"""Polynomial-plus-interval algebra shared by program scalars, joints, and IK."""

from functools import cached_property, lru_cache
from math import factorial, prod
from typing import NamedTuple

import numpy as np
from scipy.sparse import csc_matrix

from cap_ana import Unknown

MAX_DEGREE = 5


class Axis(NamedTuple):
    """One shared normalized variable u_j in [-1, 1].

    defect: None for continuous u_j; 0 for binary u_j in {-1, +1};
            positive delta when a unit-circle constraint proves 0 <= 1 - u_j^2 <= delta.
    """

    defect: float | None = None

    @property
    def is_binary(self):
        return self.defect == 0

    @property
    def is_constrained(self):
        return self.defect is not None


@lru_cache
def build_basis(axes, max_degree=MAX_DEGREE):
    """Constrained switches take degree in {0, 1}; continuous axes have total degree <= max_degree."""
    if not axes:
        return {(): 0}
    if axes[0].is_constrained:
        terms = [(deg, *rest) for deg in (0, 1) for rest in build_basis(axes[1:], max_degree)]
    else:
        terms = [
            (deg, *rest)
            for deg in range(max_degree + 1)
            for rest in build_basis(axes[1:], max_degree - deg)
        ]
    return {term: idx for idx, term in enumerate(terms)}


@lru_cache
def build_full_basis(dof, max_degree=MAX_DEGREE):
    """Fixed superset basis containing every active basis with up to `dof` axes."""
    def enumerate_terms(left_axes, left_excess):
        if left_axes == 0:
            return [()]
        return [
            (deg, *rest)
            for deg in range(left_excess + 2)
            for rest in enumerate_terms(left_axes - 1, left_excess - max(0, deg - 1))
        ]
    return {term: idx for idx, term in enumerate(enumerate_terms(dof, max_degree - 1))}


@lru_cache(32)
class PolySpace:
    """Fixed-degree polynomial basis for a robot model and active axes.

    Coefficient array layout: (num_terms, num_cols, *value_shape)
      col 0              : nominal polynomial P(u)
      col 1 .. dof       : joint error variables v_q
      col dof+1 .. dof+3 : 3D goal error variables v_g
      remaining cols     : per-substep IK residual variables
    """

    def __init__(self, dof, axes=(), substeps=1):
        self.dof = dof
        self.axes = tuple(axes)
        self.substeps = substeps
        self.order = MAX_DEGREE

        self.index = build_basis(self.axes, self.order)
        self.terms = tuple(self.index)
        full_basis = build_full_basis(dof, self.order)
        self.full_rows = np.array([full_basis[t + (0,) * (dof - len(self.axes))] for t in self.terms])
        self.full_size = len(full_basis)
        self.num_terms = len(self.terms)

        self.num_cols = substeps * dof + 4
        self.joint_cols = slice(1, 1 + dof)
        self.goal_cols = slice(1 + dof, 4 + dof)

    def substep_cols(self, substep_slot):
        start = substep_slot * self.dof + 4
        return slice(start, start + self.dof)

    def constant(self, value):
        coeffs = np.zeros((self.num_terms, self.num_cols, *np.shape(value)))
        coeffs[0, 0] = value
        return Poly(self, coeffs)

    @cached_property
    def mul_table(self):
        """Precompute product row index for every pair of basis monomials."""
        lookup = self.index.copy()
        rows = np.empty((self.num_terms, self.num_terms), dtype=int)
        for i, exp_a in enumerate(self.terms):
            for j, exp_b in enumerate(self.terms[: i + 1]):
                # Constrained axes satisfy u^2 ~= 1, so for {0, 1} exponents 1+1 reduces to 0 (= |x-y|).
                prod_exp = tuple(
                    abs(x - y) if ax.is_constrained else x + y
                    for x, y, ax in zip(exp_a, exp_b, self.axes)
                )
                rows[i, j] = rows[j, i] = lookup.setdefault(prod_exp, len(lookup))
        return rows, len(lookup)

    def multiply_coeffs(self, lhs, rhs, op):
        """Sparse batched polynomial coefficient multiplication using `op`."""
        rows, table_size = self.mul_table
        out_shape = op(lhs[0], rhs[0]).shape
        out = np.zeros((table_size, prod(out_shape)))
        nz_a = np.flatnonzero(lhs.reshape(self.num_terms, -1).any(axis=1))
        nz_b = np.flatnonzero(rhs.reshape(self.num_terms, -1).any(axis=1))
        batch_size = max(1, 2**22 // max(lhs[0].size, rhs[0].size, prod(out_shape), 1))
        total_pairs = len(nz_a) * len(nz_b)

        for start in range(0, total_pairs, batch_size):
            pair = np.arange(start, min(start + batch_size, total_pairs))
            ia, ib = nz_a[pair // len(nz_b)], nz_b[pair % len(nz_b)]
            collect = csc_matrix(
                (np.ones(len(pair)), rows[ia, ib], np.arange(len(pair) + 1)),
                shape=(table_size, len(pair)),
            )
            out += collect @ op(lhs[ia], rhs[ib]).reshape(len(pair), -1)
        return out.reshape(table_size, *out_shape)


class Poly:
    """Power polynomial P(u, v) plus a symmetric interval remainder [-err, +err]."""

    __array_priority__ = 1000

    def __init__(self, space, coeffs, err=0):
        self.space = space
        self.data = coeffs
        self.err = np.broadcast_to(err, coeffs.shape[2:]).astype(float, copy=True)
        self.trig = None

    def freeze(self):
        """Expand to fixed full-basis row indices so states can be joined directly."""
        if len(self.data) != self.space.full_size:
            full = np.zeros((self.space.full_size, *self.data.shape[1:]))
            full[self.space.full_rows] = self.data
            self.data = full
        if self.trig is not None:
            for part in self.trig:
                part.freeze()
        return self

    @property
    def coeffs(self):
        if len(self.data) == self.space.num_terms:
            return self.data
        return self.data[self.space.full_rows]

    @property
    def center(self):
        return self.data[0, 0]

    def __getitem__(self, idx):
        sl = (slice(None), slice(None), *np.index_exp[idx])
        return Poly(self.space, self.coeffs[sl], self.err[idx])

    def reshape(self, *shape):
        return Poly(self.space, self.coeffs.reshape(*self.coeffs.shape[:2], *shape), self.err.reshape(shape))

    @property
    def T(self):
        return Poly(self.space, self.coeffs.swapaxes(-1, -2), self.err.T)

    def nominal(self):
        """Drop shared error columns v and interval remainder, keeping only P_0(u)."""
        c = self.coeffs.copy()
        c[:, 1:] = 0.0
        return Poly(self.space, c)

    def is_fixed(self):
        c = self.coeffs
        return not (c[1:].any() or c[0, 1:].any() or self.err.any())

    def bounds(self):
        """Symmetric interval enclosure: center +- (sum of non-constant |coeffs| + err)."""
        radius = np.abs(self.coeffs[1:, 0]).sum(axis=0) + np.abs(self.coeffs[:, 1:]).sum(axis=(0, 1)) + self.err
        return self.center - radius, self.center + radius

    def abs_bound(self):
        """Upper bound on |P(u) + Q(u)v + err|."""
        return np.abs(self.coeffs).sum(axis=(0, 1)) + self.err

    def _align(self, other):
        ndim = max(self.err.ndim, other.err.ndim)
        return [
            p.coeffs.reshape(*p.coeffs.shape[:2], *(1,) * (ndim - p.err.ndim), *p.err.shape)
            for p in (self, other)
        ]

    def __neg__(self):
        return Poly(self.space, -self.coeffs, self.err)

    def __add__(self, other):
        if not isinstance(other, Poly):
            other = self.space.constant(other)
        lhs, rhs = self._align(other)
        return Poly(self.space, lhs + rhs, self.err + other.err)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __truediv__(self, other):
        if isinstance(other, Poly):
            if not other.is_fixed():
                raise Unknown("variable divisor")
            other = other.center
        if np.any(np.asarray(other) == 0):
            raise Unknown("zero divisor")
        return self * (1.0 / other)

    def __mul__(self, other):
        return self._mul(other, np.multiply)

    __rmul__ = __mul__

    def __matmul__(self, other):
        return self._mul(other, np.matmul)

    def _mul(self, other, op):
        if not isinstance(other, Poly):
            other = self.space.constant(other)
        space = self.space
        lhs, rhs = self._align(other)

        # (P1 + Q1 v)(P2 + Q2 v) = P1 P2 + (P1 Q2 + Q1 P2) v + O(v^2)
        nom = space.multiply_coeffs(lhs[:, :1], rhs[:, :1], op)
        active_a = lhs.reshape(space.num_terms, lhs.shape[1], -1).any(axis=(0, 2))[1:]
        active_b = rhs.reshape(space.num_terms, rhs.shape[1], -1).any(axis=(0, 2))[1:]
        used_v = np.flatnonzero(active_a | active_b) + 1

        out = np.zeros((len(nom), lhs.shape[1], *nom.shape[2:]))
        out[:, :1] = nom
        if used_v.size:
            out[:, used_v] = (
                space.multiply_coeffs(lhs[:, :1], rhs[:, used_v], op)
                + space.multiply_coeffs(lhs[:, used_v], rhs[:, :1], op)
            )

        def mag(arr):
            return np.abs(arr).sum(axis=(0, 1))

        err = op(mag(lhs), other.err) + op(self.err, mag(rhs) + other.err) + op(mag(lhs[:, 1:]), mag(rhs[:, 1:]))
        for axis_idx, axis in enumerate(space.axes):
            if axis.defect:
                has_u = [t[axis_idx] > 0 for t in space.terms]
                err += axis.defect * op(mag(lhs[has_u]), mag(rhs[has_u]))

        return Poly(space, out[: space.num_terms], err + mag(out[space.num_terms :]))


def concat_polys(polys, axis=0):
    return Poly(
        polys[0].space,
        np.concatenate([p.coeffs for p in polys], axis=axis + 2),
        np.concatenate([p.err for p in polys], axis=axis),
    )


def stack_polys(polys, axis=0):
    return Poly(
        polys[0].space,
        np.stack([p.coeffs for p in polys], axis=axis + 2),
        np.stack([p.err for p in polys], axis=axis),
    )


def sincos(x):
    """Taylor-model enclosure of (sin(x), cos(x)) expanded around x.center."""
    dx = x - x.center
    term = x.space.constant(np.ones_like(x.err))
    sin_dx, cos_dx = term * 0.0, term
    dx_bound = dx.abs_bound()

    for k in range(1, 17):
        term = term * dx / k
        sign = (-1) ** (k // 2)
        if k % 2:
            sin_dx = sin_dx + term * sign
        else:
            cos_dx = cos_dx + term * sign
        rem = dx_bound ** (k + 1) / factorial(k + 1)
        if np.max(rem) < np.finfo(float).eps:
            break

    sin_c, cos_c = np.sin(x.center), np.cos(x.center)
    sin_x = sin_dx * cos_c + cos_dx * sin_c
    cos_x = cos_dx * cos_c - sin_dx * sin_c
    sin_x.err += rem
    cos_x.err += rem
    return sin_x, cos_x
