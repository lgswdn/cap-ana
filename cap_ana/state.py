"""Abstract program state (environment of shared Polys) and lattice operations."""

from itertools import zip_longest
from typing import NamedTuple

import numpy as np
from scipy.sparse import csc_matrix

from cap_ana import Unknown
from cap_ana.poly import Axis, PolySpace, sincos

JOINTS = "@"
GOAL = "@goal"


def unit_circle_defect(trig, axis_mask):
    """Bound 1 - u_j^2 from sin^2(q) + cos^2(q) = 1 when a binary variable dies.

    For (sin q, cos q) = a + u_j * b with squared-length uncertainty `width`,
    unit length implies (1 - u_j^2) * |b|^2 <= width.
    """
    sin_q, cos_q = trig
    vecs = np.stack([sin_q.coeffs[axis_mask, 0], cos_q.coeffs[axis_mask, 0]], axis=-1)
    norm = np.linalg.norm(vecs[0], axis=1)
    unit_dir = np.divide(vecs[0], norm[:, None], out=np.zeros_like(vecs[0]), where=norm[:, None] > 0)
    lower_b = norm - np.abs((vecs[1:] * unit_dir).sum(axis=-1)).sum(axis=0)
    err = np.hypot(sin_q.err, cos_q.err)
    width = np.where(err <= 1.0, 4.0 * err, (1.0 + err) ** 2)
    delta = np.divide(width, lower_b ** 2, out=np.ones_like(err), where=lower_b > 0).min()
    return max(delta, np.finfo(float).eps) if delta < 1.0 else None


def remap_space(env, dest_space, row_slots, trig=None, scale=None):
    """Project every Poly in `env` onto `dest_space` using row index mapping `row_slots`."""
    def remap_poly(poly):
        out = dest_space.constant(np.zeros_like(poly.err))
        out.err += poly.err
        for row_idx, (dst_row, row) in enumerate(zip(row_slots, poly.coeffs)):
            if dst_row is None:
                out.err += np.abs(row).sum(axis=0)
            else:
                out.coeffs[dst_row] += row if scale is None else row * scale[row_idx]
        return out

    out_env = {name: remap_poly(poly) for name, poly in env.items()}
    if trig is not None:
        out_env[JOINTS].trig = tuple(map(remap_poly, trig))
        added_err = out_env[JOINTS].err - env[JOINTS].err
        for part in out_env[JOINTS].trig:
            part.err += added_err
    return out_env


def project_dead_vars(env, live_vars):
    """Drop dead program variables and downgrade binary axes that lose program support."""
    env = {k: p for k, p in env.items() if k in live_vars or k in (JOINTS, GOAL)}
    joints = env[JOINTS]
    space = joints.space
    kept_axes = {}
    trig = None
    for j, axis in enumerate(space.axes):
        mask = np.array([t[j] > 0 for t in space.terms])
        if not any(p.coeffs[mask].any() for p in env.values()):
            continue
        if axis.is_binary and not any(
            p.coeffs[mask].any() and not p.err.any() for k, p in env.items() if k != JOINTS
        ):
            trig = trig or sincos(joints.nominal())
            axis = Axis(unit_circle_defect(trig, mask))
        kept_axes[j] = axis

    dest_space = PolySpace(space.dof, tuple(kept_axes.values()), space.substeps)
    if dest_space is space:
        return env
    row_slots = [dest_space.index.get(tuple(t[i] for i in kept_axes)) for t in space.terms]
    return remap_space(env, dest_space, row_slots, trig)


def integer_bounds(lo, hi):
    return np.ceil(lo - 1e-9), np.floor(hi + 1e-9)


def restrict_var(env, var, lo, hi, is_int):
    """Tighten `env[var]` to `[lo, hi]`."""
    space = env[JOINTS].space
    split = hi > lo and len(space.axes) < space.dof
    if split:
        new_axis = Axis(0 if is_int and hi - lo == 1 else None)
        space = PolySpace(space.dof, space.axes + (new_axis,), space.substeps)
        row_slots = [space.index[t + (0,)] for t in env[JOINTS].space.terms]
        env = remap_space(env, space, row_slots)

    val = space.constant((lo + hi) / 2.0)
    if split:
        new_row = space.index[(0,) * (len(space.axes) - 1) + (1,)]
        val.coeffs[new_row, 0] = (hi - lo) / 2.0
    else:
        val.err[...] = (hi - lo) / 2.0
    return {**env, var: val}


def specialize_var(env, var, known_val):
    """Fix binary axes forced by `env[var] == known_val` before `var` goes dead."""
    poly = env[var]
    radius = (poly - poly.center).abs_bound()
    forced = {}
    for j, axis in enumerate(poly.space.axes):
        if not axis.is_binary:
            continue
        unit_exp = tuple(int(i == j) for i in range(len(poly.space.axes)))
        coeff = poly.coeffs[poly.space.index[unit_exp], 0]
        if not coeff:
            continue
        if poly.center + radius - 2.0 * abs(coeff) < known_val:
            forced[j] = np.sign(coeff)
        if poly.center - radius + 2.0 * abs(coeff) > known_val:
            forced[j] = -np.sign(coeff)

    if forced:
        space = poly.space
        kept_axes = tuple(ax for j, ax in enumerate(space.axes) if j not in forced)
        dest_space = PolySpace(space.dof, kept_axes, space.substeps)
        row_slots = [dest_space.index[tuple(e for j, e in enumerate(t) if j not in forced)] for t in space.terms]
        scale = np.array([np.prod([val ** t[j] for j, val in forced.items()]) for t in space.terms])
        env = remap_space(env, dest_space, row_slots, scale=scale)
    return restrict_var(env, var, known_val, known_val, is_int=True)


def widen_state(prev_state, curr_state, marks, integer_vars):
    """Widen expanding bounds to program constants."""
    space = curr_state[JOINTS].space
    bounds = {}
    changed = False
    for k, poly in curr_state.items():
        (a, b), (l, h) = poly.bounds(), prev_state[k].bounds()
        if k in integer_vars:
            (a, b), (l, h) = integer_bounds(a, b), integer_bounds(l, h)
        changed |= (a < l).any() or (b > h).any()
        lo = np.where(a < l, marks[np.searchsorted(marks, a, "right") - 1], l)
        hi = np.where(b > h, marks[np.searchsorted(marks, b)], h)
        if not np.isfinite([lo, hi]).all():
            raise Unknown(f"unbounded coordinate {k}")
        bounds[k] = (lo, hi)

    roots = [k for k in sorted(curr_state) if not curr_state[k].err.ndim and bounds[k][1] > bounds[k][0]][: space.dof]
    dest_space = PolySpace(space.dof, (Axis(),) * len(roots), space.substeps)
    changed |= len(prev_state[JOINTS].space.axes) != len(roots)
    widened = {}
    for k, (lo, hi) in bounds.items():
        widened[k] = dest_space.constant((lo + hi) / 2.0)
        if k in roots:
            unit_exp = tuple(int(i == roots.index(k)) for i in range(len(roots)))
            widened[k].coeffs[dest_space.index[unit_exp], 0] = (hi - lo) / 2.0
        else:
            widened[k].err[...] = (hi - lo) / 2.0
    return AbstractState(widened), changed


class Hull(NamedTuple):
    """Associative summary of consecutive Joins: coefficient box + affine direction projector."""

    space: PolySpace
    center: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    projection: csc_matrix
    binary: np.ndarray
    err: np.ndarray


def affine_hull_basis(delta, projection):
    """Orthonormal basis spanning both direction spaces plus the center displacement `delta`."""
    active = np.flatnonzero((projection.diagonal() != 0) | (delta != 0))
    local_delta = delta[active]
    span = projection[active][:, active].toarray()
    if local_delta.any():
        span += np.outer(local_delta, local_delta) / (local_delta @ local_delta)
    eigvals, basis = np.linalg.eigh(span)
    tol = np.finfo(float).eps * len(eigvals) * max(1.0, eigvals.max(initial=0.0))
    basis = basis[:, eigvals > tol]
    local_proj = csc_matrix(basis @ basis.T).tocoo()
    full_proj = csc_matrix((local_proj.data, (active[local_proj.row], active[local_proj.col])), shape=projection.shape)
    return full_proj, active, basis


def select_pivot_rows(basis, binary_mask, tol):
    """Greedy Gram-Schmidt row selection, preferring exact binary program coordinates."""
    rows = []
    work = basis.copy()
    for _ in range(work.shape[1]):
        norms = np.linalg.norm(work, axis=1)
        eligible = binary_mask & (norms ** 2 > tol)
        row = np.argmax(norms * eligible) if eligible.any() else np.argmax(norms)
        rows.append(row)
        unit = work[row] / norms[row]
        work -= np.outer(work @ unit, unit)
    return rows


class AbstractState(dict):
    """Abstract environment mapping live variables, JOINTS, and GOAL to shared Polys.

    Retains its `hull` across consecutive Joins so multi-way Join is order-independent.
    """

    def __init__(self, env, hull=None):
        super().__init__(env)
        self.hull = hull
        for poly in self.values():
            poly.freeze()

    def summary(self):
        if self.hull is not None:
            return self.hull
        keys = sorted(self)
        space = self[JOINTS].space
        values = [self[k] for k in keys]
        coeffs = np.concatenate([p.data[:, 0].reshape(space.full_size, -1) for p in values], axis=1)
        err = np.concatenate([(p.err + np.abs(p.coeffs[:, 1:]).sum(axis=(0, 1))).ravel() for p in values])
        is_program_var = np.concatenate([np.full(self[k].err.size, k != JOINTS, dtype=bool) for k in keys])
        exact = (err == 0) & is_program_var
        zero_proj = csc_matrix((coeffs.size, coeffs.size))
        return Hull(space, coeffs, coeffs, coeffs, zero_proj, np.broadcast_to(exact, coeffs.shape), err)

    def join(self, other):
        if self.keys() != other.keys():
            raise Unknown("inconsistent live bindings")
        a, b = self.summary(), other.summary()
        merged_axes = tuple(
            Axis(None if (ax_a.defect is None or ax_b.defect is None) else max(ax_a.defect, ax_b.defect))
            for ax_a, ax_b in zip_longest(a.space.axes, b.space.axes, fillvalue=Axis(0))
        )
        space = PolySpace(a.space.dof, merged_axes, a.space.substeps)

        lo, hi = np.minimum(a.lo, b.lo), np.maximum(a.hi, b.hi)
        binary = a.binary & b.binary
        for bound in (a.lo, a.hi, b.lo, b.hi):
            binary &= (bound == lo) | (bound == hi)
        projection, active, basis = affine_hull_basis((b.center - a.center).ravel(), a.projection + b.projection)
        hull = Hull(space, a.center, lo, hi, projection, binary, np.maximum(a.err, b.err))
        return self._rebuild(hull, active, basis)

    def _rebuild(self, hull, active, basis):
        """Parameterize the joined coefficient hull in shared axes; fold overflow into err."""
        space, center_0, lo, hi, _, binary_mask, base_err = hull
        axes = space.axes
        rank = basis.shape[1]
        err = base_err.copy()

        if rank and rank + len(axes) <= space.dof:
            active_binary = binary_mask.ravel()[active]
            pivots = select_pivot_rows(basis, active_binary, np.finfo(float).eps * space.num_terms * len(err))
            lift = np.linalg.solve(basis[pivots].T, basis.T).T
            chosen = active[pivots]
            half_width = (hi - lo).ravel()[chosen] / 2.0

            center = center_0.copy()
            center.ravel()[active] += lift @ (((lo + hi) / 2.0 - center_0).ravel()[chosen])
            directions = np.zeros((center_0.size, rank))
            directions[active] = lift * half_width

            new_axes = tuple(Axis(0 if is_bin else None) for is_bin in active_binary[pivots])
            axes = axes + new_axes
            coeff_blocks = np.concatenate(
                (center[space.full_rows, :, None], directions.reshape(*center_0.shape, rank)[space.full_rows]),
                axis=2,
            )
        else:
            coeff_blocks = ((lo[space.full_rows] + hi[space.full_rows]) / 2.0)[..., None]
            err += ((hi - lo) / 2.0).sum(axis=0)
            rank = 0

        dest_space = PolySpace(space.dof, axes, space.substeps)
        packed = dest_space.constant(np.zeros_like(err))
        for base_exp, block in zip(space.terms, coeff_blocks):
            for col_idx, col_vals in enumerate(block.T):
                ext_exp = base_exp + tuple(int(i == col_idx) for i in range(1, rank + 1))
                dst_row = dest_space.index.get(ext_exp)
                if dst_row is None:
                    err += np.abs(col_vals)
                else:
                    packed.coeffs[dst_row, 0] += col_vals
        packed.err = err

        names = sorted(self)
        offsets = np.cumsum([0] + [self[k].err.size for k in names])
        unpacked = {
            k: packed[start:end].reshape(*self[k].err.shape)
            for k, start, end in zip(names, offsets, offsets[1:])
        }
        return AbstractState(unpacked, hull)
