"""Abstract differential IK transfer and whole-arm swept bounding boxes."""

import numpy as np

from cap_ana import Unknown
from cap_ana.poly import Poly, concat_polys, sincos, stack_polys
from cap_ana.robot import IK_RCOND, IK_STEPS


def forward_kinematics(arm, q, trig):
    """Evaluate all body frames, joint origins/axes, and the task tip in polynomial arithmetic."""
    model = arm.model
    const = q.space.constant
    sin_q, cos_q = trig
    zero, one = const(0.0), const(1.0)

    frames = [(const(np.zeros(3)), const(np.eye(3)))]
    origins, axes = [], []
    for body_id in range(1, model.nbody):
        pos, rot = frames[model.body_parentid[body_id]]
        pos = pos + (rot @ model.body_pos[body_id, :, None])[:, 0]
        rot = rot @ arm.body_rotations[body_id]
        joint_id = model.body_jntadr[body_id]
        if 0 <= joint_id < arm.dof:
            origins.append(pos)
            axes.append(rot[:, 2])
            s, c = sin_q[joint_id], cos_q[joint_id]
            rot = rot @ stack_polys([stack_polys([c, -s, zero]), stack_polys([s, c, zero]), stack_polys([zero, zero, one])])
        elif joint_id >= arm.dof:
            pos = pos + (rot @ (model.jnt_axis[joint_id, :, None] * 0.04))[:, 0]
        frames.append((pos, rot))

    if arm.tip_site is not None:
        pos, rot = frames[model.site_bodyid[arm.tip_site]]
        tip = pos + (rot @ model.site_pos[arm.tip_site, :, None])[:, 0]
    else:
        tip, rot = frames[model.body("hand").id]
    return tip, rot[:, 2], frames, origins, axes


def build_ik_system(arm, q, goal, remaining, scale):
    """Build the scaled minimum-norm IK KKT system A * [dq; lambda] = b."""
    const = q.space.constant
    dof = arm.dof

    # Expand sin(q), cos(q) to first order around q.nominal() using cached nominal trig.
    sin_nom, cos_nom = q.trig
    dq_err = q - q.nominal()
    sin_q = sin_nom + cos_nom * dq_err
    cos_q = cos_nom - sin_nom * dq_err
    quad_rem = dq_err.abs_bound() ** 2 / 2.0
    sin_q.err += quad_rem
    cos_q.err += quad_rem

    tip, normal, _, origins, axes = forward_kinematics(arm, q, (sin_q, cos_q))

    def cross(a, b):
        return stack_polys([a[i - 2] * b[i - 1] - a[i - 1] * b[i - 2] for i in range(3)])

    J = stack_polys([cross(ax, tip - orig) for ax, orig in zip(axes, origins)], axis=1)
    task_err = (goal - tip) / remaining

    if arm.tip_site is None:
        J = concat_polys([J, stack_polys(axes, axis=1)[:2]])
        task_err = concat_polys([task_err, stack_polys([-normal[1], normal[0]]) / 2.0])

    K = const(scale) @ J
    task_dim = len(task_err.err)
    top = concat_polys([const(np.eye(dof)), K.T], axis=1)
    bot = concat_polys([K, const(np.zeros((task_dim, task_dim)))], axis=1)
    A = concat_polys([top, bot], axis=0)
    b = concat_polys([const(np.zeros((dof, 1))), const(scale) @ task_err.reshape(task_dim, 1)], axis=0)
    return A, b, J


def approx_kkt_inverse(A, dof):
    """Approximate the KKT inverse via Newton-Schulz on the task Gram matrix K K^T."""
    K = A[dof:, :dof].nominal()
    gram = (K @ K.T).nominal()
    eye = np.eye(len(gram.err))
    Y = A.space.constant(eye / np.linalg.norm(gram.abs_bound(), 2))
    for _ in range(16):
        res = (eye - gram @ Y).nominal()
        if res.abs_bound().max() < np.finfo(float).eps:
            break
        Y = (Y + Y @ res).nominal()
    P = (K.T @ Y).nominal()
    top = concat_polys([np.eye(dof) - P @ K, P], axis=1)
    bot = concat_polys([P.T, -Y], axis=1)
    return concat_polys([top, bot], axis=0).nominal()


def certify_step(A, b, approx_inv, candidate, J, scale, basis_L):
    """Certify candidate residual via Neumann enclosure (I - M)^{-1} in task/null coordinates."""
    dof = len(basis_L)
    const = A.space.constant
    S = np.eye(len(A.err))
    S[:dof, :dof] = basis_L
    T = np.linalg.inv(S)

    precond = const(S) @ approx_inv
    eye = np.eye(len(S))
    defect = (const(eye) - precond @ A @ T).abs_bound()
    H = np.linalg.inv(eye - defect)
    if not np.isfinite(H).all() or (H < 0).any():
        raise Unknown("inverse enclosure")

    # Verify the concrete pseudoinverse singular-value cutoff is never triggered on the region.
    inv_bound = np.abs(T) @ H @ precond.abs_bound()
    gram_inv_bound = np.abs(scale.T) @ inv_bound[dof:, dof:] @ np.abs(scale)
    if np.linalg.norm(J.abs_bound()) * np.sqrt(np.linalg.norm(gram_inv_bound)) >= 1.0 / IK_RCOND:
        raise Unknown("pseudoinverse cutoff")

    res_bound = (H @ (precond @ (A @ candidate - b)).abs_bound()[:, 0])[:dof]
    return np.linalg.inv(basis_L) * res_bound


def fold_residuals(arm, y, residual, basis_L, remaining):
    """Fold certified step residuals into substep or tick-end error columns."""
    substep_rem = remaining % arm.ik_substeps
    if substep_rem:
        y.coeffs[0, y.space.substep_cols(substep_rem)] = residual.T
        return y

    projected = (y.space.constant(basis_L) @ (y - y.nominal()).reshape(arm.dof, 1))[:, 0]
    radius = projected.abs_bound() + np.abs(basis_L @ residual).sum(axis=1)
    out = y.nominal()
    out.coeffs[0, out.space.joint_cols] = (np.linalg.inv(basis_L) * radius).T
    return out


def ik_step(arm, q, goal, remaining):
    """Run one certified abstract differential IK substep over the full polynomial region."""
    U, singular_vals, _ = np.linalg.svd(arm.jacobian(q.center))
    scale = U.T / singular_vals[:, None]
    A, b, J = build_ik_system(arm, q, goal, remaining, scale)

    # Compute a nominal candidate with one iterative-refinement pass; certify_step bounds the full error.
    approx_inv = approx_kkt_inverse(A, arm.dof)
    candidate = approx_inv @ b
    candidate.err.fill(0.0)
    candidate = candidate + approx_inv @ (b - A @ candidate)
    candidate.err.fill(0.0)

    next_q = q + candidate[:arm.dof, 0]
    J_next = arm.jacobian(next_q.center)
    null_basis = np.linalg.svd(J_next)[2][len(J_next):]
    basis_L = np.vstack((J_next, null_basis))
    residual = certify_step(A, b, approx_inv, candidate, J, scale, basis_L)
    return fold_residuals(arm, next_q, residual, basis_L, remaining)


def link_boxes(arm, q):
    """Conservative 3D axis-aligned bounding boxes of all robot links and attached tools."""
    tip, _, frames, _, _ = forward_kinematics(arm, q, sincos(q))
    low, high = [], []
    for body_id, verts in arm.body_vertices:
        pos, rot = frames[body_id]
        lo_ax, hi_ax = [], []
        for axis in range(3):
            proj = Poly(
                q.space,
                pos.coeffs[:, :, axis, None] + rot.coeffs[:, :, axis] @ verts.T,
                pos.err[axis] + np.abs(verts) @ rot.err[axis],
            )
            l, h = proj.bounds()
            lo_ax.append(l.min())
            hi_ax.append(h.max())
        low.append(lo_ax)
        high.append(hi_ax)

    if arm.tool_low is not None:
        tip_lo, tip_hi = tip.bounds()
        low.extend(tip_lo + arm.tool_low)
        high.extend(tip_hi + arm.tool_high)
    return np.array(low), np.array(high)


def move_arm(arm, q, goal):
    """Execute one abstract `move_eef(goal)` instruction and return `(end_q, swept_boxes)`."""
    cached_trig = q.trig
    q, goal = q + 0.0, goal + 0.0
    if q.err.any():
        q_rad = q.err + np.abs(q.coeffs[:, 1:]).sum(axis=(0, 1))
        q.coeffs[:, 1:] = 0.0
        q.coeffs[0, q.space.joint_cols] = np.diag(q_rad)
    goal.coeffs[0, goal.space.goal_cols] = np.diag(goal.err)
    q.err.fill(0.0)
    goal.err.fill(0.0)
    q.trig = cached_trig or sincos(q.nominal())

    boxes = []
    low, high = link_boxes(arm, q)
    for remaining in range(IK_STEPS * arm.ik_substeps, 0, -1):
        next_q = ik_step(arm, q, goal, remaining)
        sin_q, cos_q = q.trig
        sin_dq, cos_dq = sincos(next_q.nominal() - q.nominal())
        next_q.trig = (sin_q * cos_dq + cos_q * sin_dq, cos_q * cos_dq - sin_q * sin_dq)

        next_low, next_high = link_boxes(arm, next_q)
        max_turn = (
            (next_q.nominal() - q.nominal()).abs_bound()
            + (q - q.nominal()).abs_bound()
            + (next_q - next_q.nominal()).abs_bound()
        )
        margin = (arm.sweep_weights @ np.cumsum(max_turn) ** 2 / 8.0)[:, None]
        boxes.append(np.stack((np.minimum(next_low, low) - margin, np.maximum(next_high, high) + margin), axis=-1))
        q, low, high = next_q, next_low, next_high
    return q, np.concatenate(boxes)
