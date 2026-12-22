"""MuJoCo robot models, concrete differential IK, and concrete swept bounds."""

from functools import cached_property
from itertools import product
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ASSETS = Path(__file__).resolve().parents[1] / "assets"
IK_STEPS = 16
IK_RCOND = 1e-3


def swept_boxes(arm, joint_path):
    """Bound the 3D volume swept by all links along a piecewise-linear joint path."""
    low, high = np.asarray([arm.link_bounds(q) for q in joint_path]).swapaxes(0, 1)
    if len(joint_path) == 1:
        return np.stack((low[0], high[0]), axis=-1)

    # Second-derivative interpolation margin between consecutive joint waypoints.
    delta_q = np.abs(np.diff(joint_path, axis=0))
    margin = (np.cumsum(delta_q, axis=1) ** 2 @ arm.sweep_weights.T / 8.0)[:, :, None]
    lo = np.minimum(low[:-1], low[1:]) - margin
    hi = np.maximum(high[:-1], high[1:]) + margin
    return np.stack((lo, hi), axis=-1).reshape(-1, 3, 2)


class SerialArm:
    """Base class for a MuJoCo serial manipulator with differential IK."""

    ik_substeps = 1
    tool_low = None
    tool_high = None
    tip_site = None

    @property
    def dof(self):
        return len(self.q_home)

    def load(self, xml_path):
        self.model = m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(m)
        self.geom_rotations = Rotation.from_quat(m.geom_quat[:, [1, 2, 3, 0]]).as_matrix()
        self.body_rotations = Rotation.from_quat(m.body_quat[:, [1, 2, 3, 0]]).as_matrix()
        self.body_depths = np.zeros(m.nbody, dtype=int)
        for b in range(1, m.nbody):
            self.body_depths[b] = min(self.dof, self.body_depths[m.body_parentid[b]] + m.body_jntnum[b])

    def set_joints(self, q):
        self.data.qpos[:self.dof] = q[:self.dof]
        self.data.qpos[self.dof:] = 0.04
        mujoco.mj_forward(self.model, self.data)

    def _current_tip(self):
        if self.tip_site is not None:
            return self.data.site_xpos[self.tip_site]
        return self.data.body("hand").xpos

    def tip(self, q):
        self.set_joints(q)
        return self._current_tip().copy()

    def jacobian(self, q):
        self.set_joints(q)
        m, d = self.model, self.data
        pos_jac = np.zeros((3, m.nv))
        if self.tip_site is not None:
            mujoco.mj_jacSite(m, d, pos_jac, None, self.tip_site)
            return pos_jac[:, :self.dof]
        rot_jac = np.zeros_like(pos_jac)
        mujoco.mj_jacBody(m, d, pos_jac, rot_jac, m.body("hand").id)
        return np.vstack((pos_jac, rot_jac[:2]))[:, :self.dof]

    def task_linearization(self, q, target, remaining):
        J = self.jacobian(q)
        if self.tip_site is not None:
            return J, (target - self.data.site_xpos[self.tip_site]) / remaining
        hand = self.data.body("hand")
        normal = hand.xmat.reshape(3, 3)[:, 2]
        err = np.r_[(target - hand.xpos) / remaining, -normal[1] / 2.0, normal[0] / 2.0]
        return J, err

    def controller(self, start, target, steps=IK_STEPS):
        q = np.asarray(start, dtype=float)
        goal = np.asarray(target, dtype=float)
        for remaining in range(steps * self.ik_substeps, 0, -1):
            J, err = self.task_linearization(q, goal, remaining)
            q = np.clip(q + np.linalg.pinv(J, rcond=IK_RCOND) @ err, *self.stops)
            yield q

    def geom_vertices(self, geom_id, local_verts):
        return local_verts @ self.geom_rotations[geom_id].T + self.model.geom_pos[geom_id]

    def link_vertices(self):
        d = self.data
        for body_id, local_verts in self.body_vertices:
            world_verts = d.xpos[body_id] + local_verts @ d.xmat[body_id].reshape(3, 3).T
            yield self.body_depths[body_id], world_verts

    @cached_property
    def sweep_weights(self):
        """Per-link chain reach weights for second-derivative arc bounds."""
        self.set_joints(self.q_home)
        anchors = self.data.xanchor[:self.dof]
        depths, points = zip(*self.link_vertices())
        reach = [np.linalg.norm(v - anchors[d - 1], axis=1).max() for d, v in zip(depths, points)]
        if self.tool_low is not None:
            tip_reach = np.linalg.norm(self._current_tip() - anchors[-1])
            depths += (self.dof,) * len(self.tool_low)
            reach += [tip_reach] * len(self.tool_low)

        depths = np.asarray(depths)
        reach = np.asarray(reach)
        segment_lengths = np.r_[np.linalg.norm(np.diff(anchors, axis=0), axis=1), 0.0]
        weights = (np.arange(len(anchors)) < depths[:, None] - 1) * segment_lengths
        active = np.flatnonzero(depths)
        weights[active, depths[active] - 1] = reach[active]
        return weights

    def link_bounds(self, q):
        self.set_joints(q)
        low, high = (np.asarray(side) for side in zip(*((v.min(0), v.max(0)) for _, v in self.link_vertices())))
        if self.tool_low is not None:
            tip = self._current_tip()
            low = np.vstack((low, tip + self.tool_low))
            high = np.vstack((high, tip + self.tool_high))
        return low, high


class RoboPanoptes9DOF(SerialArm):
    q_home = (0.0, 0.3, 0.0, -0.65, 0.0, -0.85, 0.0, -0.8, 0.0)

    def __init__(self):
        self.load(ASSETS / "robopanoptes/snake_up.xml")
        m = self.model
        m.body("base").pos[:] = (0.18, 0.0, 0.105)
        self.tip_site = m.site("head_center").id
        self.stops = m.jnt_range.T.copy()
        corners = np.array(list(product((-1, 1), repeat=3)))
        self.body_vertices = [
            (body_id, self.geom_vertices(geom_id, aabb[:3] + corners * aabb[3:]))
            for geom_id, (body_id, aabb) in enumerate(zip(m.geom_bodyid, m.geom_aabb))
        ]


class Franka7DOF(SerialArm):
    stops = np.array([
        [-2.89, -1.76, -2.89, -3.07, -2.89, -0.01, -2.89],
        [2.89, 1.76, 2.89, -0.07, 2.89, 3.75, 2.89],
    ])
    q_home = (0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853)

    def __init__(self):
        self.load(ASSETS / "menagerie/franka_emika_panda/scene.xml")
        m = self.model
        self.body_vertices = []
        is_visual_mesh = (m.geom_group != 3) & (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
        for body_id in range(1, m.nbody):
            points = [np.zeros((1, 3)), m.body_pos[m.body_parentid == body_id]]
            for geom_id in np.flatnonzero(is_visual_mesh & (m.geom_bodyid == body_id)):
                mesh_id = m.geom_dataid[geom_id]
                start = m.mesh_vertadr[mesh_id]
                verts = m.mesh_vert[start : start + m.mesh_vertnum[mesh_id]]
                points.append(self.geom_vertices(geom_id, verts))
            hull_pts = np.vstack(points)
            self.body_vertices.append((body_id, hull_pts[ConvexHull(hull_pts).vertices]))
