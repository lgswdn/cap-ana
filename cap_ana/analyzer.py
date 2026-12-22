"""Forward abstract interpretation over the CaP control-flow graph."""

import ast
from functools import reduce
from typing import NamedTuple

import numpy as np

from cap_ana import Unknown
from cap_ana.cfg import CFG, OPS, eval_expr
from cap_ana.ik import move_arm
from cap_ana.poly import PolySpace, stack_polys
from cap_ana.robot import swept_boxes
from cap_ana.state import (
    GOAL,
    JOINTS,
    AbstractState,
    integer_bounds,
    project_dead_vars,
    restrict_var,
    specialize_var,
    widen_state,
)

WIDENING_DELAY = 4


class VoxelGrid(NamedTuple):
    origin: tuple
    resolution: float
    grid: np.ndarray

    @classmethod
    def from_boxes(cls, boxes, resolution):
        """Rasterize 3D link boxes (shape: N x 3 x 2) above the table (z >= 0)."""
        above = boxes[boxes[:, 2, 1] >= 0]
        above[:, 2, 0] = np.maximum(0.0, above[:, 2, 0])
        origin = np.floor(above[:, :, 0].min(axis=0) / resolution) * resolution
        first, last = np.floor((above - origin[:, None]) / resolution).astype(int).transpose(2, 0, 1)
        grid = np.zeros(last.max(axis=0) + 1, dtype=bool)
        for (x0, y0, z0), (x1, y1, z1) in zip(first, last + 1):
            grid[x0:x1, y0:y1, z0:z1] = True
        return cls(tuple(map(float, origin)), resolution, grid)


def is_integral_expr(expr, integer_vars):
    """Return True if `expr` is guaranteed to evaluate to an exact integer."""
    return all(
        not isinstance(node, (ast.Div, ast.List, ast.Tuple, ast.Call))
        and (not isinstance(node, ast.Name) or node.id in integer_vars)
        and (not isinstance(node, ast.Constant) or type(node.value) is int)
        for node in ast.walk(expr)
    )


def eval_branch(node, env, integer_vars):
    """Yield `(successor_id, narrowed_env)` for every feasible branch of `node`."""
    expr = node.expr
    if expr is None:
        yield from zip(node.successors, (env, env))
        return
    if not isinstance(expr, ast.Compare) or len(expr.ops) != 1:
        raise Unknown("condition")

    space = env[JOINTS].space
    lhs_ast, rhs_ast = expr.left, expr.comparators[0]
    lhs = eval_expr(lhs_ast, env, space.constant)
    rhs = eval_expr(rhs_ast, env, space.constant)
    lo, hi = (lhs - rhs).bounds()
    is_int = is_integral_expr(lhs_ast, integer_vars) and is_integral_expr(rhs_ast, integer_vars)
    if is_int:
        lo, hi = integer_bounds(lo, hi)

    op = expr.ops[0]
    cmp_fn = OPS[type(op)]
    outcomes = {cmp_fn(v, 0) for v in (lo, hi, np.clip(0, lo, hi))}
    for truth in outcomes:
        succ = node.successors[0 if truth else 1]
        out_env = env
        if len(outcomes) > 1 and not isinstance(op, (ast.Eq, ast.NotEq)):
            var_ast, var_poly, bound_poly = (lhs_ast, lhs, rhs) if isinstance(lhs_ast, ast.Name) else (rhs_ast, rhs, lhs)
            if isinstance(var_ast, ast.Name) and bound_poly.is_fixed():
                var_lo, var_hi = var_poly.bounds()
                if is_int:
                    var_lo, var_hi = integer_bounds(var_lo, var_hi)
                is_strict = truth == isinstance(op, (ast.Lt, ast.Gt))
                gap = int(is_int and is_strict)
                lhs_smaller = truth == isinstance(op, (ast.Lt, ast.LtE))
                var_is_upper_bounded = lhs_smaller == (var_ast is lhs_ast)
                if var_is_upper_bounded:
                    var_hi = min(var_hi, bound_poly.center - gap)
                else:
                    var_lo = max(var_lo, bound_poly.center + gap)
                if var_lo > var_hi:
                    continue
                out_env = restrict_var(env, var_ast.id, var_lo, var_hi, is_int)
        yield succ, out_env


class PoseAnalyzer:
    """Whole-arm forward static analyzer for CaP robot programs."""

    def __init__(self, robot, *, init_eef=(0.35, 0, 0.35), voxel_res=0.025):
        self.robot = robot
        self.init_eef = init_eef
        self.voxel_res = voxel_res
        self.q = np.array(list(robot.controller(robot.q_home, init_eef))[-1])

    def _move(self, env, target, boxes):
        q = env[JOINTS]
        if q.is_fixed() and target.is_fixed():
            path = [q.center, *self.robot.controller(q.center, target.center)]
            end_q, swept = q.space.constant(path[-1]), swept_boxes(self.robot, path)
        else:
            end_q, swept = move_arm(self.robot, q, target)
        boxes.append(swept)
        return {**env, JOINTS: end_q, GOAL: target}

    def _transfer(self, node_id, cfg, live, integer_vars, incoming, updates, known_ints, widened, boxes):
        """Apply the abstract semantics of `cfg.nodes[node_id]`."""
        node = cfg.nodes[node_id]
        track_int = node.op == "branch" or node.bind in integer_vars
        try:
            known_val = eval_expr(node.expr, known_ints) if track_int and node.expr else None
        except KeyError:
            known_val = None

        if node.op == "branch":
            common_vars = set.intersection(*(set(env) for env in incoming.values()))
            outputs = {}
            for pred in reversed(incoming):
                for succ, env in eval_branch(node, incoming[pred], integer_vars):
                    if known_val is not None and succ != node.successors[0 if known_val else 1]:
                        continue
                    if (node_id, succ) in widened and pred not in updates:
                        continue
                    keep = live[succ] | common_vars
                    branch_state = AbstractState({k: v for k, v in env.items() if k in keep})
                    outputs[succ] = outputs[succ].join(branch_state) if succ in outputs else branch_state
            return outputs

        env = reduce(AbstractState.join, incoming.values())
        if (
            node.op == "assign"
            and isinstance(node.expr, ast.Call)
            and isinstance(node.expr.func, ast.Name)
            and node.expr.func.id == "sensor"
            and len(node.expr.args) == 2
            and not node.expr.keywords
        ):
            lo = float(eval_expr(node.expr.args[0], env, env[JOINTS].space.constant).bounds()[0])
            hi = float(eval_expr(node.expr.args[1], env, env[JOINTS].space.constant).bounds()[1])
            if lo > hi:
                raise Unknown("empty sensor range")
            known_ints.pop(node.bind, None)
            return {node.successors[0]: restrict_var(env, node.bind, lo, hi, is_int=False)}
        rhs = eval_expr(node.expr, env, env[JOINTS].space.constant)
        if isinstance(rhs, tuple):
            rhs = stack_polys(rhs)
        if node.op == "range" and not (rhs.is_fixed() and float(rhs.center).is_integer()):
            raise Unknown("range")
        if node.op == "move":
            return {node.successors[0]: self._move(env, rhs, boxes)}
        if node.bind in integer_vars:
            if known_val is None:
                known_ints.pop(node.bind, None)
            else:
                known_ints[node.bind] = known_val
        return {node.successors[0]: {**env, node.bind: rhs}}

    @np.errstate(over="raise", invalid="raise")
    def analyze(self, source):
        """Solve the forward dataflow equations and return the swept VoxelGrid."""
        cfg = CFG.build(source)
        writes = [n for n in cfg.nodes if n.op in ("assign", "range")]
        integer_vars = {n.bind for n in writes}
        while non_int := {n.bind for n in writes if not is_integral_expr(n.expr, integer_vars)} & integer_vars:
            integer_vars -= non_int

        constants = {
            float(e.value)
            for node in cfg.nodes if node.expr
            for e in ast.walk(node.expr)
            if isinstance(e, ast.Constant) and type(e.value) in (int, float)
        }
        marks = np.array(sorted({-np.inf, 0.0, np.inf} | {c + d for c in constants for d in (-1, 0, 1)}))
        live = cfg.liveness()

        boxes = [swept_boxes(self.robot, [self.q])]
        const = PolySpace(self.robot.dof, (), self.robot.ik_substeps).constant
        init_state = AbstractState({JOINTS: const(self.q), GOAL: const(self.init_eef)})

        # Each CFG node receives one state per predecessor edge; pending tracks newly updated edges.
        inputs = {cfg.entry: {-1: init_state}}
        pending = {cfg.entry: {-1: {}}}
        visits, widened = {}, set()

        try:
            # Reverse node numbering ensures max(pending) drains both branches before their join.
            while pending and (node_id := max(pending)):
                updates = pending.pop(node_id)
                known_ints = dict(set.intersection(*(set(facts.items()) for facts in updates.values())))
                outputs = self._transfer(
                    node_id, cfg, live, integer_vars, inputs[node_id], updates, known_ints, widened, boxes
                )
                is_partial = len(updates) < len(inputs[node_id])
                for succ, state in outputs.items():
                    facts = {k: v for k, v in known_ints.items() if k in live[succ]}
                    for dead_var in sorted((known_ints.keys() & state.keys()) - live[succ]):
                        if not state[dead_var].is_fixed():
                            state = specialize_var(state, dead_var, known_ints[dead_var])
                    out_state = AbstractState(project_dead_vars(state, live[succ]))

                    edge = (node_id, succ)
                    succ_inputs = inputs.setdefault(succ, {})
                    if is_partial:
                        visits[edge] = visits.get(edge, 0) + 1
                        if edge in widened or visits[edge] > WIDENING_DELAY:
                            out_state, changed = widen_state(succ_inputs[node_id], out_state, marks, integer_vars)
                            if not changed and edge in widened:
                                continue
                            widened.add(edge)
                            facts = {}

                    queued = pending.setdefault(succ, {})
                    if node_id in queued:
                        out_state = succ_inputs[node_id].join(out_state)
                        facts = {k: v for k, v in facts.items() if queued[node_id].get(k) == v}
                    queued[node_id] = facts
                    succ_inputs[node_id] = out_state
        except (Unknown, np.linalg.LinAlgError, FloatingPointError) as exc:
            raise Unknown(f"line {cfg.nodes[node_id].line}: {exc}") from exc

        return VoxelGrid.from_boxes(np.concatenate(boxes), self.voxel_res)
