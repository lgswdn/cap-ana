"""Lower a CaP Python program into a small control-flow graph (CFG)."""

import ast
import operator
from dataclasses import dataclass

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


@dataclass
class Node:
    op: str
    successors: tuple[int, ...] = ()
    expr: ast.expr | None = None
    bind: str | None = None
    line: int = 0


@dataclass
class CFG:
    nodes: list[Node]
    entry: int

    @classmethod
    def build(cls, source):
        """Build CFG with reverse numbering so earlier nodes have larger IDs."""
        nodes = [Node("exit")]

        def add(op, successors=(), expr=None, bind=None, line=0):
            nodes.append(Node(op, successors, expr, bind, line))
            return len(nodes) - 1

        def lower_block(stmts, next_id, break_id=None, continue_id=None):
            # Walking statements in reverse gives earlier statements larger node IDs,
            # so a max-heap worklist visits both branches before their join node.
            for stmt in reversed(stmts):
                match stmt:
                    case ast.If(test=test):
                        then_id = lower_block(stmt.body, next_id, break_id, continue_id)
                        else_id = lower_block(stmt.orelse, next_id, break_id, continue_id)
                        cond = parse_guard(test)
                        if then_id != else_id or cond is not None:
                            next_id = add("branch", (then_id, else_id), cond, None, stmt.lineno)
                        else:
                            next_id = then_id

                    case ast.While(test=test, orelse=[]):
                        header = add("branch", (), parse_guard(test), None, stmt.lineno)
                        body_id = lower_block(stmt.body, header, break_id=next_id, continue_id=header)
                        nodes[header].successors = (body_id, next_id)
                        next_id = header

                    case ast.For(
                        target=ast.Name(id=var_name),
                        iter=ast.Call(func=ast.Name(id="range"), args=[bound], keywords=[]),
                        orelse=[],
                    ):
                        # Lower `for x in range(n)` into a standard counter loop with private locals.
                        counter, limit = f"@{len(nodes)}", f"@end{len(nodes)}"
                        cond = ast.Compare(ast.Name(counter), [ast.Lt()], [ast.Name(limit)])
                        header = add("branch", (), cond, None, stmt.lineno)
                        step = add(
                            "assign", (header,),
                            ast.BinOp(ast.Name(counter), ast.Add(), ast.Constant(1)),
                            counter, stmt.lineno,
                        )
                        body_id = lower_block(stmt.body, step, break_id=next_id, continue_id=step)
                        bind = add("assign", (body_id,), ast.Name(counter), var_name, stmt.lineno)
                        nodes[header].successors = (bind, next_id)
                        init = add("assign", (header,), ast.Constant(0), counter, stmt.lineno)
                        next_id = add("range", (init,), bound, limit, stmt.lineno)

                    case ast.Continue() if continue_id is not None:
                        next_id = continue_id

                    case ast.Break() if break_id is not None:
                        next_id = break_id

                    case ast.AugAssign(target=ast.Name(id=var_name), op=op, value=rhs):
                        expr = ast.BinOp(ast.Name(var_name), op, rhs)
                        next_id = add("assign", (next_id,), expr, var_name, stmt.lineno)

                    case ast.Assign(targets=[ast.Name(id=var_name)]):
                        next_id = add("assign", (next_id,), stmt.value, var_name, stmt.lineno)

                    case ast.Expr(value=ast.Call(func=ast.Name(id=fn), args=args, keywords=[])):
                        if fn == "move_eef" and len(args) == 1:
                            next_id = add("move", (next_id,), args[0], None, stmt.lineno)
                        elif args or fn not in ("open_gripper", "close_gripper"):
                            raise ValueError(f"unsupported instruction on line {stmt.lineno}")

                    case _:
                        raise ValueError(f"unsupported statement on line {stmt.lineno}")
            return next_id

        entry = lower_block(ast.parse(source).body, 0)
        return cls(nodes, entry)

    def liveness(self):
        """Standard backward liveness: live_in(n) = use(n) U (live_out(n) - def(n))."""
        live = [
            ({e.id for e in ast.walk(node.expr) if isinstance(e, ast.Name)} - {"sensor"}) if node.expr else set()
            for node in self.nodes
        ]
        prev_total = -1
        while prev_total != (total := sum(map(len, live))):
            prev_total = total
            for names, node in zip(live, self.nodes):
                for succ in node.successors:
                    names |= live[succ] - {node.bind}
        return live


def parse_guard(expr):
    """Normalize a branch condition; return None for unknown sensor feedback."""
    match expr:
        case ast.Constant(value=val) if type(val) in (bool, int, float):
            return ast.Compare(ast.Constant(int(bool(val))), [ast.Eq()], [ast.Constant(1)])
        case ast.UnaryOp(op=ast.Not(), operand=ast.Call() as inner):
            return parse_guard(inner)
        case ast.Call(func=ast.Name(id="feedback"), args=[ast.Constant(value=str())], keywords=[]):
            return None
    return expr


def eval_expr(expr, env, number=lambda x: x):
    """Evaluate a pure AST expression in `env`."""
    def evaluate(sub):
        return eval_expr(sub, env, number)

    match expr:
        case ast.Constant(value=val) if type(val) in (int, float):
            return number(val)
        case ast.Name(id=name):
            return env[name]
        case ast.List(elts=items) | ast.Tuple(elts=items):
            return tuple(map(evaluate, items))
        case ast.UnaryOp(op=ast.USub(), operand=inner):
            return -evaluate(inner)
        case ast.BinOp(left=a, op=op, right=b) | ast.Compare(left=a, ops=[op], comparators=[b]) if type(op) in OPS:
            return OPS[type(op)](evaluate(a), evaluate(b))
    raise ValueError(f"unsupported expression on line {expr.lineno}")
