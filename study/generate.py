"""Generate algebraic exercises from eight explicit sets of geometric laws.

A tree's internal nodes are operations, never dummy binders. Every theorem
has a fixed leaf naming convention, so names cannot inflate the corpus.
"""

import hashlib
import itertools
import json
from pathlib import Path
import random

# Each symbol has a fixed arity. The contexts are local hypotheses, not imports
# of declarations being proved. The target may mention a different operation.
SUITES = {
    "pushforward": (
        "Transport of vector fields by a connection-preserving map",
        "map",
        "push",
        [("bracket", 2), ("cov", 2), ("curv", 3), ("neg", 1)],
    ),
    "pullback": (
        "Pullback of differential forms commutes with product, sum and differentiation",
        "map",
        "pull",
        [("wedge", 2), ("plus", 2), ("extD", 1), ("neg", 1)],
    ),
    "lie_derivative": (
        "Lie derivative on forms is a derivation and commutes with d",
        "derive",
        "lie",
        [("wedge", 2), ("add", 2), ("d", 1), ("neg", 1)],
    ),
    "directional": (
        "Directional derivative of scalar functions with product and sum rules",
        "derive",
        "diff",
        [("mul", 2), ("add", 2), ("neg", 1), ("sub", 2)],
    ),
    "parallel": (
        "Parallel sections are closed under linear combinations and parallel endomorphisms",
        "closed",
        "parallel",
        [("add", 2), ("sub", 2), ("neg", 1), ("endo", 1)],
    ),
    "smooth": (
        "Closure of smooth vector fields under bracket, connection and curvature",
        "closed",
        "smooth",
        [("bracket", 2), ("nabla", 2), ("curv", 3), ("scale", 1)],
    ),
    "adjoint": (
        "Move sums and compositions of endomorphisms across a metric pairing",
        "adjoint",
        "adj",
        [("compose", 2), ("plus", 2), ("minus", 2), ("adj", 1)],
    ),
    "metric": (
        "Metric compatibility and adjoints on vector fields",
        "pair",
        "metric",
        [("plus", 2), ("neg", 1), ("selfAdjoint", 1), ("operator", 1)],
    ),
}
ROOT = Path(__file__).resolve().parents[1]
COUNTS = {"train": 64, "validation": 4, "test": 16}


def app(name, *args):
    return "(" + " ".join(["p." + name, *args]) + ")"


def target(kind, op, name, args, transformed, call=app):
    if kind == "derive" and name in ("wedge", "mul"):
        return call(
            "add",
            call(name, transformed[0], args[1]),
            call(name, args[0], transformed[1]),
        )
    if kind == "adjoint":
        if name == "compose":
            return call(name, *reversed(transformed))
        if name == "adj":
            return args[0]
    if kind == "pair":
        if name == "plus":
            return call("sum", *transformed)
        if name == "neg":
            return call("opposite", *transformed)
        adj = "dual" if name == "operator" else name
        return call(op, args[0], call(adj, "w"))
    return call(name, *transformed)


def context(description, kind, op, ops):
    def plain(name, *args):
        return "(" + " ".join([name, *args]) + ")"

    typ = "R" if kind == "pair" else "Prop" if kind == "closed" else "V"
    extra = " (R : Type)" if kind == "pair" else ""
    lines = [
        "import Std",
        "",
        "-- " + description,
        "structure Laws (V : Type)" + extra + " where",
    ]
    for name, n in ops:
        lines.append("  " + name + " : " + "V → " * n + "V")
    if op not in dict(ops):
        lines.append("  " + op + " : V → " + ("V → " if kind == "pair" else "") + typ)
    if kind == "pair":
        lines += ["  dual : V → V", "  sum : R → R → R", "  opposite : R → R"]
    for name, n in ops:
        args = list("xyz"[:n])
        more = ["w"] if kind == "pair" else []
        lhs = plain(op, plain(name, *args), *more)
        ts = [plain(op, x, *more) for x in args]
        rhs = target(kind, op, name, args, ts, plain)
        prop = " → ".join(ts + [lhs]) if kind == "closed" else lhs + " = " + rhs
        lines.append("  rule_" + name + " : ∀ " + " ".join(args + more) + ", " + prop)
    return "\n".join(lines) + "\n"


def sample_tree(ops, count, rng):
    if not count:
        return None
    name, n = rng.choice(ops)
    sizes = [0] * n
    for _ in range(count - 1):
        sizes[rng.randrange(n)] += 1
    return (name, tuple(sample_tree(ops, k, rng) for k in sizes))


def problem(kind, op, ops, tree):
    used = []

    def visit(t, w="w"):
        if t is None:
            x = next(leaves)
            used.append(x)
            return x, app(op, x, *([w] if kind == "pair" else [])), "h" + x, []
        name, children = t
        next_w = w
        if kind == "pair" and name in ("selfAdjoint", "operator"):
            next_w = app("dual" if name == "operator" else name, w)
        parts = [visit(child, next_w) for child in children]
        args, transformed, proofs, rules = map(list, zip(*parts))
        expr = app(name, *args)
        if kind == "pair" and name in ("selfAdjoint", "operator"):
            value = transformed[0]
        elif kind == "adjoint" and name == "adj":
            value = args[0]
        else:
            value = target(kind, op, name, args, transformed)
        term = "(p.rule_" + name + " " + " ".join(["_"] * len(parts) + proofs) + ")"
        return expr, value, term, ["p.rule_" + name] + sum(rules, [])

    # Fix the sequence of leaves deterministically; the tree is the source of diversity.
    leaves = itertools.cycle("xyz")
    expr, rhs, term, rules = visit(tree)
    vs = list(dict.fromkeys(used))
    bind = (
        "{V R : Type} (p : Laws V R)" if kind == "pair" else "{V : Type} (p : Laws V)"
    )
    bind += " (" + " ".join(vs + (["w"] if kind == "pair" else [])) + " : V)"
    lhs = app(op, expr, *(["w"] if kind == "pair" else []))
    if kind == "closed":
        bind += " " + " ".join(f"(h{x} : p.{op} {x})" for x in vs)
        return bind + " : " + lhs, "exact " + term
    # Involutions can also simplify in the right-hand expression.
    proof = "simp only [" + ", ".join(dict.fromkeys(rules)) + "]"
    return bind + " : " + lhs + " = " + rhs, proof


def generate():
    for suite, (description, kind, op, ops) in SUITES.items():
        rng = random.Random("lean-geometry-v1-" + suite)
        seen = set()
        preamble = context(description, kind, op, ops)
        for split, n in COUNTS.items():
            for i in range(n):
                size = {
                    "train": (2 if i < 8 else 3 if i < 28 else 4),
                    "validation": 5,
                    "test": 6,
                }[split]
                for _ in range(5000):
                    tree = sample_tree(ops, size, rng)
                    if tree in seen:
                        continue
                    statement, proof = problem(kind, op, ops, tree)
                    if len(statement) > 750 or len(proof) > 400:
                        continue
                    seen.add(tree)
                    break
                else:
                    raise RuntimeError(f"Could not construct {suite}/{split}/{i}")
                yield dict(
                    id=f"{suite}_{split}_{i:03d}",
                    split=split,
                    suite=suite,
                    operations=size,
                    tree=tree,
                    preamble=preamble,
                    statement=statement,
                    proof=proof,
                )


def main():
    rows = list(generate())
    assert len({r["statement"] for r in rows}) == len(rows)
    out = ROOT / "data" / "composition.jsonl"
    out.write_text(
        "".join(
            json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
            for r in rows
        )
    )
    print(len(rows), hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
