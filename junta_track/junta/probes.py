"""The inputs with few true conditions (section 4.3)."""

from itertools import product
from statistics import mean


def only(n, true):
    return tuple(int(i in true) for i in range(n))


def named_cells(spec):
    """All distractors false, one input for each way to set the named conditions."""
    return [("cell", "".join(map(str, a)), only(spec.n, [j for j, bit in zip(spec.J, a) if bit]))
            for a in product((0, 1), repeat=3)]


def distractors_true(spec):
    return ("distractors", "", tuple(int(i not in spec.J) for i in range(spec.n)))


def one_true(spec):
    return [("single", i, only(spec.n, [i])) for i in range(spec.n)]


def all_probes(spec):
    return one_true(spec) + named_cells(spec) + [distractors_true(spec)]


def run_probes(f, probes, **extra):
    return [{"function_id": f.spec.function_id, "n": f.spec.n, "probe": kind, "index": index,
             "answer": f(x), **extra} for kind, index, x in probes]


def describe(spec, rows):
    """Answer to the all-false input, trigger share, profile, and answer to 'distractors true'."""
    cells = {r["index"]: r["answer"] for r in rows if r["probe"] == "cell"}
    singles = [r["answer"] for r in rows if r["probe"] == "single" and r["index"] not in spec.J]
    zero = cells["000"]
    return {"function_id": spec.function_id, "n": spec.n, "zero": zero,
            "trigger_share": mean(singles) if singles and zero == 0 else None,
            "profile": profile((c.count("1"), y) for c, y in cells.items()),
            "distractors": next(r["answer"] for r in rows if r["probe"] == "distractors")}


def profile(pairs):
    """pairs of (number of true named conditions, answer)"""
    by_k = {k: [] for k in range(4)}
    for k, y in pairs:
        by_k[k].append(y)
    return [round(mean(by_k[k]), 4) for k in range(4)]
