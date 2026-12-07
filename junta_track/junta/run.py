"""The main experiment (section 4.2), on the LLM or on synthetic functions.

python -m junta.run gemma --n 8 32 128
python -m junta.run clean --n 8 32 128        (or leak, flip)
"""

import argparse
from itertools import product
import json
import random
from statistics import mean

from .learners import estimated_cost, influence, learn_from_samples, learn_junta, uniform
from .oracles import Gemma, Synthetic
from .prompts import SEED, make_specs, stable_seed
from .stats import RESULTS, write_csv

PAIRS = 300
TEST_INPUTS = 300
SAMPLES = 200


def make_oracle(kind, spec, out):
    if kind == "gemma":
        return Gemma(spec, out / "gemma_cache.jsonl")
    if kind == "leak":
        return Synthetic(spec, leak=min(i for i in range(spec.n) if i not in spec.J))
    if kind == "flip":
        return Synthetic(spec, flip_rate=0.05)
    return Synthetic(spec)


def run_function(f):
    spec, n = f.spec, f.spec.n

    def rng(step):
        return random.Random(stable_seed(SEED, spec.function_id, step))

    learned = learn_junta(f, n, rng("learn"))
    inf_J = influence(f, n, spec.J, PAIRS, rng("inf-stated"))
    inf_S = influence(f, n, learned.S, PAIRS, rng("inf-learned"))

    r = rng("eval")
    test = [uniform(n, r) for _ in range(TEST_INPUTS)]
    r = rng("passive")
    xs = [uniform(n, r) for _ in range(SAMPLES)]
    ys = [f(x) for x in xs]
    constant = int(2 * sum(ys) > len(ys))
    budget = min(SAMPLES, learned.queries())
    T, table = learn_from_samples(xs[:budget], ys[:budget])

    def error(h):
        return mean(int(h(x) != f(x)) for x in test)

    row = {"function_id": spec.function_id, "n": n,
           "J": " ".join(map(str, spec.J)), "S": " ".join(map(str, learned.S)),
           "too_many": int(learned.too_many),
           "find_queries": learned.find_queries, "stop_queries": learned.stop_queries,
           "total_queries": learned.queries(), "estimated_find_queries": round(estimated_cost(n), 2),
           "inf_J": inf_J, "inf_S": inf_S,
           "err_learner": error(learned.predict),
           "err_samples": error(lambda x: table[tuple(x[i] for i in T)]),
           "err_constant": error(lambda x: constant),
           "dist_rule": error(spec.rule)}
    if n == 8:
        cube = list(product((0, 1), repeat=8))
        row["exact_err_learner"] = mean(int(learned.predict(x) != f(x)) for x in cube)
        row["exact_dist_rule"] = mean(int(spec.rule(x) != f(x)) for x in cube)
    row["distinct_queries"] = len(f.seen)

    witnesses = [{"function_id": spec.function_id, "condition": spec.names[i], "named": i in spec.J,
                  "x": "".join(map(str, x)), "f(x)": f(x), "y": "".join(map(str, y)), "f(y)": f(y)}
                 for i, (x, y) in zip(learned.S, learned.witnesses)]
    return row, witnesses


def run(kind, ns, count, out):
    out.mkdir(parents=True, exist_ok=True)
    rows, witnesses = [], []
    for n in ns:
        for spec in make_specs(n, count):
            row, w = run_function(make_oracle(kind, spec, out))
            rows.append({"exact_err_learner": "", "exact_dist_rule": "", **row})
            witnesses += w
            print(f"{spec.function_id}: J = {row['J']}, S = {row['S'] or '-'}, influence {row['inf_J']:.3f}", flush=True)
    write_csv(out / "summary.csv", rows)
    (out / "witnesses.jsonl").write_text("".join(json.dumps(w) + "\n" for w in witnesses), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["gemma", "clean", "leak", "flip"])
    p.add_argument("--n", type=int, nargs="+", default=[8, 32, 128])
    p.add_argument("--count", type=int, default=4, help="functions for each n")
    args = p.parse_args()
    if args.kind == "gemma":
        for n in args.n:
            run("gemma", [n], args.count, RESULTS / f"gemma-main-n{n}")
    else:
        run(args.kind, args.n, args.count, RESULTS / f"synthetic-{args.kind}")


if __name__ == "__main__":
    main()
