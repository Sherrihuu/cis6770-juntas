"""Section 6.7: how much a single condition changes the margin."""

import random
from statistics import mean

from .oracles import GemmaLogprobs
from .prompts import SEED, make_specs, stable_seed
from .stats import RESULTS, show, write_csv, write_summary

OUT = RESULTS / "g4"


def main():
    rows, summary = [], []
    for n in (32, 128):
        for spec in make_specs(n, 4):
            f = GemmaLogprobs(spec, OUT / "cache.jsonl")
            rng = random.Random(stable_seed(SEED, spec.function_id, "g4"))
            change, margins = {}, []
            for kind in ("named", "distractor"):
                pool = list(spec.J) if kind == "named" else [i for i in range(n) if i not in spec.J]
                change[kind] = []
                for _ in range(200):
                    x = [rng.getrandbits(1) for _ in range(n)]
                    i = rng.choice(pool)
                    y = x[:i] + [1 - x[i]] + x[i + 1:]
                    (fx, mx), (fy, my) = f.margin(x), f.margin(y)
                    change[kind].append(abs(my - mx))
                    margins.append(mx)
                    rows.append({"function_id": spec.function_id, "n": n, "changed": kind, "i": i, "f(x)": fx,
                                 "f(y)": fy, "margin(x)": round(mx, 4), "margin(y)": round(my, 4)})
            summary.append({"n": n, "margin": mean(margins), **{k: mean(v) for k, v in change.items()}})
    write_csv(OUT / "changes.csv", rows)

    lines = [f"Answers that changed: {sum(r['f(x)'] != r['f(y)'] for r in rows)} of {len(rows)}"]
    for n in (32, 128):
        rs = [s for s in summary if s["n"] == n]
        lines.append(f"n = {n}: margin {mean(s['margin'] for s in rs):.1f}, named {mean(s['named'] for s in rs):.2f}, "
                     f"distractor {mean(s['distractor'] for s in rs):.2f}")
        lines.append(show("  difference", [s["named"] - s["distractor"] for s in rs]))
    a, b = ([s["named"] for s in summary if s["n"] == n] for n in (32, 128))
    lines.append(show("named, n = 32 minus n = 128", [u - v for u, v in zip(a, b)]))
    write_summary(OUT, lines)


if __name__ == "__main__":
    main()
