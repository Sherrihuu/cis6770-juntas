"""The numbers in section 5 and section 6.1, computed from the output of run_all."""

import json
from math import log2
import random
from statistics import mean

from .learners import estimated_cost
from .stats import RESULTS, read_csv, show, write_summary


def slope(points):
    mx, my = mean(x for x, _ in points), mean(y for _, y in points)
    return sum((x - mx) * (y - my) for x, y in points) / sum((x - mx) ** 2 for x, _ in points)


def slope_interval(by_n, draws=3000, seed=6770):
    rng = random.Random(seed)
    slopes = sorted(slope([(log2(n), y) for n, ys in by_n.items() for y in rng.choices(ys, k=len(ys))])
                    for _ in range(draws))
    return slopes[int(0.025 * draws)], slopes[int(0.975 * draws) - 1]


def average(rows, key):
    return mean(float(r[key]) for r in rows)


def main():
    lines = ["Synthetic functions"]
    for kind in ("clean", "leak", "flip"):
        rows = read_csv(RESULTS / f"synthetic-{kind}" / "summary.csv")
        inf = [float(r["inf_J"]) for r in rows]
        err = [float(r["err_learner"]) for r in rows]
        lines.append(f"{kind}: influence {mean(inf):.3f} [{min(inf):.3f}, {max(inf):.3f}], "
                     f"error of h {mean(err):.3f} [{min(err):.3f}, {max(err):.3f}], "
                     f"sample access {average(rows, 'err_samples'):.3f}")

    lines += ["", "Main experiment"]
    for n in (8, 32, 128):
        folder = RESULTS / f"gemma-main-n{n}"
        rows = read_csv(folder / "summary.csv")
        answers = [json.loads(line)["label"] for line in open(folder / "gemma_cache.jsonl", encoding="utf-8")]
        lines.append(show(f"n = {n}: influence", [float(r["inf_J"]) for r in rows]))
        lines.append(f"  answer 1 to {sum(answers)} of {len(answers)}, distance to the rule {average(rows, 'dist_rule'):.2f}, "
                     f"queries to find S {[int(r['find_queries']) for r in rows]}")
        lines.append(f"  errors: learner {average(rows, 'err_learner'):.3f}, "
                     f"sample access {average(rows, 'err_samples'):.3f}, constant {average(rows, 'err_constant'):.3f}")
        if n == 8:
            lines.append(f"  exact: error of h {average(rows, 'exact_err_learner'):.3f}, "
                         f"distance to the rule {average(rows, 'exact_dist_rule'):.2f}")

    rows = read_csv(RESULTS / "synthetic-scaling" / "summary.csv")
    by_n = {}
    for r in rows:
        by_n.setdefault(int(r["n"]), []).append(int(r["find_queries"]))
    exact = sum(set(r["J"].split()) == set(r["S"].split()) for r in rows)
    lines += ["", f"Queries to find J on clean functions (exactly J found for {exact} of {len(rows)})"]
    for n, ys in by_n.items():
        lines.append(f"n = {n}: average {mean(ys):.1f}, estimate {estimated_cost(n):.1f}")
    points = [(log2(n), y) for n, ys in by_n.items() for y in ys]
    lo, hi = slope_interval(by_n)
    lines.append(f"slope {slope(points):.2f} [{lo:.2f}, {hi:.2f}], "
                 f"estimate {(estimated_cost(128) - estimated_cost(8)) / 4:.2f}")
    out = RESULTS / "extra_ci"
    out.mkdir(exist_ok=True)
    write_summary(out, lines)


if __name__ == "__main__":
    main()
