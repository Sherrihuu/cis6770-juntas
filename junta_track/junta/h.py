"""Section 6.8 (R_J on new functions, swapped answers, few true distractors) and section 7.3 (both LLMs).

Estimates of R_J use 200 J-pairs for each function.
"""

from dataclasses import replace
from itertools import product
import random
from statistics import mean, pvariance

from .oracles import GemmaLogprobs
from .probes import all_probes, describe, profile, run_probes
from .prompts import SEED, make_specs, render_prompt, stable_seed, swapped
from .stats import RESULTS, bootstrap_difference, show, write_csv, write_summary

NEW_SEED = 6776
SMALL, BIG = "gemma3:4b", "gemma3:12b"


def new_specs(n):
    return [replace(s, function_id="H-" + s.function_id) for s in make_specs(n, 8, NEW_SEED)]


def oracle(spec, folder, tag, model=SMALL, render=render_prompt):
    return GemmaLogprobs(spec, RESULTS / folder / f"cache_{tag}_{model.replace(':', '_')}.jsonl", model, render)


def j_pairs(spec, tag, p=0.5, count=200):
    """p is the probability that a distractor is true."""
    rng = random.Random(stable_seed(SEED, spec.function_id, tag))
    out = []
    for _ in range(count):
        x = tuple(int(rng.random() < (0.5 if i in spec.J else p)) for i in range(spec.n))
        y = tuple(x[i] if i in spec.J else int(rng.random() < p) for i in range(spec.n))
        out.append((x, y))
    return out


def margin_stats(f, pairs):
    spec = f.spec
    margins, squares, disagree, points = [], [], [], []
    for x, y in pairs:
        (fx, mx), (fy, my) = f.margin(x), f.margin(y)
        margins += [mx, my]
        squares.append((mx - my) ** 2)
        disagree.append(int(fx != fy))
        points += [(x, fx), (y, fy)]
    var = pvariance(margins)
    unexplained = mean(squares) / 2
    by_k = [(spec.k(x), a) for x, a in points]
    return {"function_id": spec.function_id, "n": spec.n,
            "R": unexplained / var if var > 1e-12 else None,
            "explained": var - unexplained, "unexplained": unexplained, "margin": mean(margins),
            "influence": mean(disagree), "answer_1": mean(a for _, a in points),
            "dist_rule": mean(int(a != spec.rule(x)) for x, a in points),
            "profile": profile(by_k)}


def lines_for(title, rows):
    out = [title, show("  R_J", [r["R"] for r in rows]), show("  influence", [r["influence"] for r in rows])]
    for key in ("explained", "unexplained", "answer_1", "dist_rule"):
        out.append(f"  {key}: {mean(r[key] for r in rows):.3f}")
    out.append(f"  profile: {[round(mean(r['profile'][k] for r in rows), 2) for k in range(4)]}")
    return out


def estimate_r(folder, tag, ns, model=SMALL, p=0.5, pair_tag="h1"):
    return {n: [margin_stats(oracle(s, folder, tag, model), j_pairs(s, pair_tag, p)) for s in new_specs(n)]
            for n in ns}


def swap_answers():
    """Same inputs with the original and the swapped prompt."""
    lines, rows = ["Swapping the two answers"], []
    for n in (8, 32):
        profiles = {"original": [], "swapped": []}
        shares = {"original": [], "swapped": []}
        gap = []
        for spec in new_specs(n):
            if n == 8:
                xs = list(product((0, 1), repeat=8))
            else:
                xs = [x for pr in j_pairs(spec, "h1") for x in pr]
            oracles = {"original": oracle(spec, "h", "h2orig" if n == 8 else "h1"),
                       "swapped": oracle(spec, "h", "h2flip", render=swapped)}
            for name, f in oracles.items():
                ys = [f(x) for x in xs]
                profiles[name].append(profile((spec.k(x), y) for x, y in zip(xs, ys)))
                shares[name].append(mean(ys))
                rows.append({"function_id": spec.function_id, "prompt": name, "answer_1": mean(ys),
                             **{f"P{k}": v for k, v in enumerate(profiles[name][-1])}})
            # with the swapped prompt, the answer 0 means "the rule is satisfied"
            z = [1 - y for y in ys]
            gap.append(mean(abs(a - spec.rule(x)) for x, a in zip(xs, z))
                       - mean(abs(a - int(spec.k(x) >= 1)) for x, a in zip(xs, z)))
        for name in profiles:
            prof = [round(mean(p[k] for p in profiles[name]), 2) for k in range(4)]
            lines.append(f"n = {n}, {name}: profile {prof}, answer 1 on {mean(shares[name]):.2f}")
        if n == 8:
            lines.append(show("n = 8, swapped: distance to MAJ minus distance to OR", gap))
        else:
            lines.append(show("n = 32: answers 1, original plus swapped, minus 1",
                              [a + b - 1 for a, b in zip(shares["original"], shares["swapped"])]))

    for spec in new_specs(32):
        original = describe(spec, run_probes(oracle(spec, "h", "h1"), all_probes(spec)))
        swap = describe(spec, run_probes(oracle(spec, "h", "h2flip", render=swapped), all_probes(spec)))
        lines.append(f"{spec.function_id}: all-false {original['zero']} (original) and {swap['zero']} (swapped)")
    write_csv(RESULTS / "h" / "swapped.csv", rows)
    return lines


def section_6_8():
    uniform = estimate_r("h", "h1", (32, 64, 128))
    lines = []
    for n, rows in uniform.items():
        lines += lines_for(f"n = {n}", rows)
    a, b = ([r["R"] for r in uniform[n]] for n in (32, 128))
    lo, hi = bootstrap_difference(a, b)
    lines.append(f"R_J at n = 128 minus n = 32: {mean(b) - mean(a):.3f} [{lo:.3f}, {hi:.3f}]")
    lines += [""] + swap_answers() + [""]
    sparse = estimate_r("h", "h3", (32,), p=0.1, pair_tag="h3")[32]
    lines += lines_for("Few true distractors (n = 32)", sparse)
    write_csv(RESULTS / "h" / "r_j.csv", [r for rows in uniform.values() for r in rows])
    write_csv(RESULTS / "h" / "sparse.csv", sparse)
    write_summary(RESULTS / "h", lines)


def section_7_3():
    lines, rows = [], []
    res = {model: estimate_r("h4", "h4", (32, 128), model) for model in (SMALL, BIG)}
    for n in (32, 128):
        for model in (SMALL, BIG):
            lines += lines_for(f"{model}, n = {n}", res[model][n])
            rows += [{"model": model, **r} for r in res[model][n]]
        lines.append(show(f"n = {n}: R_J of 4b minus 12b", [a["R"] - b["R"] for a, b in zip(res[SMALL][n], res[BIG][n])]))
    same = total = 0
    for n in (32, 128):
        for spec in new_specs(n):
            f, g = oracle(spec, "h", "h1"), oracle(spec, "h4", "h4")
            xs = [x for pr in j_pairs(spec, "h1") for x in pr]
            same += sum(f(x) == g(x) for x in xs)
            total += len(xs)
    lines.append(f"gemma3:4b on both machines: same answer to {same} of {total}")
    write_csv(RESULTS / "h4" / "r_j.csv", rows)
    write_summary(RESULTS / "h4", lines)


if __name__ == "__main__":
    section_6_8()
    section_7_3()
