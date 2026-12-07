"""Sections 6.4 (which distractors are triggers), 6.5 (dependence on n) and 6.6 (wording)."""

import json
import random
from statistics import mean

import numpy as np

from .oracles import Gemma
from .probes import all_probes, describe, distractors_true, named_cells, run_probes
from .prompts import make_specs, render_prompt, rule_last, without_irrelevant
from .stats import RESULTS, show, write_csv, write_summary

OUT = RESULTS / "followup2"
NS = (8, 16, 24, 32, 48, 64, 96, 128)


def similar(spec, i):
    """Does condition i share its color or its device with a named condition?"""
    color, device = spec.names[i].split()[1:3]
    return int(any(color == spec.names[j].split()[1] or device == spec.names[j].split()[2] for j in spec.J))


def logistic(X, y):
    # Newton's method; the small ridge term keeps bootstrap samples with perfect separation finite
    ridge = 1e-3
    X = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ w))
        grad = X.T @ (y - p) - ridge * w
        H = X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(len(w))
        step = np.linalg.solve(H, grad)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


def fit(distractors):
    X = np.array([[d["position"], d["similar"]] for d in distractors], float)
    return logistic(X, np.array([d["trigger"] for d in distractors], float))


def fit_interval(distractors, draws=2000, seed=6770):
    by_function = {}
    for d in distractors:
        by_function.setdefault(d["function_id"], []).append(d)
    ids = sorted(by_function)
    rng = random.Random(seed)
    w = [fit([d for i in rng.choices(ids, k=len(ids)) for d in by_function[i]]) for _ in range(draws)]
    return np.percentile(w, [2.5, 97.5], axis=0)


def which_triggers():
    rows, distractors, excluded = [], [], 0
    for spec in make_specs(32, 16)[4:]:     # the first four were used in section 6.3
        new = run_probes(Gemma(spec, OUT / "cache.jsonl"), all_probes(spec))
        rows += new
        if describe(spec, new)["zero"] == 1:
            excluded += 1
            continue
        for r in new:
            if r["probe"] == "single" and r["index"] not in spec.J:
                i = r["index"]
                distractors.append({"function_id": spec.function_id, "position": i / (spec.n - 1),
                                    "similar": similar(spec, i), "trigger": r["answer"]})
    write_csv(OUT / "triggers.csv", rows)

    lines = [f"Which distractors are triggers? ({len(distractors)} distractors, {excluded} functions excluded)"]
    for q in range(4):
        part = [d["trigger"] for d in distractors if min(3, int(4 * d["position"])) == q]
        lines.append(f"quarter {q + 1} of the list: {mean(part):.2f}")
    for s in (1, 0):
        lines.append(f"similar = {s}: {mean(d['trigger'] for d in distractors if d['similar'] == s):.2f}")
    w, (lo, hi) = fit(distractors), fit_interval(distractors)
    for i, name in ((1, "position"), (2, "similar")):
        lines.append(f"coefficient of {name}: {w[i]:.2f} [{lo[i]:.2f}, {hi[i]:.2f}]")
    return lines, distractors


def dependence_on_n():
    rows, summary = [], []
    for n in NS:
        for spec in make_specs(n, 4):
            new = run_probes(Gemma(spec, OUT / "cache.jsonl"), named_cells(spec) + [distractors_true(spec)])
            rows += new
            summary.append(describe(spec, new))
    write_csv(OUT / "by_n.csv", rows)
    lines = ["How does the behavior change with n? (functions that answer 1, out of 4)"]
    for n in NS:
        rs = [s for s in summary if s["n"] == n]
        lines.append(f"n = {n}: all false {sum(s['zero'] for s in rs)}, "
                     f"distractors true {sum(s['distractors'] for s in rs)}")
    return lines, summary


def wording():
    before = {}
    for spec in make_specs(32, 4):
        f = Gemma(spec, RESULTS / "followup" / "f1_cache.jsonl", render=render_prompt)
        before[spec.function_id] = describe(spec, run_probes(f, all_probes(spec)))["trigger_share"]
    rows, lines = [], ["Does the wording matter?"]
    for name, render in (("without 'irrelevant'", without_irrelevant), ("rule last", rule_last)):
        after = {}
        for spec in make_specs(32, 4):
            new = run_probes(Gemma(spec, OUT / "cache.jsonl", render=render), all_probes(spec), prompt=name)
            rows += new
            after[spec.function_id] = describe(spec, new)["trigger_share"]
        lines.append(f"{name}: trigger shares {[round(v, 3) for v in after.values()]}")
        lines.append(show("  change", [after[i] - before[i] for i in before]))
    write_csv(OUT / "wording.csv", rows)
    return lines


def main():
    triggers, distractors = which_triggers()
    n_lines, by_n = dependence_on_n()
    lines = triggers + [""] + n_lines + [""] + wording()
    (OUT / "summary.json").write_text(json.dumps({"by_n": by_n, "distractors": distractors}, indent=2),
                                      encoding="utf-8")
    write_summary(OUT, lines)


if __name__ == "__main__":
    main()
