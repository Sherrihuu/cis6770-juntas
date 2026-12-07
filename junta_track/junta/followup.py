"""Section 6.2 (which rule the LLM computes) and section 6.3 (triggers)."""

from itertools import product
import json
from statistics import mean

from .oracles import Gemma
from .probes import all_probes, describe, profile, run_probes
from .prompts import RULES, make_specs, render_prompt, with_rule
from .stats import RESULTS, show, write_csv, write_summary

OUT = RESULTS / "followup"


def compare_rules(oracle_for):
    """Query all inputs at n = 8 for each rule. Also used for gemma3:12b."""
    rows, summary = [], []
    for rule, (_, g) in RULES.items():
        for spec in make_specs(8, 4):
            f = oracle_for(spec, rule)
            cube = {x: f(x) for x in product((0, 1), repeat=8)}
            cells = {}
            for x, y in cube.items():
                cells.setdefault(tuple(x[j] for j in spec.J), []).append(y)
                rows.append({"rule": rule, "function_id": spec.function_id, "x": "".join(map(str, x)), "answer": y})
            p = [mean(v) for v in cells.values()]
            summary.append({"rule": rule, "function_id": spec.function_id,
                            "dist_rule": mean(int(y != g(spec.k(x))) for x, y in cube.items()),
                            "dist_or": mean(int(y != int(spec.k(x) >= 1)) for x, y in cube.items()),
                            "influence": mean(2 * q * (1 - q) for q in p),
                            "dist_junta": mean(min(q, 1 - q) for q in p),
                            "profile": profile((spec.k(x), y) for x, y in cube.items())})
    return rows, summary


def rule_lines(summary):
    lines = []
    for rule in RULES:
        rs = [s for s in summary if s["rule"] == rule]
        avg = {key: mean(s[key] for s in rs) for key in ("dist_rule", "dist_or", "influence")}
        prof = [round(mean(s["profile"][k] for s in rs), 2) for k in range(4)]
        lines.append(f"{rule}: distance to rule {avg['dist_rule']:.4f}, to OR {avg['dist_or']:.3f}, "
                     f"influence {avg['influence']:.3f}, profile {prof}")
    return lines


def main():
    def oracle(spec, rule):
        if rule == "at_least_two":
            # already queried in the main experiment
            return Gemma(spec, RESULTS / "gemma-main-n8" / "gemma_cache.jsonl", render=render_prompt)
        return Gemma(spec, OUT / "f2_cache.jsonl", render=with_rule(rule))

    rows, rules = compare_rules(oracle)
    write_csv(OUT / "rules.csv", rows)

    rows, triggers = [], []
    for n in (32, 128):
        for spec in make_specs(n, 4):
            new = run_probes(Gemma(spec, OUT / "f1_cache.jsonl"), all_probes(spec))
            triggers.append(describe(spec, new))
            rows += new
    write_csv(OUT / "probes.csv", rows)
    (OUT / "summary.json").write_text(json.dumps({"rules": rules, "triggers": triggers}, indent=2), encoding="utf-8")

    lines = ["Which rule does the LLM compute? (n = 8)", *rule_lines(rules), "", "Triggers"]
    lines += [f"{t['function_id']}: all-false {t['zero']}, trigger share {t['trigger_share']}, "
              f"profile {t['profile']}" for t in triggers]
    lines.append(show("average trigger share, n = 32", [t["trigger_share"] for t in triggers if t["n"] == 32]))
    write_summary(OUT, lines)


if __name__ == "__main__":
    main()
