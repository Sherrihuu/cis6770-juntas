"""Section 7.1 (second machine) and section 7.2 (gemma3:12b on inputs with few true conditions)."""

import json

from .followup import compare_rules, rule_lines
from .followup2 import NS
from .oracles import Gemma, GemmaSecond
from .probes import all_probes, describe, distractors_true, named_cells, run_probes
from .prompts import make_specs, with_rule
from .stats import RESULTS, show, write_csv, write_summary

OUT = RESULTS / "g5"


def second(spec, model, **kw):
    return GemmaSecond(spec, OUT / f"cache_{model.replace(':', '_')}.jsonl", model, **kw)


def main():
    # the same LLM on both machines
    same, total, shares, main_shares = 0, 0, [], {}
    for spec in make_specs(32, 4):
        here = run_probes(second(spec, "gemma3:4b"), all_probes(spec))
        there = run_probes(Gemma(spec, RESULTS / "followup" / "f1_cache.jsonl"), all_probes(spec))
        same += sum(a["answer"] == b["answer"] for a, b in zip(here, there))
        total += len(here)
        shares.append(describe(spec, here)["trigger_share"])
        main_shares[spec.function_id] = describe(spec, there)["trigger_share"]
    lines = [f"gemma3:4b on both machines: same answer to {same} of {total}",
             show("trigger share on the second machine", shares), "", "gemma3:12b"]

    rows, by_n, triggers = [], [], []
    for n in NS:
        for spec in make_specs(n, 4):
            new = run_probes(second(spec, "gemma3:12b"), named_cells(spec) + [distractors_true(spec)])
            rows += new
            by_n.append(describe(spec, new))
        rs = [s for s in by_n if s["n"] == n]
        lines.append(f"n = {n}: all false {sum(s['zero'] for s in rs)}, distractors true {sum(s['distractors'] for s in rs)}")
    for n in (32, 128):
        for spec in make_specs(n, 4):
            new = run_probes(second(spec, "gemma3:12b"), all_probes(spec))
            rows += new
            triggers.append(describe(spec, new))
    write_csv(OUT / "probes.csv", rows)
    lines += [f"{t['function_id']}: trigger share {t['trigger_share']:.3f}" for t in triggers]
    lines.append(show("trigger share minus gemma3:4b, n = 32",
                      [t["trigger_share"] - main_shares[t["function_id"]] for t in triggers if t["n"] == 32]))

    rows, rules = compare_rules(lambda spec, rule: second(spec, "gemma3:12b", render=with_rule(rule)))
    write_csv(OUT / "rules.csv", rows)
    lines += rule_lines(rules)
    (OUT / "summary.json").write_text(json.dumps({"by_n": by_n, "triggers": triggers, "rules": rules}, indent=2),
                                      encoding="utf-8")
    write_summary(OUT, lines)


if __name__ == "__main__":
    main()
