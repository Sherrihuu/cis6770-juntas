# Second follow-up pre-registration (G1–G3): collapse threshold, which distractors trigger, prompt sensitivity

**Status: COMMITTED 2026-12-05, after F1/F2 and before any G1–G3 call.** This is a third pre-registered experiment, motivated by F1/F2 and by an exploratory look at the F1 data (section 0). Model, decoding, machine and prompt format are as in [PREREGISTRATION.md](PREREGISTRATION.md), except for the prompt variants defined in G3. Code: `junta/followup2.py`. Output: `results/followup2/`.

## 0. Motivation

From F1 and F2 (`results/followup/FOLLOWUP_SUMMARY.md`):

- At n = 32, Gemma answers 0 on the all-false input and does an OR over the three stated conditions. On top of that, 28–93% of distractors (mean 0.54) flip the answer to 1 on their own.
- At n = 128, Gemma answers 1 even on the all-false input.
- At n = 8, "at least two" and "exactly one" are executed as OR, while "all three" is executed roughly as AND.

An exploratory look at the 116 distractor singles in the four n = 32 functions (seen before this commit) suggested two effects:

- distractors later in the list trigger more often (33% in positions 1–8, 68% in positions 25–32);
- distractors whose name shares a color or device word with a stated condition trigger more often (65% vs 47%).

These four functions are **excluded** from the G2 confirmatory test.

## G1: where does the answer stop depending on the input?

- **Design.** n ∈ {8, 16, 24, 32, 48, 64, 96, 128}, 4 functions per n (the standard specs, indices 0–3).
- **Probes.** The 8 assignments of the three stated conditions with all distractors false (the 000 cell is the all-false input), plus one input with all distractors true and the stated three false. That is 9 calls per function and 288 in total.
- **Measured.** f(all false); the profile P(f = 1 | k stated conditions true), k = 0..3; f(all distractors).
- **Pre-registered quantity.** n* = the smallest n at which at least 3 of 4 functions answer 1 on the all-false input.
- **Prediction.** n* ∈ {48, 64, 96}, and the share of functions answering 1 on the all-false input is non-decreasing in n. A non-monotone pattern is reported as such.

## G2: which distractors trigger? (confirmatory, 12 new functions)

- **Design.** n = 32, 12 new functions (spec indices 4–15; placements cycle front, middle, back). Feature names are shuffled independently per function, so position and name similarity vary independently across distractors.
- **Probes.** The same as F1: all false; each single condition; the 8 J cells; all distractors. At most 42 calls per function, about 500 in total.
- **Unit and outcome.** Each distractor single e_i in a function where f(all false) = 0. Outcome y = 1 if f(e_i) = 1.
- **Predictors.**
  - rel_pos = i / (n − 1);
  - similar = 1 if the name of distractor i shares its color word or its device word with at least one stated condition.
- **Model.** Logistic regression y ~ rel_pos + similar, fitted by maximum likelihood. 95% CIs come from a cluster bootstrap over functions (2,000 draws, seed 6770). Functions with f(all false) = 1 contribute no distractor units; their number is reported.
- **Predictions (committed).** The rel_pos coefficient is positive with a CI excluding 0. The similar coefficient is positive with a CI excluding 0. Each is judged separately.
- **Secondary.** The same model on all 16 functions (including the 4 exploratory ones), and the trigger rate by quartile of position and by similarity, are reported as descriptive.

## G3: is the effect produced by the prompt wording?

- **Design.** The four original n = 32 functions (indices 0–3), F1 probes, under two variants of the prompt. Every other part of the prompt is unchanged.
  - **no_irrelevant**: the sentence "All other conditions are irrelevant." is removed.
  - **rule_last**: the condition list comes first and the rule sentence after it. The first line becomes "Apply the rule given after the conditions to this fictional machine-control scenario."
- **Cost.** At most 42 calls per function per variant, about 340 in total.
- **Measured.** Per function: f(all false), D = the share of distractor singles that change the answer, and the J profile. Compared with the F1 values for the same functions (the original prompt) through the paired difference in mean D, with a function bootstrap 95% CI (3,000 draws, seed 6770).
- **Predictions.**
  - no_irrelevant: D increases. Without the explicit instruction, even more distractors are treated as part of the rule.
  - rule_last: no directional prediction; reported as exploratory.
  - With 4 functions, a CI that includes 0 is reported as inconclusive, not as "no effect".

## Fixed choices

No cut rules; the total is about 1,100 calls. The model identity must equal the main run's; otherwise the run stops. An unparseable answer counts as 0 and is reported. Earlier pre-registrations and their results are unchanged.
