# Fourth follow-up pre-registration (H1–H4): a margin-based junta statistic and three controls

**Status: COMMITTED 2026-12-06, before any H1, H2, H3 or H4 call.** These experiments answer a review of the draft report (summary of the points below). Earlier pre-registrations and their results are unchanged and are not re-judged. Code: `junta/h.py` (dry run: `python -m junta.h --exp h1,h2,h3,h4 --fake --out <tmp>`). Task sheet for H4: [H4_TASKS.md](H4_TASKS.md).

## Why

The review raised three points that the existing data cannot settle:

1. At n ≥ 32 gemma3:4b answers 1 on almost every uniform input, so the 0/1 junta tester has nothing to measure; the log n advantage of the learner shows only on planted functions.
2. The OR reading at n = 8, the distractor triggers at n = 32 and the constant 1 at n = 128 may all come partly from a preference for the token "1" rather than from how the rule is read.
3. "At n = 128 the model ignores the input" is too strong: G4 showed that the log-probability margin still moves with the stated conditions.

## Common settings

- Decoding as in every earlier run: temperature 0, the options in `configs/gemma_pilot.toml`, `num_ctx` 4096. Log-probabilities on (top 10 of the first output token). A token missing from the top 10 gets −30. An unparseable answer counts as 0 and is reported; a run stops after 20.
- **New functions.** 8 per n, from `make_spec(n, i, placement, master=6776)` for i = 0..7 with placements cycling front/middle/back. Seed 6776 was never used before (all earlier functions use 6770), so these functions are untouched by any earlier analysis. Rule: majority of 3 ("at least two of these three conditions are true"), wording as in the main run.
- **Margin.** μ(x) = log P("1" | x) − log P("0" | x).
- **J-pair.** x is drawn from the input distribution; x′ equals x on J and redraws every other coordinate from the same distribution.
- **Statistics.** The unit is the function. 95% CIs are function bootstraps (3,000 draws, seed 6770). Unpaired differences bootstrap each group separately.

## The statistic R_J

For a real-valued μ on {0,1}^n and a set J,

R_J = E[(μ(x) − μ(x′))²] / (2 Var μ),  with (x, x′) a J-pair.

Estimated per function from 200 J-pairs (400 calls): the numerator is the mean squared difference over the pairs, Var μ is the population variance over the 400 margins. If Var μ = 0 the function is reported as **undetermined**, never as "close to a junta".

Facts used in the report (short proofs go in the paper):

- E[(μ(x) − μ(x′))²] = 2 E[Var(μ | x_J)], so R_J · Var μ = min over J-juntas g of E[(μ − g)²]. R_J = 0 means μ depends on J only; R_J = 1 means J explains none of the variance of μ.
- R_J does not change when a constant is added to μ or μ is scaled, so a fixed preference for "1" does not move it.
- For f_τ = 1[μ > τ], E|μ(x) − μ(x′)| = ∫ Pr[f_τ(x) ≠ f_τ(x′)] dτ: the 0/1 tester sees only the layer τ = 0, while the margin integrates all layers.

## H1: R_J on gemma3:4b

- **Machine and model.** gemma3:4b on the main-run machine (RTX 2080 Ti). The script stops if the digest differs from the main run's.
- **Design.** n ∈ {32, 64, 128}, 8 new functions each, uniform inputs, 200 J-pairs per function: 9,600 calls.
- **Measured per function.** R_J; the 0/1 outside influence Pr[f(x) ≠ f(x′)] on the same pairs; mean and variance of μ; positive rate; distance to the stated rule.
- **Predictions (committed).**
  - **P1.** At n = 32, mean R_J < 0.5: the upper end of the CI is below 0.5.
  - **P2.** R_J is larger at n = 128 than at n = 32: the CI of the difference (n = 128 minus n = 32) excludes 0 from above.
  - **P3.** At n = 128 the 0/1 tester and R_J disagree: the CI upper end of the 0/1 outside influence is at most 0.05 *and* the CI lower end of R_J is above 0.5.
- **Descriptive bands** for single functions: R_J ≤ 0.2 "J-dominated", R_J ≥ 0.5 "distractor-dominated".

## H2: is the "1" a preference for the token?

- **Flipped prompt.** "Return 0 exactly when at least two of these three conditions are true: …. Return 1 otherwise." Everything else is identical. Let z = 1 when the model's answer means "the rule is satisfied" (z = answer in the original prompt, z = 1 − answer in the flipped one).
- **Answer bias.** B = P(answer 1 | original) + P(answer 1 | flipped) − 1. B = 0 if the model's judgement does not depend on which token means "satisfied"; B > 0 is a preference for the token "1".
- **Design.**
  - n = 8: 8 new functions, full cube (256 inputs) in both polarities: 4,096 calls.
  - n = 32: H1's 8 functions. The 400 H1 points under the flipped prompt (the original answers come from H1's cache), plus the 41 corner probes (32 single conditions, 8 J cells, all distractors true) in both polarities: about 3,500 calls.
- **Predictions (committed).**
  - **P4.** At n = 8 the flipped prompt still computes OR rather than majority: dist(z, MAJ) − dist(z, OR) > 0 with the CI excluding 0. If it holds, the OR reading is not a token preference.
  - **P5.** At n = 32 on uniform inputs, B > 0 with the CI excluding 0: the saturation at 1 is at least partly a token preference.
- **Exploratory.** B at n = 8; the distractor-trigger share D in both polarities at n = 32 (computed on z).

## H3: sparse distractors

- **Design.** H1's 8 functions at n = 32. J coordinates ~ Bernoulli(1/2), distractors ~ Bernoulli(0.1), so about 3 distractors are true. 200 J-pairs from this distribution: about 3,200 calls.
- **Prediction (committed).**
  - **P6.** Under this distribution the 0/1 outside influence of J is clearly positive: the CI lower end exceeds 0.05. If it holds, the uniform-input acceptance at n ≥ 32 is a property of the input distribution, not evidence that distractors are ignored.
- **Exploratory.** R_J under this distribution; the paired change in the 0/1 outside influence against H1's uniform inputs.

## H4: gemma3:12b against gemma3:4b on one machine

- **Machine.** A teammate's RTX 5070 (16 GB). Both models run on this machine, so the 12b-vs-4b comparison is within one machine (G5 was confounded with the machine: anchor agreement 0.939).
- **Design.** H1's design at n ∈ {32, 128} (the same 16 functions and the same J-pairs as H1), on gemma3:12b and on gemma3:4b: 6,400 calls each.
- **Prediction (committed).**
  - **P7.** At n = 128, R_J(12b) < R_J(4b): the paired CI (12b minus 4b) lies below 0.
- **Descriptive.** The paired difference at n = 32; the agreement of this machine's 4b labels with H1's labels on the same prompts.

## Report changes that need no new data

Made regardless of the outcomes: "on every input" becomes "on every queried input"; "12b has no distractor problem" becomes "12b's distractor problem is much smaller"; G3's "the reminder makes it worse" (3 of 4 functions down, 1 unchanged) is labelled exploratory.

## Not changed

No cut rules. Each prediction is judged separately and a failed prediction is reported as such. Results go to `results/h/` (H1–H3) and `results/h4/` (H4). H4 comes in through a pull request into `junta-track`.
