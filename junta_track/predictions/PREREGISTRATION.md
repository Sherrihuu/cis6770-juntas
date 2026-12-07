# Pre-registration: is Gemma's decision function the junta it was told to be?

**Status: COMMITTED 2026-12-05, before any Gemma call of this study.** After this commit, only the scale may change, and only through the mechanical tiers in section 7. Planted-target runs validate code and contain no Gemma data.

Settings fixed at commit (the draft defaults): the prompt in `junta/prompts.py` as of this commit, including the sentence "All other conditions are irrelevant."; ε = 0.05, δ = 0.1; decision thresholds 0.05 and 0.10; 4 functions per n; master seed 6770; one machine (RTX 2080 Ti, Ollama 0.40.21, gemma3:4b). The large-n planted scaling study (E2 in DESIGN_RATIONALE.md) is not part of this pre-registration; if run, it is reported as exploratory.

## 1. Access model

The learner has **membership queries**. It chooses any x ∈ {0,1}^n and receives Gemma's binary answer. Model: gemma3:4b through local Ollama, temperature 0, the decoding settings in `configs/gemma_pilot.toml`, and `num_ctx` raised to 4096. At temperature 0 a repeated input returns the same answer, so each distinct input is queried once and cached.

For comparison, the **passive** learner receives uniform random labelled examples only.

## 2. Object and distance

- **Object.** f : {0,1}^n → {0,1}, where f(x) is Gemma's answer to the prompt that renders x (`junta/prompts.py`). The prompt states a rule over three named features J and lists all n features with their values. An unparseable answer counts as 0, and every such case is reported. The run halts after 20 invalid answers.
- **Distance.** dist(f, g) = Pr over uniform x of [f(x) ≠ g(x)].
- **Rule adherence** (a separate quantity): dist(f, stated rule).

## 3. Concept class

**k-juntas with k = 3.** The stated rule is majority-of-3, "at least two of these three conditions are true", so P(f = 1) is about 1/2 and a constant predictor errs about 50% of the time. The class we test against is the set of **J-juntas**: functions of the stated features only.

## 4. Learner, guarantee and theory (course notes, Week 9)

Let J be a set of coordinates. A J-pair is (x, x′) where x is uniform and x′ agrees with x on J and is uniform elsewhere. Define Inf_out(J) = Pr[f(x) ≠ f(x′)]. Write p(x_J) = Pr[f = 1 | x_J]. Then Inf_out(J) = E[2p(1−p)] and dist(f, J-juntas) = E[min(p, 1−p)], so

  **dist(f, J-juntas) ≤ Inf_out(J) ≤ 2 · dist(f, J-juntas).**

This is Claim 9.1.3 in quantitative form. Estimating Inf_out(J) from m J-pairs costs 2m queries, independent of n (Lemma 9.1.4).

The learner (`junta/learners.py`) follows the junta tester of section 9.2:

1. Draw J-pairs. When a pair disagrees, binary-search the path between its two inputs. This costs ⌈log₂ d⌉ queries for Hamming distance d and returns a coordinate i with a **witness**: two inputs that differ only in x_i and get different answers.
2. Add i to J and repeat.
3. Stop after m = ⌈ln(1/δ)/ε⌉ = 47 consecutive agreeing pairs (ε = 0.05, δ = 0.1). Then Inf_out(J) < ε with probability at least 1 − δ. The run is also capped at more than 6 variables.
4. Fill the truth table on J with one random completion per cell.

By section 9.3, naming each relevant variable needs Ω(log n) queries, so a log n term per variable is unavoidable.

## 5. Predictions (written before running Gemma)

For a clean majority-of-3 target, the expected number of J-pairs before a disagreement is 2, 8/3 and 4 for |J| = 0, 1, 2. Each binary search costs about log₂((n−|J|)/2) queries.

| n | Predicted discovery queries | Stop queries | Table | Learner total | Distinct calls per function (all phases) |
|---:|---:|---:|---:|---:|---:|
| 8 | ≈ 23 | 94 | 8 | ≈ 125 | 256 (the whole cube is queried) |
| 32 | ≈ 29 | 94 | 8 | ≈ 131 | ≈ 1,830 |
| 128 | ≈ 35 | 94 | 8 | ≈ 137 | ≈ 1,830 |

The discovery cost grows by about **3 per unit of log₂ n** (k = 3). The stop cost does not depend on n. Passive learning of a 3-junta from random examples alone needs to rule out all C(n, 3) triples. We expect it to need more examples than the learner needs queries at n = 128.

**Null model.** A perfect rule-follower is the planted clean junta: Inf_out(J) = 0, the learner finds exactly J, and dist(f, stated rule) = 0. Any departure of Gemma from this is the finding. This is the professor's point that Gemma could be replaced by a synthetic function, turned into the null hypothesis.

## 6. Questions and decision rules

**Q1 (primary).** At n = 128, what is Inf_out(stated J) for Gemma? Report the mean over functions with a 95% bootstrap CI (3,000 draws over functions, seed 6770), and the same for n = 8 and n = 32.

- If the upper CI end is below 0.05: Gemma is **ε-close to a J-junta** (ε = 0.05). It ignores the distractors.
- If the lower CI end is above 0.10: Gemma is **ε-far from every J-junta**, because dist ≥ Inf/2 > 0.05.
- Otherwise: inconclusive at ε = 0.05. Report the interval.

Directional prediction (committed): Inf_out(stated J) is **larger at n = 128 than at n = 8**, because more distractors leak into the decision.

**Q2.** Fit an OLS slope of discovery queries on log₂ n with a bootstrap CI. Compare it with the prediction (about 3) and with the planted-clean slope.

**Q3.** Which distractor coordinates did the learner certify, with witness pairs? Does their number, or Inf_out, depend on where J sits in the list (front, middle, back)?

**Always reported:**
- constant predictor;
- full cube at n = 8 (256 queries; exact values);
- passive ERM over 3-juntas, at the learner's budget and at 200 examples;
- dist(f, stated rule);
- positive rate.

## 7. Scale and cut rules (mechanical; no Gemma data is seen before this file is committed)

Default scale: n ∈ {8, 32, 128}, 4 functions per n (12 functions), 300 influence pairs per J (for both the stated and the learned J), 300 evaluation points and 200 passive examples. That is 1,830 distinct calls per function for n ≥ 32 and 256 for n = 8 (the whole cube), so about **15,700 Gemma calls** in total.

**Speed probe.** After this file is committed, A runs `junta/speed_probe.py`: 50 random inputs at each of n = 8, 32, 64, 128, sequentially, giving mean seconds per call t8, t32, t64, t128. These calls are not main data. The scale is then chosen by the first tier whose projected sequential time H is at most 2 hours:

| Tier | Change | Calls per function (n ≥ 32) | H (hours) |
|---|---|---:|---|
| 0 | none | 1,830 | (1,024·t8 + 7,320·(t32 + t128)) / 3600 |
| 1 | influence pairs 300 → 200 | 1,430 | (1,024·t8 + 5,720·(t32 + t128)) / 3600 |
| 2 | tier 1, plus evaluation points 300 → 200 | 1,330 | (1,024·t8 + 5,320·(t32 + t128)) / 3600 |
| 3 | tier 2, plus n = 128 → n = 64 | 1,330 | (1,024·t8 + 5,320·(t32 + t64)) / 3600 |

If even tier 3 exceeds 2 hours, use tier 3 anyway and report the actual time. Running several processes in parallel on the same machine only shortens wall-clock time; it does not change the tier. The questions and decision rules do not change. If the main run finishes early, a second batch of 2 functions per n (placements cycled again) may be added at the same tier and reported together with the first batch.

## 8. Validation (planted targets, before Gemma)

`python -m junta.run --oracle planted --planted {clean,leak,flip}` must show:

- **clean:** the learner finds exactly J, Inf_out = 0 and error 0.
- **leak** (a 4-junta with one distractor): the learner finds J plus the leaked coordinate, and Inf_out(J) ≈ 0.1875.
- **flip** (5% hashed flips, far from any junta): the learner hits the cap, and Inf_out(J) ≈ 0.095.
