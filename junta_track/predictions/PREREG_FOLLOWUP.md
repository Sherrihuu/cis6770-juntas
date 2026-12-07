# Follow-up pre-registration (F1, F2): why does Gemma's answer collapse?

**Status: COMMITTED 2026-12-05, after the main run and before any F1/F2 call.** This is a second, separately pre-registered experiment. It is motivated by the main-run results below, and the report presents it as a follow-up, not as part of the original plan. Model, decoding, machine, prompt format and function specs are the same as in [PREREGISTRATION.md](PREREGISTRATION.md). Code: `junta/followup.py`. Output: `results/followup/`.

## 0. What the main run showed (the motivation)

- **n = 8 (full cube):** Gemma answers 1 whenever at least one of the three stated conditions is true. It answers 0 almost only when all three are false. That is the OR of J, not the stated majority. 2 of 4 functions are exactly OR(J). The other 2 depend on one distractor each, with witness pairs.
- **n = 32 and 128:** Gemma answers 1 on 14,358 of 14,360 inputs. The only two 0s occurred when all three stated conditions were false.
- So Inf_out(stated J) = 0 at n = 128 only because f is (nearly) constant. A constant function is a 0-junta, so the pre-registered "ε-close" verdict is vacuous there.

## 1. Hypotheses

- **H_OR (main hypothesis).** Gemma executes the stated rule as "return 1 if any listed condition is true". It does not separate the three named conditions from the distractors. Under uniform inputs with n ≥ 32, some condition is almost always true, so the answer saturates at 1.
- **H_J.** Gemma computes OR over the three named conditions only. The distractors play no role.
- **H_1.** Gemma answers 1 regardless of the input.
- **H_THR (rule reading).** Gemma reads every threshold rule over the three named conditions (at least one, at least two, all three, exactly one) as OR.

## 2. F1: single-condition probes at the all-false corner (n = 32, 128)

The four main-run functions per n are reused (same names, same J). Every probe sets most conditions to false, so that the uniform-input saturation cannot hide anything.

| Probe | Input | Count per function |
|---|---|---:|
| base | all n conditions false | 1 |
| single | exactly condition i true, for every i = 1..n | n |
| J cells | the three stated conditions set to each of the 8 patterns, all distractors false | 8 (one coincides with base, three with singles) |
| all distractors | every distractor true, the stated three false | 1 |

That is at most n + 10 calls per function, about 720 calls in total.

**What is measured, per function:** f(base); the fraction D of distractors i with f(e_i) ≠ f(base); f(e_j) for each stated j; the J-profile P(f = 1 | k stated conditions true, distractors false) for k = 0..3; f(all distractors).

Each pair (base, e_i) with different answers is a witness edge in the sense of Weeks 8 and 9: a certified relevant coordinate.

**Pre-registered classification, per function:**

| Class | Condition |
|---|---|
| H_1 | f(base) = 1 |
| H_OR | f(base) = 0 and D ≥ 0.9 |
| H_J | f(base) = 0, D ≤ 0.1, and f(e_j) = 1 for at least two of the three stated j |
| mixed | anything else; D is reported |

**Prediction (committed):** H_OR for at least 6 of the 8 functions. Report D per function and its mean per n with a function-level bootstrap 95% CI (3,000 draws, seed 6770).

**Theory point to report either way.** If H_OR holds, every one of the n coordinates is relevant: f is not a k-junta for any k < n. Yet under the uniform distribution f differs from the constant 1 only on the all-false input, a 2^−n fraction. The uniform-distribution junta tester of Week 9 therefore correctly reports "close to a 3-junta", because closeness is measured under the uniform distribution. Relevance and influence come apart, and only probes at a sparse corner reveal the relevant variables.

## 3. F2: rule-type swap at n = 8 (full cube)

The four main-run n = 8 functions (same names, same J) get each rule below. All 256 inputs are queried for every function and rule.

| Rule | Wording of the rule sentence | Stated function on J |
|---|---|---|
| at_least_one | "at least one of these three conditions is true" | OR |
| at_least_two | (main run, reused from its cache; no new calls) | majority |
| all_three | "all three of these conditions are true" | AND |
| exactly_one | "exactly one of these three conditions is true" | exactly-one |

The rest of the prompt is unchanged. That is 3 new rules × 4 functions × 256 = 3,072 calls.

**What is measured, per function and rule (exact, from the full cube):**
- dist(f, stated rule) and dist(f, OR(J));
- the threshold profile P(f = 1 | k of the stated conditions true), k = 0..3;
- the exact Inf_out(J) and the exact dist(f, J-juntas), using the identity in PREREGISTRATION.md section 4.

**Pre-registered decision, per rule** (mean over the 4 functions):

| Verdict | Condition |
|---|---|
| executed as OR | dist(f, OR(J)) ≤ 0.1 |
| executed as stated | dist(f, stated rule) ≤ 0.1 |
| neither | report the profile |

**Prediction (committed, H_THR):** all_three and exactly_one are both "executed as OR". at_least_one is executed as stated, which is the same as OR.

## 4. Scale and fixed choices

No cut rules: the total is about 3,800 calls (well under 20 minutes at the measured speed). The model identity must equal the main run's `model_identity.json`; otherwise the run stops. An unparseable answer counts as 0 and is reported, as in the main pre-registration. Nothing in the main pre-registration or its results changes.
