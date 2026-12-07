# Third follow-up pre-registration (G4, G5): confidence under saturation, and a larger model

**Status: COMMITTED 2026-12-05, before any G4 or G5 call.** These experiments are motivated by the main run, F1/F2 and G1–G3 (summary in [RESULTS.md](RESULTS.md)). The report presents them as follow-ups. Earlier pre-registrations and their results are unchanged. Code: `junta/model_oracle.py`, `junta/g4.py`, `junta/g5.py`. Task assignment: [G4_G5_TASKS.md](G4_G5_TASKS.md).

Decoding is the same as in the main run: temperature 0, the options in `configs/gemma_pilot.toml`, and `num_ctx` 4096. An unparseable answer counts as 0 and is reported; the run stops after 20.

## G4: does confidence still track the stated conditions when the 0/1 answer saturates?

- **Machine and model.** gemma3:4b on the main-run machine (RTX 2080 Ti). The script stops if the model digest differs from the main run's.
- **Object.** margin(x) = log P("1" | x) − log P("0" | x), from the first output token's top-10 log-probabilities. A token missing from the top 10 gets log-prob −30.
- **Design.** n ∈ {32, 128}, the 4 standard functions per n (as in the main run). For each function, at uniform random x:
  - 200 **J-edges**: flip one stated condition, chosen uniformly from the three;
  - 200 **D-edges**: flip one distractor, chosen uniformly.

  That is 2 calls per edge, about 6,400 calls in total.
- **Measured.** Per function: mean |Δmargin| over J-edges and over D-edges; the label-flip rates; the mean margin.
- **Predictions (committed).**
  1. At both n = 32 and n = 128, mean |Δmargin| on J-edges exceeds that on D-edges. Judged by the paired difference with a function-bootstrap 95% CI (3,000 draws, seed 6770) excluding 0.
  2. J-edge sensitivity is smaller at n = 128 than at n = 32 (paired by function index, CI excluding 0).
- **Descriptive threshold.** At n = 128, a mean J-edge |Δmargin| of at least 0.1 nats is reported as "confidence still tracks J". Below that, it is reported as "confidence also ignores J".
- **Course link.** This is the edge influence of Weeks 8 and 9 applied to a real-valued function. It shows whether the collapse at n = 128 happens only at the 0/1 answer or also in the model's internal preference.

## G5: are the findings specific to the 4B model?

- **Machine and model.** gemma3:12b on a teammate's RTX 5070 (16 GB).
- **Anchor.** On the same machine, gemma3:4b reruns the F1 probes for the 4 standard n = 32 functions, about 170 calls. Its labels are compared with the original F1 labels from the main machine.
  - Agreement of at least 0.99 is required before 12b-vs-4b differences are attributed to the model.
  - Lower agreement is reported, and the comparison is then described as confounded with the machine.
- **12b probes.**
  - G1: n ∈ {8, 16, 24, 32, 48, 64, 96, 128}, 4 functions each, with the 8 J cells plus all distractors true;
  - F1: n ∈ {32, 128}, 4 functions each, with all single conditions, the J cells and all distractors true;
  - F2: n = 8, 4 functions × 4 rules (at least one, at least two, all three, exactly one), full cube.

  That is about 5,100 calls of 12b.
- **Predictions (committed).**
  - **P1.** 12b executes "at least two" as stated: mean dist(f, stated rule) ≤ 0.1 at n = 8.
  - **P2.** At n = 32, 12b's distractor-trigger share D is lower than 4b's. Judged by the paired difference with a function-bootstrap 95% CI below 0.
  - **P3.** At n = 128, at most 1 of 4 functions answers 1 on the all-false input; that is, 12b does not collapse.
- Each prediction is judged separately. A failed prediction is reported as such.

## Not changed

No cut rules. Results go to `results/g4/` and `results/g5/`. G5 is merged through a pull request into `junta-track`.
