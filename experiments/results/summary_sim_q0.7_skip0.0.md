# Experiment results (sim_q0.7_skip0.0)

12 cases x 30 run(s) per case x 2 arms = 720 runs

| Metric | Before (Assignment 2) | After (loop control) |
|---|---|---|
| Success rate (final draft has 0 violations) | 66.7% | 94.7% |
| Draft delivered | 99.7% | 99.7% |
| Residual violations per run (accuracy, lower is better) | 0.94 | 0.11 |
| LLM calls per run | 7.13 | 3.03 |
| Prompt characters sent per run (token proxy) | 33,859 | 12,419 |
| Tool calls per run | 4.69 | 6.82 |
| Tool success rate (usable result / calls) | 100.0% | 100.0% |
| Invalid LLM replies / LLM calls | 3.5% | 3.9% |
| Harness time per run (ms, excludes real LLM latency) | 13.3 | 14.9 |

Paired comparison (360 pairs): improved succeeds where baseline fails in 112, baseline succeeds where improved fails in 11, same outcome in 237. Success-rate difference +28.1% (95% bootstrap CI +22.8% to +33.3%).

## Per class

| Class (level) | Baseline success | Improved success | Baseline LLM calls | Improved LLM calls |
|---|---|---|---|---|
| A (A1) | 51.7% | 92.5% | 7.65 | 3.53 |
| B (A2) | 63.3% | 96.7% | 7.47 | 3.27 |
| C (B1) | 85.0% | 95.0% | 6.28 | 2.27 |

## Final status counts

| Arm | llm_error | passed | stagnated | step_limit |
|---|---|---|---|---|
| baseline | 2 | 155 | 0 | 203 |
| improved | 1 | 341 | 18 | 0 |

## Sensitivity to the simulated LLM

| q (fix prob.) | skip (forgets a check, baseline only) | Baseline success | Improved success | Baseline LLM calls | Improved LLM calls |
|---|---|---|---|---|---|
| 0.5 | 0.0 | 46.1% | 80.8% | 7.26 | 3.70 |
| 0.5 | 0.1 | 41.1% | 80.8% | 6.38 | 3.70 |
| 0.7 | 0.0 | 66.7% | 94.7% | 7.13 | 3.03 |
| 0.7 | 0.1 | 56.9% | 94.7% | 6.26 | 3.03 |
| 0.9 | 0.0 | 86.4% | 99.2% | 6.94 | 2.40 |
| 0.9 | 0.1 | 74.2% | 99.2% | 6.11 | 2.40 |

## Ablation (which part of the enhancement matters)

| Variant | Success rate | Residual violations | LLM calls |
|---|---|---|---|
| improved (all parts) | 94.7% | 0.11 | 3.03 |
| - best-draft tracking | 95.6% | 0.12 | 3.04 |
| - stagnation stop | 99.2% | 0.01 | 3.11 |
| baseline (Assignment 2) | 66.7% | 0.94 | 7.13 |
