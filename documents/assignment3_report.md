# Assignment 3: Agent Enhancement and Experiment (Loop Control)

Name: 張永亮 · Student ID: 411385055 · Course: AI Agent · Date: 2026-12-06

**GitHub repository:** [https://github.com/billyprasetiontpu/AI-Agent-411385055](https://github.com/billyprasetiontpu/AI-Agent-411385055)

> **Read this first.** The experiment below uses a **seeded simulated LLM** (`src/classprep/simllm.py`), not a real language model, because no LLM server was available to me. The results therefore measure how the *agent loop* behaves under stated assumptions about LLM behaviour, **not** the quality of a real model's Chinese. A command to repeat the same experiment with a real model is in section 6.

## 1. Original problem (Assignment 2 agent)
In Assignment 2 the LLM chooses every action, including which check to run. From the execution traces and failure case F1 I identified three weaknesses:

| # | Problem in the Assignment 2 agent | Evidence |
|---|---|---|
| P1 | One fix cycle costs 3 LLM calls (submit, check_vocab, check_text), so the 8-step budget allows only about 2 fix cycles. The model can also skip a check. | `documents/trace_normal.txt`: 6 LLM calls for one fix |
| P2 | A check reports only one kind of error at a time, so vocabulary errors and Simplified characters are fixed in separate cycles. | trace steps 2 to 5 |
| P3 | When fixes fail, the loop runs to the step limit and returns the **last** draft, even if an earlier draft was better. | failure case F1 (`step_limit`) |

## 2. Technical enhancement: Loop Control + State Management
Implemented in `src/classprep/agent_v2.py`; the Assignment 2 loop (`agent.py`) is kept unchanged as the baseline.

1. **Automatic merged checks.** After every `submit_draft` the harness runs `check_vocab` and `check_text` itself and gives the LLM one observation listing all problems. The LLM's actions shrink to `submit_draft` / `finish`. (fixes P1, P2)
2. **Stop on pass.** When both checks pass the loop ends without an extra "finish" call.
3. **Best-draft tracking.** The draft with the fewest violations is kept and returned. (P3)
4. **Stagnation detection.** If a draft is not better than the best one, the next observation adds a stronger hint (allowed words); after 3 non-improving drafts the loop stops early.
5. **Finish guard.** A premature `finish` while problems remain is rejected once.

```
Before: submit_draft -> check_vocab -> (fix) submit_draft -> check_vocab -> check_text -> finish   (6 LLM calls)
After : submit_draft [+auto checks] -> (fix) submit_draft [+auto checks] -> passed, stop           (2 LLM calls)
```
Guardrails are unchanged: no save without approval, maximum 8 LLM steps. Tests: 35 pass (`python -m pytest -q`), 11 of them new for this enhancement.

## 3. Experiment design
**Pipeline:** original agent -> problem -> enhancement -> improved agent -> experiment (as required by the spec).

* **Test set:** 12 lesson requests (`experiments/cases.json`): 4 for class A (A1), 4 for class B (A2), 4 for class C (B1). Content comes from sentence pools in `experiments/pools.json`; I verified with the tools that every "safe" sentence passes the class level and every "risky" sentence is flagged. Each case is run with **30 random seeds**, giving 360 paired runs per arm. The first draft depends only on (case, seed), so both arms start from the same draft.
* **Simulated LLM assumptions (same for both arms):** each initial sentence uses an above-level word with p = 0.4 (classes A and B), contains Simplified characters with p = 0.15, a flagged sentence is fixed with q = 0.7, an unflagged sentence breaks when the draft is rewritten with p = 0.05, and 3% of replies are not valid JSON. The model never forgets to run a check (skip = 0), which is the conservative setting because it removes one advantage of the improved agent.
* **Metrics:** success = the final draft has 0 violations when re-checked by an **independent** method (forward maximum-matching segmentation, not jieba, to avoid a circular test); residual violations (accuracy); LLM calls; prompt characters sent (token proxy); tool calls; tool success rate; invalid replies. Latency of a real LLM cannot be measured with a simulation; the harness time is reported only for completeness.

## 4. Results (12 cases x 30 seeds, q = 0.7)
| Metric | Before (Assignment 2) | After (loop control) |
|---|---|---|
| Success rate (0 violations in final draft) | 66.7% | **94.7%** |
| Residual violations per run (accuracy, lower is better) | 0.94 | **0.11** |
| LLM calls per run | 7.13 | **3.03** |
| Prompt characters sent per run | 33,859 | **12,434** |
| Tool calls per run | 4.69 | 6.82 |
| Tool success rate | 100.0% | 100.0% |
| Invalid LLM replies / LLM calls | 3.5% | 3.9% |
| Harness time per run (ms; no real LLM latency) | 12.5 | 14.0 |

Paired comparison (360 pairs): the improved agent succeeds where the baseline fails in 112 pairs, the reverse happens in 11 pairs, and 237 pairs have the same result. Success-rate difference **+28.1 points (95% bootstrap CI +22.8 to +33.3)**. By class, success rises from 51.7% to 92.5% (A), 63.3% to 96.7% (B) and 85.0% to 95.0% (C).

**Final status.** Baseline: 203 of 360 runs hit the step limit, 155 ended as `passed`, 2 `llm_error`. Improved: 341 `passed`, 18 `stagnated`, 1 `llm_error`, 0 step-limit.

**Sensitivity** (does the result depend on the assumed q?): improved vs baseline success is 80.8% vs 46.1% (q = 0.5), 94.7% vs 66.7% (q = 0.7) and 99.2% vs 86.4% (q = 0.9). With skip = 0.1 the baseline drops further (for example 56.9% at q = 0.7), the improved agent is unchanged. The improved agent wins at every setting, but the size of the gain depends on the assumptions.

**Ablation** (q = 0.7):

| Variant | Success | Residual | LLM calls |
|---|---|---|---|
| Improved, all parts | 94.7% | 0.11 | 3.03 |
| without best-draft tracking | 95.6% | 0.12 | 3.04 |
| without stagnation stop | 99.2% | 0.01 | 3.11 |
| Baseline (Assignment 2) | 66.7% | 0.94 | 7.13 |

## 5. Analysis and conclusion
* **Most of the gain comes from components 1 and 2** (automatic merged checks and stopping on pass): they cut LLM calls per run from 7.1 to 3.0 and prompt size by 63%, so the same step budget allows more fix attempts, and one cycle fixes vocabulary and script errors together. This answers P1 and P2. The price is more tool calls (6.8 vs 4.7), which are local and cheap compared with LLM calls.
* **Two parts did not help in this experiment.** Best-draft tracking changed nothing measurable (95.6% vs 94.7% is within noise) because in the simulation a rewrite rarely makes a draft worse. The stagnation stop **hurt**: it ended 18 runs early that would often have succeeded (94.7% vs 99.2% without it) and saved only 0.08 LLM calls. All 11 pairs where the baseline won are such early stops (status `stagnated`). For the final project I would remove the stagnation stop or raise its patience, and keep best-draft tracking only as a safety net for real models, which may behave worse than the simulation.
* **Failure cases left:** 1 run ended with `llm_error` in each arm (two invalid JSON replies in a row); the 18 improved runs that stagnated (mostly cases A-04, A-01, C-02) ended with 1 to 5 residual violations.
* **Limits.** (1) The simulated LLM defines how often fixes succeed, so the absolute numbers are not predictions for a real model; only the direction and the mechanism (fewer calls per fix cycle) are supported. (2) The "allowed words" hint is not modelled by the simulation, so its value is untested. (3) The word list is a small sample and the test sentences are templated, not free-form lessons. (4) Real latency, naturalness of Chinese and tutor effort were not measured.

**Conclusion.** Moving the checks out of the LLM's decision loop and merging their results is a clear improvement in efficiency and reliability under the stated assumptions (+28 points success, 58% fewer LLM calls). It still has to be confirmed with a real LLM, where I expect a smaller effect.

## 6. Reproduce
```
python -m pytest -q
python experiments/run_experiment.py --seeds 30 --sensitivity --ablation     # simulated, about 1 minute
LLM_API_KEY=... python experiments/run_experiment.py --llm openai            # real model, 12 cases, 1 run each
```
Results: `experiments/results/summary_sim_q0.7_skip0.0.md` and `runs_*.csv`. Traces of the two agents on the same request: `documents/trace3_v1.txt` (6 LLM calls) and `documents/trace3_v2.txt` (2 LLM calls); both use the scripted mock LLM.
