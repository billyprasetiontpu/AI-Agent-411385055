# Assignment 2: Executable ClassPrep Agent (Tool + ReAct)

Name: 張永亮 · Student ID: 411385055 · Course: AI Agent · Date: 2026-11-22

**GitHub repository:** [https://github.com/billyprasetiontpu/AI-Agent-411385055](https://github.com/billyprasetiontpu/AI-Agent-411385055)

Builds on Assignment 1 (ClassPrep Agent, TOCFL A1 to B1). Code: `src/classprep/`. Run instructions: `README.md`.

## 1. What changed from Assignment 1
| Item | Assignment 1 plan | Assignment 2 implementation |
|---|---|---|
| Framework | Python + LangGraph or textbook ReAct | Plain-Python ReAct loop (`agent.py`, about 150 lines), easy to explain and test |
| LLM | hosted chat model via env var | Any OpenAI-compatible server (`llm.py`); offline `MockLLM` for tests/demos |
| First action | LLM chooses | `get_class` is always run first by the harness (saves one of the 8 steps); all later actions are LLM-chosen |
| UI | Streamlit | Streamlit page (`app.py`) plus a CLI (`cli.py`) |
| Level list | TOCFL list | **Small hand-made sample list (271 words)**; the official list must be dropped into `data/tocfl_sample_words.csv` |
| Repetition / review check | in the LLM prompt | also computed by `check_vocab` (4-gram overlap, review-word coverage) |

Workflow: `user request -> get_class -> [LLM: submit_draft -> check_vocab -> (rewrite) -> check_text] -> finish -> tutor approval -> save_and_export`.
Guardrails: `save_and_export` is not in the LLM's action list; only `approve_and_save()` can call it and it refuses unless `approved is True`. Max 8 LLM steps.

## 2. Tool definitions
| Tool | Purpose | Input | Output | Error handling |
|---|---|---|---|---|
| `get_class` | Load class profile and history from SQLite | `label` | level, format, goal, taught words, error notes, previous lessons | unknown label or DB error returns `{ok:false,error}`; run stops with `status=error` |
| `check_vocab` | Find words above the class level; review coverage; repetition | draft, class label | `out_of_level[{word,level,sentence}]`, `unlisted`, `review_coverage`, `repetition_overlap` | malformed draft returns `{ok:false,error}` which is shown to the LLM; words the tutor allowed or already taught are skipped |
| `check_text` | Detect Simplified characters; compare pinyin with pypinyin | draft | `simplified[{char,traditional}]`, `pinyin_mismatches` | malformed draft returns error; 一/不 and 3rd-tone sandhi accepted; variants such as 吃 exempt |
| `save_and_export` | Write Word file, update lessons and taught words | class, topic, draft, `approved` | docx path, new words | refuses without approval; file/DB failures return `{ok:false}` |

`call_tool` retries once if a tool crashes unexpectedly, then returns the error (NFR reliability).

## 3. Agent execution trace (class B, "ordering food in a restaurant")
Produced by `python -m classprep.cli --class B --request "..." --mock --approve` (`documents/trace_normal.txt`).
**This used the scripted MockLLM, not a real model**; it demonstrates the loop and the tools, which ran for real.
```
[step 0] get_class     -> level=A2 taught=11 error_notes=1 lessons=1
[step 1] submit_draft  -> draft stored
[step 2] check_vocab   -> ok=False out_of_level=['推薦','招牌'] unlisted=0 overlap=0.03
[step 3] submit_draft  -> draft stored   (Thought: words above level; rewrite those sentences)
[step 4] check_vocab   -> ok=True out_of_level=[]
[step 5] check_text    -> ok=True simplified=[] pinyin_mismatches=0
[step 6] finish
status=passed  llm_calls=6  tool_calls=4 (ok 4)  -> Word file saved after approval
```
Decision -> Tool Call -> Observation -> Decision is visible at steps 2 to 4.

## 4. Failure cases
| # | Failure | Cause | Handling | Evidence |
|---|---|---|---|---|
| F1 | Agent never converges: the LLM resubmits a draft containing 推薦/招牌 | Model ignores the observation | Step limit (8) stops the loop; status `step_limit`; draft shown with the failed check; tutor decides | `test_agent_stops_at_step_limit`, `documents/trace_stubborn.txt` |
| F2 | LLM does not return JSON (or the server is down) | Weak model / prose reply / network error | One corrective retry, then `status=llm_error`; no crash, no save | `test_agent_survives_invalid_json`, `..._dead_llm_server`, `trace_badjson.txt` |
| F3 | `check_text` reported 吃 as Simplified | OpenCC `s2t` rewrites valid variant 吃 to 喫 | Found in the first run; exempt characters that appear in the Traditional word list plus a small variant list | seen in development; `test_agent_fixes_out_of_level_words` now passes |
| F4 (known, not fixed) | Many `unlisted` words with a real model | Sample word list is tiny; jieba merges words (一家, 很多 were unlisted until added) | Reported as warnings, not failures; replace the list with the official TOCFL list | `check_vocab.unlisted` |

## 5. Testing
`python -m pytest -q` gives 24 passed, offline: tool unit tests (level flagging, Simplified detection, wrong syllable/tone, sandhi, repetition, review coverage, second segmentation method agrees with jieba), the ReAct loop (fix cycle, step limit, bad JSON, dead server, unknown class), and guardrails (no save without approval; save updates record; edited draft re-checked).

## 6. Not verified (be honest in presentation)
- No run with a real LLM yet; real-model behaviour (JSON compliance, quality of Chinese) is untested.
- Podman: the Containerfile was written but **not built** (Podman is not installed on this machine). Run the README commands once before submitting.
- The word list is a sample with levels assigned by hand, not the official TOCFL list; pinyin checking relies on pypinyin, which can be wrong on rare polyphones.
- The Word file was generated but its Traditional-character rendering was not visually inspected in Word.
