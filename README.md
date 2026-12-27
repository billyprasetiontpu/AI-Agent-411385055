# ClassPrep Agent (Assignment 2) 411385055

A ReAct agent that helps a private Chinese-as-a-foreign-language tutor prepare class-specific lesson
materials (TOCFL A1 to B1, Traditional characters, English instruction). It drafts a reading text,
vocabulary and exercises with an LLM, then checks the draft with tools (word level, script, pinyin),
revises until the checks pass or a step limit is reached, and only after tutor approval exports a Word
file and updates the class record.

Design: see `documents/assignment2_report.md` (tool definitions, execution trace, failure cases).

**Assignment 3** (loop-control enhancement, experiment): `documents/assignment3_report.md`. Code in `src/classprep/agent_v2.py`; 
experiment in `experiments/` (`python experiments/run_experiment.py --sensitivity --ablation`). The CLI and web page use the improved agent by default (`--agent v1` runs the Assignment 2 loop).

## Layout
```
README.md  requirements.txt  Containerfile  pytest.ini
src/classprep/   agent.py (ReAct loop)  tools.py (4 tools)  llm.py  db.py  draft.py  cli.py  app.py (web page)
data/            tocfl_sample_words.csv  seed_classes.json (synthetic classes A, B, C)
tests/           test_classprep.py, test_agent_v2.py (35 tests, offline)
experiments/     cases.json, pools.json, run_experiment.py, results/
documents/       assignment2_report.md  trace_*.txt
```

## System requirements
- Podman (recommended) **or** Python 3.12
- [Ollama](https://ollama.com) with an open-source model (`qwen2.5:7b`, Apache 2.0) for real runs. Not needed
  for tests or the offline demo (`--mock`).

## Environment variables
| Variable | Meaning | Default |
|---|---|---|
| `LLM_BASE_URL` | endpoint of the model server (Ollama, OpenAI-compatible protocol) | `http://localhost:11434/v1` |
| `LLM_API_KEY` | only if your server requires one (Ollama does not) | empty |
| `LLM_MODEL` | open-source model name | `qwen2.5:7b` |
| `CLASSPREP_MAX_STEPS` | max LLM steps per request | `8` |
| `CLASSPREP_DB`, `CLASSPREP_OUTPUT`, `CLASSPREP_WORDLIST` | paths for DB, Word output, word list | `data/`, `output/` |

## Install, build, run, test with Podman
```bash
podman build -t classprep -f Containerfile .
```
```bash
ollama pull qwen2.5:7b
```
```bash
podman run --rm -p 8501:8501 -e LLM_BASE_URL=http://host.containers.internal:11434/v1 -v ./output:/app/output classprep
```
Open http://localhost:8501. Without `LLM_BASE_URL` the page defaults to the offline mock LLM.
```bash
podman run --rm classprep python -m pytest -q
```
```bash
podman run --rm -v ./output:/app/output classprep python -m classprep.cli --class B --request "Next lesson: ordering food in a restaurant." --mock --approve
```

## Without a container
```bash
pip install -r requirements.txt
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python -m classprep.cli --class B --request "Next lesson: ordering food in a restaurant." --mock --approve
PYTHONPATH=src streamlit run src/classprep/app.py
```
(PowerShell: set `$env:PYTHONPATH="src"` first.)

## Expected output
`pytest`: `35 passed`. The `--mock` CLI run prints the trace in `documents/trace_normal.txt`
(first draft fails with 推薦/招牌 above A2, the agent rewrites, then `status=passed`), then
`Saved: output/class_B_<time>.docx`.

## Automatic verification
`.github/workflows/verify.yml` builds the image with Podman, runs the tests inside it, and runs the 12 cases on
`qwen2.5:7b` on a GitHub runner (Actions tab; results in the `real-model-results` artifact).

## Troubleshooting
- `ModuleNotFoundError: classprep` -> set `PYTHONPATH=src`.
- `status=llm_error` -> check that Ollama is running and `LLM_BASE_URL` / `LLM_MODEL`; the model must follow "reply with one JSON object".
- Many `unlisted` words -> the bundled word list is a small **sample**, replace `data/tocfl_sample_words.csv`
  (`word,level` with levels A1/A2/B1) with the official TOCFL list.
- Delete `data/classprep.db` to reset the synthetic class records.
- Chinese text garbled in a Windows terminal -> `set PYTHONIOENCODING=utf-8`.

## Privacy
Classes are identified by labels only; the repository contains synthetic data. API keys come from environment variables.
