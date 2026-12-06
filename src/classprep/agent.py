"""ReAct loop: the LLM chooses one action per step, the harness runs the tool and returns an
Observation. save_and_export is NOT available to the LLM; only approve_and_save() calls it
(guardrail FR-09: never save or export without tutor approval)."""
import json
import re

from . import config, tools
from .draft import validate_draft

SYSTEM_PROMPT = """You are ClassPrep, an agent that prepares Chinese lesson materials for a private tutor.
Use Traditional characters and pinyin with tone marks. English is the language of instruction.
Respect the class level: use only words at or below the class level, plus words in 'taught_words'.
Include review words from 'error_notes' and do not repeat earlier lesson texts.

Each turn reply with ONE JSON object and nothing else:
{"thought": "<short reasoning>", "action": "<submit_draft|check_vocab|check_text|finish>", "draft": {...}}
Actions:
- submit_draft: store a new or revised draft. "draft" is required with this shape:
  {"title": str,
   "reading": [{"zh": str, "pinyin": str}],            (one item per sentence)
   "vocab": [{"zh": str, "pinyin": str, "en": str}],
   "exercises": [{"q_zh": str, "q_pinyin": str, "a_zh": str, "a_pinyin": str}]}
- check_vocab: run the vocabulary-level tool on the current draft.
- check_text: run the script (Traditional) and pinyin tool on the current draft.
- finish: stop. Only finish after both checks passed on the current draft, or if you cannot improve it.
After a draft changes, both checks must be run again. You have a limited number of steps."""


def parse_action(raw):
    """Extract the JSON object from an LLM reply (tolerates code fences / extra prose)."""
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError("no JSON object found")
    obj = json.loads(m.group(0))
    if obj.get("action") not in ("submit_draft", "check_vocab", "check_text", "finish"):
        raise ValueError(f"unknown action {obj.get('action')!r}")
    return obj


def _short(obs):
    """Compact one-line observation for the trace display."""
    if obs.get("tool") == "check_vocab":
        return (f"ok={obs['ok']} out_of_level={[w['word'] for w in obs['out_of_level']]} "
                f"unlisted={len(obs['unlisted'])} overlap={obs['repetition_overlap']}")
    if obs.get("tool") == "check_text":
        return (f"ok={obs['ok']} simplified={[c['char'] for c in obs['simplified']]} "
                f"pinyin_mismatches={len(obs['pinyin_mismatches'])}")
    return json.dumps(obs, ensure_ascii=False)[:160]


def run_agent(llm, class_label, request, max_steps=None, db_path=None):
    """Run one lesson request. Returns a state dict with status, draft, checks and trace."""
    max_steps = max_steps or config.MAX_STEPS
    state = {"class_label": class_label, "request": request, "draft": None, "vocab_result": None,
             "text_result": None, "trace": [], "llm_calls": 0, "tool_calls": 0, "tool_ok": 0,
             "tool_valid": 0, "status": "running"}

    def tool(name, **kw):
        res = tools.call_tool(name, **kw)
        state["tool_calls"] += 1
        state["tool_ok"] += bool(res.get("ok"))
        state["tool_valid"] += "error" not in res  # instrumentation for Assignment 3 metrics
        return res

    # Step 0 (harness-run, not LLM-chosen): load the class record.
    info = tool("get_class", label=class_label, db_path=db_path)
    state["trace"].append({"step": 0, "thought": "Load the class record first.", "action": "get_class",
                           "observation": _short(info) if not info["ok"] else
                           f"level={info['level']} taught={len(info['taught_words'])} "
                           f"error_notes={len(info['error_notes'])} lessons={len(info['previous_lessons'])}"})
    if not info["ok"]:
        state["status"] = "error: " + info["error"]
        return state
    state["class_info"] = info
    profile = json.dumps({k: info[k] for k in ("label", "level", "format", "size", "goal", "taught_words",
                                               "error_notes")}, ensure_ascii=False)
    previous = json.dumps([l["title"] + ": " + l["text_zh"] for l in info["previous_lessons"]],
                          ensure_ascii=False)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Class profile: {profile}\nPrevious lesson texts (do not repeat): "
                                            f"{previous}\nTutor request: {request}"}]

    bad_json_streak = 0
    while state["llm_calls"] < max_steps:
        # --- Reason ---
        try:
            raw = llm.chat(messages)
        except Exception as e:  # network / server error: retry once (counts as a step)
            state["llm_calls"] += 1
            state["trace"].append({"step": state["llm_calls"], "thought": "", "action": "llm_error",
                                   "observation": str(e)})
            bad_json_streak += 1
            if bad_json_streak >= 2:
                state["status"] = "llm_error"
                return state
            continue
        state["llm_calls"] += 1
        step = state["llm_calls"]
        try:
            act = parse_action(raw)
            bad_json_streak = 0
        except Exception as e:
            bad_json_streak += 1
            state["trace"].append({"step": step, "thought": "", "action": "invalid_reply",
                                   "observation": f"{e}: {raw[:80]!r}"})
            if bad_json_streak >= 2:
                state["status"] = "llm_error"
                return state
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": "Observation: invalid reply. Reply with ONE JSON object only."}]
            continue
        messages.append({"role": "assistant", "content": raw})
        name = act["action"]

        # --- Act + Observe ---
        if name == "submit_draft":
            errs = validate_draft(act.get("draft"))
            if errs:
                obs = {"ok": False, "error": "; ".join(errs)}
                text = "Observation: draft rejected: " + obs["error"]
            else:
                state["draft"] = act["draft"]
                state["vocab_result"] = state["text_result"] = None  # old checks no longer valid
                obs = {"ok": True}
                text = "Observation: draft stored. Run the checks."
            state["trace"].append({"step": step, "thought": act.get("thought", ""), "action": name,
                                   "observation": "draft stored" if obs["ok"] else text})
        elif name in ("check_vocab", "check_text"):
            if state["draft"] is None:
                obs = {"ok": False, "error": "no draft yet; use submit_draft first"}
            elif name == "check_vocab":
                obs = tool(name, draft=state["draft"], class_label=class_label, db_path=db_path)
                if obs["ok"] or "out_of_level" in obs:
                    state["vocab_result"] = obs
            else:
                obs = tool(name, draft=state["draft"])
                if "simplified" in obs:
                    state["text_result"] = obs
            text = "Observation: " + json.dumps(obs, ensure_ascii=False)
            state["trace"].append({"step": step, "thought": act.get("thought", ""), "action": name,
                                   "observation": _short(obs) if "tool" in obs else obs.get("error", "")})
        else:  # finish
            state["trace"].append({"step": step, "thought": act.get("thought", ""), "action": "finish",
                                   "observation": ""})
            break
        messages.append({"role": "user", "content": text})
    else:
        state["status"] = "step_limit"

    if state["status"] == "running":
        state["status"] = _final_status(state)
    elif state["status"] == "step_limit":
        state["status"] = "step_limit" + ("" if state["draft"] else " (no draft)")
    return state


def _final_status(state):
    if state["draft"] is None:
        return "no_draft"
    v, t = state["vocab_result"], state["text_result"]
    if v and t and v["ok"] and t["ok"]:
        return "passed"
    return "unverified" if not (v and t) else "checks_failed"


def recheck(state, draft, db_path=None):
    """Deterministic re-check of a tutor-edited draft (no LLM call)."""
    errs = validate_draft(draft)
    if errs:
        return {"ok": False, "error": "; ".join(errs)}
    v = tools.check_vocab(draft, state["class_label"], db_path=db_path)
    t = tools.check_text(draft)
    return {"ok": bool(v.get("ok") and t.get("ok")), "vocab": v, "text": t}


def approve_and_save(state, approved, draft=None, db_path=None, out_dir=None):
    """The ONLY path to save_and_export: requires explicit tutor approval."""
    return tools.save_and_export(state["class_label"], state["request"], draft or state["draft"],
                                 approved, db_path=db_path, out_dir=out_dir)


def render_trace(state):
    lines = []
    for t in state["trace"]:
        lines.append(f"[step {t['step']}] Thought: {t['thought']}")
        lines.append(f"          Action: {t['action']}")
        if t["observation"]:
            lines.append(f"          Observation: {t['observation']}")
    lines.append(f"status={state['status']}  llm_calls={state['llm_calls']}  "
                 f"tool_calls={state['tool_calls']} (ok {state['tool_ok']})")
    return "\n".join(lines)
