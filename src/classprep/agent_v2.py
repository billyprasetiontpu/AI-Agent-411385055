"""Assignment 3 enhancement: LOOP CONTROL + STATE MANAGEMENT for the ReAct loop.

Problems seen in Assignment 2 (failure case F1 and the step budget):
  P1  The LLM spends steps choosing check_vocab / check_text (3 LLM calls per fix cycle), and may
      skip a check or finish early.
  P2  When fixes fail, the loop keeps going until the step limit and returns the LAST draft,
      even if an earlier draft was better.
  P3  A check only reports one kind of problem at a time, so one cycle fixes one kind of error.

Changes (agent_v1 = agent.py is kept unchanged as the baseline):
  1. Checks run automatically after every submit_draft; the LLM sees ONE merged observation
     (word level + script + pinyin).  The LLM's actions are only submit_draft / finish.
  2. As soon as both checks pass, the harness stops (no extra 'finish' call).
  3. Best-draft tracking: the draft with the fewest violations is kept and returned.
  4. Stagnation detection: if a new draft is not better than the best one, the next observation
     adds a stronger hint (allowed words); after `patience` non-improving drafts the loop stops early.
  5. Finish guard: a premature 'finish' while issues remain is rejected once.
"""
import json

from . import config, tools
from .agent import _final_status, parse_action, render_trace, approve_and_save, recheck  # noqa: F401
from .draft import validate_draft

SYSTEM_PROMPT_V2 = """You are ClassPrep, an agent that prepares Chinese lesson materials for a private tutor.
Use Traditional characters and pinyin with tone marks. English is the language of instruction.
Respect the class level: use only words at or below the class level, plus words in 'taught_words'.
Include review words from 'error_notes' and do not repeat earlier lesson texts.

Each turn reply with ONE JSON object and nothing else:
{"thought": "<short reasoning>", "action": "<submit_draft|finish>", "draft": {...}}
- submit_draft: store a new or revised draft. "draft" is required with this shape:
  {"title": str,
   "reading": [{"zh": str, "pinyin": str}],            (one item per sentence)
   "vocab": [{"zh": str, "pinyin": str, "en": str}],
   "exercises": [{"q_zh": str, "q_pinyin": str, "a_zh": str, "a_pinyin": str}]}
  The system then runs ALL checks automatically (word level, Traditional script, pinyin) and replies
  with one 'checks' observation listing every problem. Fix exactly the listed problems and keep
  everything else unchanged, then submit the whole draft again.
- finish: stop. Only use it if you cannot improve the draft further.
You have a limited number of steps."""


def count_violations(vres, tres):
    return (len(vres.get("out_of_level", [])) + len(tres.get("simplified", []))
            + len(tres.get("pinyin_mismatches", [])))


def _allowed_hint(info, n=30):
    wl = tools.words()
    limit = config.LEVEL_ORDER[info["level"]]
    ok = [w for w, lvl in wl.items() if config.LEVEL_ORDER[lvl] <= limit and len(w) > 1]
    return sorted(set(info["taught_words"]) | set(ok[:n]))[:n + 10]


def _checks_obs(vres, tres, score, passed, note="", hint=None):
    obs = {"tool": "checks", "passed": passed, "violations": score,
           "out_of_level": [{"word": w["word"], "level": w["level"], "sentence": w["sentence"]}
                            for w in vres.get("out_of_level", [])],
           "simplified": tres.get("simplified", []),
           "pinyin_mismatches": [{"zh": m["zh"], "mismatches": m["mismatches"]}
                                 for m in tres.get("pinyin_mismatches", [])]}
    if note:
        obs["note"] = note
    if hint:
        obs["allowed_words_hint"] = hint
    return obs


def _short(obs):
    return (f"passed={obs['passed']} violations={obs['violations']} "
            f"out_of_level={[w['word'] for w in obs['out_of_level']]} "
            f"simplified={[c['char'] for c in obs['simplified']]} "
            f"pinyin_mismatches={len(obs['pinyin_mismatches'])}"
            + (f" NOTE: {obs['note']}" if obs.get("note") else ""))


def run_agent_v2(llm, class_label, request, max_steps=None, db_path=None, patience=3, track_best=True):
    max_steps = max_steps or config.MAX_STEPS
    state = {"class_label": class_label, "request": request, "draft": None, "vocab_result": None,
             "text_result": None, "trace": [], "llm_calls": 0, "tool_calls": 0, "tool_ok": 0,
             "tool_valid": 0, "invalid_replies": 0, "status": "running", "scores": []}

    def tool(name, **kw):
        res = tools.call_tool(name, **kw)
        state["tool_calls"] += 1
        state["tool_ok"] += bool(res.get("ok"))
        state["tool_valid"] += "error" not in res  # tool executed and returned a usable result
        return res

    info = tool("get_class", label=class_label, db_path=db_path)
    state["trace"].append({"step": 0, "thought": "Load the class record first.", "action": "get_class",
                           "observation": info.get("error") or
                           f"level={info['level']} taught={len(info['taught_words'])} "
                           f"error_notes={len(info['error_notes'])} lessons={len(info['previous_lessons'])}"})
    if not info["ok"]:
        state["status"] = "error: " + info["error"]
        return state
    state["class_info"] = info
    profile = json.dumps({k: info[k] for k in ("label", "level", "format", "size", "goal", "taught_words",
                                               "error_notes")}, ensure_ascii=False)
    previous = json.dumps([x["title"] + ": " + x["text_zh"] for x in info["previous_lessons"]],
                          ensure_ascii=False)
    messages = [{"role": "system", "content": SYSTEM_PROMPT_V2},
                {"role": "user", "content": f"Class profile: {profile}\nPrevious lesson texts (do not repeat): "
                                            f"{previous}\nTutor request: {request}"}]

    best = None            # (score, draft, vres, tres)
    stagnation = 0         # consecutive drafts that did not beat the best one
    finish_rejected = False
    bad_streak = 0
    while state["llm_calls"] < max_steps:
        try:
            raw = llm.chat(messages)
        except Exception as e:
            state["llm_calls"] += 1
            state["trace"].append({"step": state["llm_calls"], "thought": "", "action": "llm_error",
                                   "observation": str(e)})
            bad_streak += 1
            if bad_streak >= 2:
                state["status"] = "llm_error"
                break
            continue
        state["llm_calls"] += 1
        step = state["llm_calls"]
        try:
            act = parse_action(raw)
            if act["action"] in ("check_vocab", "check_text"):
                act["action"] = "auto_check"
            bad_streak = 0
        except Exception as e:
            bad_streak += 1
            state["invalid_replies"] += 1
            state["trace"].append({"step": step, "thought": "", "action": "invalid_reply",
                                   "observation": f"{e}: {raw[:80]!r}"})
            if bad_streak >= 2:
                state["status"] = "llm_error"
                break
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": "Observation: invalid reply. Reply with ONE JSON object only."}]
            continue
        messages.append({"role": "assistant", "content": raw})
        name = act["action"]

        if name == "submit_draft":
            errs = validate_draft(act.get("draft"))
            if errs:
                state["trace"].append({"step": step, "thought": act.get("thought", ""), "action": name,
                                       "observation": "draft rejected: " + "; ".join(errs)})
                messages.append({"role": "user", "content": "Observation: draft rejected: " + "; ".join(errs)})
                continue
            draft = act["draft"]
            vres = tool("check_vocab", draft=draft, class_label=class_label, db_path=db_path)
            tres = tool("check_text", draft=draft)
            if "error" in vres or "error" in tres:   # tool failure: report, do not guess
                err = vres.get("error") or tres.get("error")
                state["trace"].append({"step": step, "thought": act.get("thought", ""), "action": name,
                                       "observation": "tool error: " + err})
                messages.append({"role": "user", "content": "Observation: tool error: " + err})
                continue
            score = count_violations(vres, tres)
            passed = bool(vres["ok"] and tres["ok"])
            state["scores"].append(score)
            improved = best is None or score < best[0]
            if improved:
                best, stagnation = (score, draft, vres, tres), 0
            else:
                stagnation += 1
                if not track_best:          # ablation: always keep the latest draft instead of the best
                    best = (score, draft, vres, tres)
            note = "" if improved or passed else (
                f"No improvement over the best draft; change ONLY the flagged "
                f"sentences, rewriting them with allowed words.")
            obs = _checks_obs(vres, tres, score, passed, note,
                              hint=_allowed_hint(info) if stagnation >= 1 else None)
            state["trace"].append({"step": step, "thought": act.get("thought", ""), "action": name + "+auto_checks",
                                   "observation": _short(obs)})
            if passed:
                state["status"] = "passed"
                break
            if stagnation >= patience:
                state["status"] = "stagnated"
                break
            messages.append({"role": "user", "content": "Observation: " + json.dumps(obs, ensure_ascii=False)})
        elif name == "auto_check":
            state["trace"].append({"step": step, "thought": act.get("thought", ""), "action": "auto_check",
                                   "observation": "checks run automatically after submit_draft"})
            messages.append({"role": "user", "content":
                             "Observation: checks run automatically after submit_draft; submit a draft or finish."})
        else:  # finish
            if best is not None and not finish_rejected and best[0] > 0:
                finish_rejected = True
                obs = _checks_obs(best[2], best[3], best[0], False,
                                  "finish rejected: issues remain; revise the draft or finish again to stop")
                state["trace"].append({"step": step, "thought": act.get("thought", ""), "action": "finish",
                                       "observation": "rejected once: " + _short(obs)})
                messages.append({"role": "user", "content": "Observation: " + json.dumps(obs, ensure_ascii=False)})
                continue
            state["trace"].append({"step": step, "thought": act.get("thought", ""), "action": "finish",
                                   "observation": ""})
            state["status"] = "finished"
            break
    else:
        state["status"] = "step_limit"

    if best is not None:
        _, state["draft"], state["vocab_result"], state["text_result"] = best
    if state["status"] in ("finished", "running"):
        state["status"] = _final_status(state)
    elif state["status"] in ("stagnated", "step_limit") and state["draft"] is None:
        state["status"] += " (no draft)"
    return state
