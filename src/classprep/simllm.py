"""SimLLM: a seeded, stochastic stand-in for an LLM, used ONLY for the Assignment 3 experiment.

It is NOT a language model. It models a few behaviours that a real LLM shows when it drafts
lessons, with fixed, documented probabilities:
  p_risky   each initial sentence uses a word above the class level
  p_slip    each initial sentence contains Simplified characters
  q         a flagged sentence is fixed when the observation names the problem
  relapse   an unflagged sentence breaks when the whole draft is rewritten
  skip      (baseline only) after submit_draft the model forgets a check and calls finish
  badjson   the reply is not valid JSON
Both agent versions receive the same SimLLM, so differences come from the agent loop only.
The initial draft depends only on (case, seed), so it is identical in both arms.
"""
import json
import random

import pypinyin

SIMPLIFY = dict(zip("們學個電會問題這說對計畫覺點買進備議動傳統機經驗飯時間",
                    "们学个电会问题这说对计画觉点买进备议动传统机经验饭时间"))


def to_pinyin(zh):
    return " ".join(x[0] for x in pypinyin.pinyin(zh, style=pypinyin.Style.TONE, errors="ignore"))


def simplify(s):
    return "".join(SIMPLIFY.get(c, c) for c in s)


class SimLLM:
    def __init__(self, pools, class_label, seed, case_id="", q=0.7, p_risky=0.4, p_slip=0.15,
                 relapse=0.05, skip=0.0, badjson=0.03, n_slots=6):
        self.pool = pools[class_label]
        self.q, self.relapse, self.skip, self.badjson = q, relapse, skip, badjson
        init = random.Random(f"{case_id}-{seed}-init")
        self.rng = random.Random(f"{case_id}-{seed}-act")
        safe = list(self.pool["safe"])
        init.shuffle(safe)
        self.unused = safe[n_slots:]
        self.slots = []
        for s in safe[:n_slots]:
            risky = bool(self.pool["risky"]) and init.random() < p_risky
            base = init.choice(self.pool["risky"]) if risky else s
            slip = init.random() < p_slip and simplify(base) != base
            self.slots.append({"base": base, "risky": risky, "slip": slip})
        self.submitted = False
        self.last_reply = None

    # ---- content ----
    def _text(self, slot):
        return simplify(slot["base"]) if slot["slip"] else slot["base"]

    def _draft(self):
        reading = [{"zh": self._text(s), "pinyin": to_pinyin(s["base"])} for s in self.slots]
        vocab = [{"zh": w, "pinyin": to_pinyin(w), "en": "see class notes"} for w in self.pool["vocab"]]
        ex = []
        for s in self.slots[:5]:
            t = self._text(s)
            q = t[:-1] + "，是不是？" if t.endswith("。") else t
            ex.append({"q_zh": q, "q_pinyin": to_pinyin(s["base"]) if q == t else
                       to_pinyin(s["base"][:-1] + "，是不是？"), "a_zh": "是。", "a_pinyin": "shì."})
        return {"title": "Lesson", "reading": reading, "vocab": vocab, "exercises": ex}

    def _fix(self, words, chars):
        for s in self.slots:
            text = self._text(s)
            hit = any(w in text for w in words) or any(c in text for c in chars)
            if hit:
                if self.rng.random() < self.q:   # the model fixes this flagged sentence
                    if s["risky"]:
                        s["base"] = self.unused.pop() if self.unused else self.rng.choice(self.pool["safe"])
                        s["risky"] = False
                    s["slip"] = False
            elif self.rng.random() < self.relapse:
                if self.pool["risky"] and self.rng.random() < 0.5:
                    s["base"], s["risky"] = self.rng.choice(self.pool["risky"]), True
                elif simplify(s["base"]) != s["base"]:
                    s["slip"] = True

    def _submit(self, thought):
        self.submitted = True
        self.last_reply = json.dumps({"thought": thought, "action": "submit_draft", "draft": self._draft()},
                                     ensure_ascii=False)
        return self.last_reply

    # ---- the "model" ----
    def chat(self, messages):
        last = messages[-1]["content"]
        if self.rng.random() < self.badjson:
            return "Sure! Here is the lesson you asked for (no JSON)."
        if "Class profile" in last and not self.submitted:
            return self._submit("Draft the lesson for this class.")
        if "invalid reply" in last:
            return self.last_reply or self._submit("Draft the lesson.")
        if last.startswith("Observation: draft stored"):                    # baseline only
            if self.rng.random() < self.skip:
                return json.dumps({"thought": "Looks fine.", "action": "finish"})
            self.last_reply = json.dumps({"thought": "Check vocabulary.", "action": "check_vocab"})
            return self.last_reply
        if '"tool": "check_vocab"' in last:                                  # baseline
            res = json.loads(last.split("Observation: ", 1)[1])
            words = [w["word"] for w in res.get("out_of_level", [])]
            if words:
                self._fix(words, [])
                return self._submit(f"Rewrite sentences with {words}.")
            if self.rng.random() < self.skip:
                return json.dumps({"thought": "Good enough.", "action": "finish"})
            self.last_reply = json.dumps({"thought": "Check script and pinyin.", "action": "check_text"})
            return self.last_reply
        if '"tool": "check_text"' in last:                                   # baseline
            res = json.loads(last.split("Observation: ", 1)[1])
            chars = [c["char"] for c in res.get("simplified", [])]
            if chars:
                self._fix([], chars)
                return self._submit(f"Replace Simplified characters {chars}.")
            return json.dumps({"thought": "Done.", "action": "finish"})
        if '"tool": "checks"' in last:                                       # improved
            res = json.loads(last.split("Observation: ", 1)[1])
            if res["passed"]:
                return json.dumps({"thought": "All checks pass.", "action": "finish"})
            words = [w["word"] for w in res["out_of_level"]]
            chars = [c["char"] for c in res["simplified"]]
            self._fix(words, chars)
            return self._submit(f"Fix {words} {chars}.")
        return json.dumps({"thought": "Nothing more to do.", "action": "finish"})
