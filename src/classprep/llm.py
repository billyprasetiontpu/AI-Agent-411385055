"""LLM clients. OpenAILLM talks to any OpenAI-compatible server (hosted or local, e.g. Ollama).
MockLLM is a scripted stand-in so tests and demos run offline; it is NOT a real model."""
import json

from . import config

# ---- a flawed first draft (two B1 words) and a clean A2 revision, for class B / restaurant topic ----
_READING_COMMON = [
    ("今天是星期六。", "Jīntiān shì xīngqīliù."),
    ("我和朋友去一家餐廳吃飯。", "Wǒ hé péngyǒu qù yì jiā cāntīng chīfàn."),
    ("餐廳裡有很多人。", "Cāntīng lǐ yǒu hěn duō rén."),
]
_READING_TAIL = [
    ("我想吃牛肉麵，朋友想吃魚。", "Wǒ xiǎng chī niúròumiàn, péngyǒu xiǎng chī yú."),
    ("我們也要兩杯茶。", "Wǒmen yě yào liǎng bēi chá."),
    ("吃完以後，我們付錢，然後回家。", "Chī wán yǐhòu, wǒmen fù qián, ránhòu huíjiā."),
]
_VOCAB = [
    ("餐廳", "cāntīng", "restaurant"), ("菜單", "càidān", "menu"),
    ("服務員", "fúwùyuán", "waiter"), ("牛肉麵", "niúròumiàn", "beef noodles"),
    ("付錢", "fù qián", "to pay"),
]
_EXERCISES = [
    ("他們去哪裡吃飯？", "Tāmen qù nǎlǐ chīfàn?", "他們去餐廳吃飯。", "Tāmen qù cāntīng chīfàn."),
    ("朋友想吃什麼？", "Péngyǒu xiǎng chī shénme?", "朋友想吃魚。", "Péngyǒu xiǎng chī yú."),
    ("他們要幾杯茶？", "Tāmen yào jǐ bēi chá?", "他們要兩杯茶。", "Tāmen yào liǎng bēi chá."),
    ("吃完以後，他們做什麼？", "Chī wán yǐhòu, tāmen zuò shénme?", "他們付錢，然後回家。", "Tāmen fù qián, ránhòu huíjiā."),
    ("今天是星期幾？", "Jīntiān shì xīngqī jǐ?", "今天是星期六。", "Jīntiān shì xīngqīliù."),
]


def _draft(flawed):
    mid = ([("服務員推薦招牌菜。", "Fúwùyuán tuījiàn zhāopái cài.")] if flawed
           else [("服務員給我們菜單。", "Fúwùyuán gěi wǒmen càidān.")])
    return {
        "title": "Ordering food in a restaurant",
        "reading": [{"zh": z, "pinyin": p} for z, p in _READING_COMMON + mid + _READING_TAIL],
        "vocab": [{"zh": z, "pinyin": p, "en": e} for z, p, e in _VOCAB],
        "exercises": [{"q_zh": a, "q_pinyin": b, "a_zh": c, "a_pinyin": d} for a, b, c, d in _EXERCISES],
    }


class MockLLM:
    """Scripted behaviour. scenario: 'normal' (flawed draft, then fixed), 'stubborn' (never fixes
    the draft), 'badjson' (never returns valid JSON), 'offline' (raises like a dead server)."""

    def __init__(self, scenario="normal"):
        self.scenario = scenario
        self.calls = 0

    def chat(self, messages):
        self.calls += 1
        if self.scenario == "offline":
            raise ConnectionError("mock LLM server unreachable")
        if self.scenario == "badjson":
            return "Sure! Here is a lesson about restaurants (not JSON)."
        last = messages[-1]["content"]
        if "Class profile" in last or "Observation: draft rejected" in last:
            return json.dumps({"thought": "Draft the lesson for this class.", "action": "submit_draft",
                               "draft": _draft(flawed=True)})
        if '"tool": "checks"' in last:  # agent_v2: merged observation
            res = json.loads(last.split("Observation: ", 1)[1])
            if res["passed"]:
                return json.dumps({"thought": "All checks pass.", "action": "finish"})
            if self.scenario == "stubborn":
                return json.dumps({"thought": "Submitting again.", "action": "submit_draft",
                                   "draft": _draft(flawed=True)})
            bad = ", ".join(w["word"] for w in res["out_of_level"])
            return json.dumps({"thought": f"Fix flagged problems ({bad}).", "action": "submit_draft",
                               "draft": _draft(flawed=False)})
        if "Observation: draft stored" in last:
            return json.dumps({"thought": "Check the vocabulary level.", "action": "check_vocab"})
        if '"tool": "check_vocab"' in last:
            res = json.loads(last.split("Observation: ", 1)[1])
            if res.get("out_of_level"):
                bad = ", ".join(w["word"] for w in res["out_of_level"])
                if self.scenario == "stubborn":
                    return json.dumps({"thought": f"Out-of-level words {bad}; submitting again.",
                                       "action": "submit_draft", "draft": _draft(flawed=True)})
                return json.dumps({"thought": f"Words above level ({bad}); rewrite those sentences.",
                                   "action": "submit_draft", "draft": _draft(flawed=False)})
            return json.dumps({"thought": "Vocabulary is in level; check script and pinyin.",
                               "action": "check_text"})
        if '"tool": "check_text"' in last:
            return json.dumps({"thought": "Both checks done.", "action": "finish"})
        return json.dumps({"thought": "Unsure; finish.", "action": "finish"})


class OpenAILLM:
    def __init__(self, base_url=None, api_key=None, model=None):
        from openai import OpenAI
        self.model = model or config.LLM_MODEL
        self.client = OpenAI(base_url=base_url or config.LLM_BASE_URL,
                             api_key=api_key or config.LLM_API_KEY or "not-needed",
                             timeout=1200, max_retries=0)  # slow local CPUs; the agent does its own retry

    def chat(self, messages):
        r = self.client.chat.completions.create(model=self.model, messages=messages, temperature=0.3,
                                                response_format={"type": "json_object"})
        return r.choices[0].message.content or ""
