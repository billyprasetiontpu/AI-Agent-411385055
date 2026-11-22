"""Draft structure shared by the agent and the tools."""
import re

CJK = re.compile(r"[一-鿿]+")


def validate_draft(d):
    """Return a list of problems (empty list = well-formed)."""
    errs = []
    if not isinstance(d, dict):
        return ["draft must be a JSON object"]
    spec = {"reading": ("zh", "pinyin"), "vocab": ("zh", "pinyin", "en"),
            "exercises": ("q_zh", "q_pinyin", "a_zh", "a_pinyin")}
    if not isinstance(d.get("title"), str) or not d.get("title"):
        errs.append("missing 'title'")
    for key, fields in spec.items():
        items = d.get(key)
        if not isinstance(items, list) or not items:
            errs.append(f"'{key}' must be a non-empty list")
            continue
        for i, it in enumerate(items):
            if not isinstance(it, dict) or any(not isinstance(it.get(f), str) or not it.get(f) for f in fields):
                errs.append(f"{key}[{i}] needs string fields {list(fields)}")
    return errs


def all_zh(d):
    """All Chinese text in the draft, one item per line."""
    parts = [s["zh"] for s in d["reading"]] + [v["zh"] for v in d["vocab"]]
    for e in d["exercises"]:
        parts += [e["q_zh"], e["a_zh"]]
    return "\n".join(parts)


def pinyin_pairs(d):
    pairs = [(s["zh"], s["pinyin"]) for s in d["reading"]]
    pairs += [(v["zh"], v["pinyin"]) for v in d["vocab"]]
    for e in d["exercises"]:
        pairs += [(e["q_zh"], e["q_pinyin"]), (e["a_zh"], e["a_pinyin"])]
    return pairs


def reading_text(d):
    return "".join(s["zh"] for s in d["reading"])
