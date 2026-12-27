"""The four agent tools. Every tool returns {"ok": bool, ...}; failures return
{"ok": False, "error": "..."} instead of raising, so the agent can react."""
import re
import unicodedata
from datetime import datetime
from pathlib import Path

import jieba
import pypinyin
from opencc import OpenCC

from . import config, db
from .draft import CJK, all_zh, pinyin_pairs, reading_text, validate_draft

# Tool specifications (also documented in documents/assignment2_report.md)
TOOL_SPECS = {
    "get_class": {"purpose": "Load a class profile and lesson history from SQLite",
                  "input": "label: str", "output": "profile, taught words, error notes, previous lessons"},
    "check_vocab": {"purpose": "Find words above the class level; report review coverage and repetition",
                    "input": "draft, class_label", "output": "out_of_level, unlisted, review_coverage, repetition"},
    "check_text": {"purpose": "Find Simplified characters and pinyin mismatches",
                   "input": "draft", "output": "simplified chars, pinyin mismatches"},
    "save_and_export": {"purpose": "Write a Word file and update the class record (approval required)",
                        "input": "class_label, topic, draft, approved: bool", "output": "docx path, new words saved"},
}

# ---------- word list ----------
_WORDS = {}
_READY = False


def load_words(path=None):
    global _WORDS, _READY
    path = path or config.WORDLIST_PATH
    words = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines()[1:]:
        if line.strip():
            w, lvl = line.split(",")
            words[w.strip()] = lvl.strip()
    _WORDS = words
    for w in words:
        jieba.add_word(w, freq=1_000_000)
    _READY = True
    return words


def words():
    return _WORDS if _READY else load_words()


def segment(text, method="jieba"):
    """Split Chinese runs into words. method='maxmatch' is an independent second method."""
    wl = words()
    tokens = []
    for run in CJK.findall(text):
        if method == "jieba":
            tokens += list(jieba.cut(run, HMM=False))
        else:  # forward maximum matching against the word list
            i = 0
            while i < len(run):
                for j in range(min(len(run), i + 6), i, -1):
                    if run[i:j] in wl or j == i + 1:
                        tokens.append(run[i:j])
                        i = j
                        break
    return tokens


def _sentence_of(text, word):
    for s in re.split(r"[。！？\n]", text):
        if word in s:
            return s
    return ""


def _ngrams(s, n=4):
    s = "".join(CJK.findall(s))
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


# ---------- tool 1: get_class ----------
def get_class(label, db_path=None):
    try:
        conn = db.connect(db_path)
        row = conn.execute("SELECT * FROM classes WHERE label=?", (label,)).fetchone()
        if row is None:
            conn.close()
            return {"ok": False, "error": f"unknown class label '{label}'"}
        out = {
            "ok": True, "label": row["label"], "level": row["level"], "format": row["format"],
            "size": row["size"], "goal": row["goal"],
            "taught_words": [r["word"] for r in conn.execute(
                "SELECT word FROM taught_words WHERE class_label=? ORDER BY word", (label,))],
            "error_notes": [{"word": r["word"], "note": r["note"]} for r in conn.execute(
                "SELECT word, note FROM error_notes WHERE class_label=?", (label,))],
            "allowed_words": [r["word"] for r in conn.execute(
                "SELECT word FROM allowed_words WHERE class_label=?", (label,))],
            "previous_lessons": [{"title": r["title"], "topic": r["topic"], "text_zh": r["text_zh"]}
                                 for r in conn.execute(
                "SELECT title, topic, text_zh FROM lessons WHERE class_label=? ORDER BY id", (label,))],
        }
        conn.close()
        return out
    except Exception as e:  # sqlite3.Error etc.
        return {"ok": False, "error": f"get_class failed: {e}"}


# ---------- tool 2: check_vocab ----------
def check_vocab(draft, class_label, method="jieba", db_path=None):
    errs = validate_draft(draft)
    if errs:
        return {"ok": False, "error": "malformed draft: " + "; ".join(errs)}
    info = get_class(class_label, db_path)
    if not info["ok"]:
        return info
    wl = words()
    limit = config.LEVEL_ORDER[info["level"]]
    allowed = set(info["taught_words"]) | set(info["allowed_words"])
    text = all_zh(draft)
    tokens = segment(text, method)
    out_of_level, unlisted = {}, {}
    for t in tokens:
        if t in allowed:
            continue
        lvl = wl.get(t)
        if lvl is None:
            unlisted.setdefault(t, _sentence_of(text, t))
        elif config.LEVEL_ORDER[lvl] > limit:
            out_of_level.setdefault(t, {"word": t, "level": lvl, "sentence": _sentence_of(text, t)})
    review = [{"word": n["word"], "used": n["word"] in text} for n in info["error_notes"]]
    new_ng = _ngrams(reading_text(draft))
    overlap = 0.0
    for les in info["previous_lessons"]:
        old = _ngrams(les["text_zh"])
        if new_ng and old:
            overlap = max(overlap, len(new_ng & old) / len(new_ng | old))
    return {
        "ok": not out_of_level, "tool": "check_vocab", "level": info["level"],
        "tokens": len(tokens), "out_of_level": list(out_of_level.values()),
        "unlisted": [{"word": w, "sentence": s} for w, s in unlisted.items()],
        "review_coverage": review, "repetition_overlap": round(overlap, 2),
        "repetition_flag": overlap > 0.5,
    }


# ---------- tool 3: check_text ----------
_S2T = OpenCC("s2t")
_VARIANT_OK = set("吃台")  # valid Traditional (Taiwan) forms that OpenCC s2t would rewrite
_NEUTRAL_OK = set("們麼嗎呢吧啊")  # particles usually read in the neutral tone; some pypinyin versions give a full tone
_TONE_MARKS = {"̄": 1, "́": 2, "̌": 3, "̀": 4}


def _tone(s):
    for ch in unicodedata.normalize("NFD", s):
        if ch in _TONE_MARKS:
            return _TONE_MARKS[ch]
    return 5


def _strip_tone(s):
    d = "".join(c for c in unicodedata.normalize("NFD", s) if c not in _TONE_MARKS)
    return unicodedata.normalize("NFC", d)


def _norm_given(p):
    p = unicodedata.normalize("NFC", p.lower()).replace("v", "ü")
    return "".join(c for c in p if c.isalpha())


def compare_pinyin(zh, given):
    """Return (mismatches, notes). Syllable-aligned comparison against pypinyin."""
    han = [c for c in zh if CJK.match(c)]
    exp = [unicodedata.normalize("NFC", x[0]) for x in
           pypinyin.pinyin(zh, style=pypinyin.Style.TONE, errors="ignore")]
    g = _norm_given(given)
    mism, notes, pos = [], [], 0
    for i, (ch, syl) in enumerate(zip(han, exp)):
        seg = g[pos:pos + len(syl)]
        pos += len(syl)
        if seg == syl:
            continue
        if _strip_tone(seg) == _strip_tone(syl):
            if ch in _NEUTRAL_OK and _tone(seg) == 5:
                continue
            nxt_third = i + 1 < len(exp) and _tone(exp[i + 1]) == 3
            if ch in "一不" or (_tone(syl) == 3 and _tone(seg) == 2 and nxt_third):
                notes.append({"char": ch, "expected": syl, "given": seg, "reason": "tone sandhi (accepted)"})
                continue
        mism.append({"char": ch, "expected": syl, "given": seg or "(missing)"})
    if pos != len(g) and not mism:
        mism.append({"char": "", "expected": f"{len(exp)} syllables", "given": "different length"})
    return mism, notes


def check_text(draft):
    errs = validate_draft(draft)
    if errs:
        return {"ok": False, "error": "malformed draft: " + "; ".join(errs)}
    simplified, seen = [], set()
    # OpenCC s2t also rewrites valid Traditional variants (e.g. 吃 -> 喫), so characters that appear in
    # the (Traditional) level word list or in _VARIANT_OK are never reported as Simplified.
    exempt = set("".join(words())) | _VARIANT_OK
    for c in "".join(CJK.findall(all_zh(draft))):
        if c not in seen and c not in exempt:
            seen.add(c)
            t = _S2T.convert(c)
            if t != c:
                simplified.append({"char": c, "traditional": t})
    mism, accepted = [], 0
    for zh, py in pinyin_pairs(draft):
        m, n = compare_pinyin(zh, py)
        if m:
            mism.append({"zh": zh, "given": py, "mismatches": m})
        accepted += len(n)
    return {"ok": not simplified and not mism, "tool": "check_text",
            "simplified": simplified, "pinyin_mismatches": mism, "accepted_sandhi": accepted}


# ---------- tool 4: save_and_export ----------
def _set_font(run, name="Microsoft JhengHei"):
    from docx.oxml.ns import qn
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def save_and_export(class_label, topic, draft, approved, db_path=None, out_dir=None):
    if approved is not True:
        return {"ok": False, "error": "tutor approval is required before saving or exporting"}
    errs = validate_draft(draft)
    if errs:
        return {"ok": False, "error": "malformed draft: " + "; ".join(errs)}
    try:
        from docx import Document
        from docx.shared import Pt

        out_dir = Path(out_dir or config.OUTPUT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        doc = Document()
        h = doc.add_heading(level=1)
        _set_font(h.add_run(f"Class {class_label}: {draft['title']}"))
        doc.add_heading("Reading", level=2)
        for s in draft["reading"]:
            p = doc.add_paragraph()
            _set_font(p.add_run(s["zh"]))
            r = p.add_run("\n" + s["pinyin"])
            r.italic = True
            r.font.size = Pt(9)
        doc.add_heading("Vocabulary", level=2)
        t = doc.add_table(rows=1, cols=3)
        for c, label in zip(t.rows[0].cells, ("Word", "Pinyin", "English")):
            c.text = label
        for v in draft["vocab"]:
            cells = t.add_row().cells
            cells[0].text, cells[1].text, cells[2].text = v["zh"], v["pinyin"], v["en"]
            _set_font(cells[0].paragraphs[0].runs[0])
        doc.add_heading("Exercises", level=2)
        for i, e in enumerate(draft["exercises"], 1):
            p = doc.add_paragraph()
            _set_font(p.add_run(f"{i}. {e['q_zh']}"))
            r = p.add_run("\n" + e["q_pinyin"])
            r.italic = True
            r.font.size = Pt(9)
        doc.add_page_break()
        doc.add_heading("Answer key", level=2)
        for i, e in enumerate(draft["exercises"], 1):
            p = doc.add_paragraph()
            _set_font(p.add_run(f"{i}. {e['a_zh']}  ({e['a_pinyin']})"))
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"class_{class_label}_{stamp}.docx"
        doc.save(path)

        conn = db.connect(db_path)
        known = {r["word"] for r in conn.execute(
            "SELECT word FROM taught_words WHERE class_label=?", (class_label,))}
        new_words = [v["zh"] for v in draft["vocab"] if v["zh"] not in known]
        conn.execute("INSERT INTO lessons(class_label,topic,title,text_zh) VALUES(?,?,?,?)",
                     (class_label, topic, draft["title"], reading_text(draft)))
        for w in new_words:
            conn.execute("INSERT OR IGNORE INTO taught_words VALUES(?,?)", (class_label, w))
        conn.commit()
        conn.close()
        return {"ok": True, "tool": "save_and_export", "path": str(path), "new_words": new_words}
    except Exception as e:
        return {"ok": False, "error": f"save_and_export failed: {e}"}


# ---------- dispatcher: one retry on an unexpected crash (NFR: reliability) ----------
def call_tool(name, **kwargs):
    fn = {"get_class": get_class, "check_vocab": check_vocab, "check_text": check_text}.get(name)
    if fn is None:
        return {"ok": False, "error": f"unknown tool '{name}'"}
    for attempt in (1, 2):
        try:
            return fn(**kwargs)
        except Exception as e:
            if attempt == 2:
                return {"ok": False, "error": f"{name} crashed twice: {e}"}
