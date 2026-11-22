"""Tests for tools, the ReAct loop and the guardrails. They use MockLLM, so they run offline."""
import copy
import sqlite3

import pytest

from classprep import agent, db, tools
from classprep.llm import MockLLM, _draft

REQ = "Next lesson: ordering food in a restaurant."


@pytest.fixture
def dbp(tmp_path):
    p = tmp_path / "t.db"
    db.init_db(p)
    return p


# ---------- get_class ----------
def test_get_class_ok(dbp):
    r = tools.get_class("B", dbp)
    assert r["ok"] and r["level"] == "A2" and r["error_notes"][0]["word"] == "兩"


def test_get_class_unknown_label(dbp):
    r = tools.get_class("Z", dbp)
    assert not r["ok"] and "unknown class" in r["error"]


# ---------- check_vocab ----------
def test_check_vocab_flags_out_of_level(dbp):
    r = tools.check_vocab(_draft(flawed=True), "B", db_path=dbp)
    assert not r["ok"]
    assert {w["word"] for w in r["out_of_level"]} == {"推薦", "招牌"}


def test_check_vocab_clean_draft_passes(dbp):
    r = tools.check_vocab(_draft(flawed=False), "B", db_path=dbp)
    assert r["ok"] and r["out_of_level"] == []


def test_check_vocab_same_draft_fails_for_lower_level(dbp):
    r = tools.check_vocab(_draft(flawed=False), "A", db_path=dbp)  # class A is A1
    assert not r["ok"] and len(r["out_of_level"]) > 5


def test_check_vocab_review_coverage_and_repetition(dbp):
    r = tools.check_vocab(_draft(flawed=False), "B", db_path=dbp)
    assert r["review_coverage"] == [{"word": "兩", "used": True}]
    d = _draft(flawed=False)  # copy an earlier lesson text: should be flagged as repetition
    d["reading"] = [{"zh": "星期日我和朋友去市場買蘋果。蘋果很便宜，我們買了兩個。", "pinyin": "x"}]
    assert tools.check_vocab(d, "B", db_path=dbp)["repetition_flag"]


def test_check_vocab_second_method_agrees(dbp):
    a = tools.check_vocab(_draft(flawed=True), "B", method="jieba", db_path=dbp)
    b = tools.check_vocab(_draft(flawed=True), "B", method="maxmatch", db_path=dbp)
    assert {w["word"] for w in a["out_of_level"]} == {w["word"] for w in b["out_of_level"]}


def test_check_vocab_malformed_draft(dbp):
    r = tools.check_vocab({"title": "x"}, "B", db_path=dbp)
    assert not r["ok"] and "malformed" in r["error"]


# ---------- check_text ----------
def test_check_text_clean_draft_passes():
    r = tools.check_text(_draft(flawed=False))
    assert r["ok"], r


def test_check_text_detects_simplified():
    d = _draft(flawed=False)
    d["reading"][0] = {"zh": "今天是星期六，我们去学校。", "pinyin": "Jīntiān shì xīngqīliù, wǒmen qù xuéxiào."}
    r = tools.check_text(d)
    assert not r["ok"] and {"们", "学"} <= {c["char"] for c in r["simplified"]}


def test_check_text_detects_wrong_pinyin():
    d = _draft(flawed=False)
    d["reading"][0]["pinyin"] = "Jīntiān shì xīngqīwu."  # wrong syllable
    r = tools.check_text(d)
    assert not r["ok"] and r["pinyin_mismatches"][0]["zh"] == "今天是星期六。"


def test_check_text_detects_wrong_tone():
    m, _ = tools.compare_pinyin("你好嗎", "nǐ hǎo mā")  # 嗎 is neutral/ma, given with tone 1
    assert any(x["char"] == "嗎" for x in m)


def test_check_text_accepts_tone_sandhi():
    m, notes = tools.compare_pinyin("你好", "ní hǎo")  # 3rd-tone sandhi written out
    assert m == [] and notes


# ---------- agent loop ----------
def test_agent_fixes_out_of_level_words(dbp):
    s = agent.run_agent(MockLLM("normal"), "B", REQ, db_path=dbp)
    assert s["status"] == "passed"
    actions = [t["action"] for t in s["trace"]]
    assert actions == ["get_class", "submit_draft", "check_vocab", "submit_draft", "check_vocab",
                       "check_text", "finish"]
    assert s["llm_calls"] == 6 <= 8


def test_agent_stops_at_step_limit(dbp):
    s = agent.run_agent(MockLLM("stubborn"), "B", REQ, db_path=dbp)
    assert s["status"].startswith("step_limit") and s["llm_calls"] == 8
    assert s["vocab_result"] is None or not s["vocab_result"]["ok"]


def test_agent_survives_invalid_json(dbp):
    s = agent.run_agent(MockLLM("badjson"), "B", REQ, db_path=dbp)
    assert s["status"] == "llm_error" and s["llm_calls"] == 2 and s["draft"] is None


def test_agent_survives_dead_llm_server(dbp):
    s = agent.run_agent(MockLLM("offline"), "B", REQ, db_path=dbp)
    assert s["status"] == "llm_error"


def test_agent_unknown_class(dbp):
    s = agent.run_agent(MockLLM(), "Z", REQ, db_path=dbp)
    assert s["status"].startswith("error") and s["llm_calls"] == 0


def test_parse_action_handles_code_fence():
    act = agent.parse_action('```json\n{"thought": "t", "action": "check_vocab"}\n```')
    assert act["action"] == "check_vocab"
    with pytest.raises(ValueError):
        agent.parse_action('{"action": "delete_everything"}')


# ---------- guardrails and persistence ----------
def test_no_save_without_approval(dbp, tmp_path):
    s = agent.run_agent(MockLLM(), "B", REQ, db_path=dbp)
    r = agent.approve_and_save(s, False, db_path=dbp, out_dir=tmp_path)
    assert not r["ok"] and not list(tmp_path.glob("*.docx"))
    conn = sqlite3.connect(dbp)
    assert conn.execute("SELECT COUNT(*) FROM lessons WHERE class_label='B'").fetchone()[0] == 1


def test_save_after_approval_updates_record(dbp, tmp_path):
    s = agent.run_agent(MockLLM(), "B", REQ, db_path=dbp)
    r = agent.approve_and_save(s, True, db_path=dbp, out_dir=tmp_path)
    assert r["ok"] and len(list(tmp_path.glob("*.docx"))) == 1
    assert "餐廳" in r["new_words"]
    info = tools.get_class("B", dbp)
    assert "餐廳" in info["taught_words"] and len(info["previous_lessons"]) == 2


def test_second_lesson_detects_repetition(dbp, tmp_path):
    s = agent.run_agent(MockLLM(), "B", REQ, db_path=dbp)
    agent.approve_and_save(s, True, db_path=dbp, out_dir=tmp_path)
    again = tools.check_vocab(s["draft"], "B", db_path=dbp)  # same text again after it was saved
    assert again["repetition_flag"]


def test_recheck_edited_draft(dbp):
    s = agent.run_agent(MockLLM(), "B", REQ, db_path=dbp)
    edited = copy.deepcopy(s["draft"])
    edited["reading"][1]["zh"] = "我和朋友去一家餐廳吃飯，然後預訂位子。"  # tutor adds a B1 word
    r = agent.recheck(s, edited, db_path=dbp)
    assert not r["ok"] and r["vocab"]["out_of_level"][0]["word"] == "預訂"


def test_unknown_tool_name():
    assert not tools.call_tool("rm_rf")["ok"]
