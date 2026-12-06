"""Tests for the Assignment 3 enhancement (agent_v2) and the experiment pieces."""
import json

import pytest

from classprep import agent, agent_v2, db
from classprep.llm import MockLLM, _draft
from classprep.simllm import SimLLM

REQ = "Next lesson: ordering food in a restaurant."


class Scripted:
    """Returns a fixed list of replies (strings or dicts)."""

    def __init__(self, replies):
        self.replies, self.i = list(replies), 0

    def chat(self, messages):
        r = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        return r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)


def submit(flawed):
    return {"thought": "t", "action": "submit_draft", "draft": _draft(flawed)}


FINISH = {"thought": "t", "action": "finish"}


@pytest.fixture
def dbp(tmp_path):
    p = tmp_path / "t.db"
    db.init_db(p)
    return p


def test_v2_checks_run_automatically_and_stop_on_pass(dbp):
    s = agent_v2.run_agent_v2(MockLLM("normal"), "B", REQ, db_path=dbp)
    assert s["status"] == "passed" and s["llm_calls"] == 2          # baseline needs 6
    assert [t["action"] for t in s["trace"]] == ["get_class", "submit_draft+auto_checks", "submit_draft+auto_checks"]
    assert s["tool_calls"] == 5 and s["tool_valid"] == 5


def test_v2_uses_fewer_llm_calls_than_baseline(dbp):
    a = agent.run_agent(MockLLM("normal"), "B", REQ, db_path=dbp)
    b = agent_v2.run_agent_v2(MockLLM("normal"), "B", REQ, db_path=dbp)
    assert b["llm_calls"] < a["llm_calls"] and a["status"] == b["status"] == "passed"


def test_v2_observation_merges_all_problems(dbp):
    d = _draft(True)
    d["reading"][0] = {"zh": "今天是星期六，我们去学校。", "pinyin": "x"}
    seen = []

    class Spy(Scripted):
        def chat(self, messages):
            seen.append(messages[-1]["content"])
            return super().chat(messages)

    agent_v2.run_agent_v2(Spy([{"thought": "t", "action": "submit_draft", "draft": d}, FINISH, FINISH]),
                          "B", REQ, db_path=dbp)
    obs = json.loads(seen[1].split("Observation: ", 1)[1])
    assert obs["out_of_level"] and obs["simplified"] and not obs["passed"]   # both kinds in ONE observation


def test_v2_returns_best_draft_not_last(dbp):
    worse = _draft(True)
    worse["reading"][1]["zh"] = "我想預訂一位，服務員推薦招牌菜。"
    good_but_flawed = submit(True)           # 2 violations
    llm = Scripted([good_but_flawed, {"thought": "t", "action": "submit_draft", "draft": worse}, FINISH, FINISH])
    s = agent_v2.run_agent_v2(llm, "B", REQ, db_path=dbp)
    assert s["scores"][0] < s["scores"][1]                        # second draft is worse
    assert s["draft"]["reading"][1]["zh"] != worse["reading"][1]["zh"]   # best (first) draft is returned
    assert s["status"] in ("checks_failed", "finished")


def test_v2_ablation_without_best_tracking_returns_last(dbp):
    worse = _draft(True)
    worse["reading"][1]["zh"] = "我想預訂一位，服務員推薦招牌菜。"
    llm = Scripted([submit(True), {"thought": "t", "action": "submit_draft", "draft": worse}, FINISH, FINISH])
    s = agent_v2.run_agent_v2(llm, "B", REQ, db_path=dbp, track_best=False)
    assert s["draft"]["reading"][1]["zh"] == worse["reading"][1]["zh"]


def test_v2_stagnation_stops_early(dbp):
    s = agent_v2.run_agent_v2(MockLLM("stubborn"), "B", REQ, db_path=dbp)   # keeps resubmitting the same flaw
    assert s["status"] == "stagnated" and s["llm_calls"] == 4 < 8


def test_v2_finish_rejected_once_then_accepted(dbp):
    s = agent_v2.run_agent_v2(Scripted([submit(True), FINISH, FINISH]), "B", REQ, db_path=dbp)
    actions = [(t["action"], t["observation"][:8]) for t in s["trace"] if t["action"] == "finish"]
    assert actions[0][1] == "rejected" and len(actions) == 2
    assert s["status"] == "checks_failed" and s["draft"] is not None


def test_v2_invalid_json_then_stop(dbp):
    s = agent_v2.run_agent_v2(MockLLM("badjson"), "B", REQ, db_path=dbp)
    assert s["status"] == "llm_error" and s["draft"] is None and s["invalid_replies"] == 2


def test_v2_step_limit(dbp):
    s = agent_v2.run_agent_v2(MockLLM("stubborn"), "B", REQ, max_steps=2, db_path=dbp, patience=99)
    assert s["status"] == "step_limit" and s["llm_calls"] == 2


def test_v2_no_save_without_approval(dbp, tmp_path):
    s = agent_v2.run_agent_v2(MockLLM("normal"), "B", REQ, db_path=dbp)
    assert not agent.approve_and_save(s, False, db_path=dbp, out_dir=tmp_path)["ok"]
    assert agent.approve_and_save(s, True, db_path=dbp, out_dir=tmp_path)["ok"]


def test_simllm_initial_draft_identical_across_arms():
    pools = json.load(open("experiments/pools.json", encoding="utf-8"))
    a = SimLLM(pools, "B", 5, "B-01")
    b = SimLLM(pools, "B", 5, "B-01")
    assert a._draft() == b._draft()
    assert a._draft() != SimLLM(pools, "B", 6, "B-01")._draft()
