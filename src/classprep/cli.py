"""Command line entry:  python -m classprep.cli --class B --request "..." [--mock normal] [--approve]"""
import argparse
import json
import sys

from . import agent, agent_v2, db
from .llm import MockLLM, OpenAILLM


def main(argv=None):
    ap = argparse.ArgumentParser(description="ClassPrep Agent")
    ap.add_argument("--class", dest="cls", required=True, help="class label, e.g. A, B or C")
    ap.add_argument("--request", required=True, help="lesson request text")
    ap.add_argument("--mock", nargs="?", const="normal", help="use the scripted offline LLM "
                    "(normal|stubborn|badjson|offline) instead of a real model")
    ap.add_argument("--agent", choices=["v1", "v2"], default="v2", help="v1 = Assignment 2 loop, v2 = Assignment 3 loop control")
    ap.add_argument("--approve", action="store_true", help="approve without prompting (demo/test)")
    ap.add_argument("--show-draft", action="store_true", help="print the full draft JSON")
    args = ap.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    db.init_db()
    llm = MockLLM(args.mock) if args.mock else OpenAILLM()
    run = agent_v2.run_agent_v2 if args.agent == "v2" else agent.run_agent
    state = run(llm, args.cls, args.request)
    print(agent.render_trace(state))
    if state["draft"] is None:
        return 1
    if args.show_draft:
        print(json.dumps(state["draft"], ensure_ascii=False, indent=2))
    else:
        print("Reading:", "".join(s["zh"] for s in state["draft"]["reading"]))
    ok = args.approve or input("Approve and export? [y/N] ").strip().lower() == "y"
    res = agent.approve_and_save(state, ok)
    print("Saved:" if res["ok"] else "Not saved:", res.get("path") or res.get("error"))
    return 0 if state["status"] == "passed" else 2


if __name__ == "__main__":
    sys.exit(main())
