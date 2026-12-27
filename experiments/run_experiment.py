"""Assignment 3 experiment: baseline agent (Assignment 2) vs improved agent (loop control).

  python experiments/run_experiment.py                     # simulated LLM, 12 cases x 30 seeds, both arms
  python experiments/run_experiment.py --sensitivity       # also sweep q and skip
  python experiments/run_experiment.py --llm openai        # REAL model (needs LLM_API_KEY), 1 run per case

Outputs go to experiments/results/. Metrics are computed by an independent re-check of the final draft
that uses a different word segmentation method (forward maximum matching) than the agent's tool.
"""
import argparse
import csv
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from classprep import agent, agent_v2, db, tools  # noqa: E402
from classprep.simllm import SimLLM  # noqa: E402

import functools  # noqa: E402

ARMS = {"baseline": agent.run_agent, "improved": agent_v2.run_agent_v2}
ABLATION = {"improved (all parts)": agent_v2.run_agent_v2,
            "- best-draft tracking": functools.partial(agent_v2.run_agent_v2, track_best=False),
            "- stagnation stop": functools.partial(agent_v2.run_agent_v2, patience=99),
            "baseline (Assignment 2)": agent.run_agent}


class CountingLLM:
    """Wraps an LLM and counts the characters sent to it (a rough, harness-independent token proxy)."""

    def __init__(self, inner):
        self.inner, self.chars = inner, 0

    def chat(self, messages):
        self.chars += sum(len(m["content"]) for m in messages)
        return self.inner.chat(messages)


def verify(state, class_label, db_path):
    """Independent check of the FINAL draft (second segmentation method)."""
    d = state["draft"]
    if d is None:
        return None
    v = tools.check_vocab(d, class_label, method="maxmatch", db_path=db_path)
    t = tools.check_text(d)
    return len(v["out_of_level"]) + len(t["simplified"]) + len(t["pinyin_mismatches"])


def run_one(arm, case, seed, make_llm, db_path, arms=None, trace_dir=None):
    llm = CountingLLM(make_llm(case, seed))
    t0 = time.perf_counter()
    state = (arms or ARMS)[arm](llm, case["class"], case["request"], db_path=db_path)
    elapsed = time.perf_counter() - t0
    resid = verify(state, case["class"], db_path)
    if trace_dir:
        (trace_dir / f"trace_{arm}_{case['id']}.txt").write_text(agent.render_trace(state) + "\n", encoding="utf-8")
    return {"arm": arm, "case": case["id"], "class": case["class"], "seed": seed, "status": state["status"],
            "delivered": int(state["draft"] is not None), "residual": "" if resid is None else resid,
            "success": int(resid == 0), "llm_calls": state["llm_calls"], "tool_calls": state["tool_calls"],
            "tool_valid": state["tool_valid"], "prompt_chars": llm.chars,
            "invalid_replies": sum(t["action"] == "invalid_reply" for t in state["trace"]),
            "harness_ms": round(elapsed * 1000, 1)}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(rows):
    out = {}
    for arm in ARMS:
        r = [x for x in rows if x["arm"] == arm]
        resid = [x["residual"] for x in r if x["residual"] != ""]
        out[arm] = {
            "n": len(r), "success": mean(x["success"] for x in r), "delivered": mean(x["delivered"] for x in r),
            "residual": mean(resid), "llm_calls": mean(x["llm_calls"] for x in r),
            "prompt_chars": mean(x["prompt_chars"] for x in r), "tool_calls": mean(x["tool_calls"] for x in r),
            "tool_valid": sum(x["tool_valid"] for x in r) / max(1, sum(x["tool_calls"] for x in r)),
            "invalid": sum(x["invalid_replies"] for x in r) / max(1, sum(x["llm_calls"] for x in r)),
            "harness_ms": mean(x["harness_ms"] for x in r)}
    return out


def paired(rows):
    """Win/tie/loss and a paired bootstrap 95% CI for the success-rate difference."""
    key = lambda x: (x["case"], x["seed"])  # noqa: E731
    b = {key(x): x for x in rows if x["arm"] == "baseline"}
    i = {key(x): x for x in rows if x["arm"] == "improved"}
    diffs = [i[k]["success"] - b[k]["success"] for k in b if k in i]
    wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    rng = random.Random(0)
    boots = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(2000))
    return {"pairs": len(diffs), "improved_only": wins, "baseline_only": losses,
            "both_same": len(diffs) - wins - losses, "diff": mean(diffs),
            "ci": (boots[50], boots[1949])}


def table(summ):
    b, i = summ["baseline"], summ["improved"]
    rows = [("Success rate (final draft has 0 violations)", "success", "{:.1%}"),
            ("Draft delivered", "delivered", "{:.1%}"),
            ("Residual violations per run (accuracy, lower is better)", "residual", "{:.2f}"),
            ("LLM calls per run", "llm_calls", "{:.2f}"),
            ("Prompt characters sent per run (token proxy)", "prompt_chars", "{:,.0f}"),
            ("Tool calls per run", "tool_calls", "{:.2f}"),
            ("Tool success rate (usable result / calls)", "tool_valid", "{:.1%}"),
            ("Invalid LLM replies / LLM calls", "invalid", "{:.1%}"),
            ("Harness time per run (ms, excludes real LLM latency)", "harness_ms", "{:.1f}")]
    lines = ["| Metric | Before (Assignment 2) | After (loop control) |", "|---|---|---|"]
    for label, k, f in rows:
        lines.append(f"| {label} | {f.format(b[k])} | {f.format(i[k])} |")
    return "\n".join(lines)


def merge(src, outdir):
    """Combine the per-case CSV files of a real-model run (used by the CI workflow)."""
    rows = []
    for f in sorted(src.rglob("runs_*.csv")):
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                for k in ("seed", "delivered", "success", "llm_calls", "tool_calls", "tool_valid",
                          "prompt_chars", "invalid_replies"):
                    r[k] = int(r[k])
                r["harness_ms"] = float(r["harness_ms"])
                r["residual"] = "" if r["residual"] == "" else int(r["residual"])
                rows.append(r)
    if not rows:
        raise SystemExit(f"no runs_*.csv under {src}")
    outdir.mkdir(parents=True, exist_ok=True)
    pr = paired(rows)
    lines = ["# Real open-source model results", "", f"Model: {os.environ.get('LLM_MODEL', 'unknown')}. "
             f"{pr['pairs']} cases, 1 run per case and arm.", "",
             table(summarize(rows)).replace("excludes real LLM latency", "includes LLM time"), "",
             f"Improved succeeds where baseline fails: {pr['improved_only']}; the reverse: {pr['baseline_only']}; "
             f"same outcome: {pr['both_same']}.", "",
             "| Test ID | Arm | Expected | Actual violations | LLM calls | Status | Result |", "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: (x["case"], x["arm"])):
        actual = "no draft" if r["residual"] == "" else r["residual"]
        lines.append(f"| {r['case']} | {r['arm']} | 0 violations | {actual} | {r['llm_calls']} | {r['status']} | "
                     f"{'Pass' if r['success'] else 'Fail'} |")
    (outdir / "summary_real.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["sim", "openai"], default="sim")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--q", type=float, default=0.7)
    ap.add_argument("--skip", type=float, default=0.0)
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--case", help="run only this case id, e.g. B-01")
    ap.add_argument("--out", help="output folder (default experiments/results)")
    ap.add_argument("--merge", help="combine runs_*.csv files found under this folder into one summary")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    pools = json.loads((HERE / "pools.json").read_text(encoding="utf-8"))
    if args.merge:
        return merge(Path(args.merge), Path(args.out or HERE / "results"))
    if args.case:
        cases = [c for c in cases if c["id"] == args.case]
        if not cases:
            raise SystemExit(f"unknown case {args.case}")
    db_path = Path(tempfile.mkdtemp()) / "exp.db"
    db.init_db(db_path)
    outdir = Path(args.out or HERE / "results")
    outdir.mkdir(parents=True, exist_ok=True)

    def run_all(q, skip, seeds, tag):
        if args.llm == "openai":
            from classprep.llm import OpenAILLM
            real = OpenAILLM()
            make = lambda case, seed: real  # noqa: E731
            seeds = 1
        else:
            make = lambda case, seed: SimLLM(pools, case["class"], seed, case["id"], q=q, skip=skip)  # noqa: E731
        traces = outdir if args.llm == "openai" else None
        rows = [run_one(arm, c, s, make, db_path, trace_dir=traces)
                for c in cases for s in range(seeds) for arm in ARMS]
        with open(outdir / f"runs_{tag}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return rows

    tag = args.llm if args.llm == "openai" else f"sim_q{args.q}_skip{args.skip}"
    rows = run_all(args.q, args.skip, args.seeds, tag)
    summ, pr = summarize(rows), paired(rows)
    report = [f"# Experiment results ({tag})", "", f"{len(cases)} cases x {len(rows) // len(cases) // 2} "
              f"run(s) per case x 2 arms = {len(rows)} runs", "", table(summ), "",
              f"Paired comparison ({pr['pairs']} pairs): improved succeeds where baseline fails in "
              f"{pr['improved_only']}, baseline succeeds where improved fails in {pr['baseline_only']}, "
              f"same outcome in {pr['both_same']}. Success-rate difference {pr['diff']:+.1%} "
              f"(95% bootstrap CI {pr['ci'][0]:+.1%} to {pr['ci'][1]:+.1%}).", "",
              "## Per class", "", "| Class (level) | Baseline success | Improved success | Baseline LLM calls | Improved LLM calls |",
              "|---|---|---|---|---|"]
    for c, lvl in (("A", "A1"), ("B", "A2"), ("C", "B1")):
        s = summarize([r for r in rows if r["class"] == c])
        report.append(f"| {c} ({lvl}) | {s['baseline']['success']:.1%} | {s['improved']['success']:.1%} | "
                      f"{s['baseline']['llm_calls']:.2f} | {s['improved']['llm_calls']:.2f} |")
    report += ["", "## Final status counts", "", "| Arm | " + " | ".join(sorted({r['status'] for r in rows})) + " |",
               "|---|" + "---|" * len({r['status'] for r in rows})]
    for arm in ARMS:
        report.append(f"| {arm} | " + " | ".join(
            str(sum(1 for r in rows if r["arm"] == arm and r["status"] == st))
            for st in sorted({r['status'] for r in rows})) + " |")

    if args.sensitivity and args.llm == "sim":
        report += ["", "## Sensitivity to the simulated LLM", "",
                   "| q (fix prob.) | skip (forgets a check, baseline only) | Baseline success | Improved success | "
                   "Baseline LLM calls | Improved LLM calls |", "|---|---|---|---|---|---|"]
        for q in (0.5, 0.7, 0.9):
            for skip in (0.0, 0.1):
                s = summarize(run_all(q, skip, args.seeds, f"sim_q{q}_skip{skip}"))
                report.append(f"| {q} | {skip} | {s['baseline']['success']:.1%} | {s['improved']['success']:.1%} | "
                              f"{s['baseline']['llm_calls']:.2f} | {s['improved']['llm_calls']:.2f} |")
    if args.ablation and args.llm == "sim":
        make = lambda case, seed: SimLLM(pools, case["class"], seed, case["id"], q=args.q, skip=args.skip)  # noqa: E731
        report += ["", "## Ablation (which part of the enhancement matters)", "",
                   "| Variant | Success rate | Residual violations | LLM calls |", "|---|---|---|---|"]
        for name in ABLATION:
            rr = [run_one(name, c, s, make, db_path, ABLATION) for c in cases for s in range(args.seeds)]
            report.append(f"| {name} | {mean(x['success'] for x in rr):.1%} | "
                          f"{mean(x['residual'] for x in rr if x['residual'] != ''):.2f} | "
                          f"{mean(x['llm_calls'] for x in rr):.2f} |")
    (outdir / f"summary_{tag}.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
