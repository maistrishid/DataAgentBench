"""Batch runner for the stratified 30-task subset (subset_30.json).

Runs run_agent.py once per task, validates the answer with the task's own
validate.py, and reports weighted / baseline-corrected accuracy.

Tasks of the same dataset share DB names, so they run sequentially;
different datasets run in parallel (--workers).
"""
import json
import subprocess
import sys
import time
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common_scaffold.validate.validate import validate  # noqa: E402

# Mean Opus-4.6 pass rate over the 45-task baseline pool the subset was drawn from.
POOL_BASELINE = 0.64


def run_task(task, args, root_name):
    query_dir = ROOT / task["dir"] / f"query{task['query']}"
    cmd = [sys.executable, str(ROOT / "run_agent.py"),
           "--dataset", task["dir"].replace("query_", "", 1),
           "--query_id", str(task["query"]),
           "--llm", args.llm,
           "--iterations", str(args.iterations),
           "--root_name", root_name]  # no --use_hints: hints stay off
    t0 = time.time()
    status = "ok"
    try:
        subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        status = "timeout"
    rec = {**task, "status": status, "duration": round(time.time() - t0, 1)}
    final = query_dir / "logs" / "data_agent" / root_name / "final_agent.json"
    answer, reason = "", status
    if final.exists():
        f = json.loads(final.read_text())
        answer, reason = f.get("final_result") or "", f.get("terminate_reason")
        rec["llm_calls"] = f.get("llm_call_count")
    else:
        rec["status"] = "no_final_agent_json" if status == "ok" else status
    try:
        v = validate(query_dir, answer, reason)
        rec.update(is_valid=bool(v["is_valid"]), answer=answer, reason=v["reason"])
    except Exception as e:  # validator crash counts as a failure, but is flagged
        rec.update(is_valid=False, answer=answer, reason=f"validator_error: {e}")
    print(f"[{'PASS' if rec['is_valid'] else 'FAIL'}] {task['dataset']}/{task['query']} "
          f"({rec['duration']}s, calls={rec.get('llm_calls')}, {rec['status']})", flush=True)
    return rec


def run_group(tasks, args, root_name, out):
    for t in tasks:
        rec = run_task(t, args, root_name)
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def summarize(recs):
    n = len(recs)
    ok = [r["is_valid"] for r in recs]
    wsum = sum(r["weight"] for r in recs)
    weighted = sum(r["weight"] * r["is_valid"] for r in recs) / wsum
    base_subset = sum(r["weight"] * r["opus_pass"] / 5 for r in recs) / wsum
    print(f"\nTasks: {n}   passed: {sum(ok)}   raw accuracy: {sum(ok) / n:.1%}")
    print(f"Weighted accuracy: {weighted:.1%}")
    print(f"Baseline-corrected: {POOL_BASELINE + weighted - base_subset:.1%} "
          f"(Opus on subset {base_subset:.1%}, on pool {POOL_BASELINE:.1%})")
    for s in ("easy", "mid", "hard"):
        g = [r for r in recs if r["stratum"] == s]
        if g:
            print(f"  {s:5s} {sum(r['is_valid'] for r in g)}/{len(g)}")
    bad = [r for r in recs if r["status"] != "ok"]
    if bad:
        print("Infrastructure problems:", [(r["dataset"], r["query"], r["status"]) for r in bad])


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--llm", required=True)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--timeout", type=int, default=3600, help="per-task wall clock, seconds")
    p.add_argument("--subset", default=str(ROOT / "subset_30.json"))
    p.add_argument("--only", nargs="*", help="limit to tasks like bookreview:1 (smoke test)")
    args = p.parse_args()

    tasks = json.loads(Path(args.subset).read_text())
    if args.only:
        tasks = [t for t in tasks if f"{t['dataset']}:{t['query']}" in args.only]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root_name = f"subset30_{args.llm}_{stamp}"
    out_dir = ROOT / "subset_results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{root_name}.jsonl"
    print(f"run: {root_name}, tasks: {len(tasks)}, results -> {out}", flush=True)

    groups = defaultdict(list)
    for t in tasks:
        groups[t["dataset"]].append(t)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in [ex.submit(run_group, g, args, root_name, out) for g in groups.values()]:
            fut.result()

    summarize([json.loads(l) for l in out.read_text().splitlines()])
