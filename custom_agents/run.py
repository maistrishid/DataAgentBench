"""Run a custom agent over DAB tasks.

  python -m custom_agents.run --agent baseline --llm gpt-6-luna --tasks subset_30.json --runs 1
  python -m custom_agents.run --agent baseline --llm X --tasks all --runs 5 --workers 4

Output: custom_agents/runs/<agent>_<llm>_<ts>/
  answers.jsonl            one line per (dataset, query, run): answer, validation, timing
  traces/<ds>/q<id>/run<k> full agent trace (required for submission)
  run_config.json
Tasks of one dataset share DB names, so they run sequentially; datasets run in parallel.
Validation here is for your own scoring only; the agent never sees it.
"""
import importlib
import json
import sys
import time
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from custom_agents.base import Task  # noqa: E402
from common_scaffold.validate.validate import validate  # noqa: E402


def load_tasks(spec):
    if spec == "all":  # canonical 54-query set
        recs = json.load(open(ROOT / "leaderboard_submissions/claude-opus-4-6_results.json"))
        return sorted({(r["dataset"], str(r["query"])) for r in recs})
    return [(t["dataset"], str(t["query"])) for t in json.load(open(ROOT / spec))]


def load_agent(name, config):
    mod = importlib.import_module(f"custom_agents.agents.{name}.agent")
    return mod.Agent_(**config)


def run_one(agent, ds, q, run, args, out_dir, lock_out):
    trace_dir = out_dir / "traces" / ds / f"q{q}" / f"run{run}"
    trace_dir.mkdir(parents=True, exist_ok=True)
    task = Task(dataset=ds, query=q, run=run, llm=args.llm, use_hints=args.use_hints,
                max_iterations=args.iterations, trace_dir=trace_dir)
    t0 = time.time()
    rec = {"dataset": ds, "query": q, "run": run}
    try:
        res = agent.solve(task)
        rec.update(answer=res.answer, llm_calls=res.llm_calls, terminate_reason=res.terminate_reason)
    except Exception as e:
        rec.update(answer="", terminate_reason=f"agent_crash ({type(e).__name__}): {e}")
    rec["duration"] = round(time.time() - t0, 1)
    try:
        v = validate(task.query_dir, rec["answer"], rec.get("terminate_reason"))
        rec.update(is_valid=bool(v["is_valid"]), reason=v["reason"])
    except Exception as e:
        rec.update(is_valid=False, reason=f"validator_error: {e}")
    with open(lock_out, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[{'PASS' if rec['is_valid'] else 'FAIL'}] {ds}/{q} run{run} "
          f"({rec['duration']}s, calls={rec.get('llm_calls')})", flush=True)


def main():
    p = ArgumentParser()
    p.add_argument("--agent", required=True)
    p.add_argument("--llm", required=True)
    p.add_argument("--tasks", default="subset_30.json", help="'all' or a JSON file of {dataset,query}")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--use_hints", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--config", nargs="*", default=[], help="key=value passed to the agent")
    p.add_argument("--out", help="resume/append into an existing run dir")
    args = p.parse_args()

    config = dict(kv.split("=", 1) for kv in args.config)
    agent = load_agent(args.agent, config)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else ROOT / "custom_agents/runs" / f"{args.agent}_{args.llm}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_config.json").write_text(json.dumps(
        {**vars(args), "agent_config": config, "started": ts}, indent=2))
    answers = out_dir / "answers.jsonl"
    done = set()
    if answers.exists():
        done = {(r["dataset"], r["query"], r["run"]) for r in map(json.loads, open(answers))}

    groups = defaultdict(list)
    for ds, q in load_tasks(args.tasks):
        for run in range(args.runs):
            if (ds, q, run) not in done:
                groups[ds].append((q, run))

    def work(ds):
        for q, run in groups[ds]:
            run_one(agent, ds, q, run, args, out_dir, answers)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, groups))

    recs = [json.loads(l) for l in open(answers)]
    print(f"\n{sum(r['is_valid'] for r in recs)}/{len(recs)} passed  -> {out_dir}")


if __name__ == "__main__":
    main()
