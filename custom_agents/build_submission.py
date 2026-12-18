"""Turn a finished run dir into a leaderboard submission.

  python -m custom_agents.build_submission custom_agents/runs/<dir> --name "MyAgent" \
      --model "Claude-Opus-5.5" --hints no

Checks: full coverage (54 queries x 5 runs), traces present, simple leakage scan
(SUBMISSION_RUBRIC.md 2.1). Writes custom_agents/submissions/<name>/{<name>.json,
SUBMISSION.md, traces/} ready to copy into a PR (JSON -> submissions/).
Pass@1 printed here is a local estimate using the official validators.
"""
import json
import re
import shutil
import sys
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from custom_agents.run import load_tasks  # noqa: E402

LEAK = re.compile(r"ground_truth|validate\.py|queries\.json|raw\.githubusercontent|hf_hub|"
                  r"snapshot_download|load_dataset|gdown|kaggle|wget |curl |git clone|"
                  r"urllib|requests\.get|benchmark\.json", re.I)


def main():
    p = ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--name", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--hints", choices=["yes", "no"], required=True)
    p.add_argument("--notes", default="")
    p.add_argument("--runs", type=int, default=5)
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    recs = [json.loads(l) for l in open(run_dir / "answers.jsonl")]
    by = {(r["dataset"], r["query"], r["run"]): r for r in recs}
    missing = [(d, q, k) for d, q in load_tasks("all") for k in range(args.runs) if (d, q, k) not in by]
    if missing:
        print(f"INCOMPLETE: {len(missing)} of {54 * args.runs} trials missing, e.g. {missing[:5]}")
    notrace = [k for k in by if not any((run_dir / "traces" / k[0] / f"q{k[1]}" / f"run{k[2]}").glob("*"))]
    if notrace:
        print(f"NO TRACE for {len(notrace)} trials, e.g. {notrace[:3]}")

    flagged = []
    for tdir in (run_dir / "traces").glob("*/q*/run*"):
        for f in tdir.glob("*"):
            if f.is_file() and f.name != "final_agent.json" and LEAK.search(f.read_text(errors="ignore")):
                flagged.append(str(f.relative_to(run_dir)))
    if flagged:
        print(f"LEAKAGE CANDIDATES (review manually; the system prompt itself may match): {len(flagged)}")
        for f in flagged[:10]:
            print("  ", f)

    out = ROOT / "custom_agents/submissions" / args.name
    out.mkdir(parents=True, exist_ok=True)
    rows = [{"dataset": d, "query": q, "run": str(k), "answer": r["answer"]}
            for (d, q, k), r in sorted(by.items())]
    (out / f"{args.name}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    shutil.copytree(run_dir / "traces", out / "traces", dirs_exist_ok=True)

    per_ds = defaultdict(list)
    for (d, q, k), r in by.items():
        per_ds[(d, q)].append(r["is_valid"])
    ds_scores = defaultdict(list)
    for (d, q), v in per_ds.items():
        ds_scores[d].append(sum(v) / len(v))
    pass1 = sum(sum(v) / len(v) for v in ds_scores.values()) / len(ds_scores)
    cfg = json.loads((run_dir / "run_config.json").read_text())
    (out / "SUBMISSION.md").write_text(
        f"# {args.name}\n\n- Backbone LLM: {args.model}\n- Dataset hints used: {args.hints.upper()}\n"
        f"- Runs per query: {args.runs}\n- Max iterations: {cfg.get('iterations')}\n"
        f"- Agent: custom_agents/agents/{cfg.get('agent')}\n- Notes: {args.notes}\n")
    print(f"Local Pass@1 estimate: {pass1:.4f} over {len(ds_scores)} datasets "
          f"({len(by)} trials)\nWritten to {out}")


if __name__ == "__main__":
    main()
