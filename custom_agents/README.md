# custom_agents

Sandbox for custom DAB harnesses: develop, test on a subset, and produce a leaderboard submission.

```
custom_agents/
  base.py              Task / AgentResult / Agent interface
  agents/<name>/agent.py   one dir per agent; expose class `Agent_` (subclass of Agent)
  agents/baseline/     stock DataAgent scaffold (reference implementation)
  run.py               batch runner + local validation
  build_submission.py  coverage/leakage check, submission JSON + SUBMISSION.md
  runs/                run outputs (answers.jsonl, traces/)   [gitignored]
  submissions/         built submissions                      [gitignored]
```

## Workflow
1. New agent: copy `agents/baseline`, edit `solve(task)`. Use only `Task` fields (question,
   db_description, db_config) -- never `ground_truth.csv` / `validate.py` (SUBMISSION_RUBRIC.md).
   Write the full trace into `task.trace_dir`.
2. Smoke / quick estimate (30 stratified tasks, 1 run):
   `python -m custom_agents.run --agent <name> --llm <deployment> --tasks subset_30.json --runs 1`
3. Full evaluation for the leaderboard (54 queries x 5 runs = 270 trials):
   `python -m custom_agents.run --agent <name> --llm <deployment> --tasks all --runs 5 --workers 4`
   (re-run with `--out <run_dir>` to resume; finished trials are skipped)
4. `python -m custom_agents.build_submission <run_dir> --name MyAgent --model "..." --hints no`
5. PR: copy `submissions/MyAgent/MyAgent.json` to `submissions/`, traces + description with it.
   Hints: `--use_hints` => "Hints = Yes" on the board. Tuned per-query prompts/tools are marked
   "Tuned prompt" by the maintainers, so keep the prompt generic if you want an unmarked entry.
