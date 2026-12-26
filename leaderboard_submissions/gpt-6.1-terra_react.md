# [Leaderboard] gpt-6.1-terra react (Microcosm): 60.5% pass@1

- **Agent name:** gpt-6.1-terra react
- **Team:** Microcosm
- **Backbone LLM:** gpt-6.1-terra
- **Dataset hints:** No (`use_hints=false`; only the task's own `db_description` file is given, as in the stock scaffold)
- **Tuned prompt:** No. The prompt, tools and agent loop are those of the stock `common_scaffold/DataAgent.py`; nothing is tuned per dataset or per query
- **Coverage:** 54 queries x 5 runs = 270 trials, all completed
- **Pass@1:** 60.5% (mean over the 12 datasets of each dataset's average per-query pass rate). Per trial: 167 of 270 valid = 61.9%. Local estimate with the official validators.
- **Max iterations:** 100

## Architecture

The stock `DataAgent` of this repository, unmodified: a single ReAct-style tool-calling loop with the tools
`list_db`, `query_db`, `execute_python` and `return_answer`. There is no extra tool, no data profile, no
reviewer stage and no restarts. The loop ends when the model calls `return_answer` or replies without a tool
call (the reply is then taken as the answer; this ended 263 of the 270 trials).

Only runtime settings differ from a plain run:

- every database query (SQLite, DuckDB, PostgreSQL, MongoDB) is cancelled after 180 s: the agent gets an
  error and continues instead of waiting indefinitely;
- `execute_python` has a 600 s limit;
- model calls are rate-limited on the client side to the deployment quota.

## Results

| Dataset | Queries | Pass@1 | Valid trials |
|---|---:|---:|---:|
| DEPS_DEV_V1 | 2 | 50.0% | 5/10 |
| GITHUB_REPOS | 4 | 65.0% | 13/20 |
| PANCANCER_ATLAS | 3 | 26.7% | 4/15 |
| PATENTS | 3 | 46.7% | 7/15 |
| agnews | 4 | 25.0% | 5/20 |
| bookreview | 3 | 100.0% | 15/15 |
| crmarenapro | 13 | 64.6% | 42/65 |
| googlelocal | 4 | 100.0% | 20/20 |
| music_brainz_20k | 3 | 60.0% | 9/15 |
| stockindex | 3 | 53.3% | 8/15 |
| stockmarket | 5 | 80.0% | 20/25 |
| yelp | 7 | 54.3% | 19/35 |
| **Mean over datasets (Pass@1)** | 54 | **60.5%** | |
| Mean over all trials | 54 | 61.9% | 167/270 |

## Notes

- No ground truth, `validate.py`, `queries.json`, other agents' results or network resources are read by the
  agent. The only trace matches for `git clone` are README texts stored in the `GITHUB_REPOS` database.
- Traces for each trial (`llm_calls.jsonl`, `tool_calls.jsonl`, `final_agent.json`,
  `execute_python_artifacts.jsonl`) are in `traces/<dataset>/q<id>/run<k>/` inside
  `gpt-6.1-terra_react_traces.tar.xz`.
- Single worker, sequential runs; mean 7.3 LLM calls and 39 s per trial.
