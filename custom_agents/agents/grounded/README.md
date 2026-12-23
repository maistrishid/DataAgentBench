# grounded

Stock `DataAgent` + grounding tools derived from [LabRat](https://github.com/esagduyu/labrat)
(AGPL-3.0, see `/NOTICE` and `/LICENSE`). `common_scaffold/` is untouched.

| `--config` | Effect (default `1`) |
|---|---|
| `sql_hints` | Failed SQL in `query_db` gets a "Schema check": unknown tables/columns with the closest real names; PostgreSQL mixed-case identifiers that need double quotes. |
| `verify_join` | New tool: match rate of two key columns (same or different databases, SQL or Mongo), fan-out on each side, and the normalisation (digits only, lower+trim, prefix stripped, numeric id) under which keys match. |
| `profile` | A deterministic profile of the SQL databases is appended to the first user message: row counts, low-cardinality values, ranges, JSON-like text columns, code-vs-name columns, checked candidate join keys. Computed fresh in every run (nothing is cached between runs). |

```
python -m custom_agents.run --agent grounded --llm gpt-6-luna --tasks subset_30.json --runs 1
python -m custom_agents.run --agent grounded --llm gpt-6-luna --tasks subset_30.json --runs 1 --config profile=0   # ablation
```

Everything is derived from the task's own databases at run time; no dataset- or query-specific knowledge.
MongoDB is skipped by the profile (its keys can still be checked with `verify_join`).
