# grounded_validate

`react_validate` (main loop, adversarial validator, restart on a compromised verdict) combined with the
LabRat-derived grounding tools of `grounded` (AGPL-3.0, see `/NOTICE`). The other agents are not modified.

| `--config` | Default | Effect |
|---|---|---|
| `validator_steps`, `max_restarts`, `use_validator`, `lenient_exec`, `validator_llm`, `validator_env` | as in `react_validate` | unchanged |
| `sql_hints` | 1 | schema hints on failed SQL (main loop and validator) |
| `verify_join` | 1 | `verify_join` tool for the main loop and the validator |
| `profile` | 1 | data profile appended to the task text (seen by the main loop and the validator) |

```
python -m custom_agents.run --agent grounded_validate --llm gpt-6-luna --tasks subset_30.json --runs 1
```
