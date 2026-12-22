# LabRat agent (esagduyu/labrat) in DAB

Not vendored: clone + local patch (LabRat has no license file).

```bash
custom_agents/agents/labrat/setup.sh   # clone @ LABRAT_SHA + labrat.patch + .venv (python3.12) + pins
```

`labrat.patch`: (1) new provider `azure` (Responses API on Azure OpenAI, AZURE_API_* env,
`--agent-model` = deployment name), (2) Postgres ATTACH uses PG_HOST/PG_PORT/PG_USER (+PGPASSWORD env).

Run (any machine with this checkout, `.env`/`.env.luna*` with keys, Postgres+Mongo reachable via PG_*/MONGO_URI):
`python run_subset.py --agent labrat --agent-config reasoning=high timeout=2700 verify=1 --model gpt-6-luna=.env.luna6 --workers 1`
`verify=1` adds `--agent-verify` (LLM sufficiency judge); Cartographer, levers, ledger and all tools are on by default.

Caveats: LabRat needs the PG/Mongo DBs loaded persistently; DataAgent drops them per task, so do not
run both concurrently. `--informed-*` packs (benchmark-tuned) are never enabled; hints follow `--use_hints`.

Rate limits: the `azure` provider uses the shared `custom_agents/ratelimit.py` (one budget per deployment
across Datus/LabRat/any agent; `AZURE_LIMIT_TPM` default 100000, `AZURE_LIMIT_RPM` default 100, `LABRAT_AZURE_*` fallbacks; gpt-6-luna
deployment limit is 125k TPM / 125 RPM). On 429 it waits `retry-after` and repeats the same request
(logs `[azure-429] ...` with headers/body to labrat_stdout.log) instead of failing the trial.
