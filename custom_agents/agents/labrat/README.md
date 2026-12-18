# LabRat agent (esagduyu/labrat) in DAB

Not vendored: clone + local patch (LabRat has no license file).

```bash
cd custom_agents/vendor && git clone https://github.com/esagduyu/labrat.git labrat
cd labrat && git checkout $(cat ../../agents/labrat/LABRAT_SHA) && git apply ../../agents/labrat/labrat.patch
python3.12 -m venv .venv && .venv/bin/pip install -e . && .venv/bin/pip install -r ../../agents/labrat/pins.txt  # duckdb 2.x breaks .pl()
```

`labrat.patch`: (1) new provider `azure` (Responses API on Azure OpenAI, AZURE_API_* env,
`--agent-model` = deployment name), (2) Postgres ATTACH uses PG_HOST/PG_PORT/PG_USER (+PGPASSWORD env).

Run: `python -m custom_agents.run --agent labrat --llm <deployment> --tasks subset_30.json --runs 1 --config reasoning=high timeout=1200`

Caveats: LabRat needs the PG/Mongo DBs loaded persistently; DataAgent drops them per task, so do not
run both concurrently. `--informed-*` packs (benchmark-tuned) are never enabled; hints follow `--use_hints`.

Rate limits: the `azure` provider shares one cross-process token/request budget per deployment
(file lock in $TMPDIR, `LABRAT_AZURE_TPM` default 100000, `LABRAT_AZURE_RPM` default 100; gpt-6-luna
deployment limit is 125k TPM / 125 RPM). On 429 it waits `retry-after` and repeats the same request
(logs `[azure-429] ...` with headers/body to labrat_stdout.log) instead of failing the trial.
