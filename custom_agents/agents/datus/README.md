# Datus (Datus-ai/Datus-agent) in DAB

Stock `datus-agent` from PyPI, nothing cloned or modified on disk.

```bash
python3.12 -m venv custom_agents/vendor/datus-venv
custom_agents/vendor/datus-venv/bin/pip install datus-agent==0.4.7 datus-postgresql 'datus-mongodb[sql]==0.1.0'
set -a; . ./.env; set +a
venv/bin/python -m custom_agents.run --agent datus --llm gpt-6-luna --tasks subset_30.json --runs 1 \
    --workers 2 --config envfile=.env.luna6 timeout=1800
```

- `agent.py`: per task builds an isolated `agent.yml` (one datasource per `db_clients` entry, same names as
  in `db_description.txt`; Mongo gets a generated BSON `schema_file`), runs `datus --print`, keeps the JSON
  event stream as the trace (`datus_stdout.jsonl`), answer = last depth-0 `markdown` event.
- `launcher.py` + `patches.py`: runtime patches applied inside the Datus process: (1) our Azure host counts as
  an "official OpenAI" endpoint, so Datus uses the Responses API (chat/completions rejects reasoning + tools);
  (2) shared TPM/RPM limiter (`custom_agents/ratelimit.py`, `AZURE_LIMIT_TPM/RPM`, defaults 100000/100) with
  in-place 429 retry.
- Isolation: `agent.home`, workspace and sessions are inside the trial's trace dir; bash runs in a strict
  network-less bwrap sandbox, filesystem tools strict, SQL read-only (`permissions.profile: dangerous` is
  contained by those). No hints, no KB seeding.
- Datus sends a ~25k-token system prompt per request, so with a 125k TPM deployment expect ~3-4 requests/min.
