"""LabRat (esagduyu/labrat) driven through its own DAB runner, scripts/eval_dab.py.

Setup (once):  see custom_agents/agents/labrat/README.md  (clone + venv + labrat.patch).
Per task we (1) make sure the dataset's Postgres/Mongo databases are loaded
(LabRat reads them in place; DataAgent loads/drops them per task, so never run both
at the same time), (2) run eval_dab.py with --n-trials 1 into task.trace_dir,
(3) read the answer from its trials.jsonl / submission.json.

Config (--config key=value): reasoning=high  timeout=1200  cartograph=1  verify=0|1 (--agent-verify)  extra="--flag ..."
Prompt packs --informed-* (benchmark-tuned) are intentionally never enabled.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

from custom_agents.base import ROOT, Agent, AgentResult, Task
from custom_agents.dbs import ensure_dbs

sys.path.insert(0, str(ROOT))
from common_scaffold.tools.db_utils.db_config import PG_HOST, PG_PASSWORD, PG_PORT, PG_USER  # noqa: E402

LABRAT_DIR = ROOT / "custom_agents" / "vendor" / "labrat"


class LabratAgent(Agent):
    name = "labrat"

    def solve(self, task: Task) -> AgentResult:
        py = LABRAT_DIR / ".venv" / "bin" / "python"
        if not py.exists():
            raise RuntimeError("LabRat not installed: see custom_agents/agents/labrat/README.md")
        ensure_dbs(task)
        out = Path(task.trace_dir)
        timeout = int(self.config.get("timeout", 1200))
        cmd = [str(py), "scripts/eval_dab.py", "--dab-dir", str(ROOT),
               "--driver", "labrat-agent", "--agent-provider", self.config.get("provider", "azure"),
               "--agent-model", task.llm, "--agent-reasoning", self.config.get("reasoning", "high"),
               "--no-hints" if not task.use_hints else "--hints",
               # LabRat lowercases dataset ids (DEPS_DEV_V1 -> deps_dev_v1)
               "--tasks", f"{task.dataset.lower()}:{task.query}", "--n-trials", "1",
               "--agent-timeout", str(timeout), "--output-dir", str(out / "labrat_out")]
        if self.config.get("cartograph", "1") != "0":
            cmd.append("--agent-cartograph")
        if "max_turns" in self.config:
            cmd += ["--max-turns", str(self.config["max_turns"])]
        if self.config.get("verify", "0") not in ("0", "", "false"):
            cmd.append("--agent-verify")
        cmd += self.config.get("extra", "").split()
        env = {**os.environ, "PG_HOST": str(PG_HOST), "PG_PORT": str(PG_PORT), "PG_USER": str(PG_USER),
               "PGPASSWORD": str(PG_PASSWORD),
               # bound DuckDB memory, spill to the trial dir (override via env if needed)
               "LABRAT_DUCKDB_MEMORY_LIMIT": os.environ.get("LABRAT_DUCKDB_MEMORY_LIMIT", "6GB"),
               "LABRAT_DUCKDB_TEMP_DIR": str(out / "duckdb_tmp"),
               # lets the provider inside LabRat's venv import custom_agents.ratelimit
               "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))}
        proc = subprocess.run(cmd, cwd=LABRAT_DIR, env=env, capture_output=True, text=True,
                              timeout=timeout + 300)
        (out / "labrat_stdout.log").write_text(
            (proc.stdout or "") + "\n--- stderr ---\n" + (proc.stderr or ""))
        trials, sub_path = out / "labrat_out" / "trials.jsonl", out / "labrat_out" / "submission.json"
        lines = trials.read_text().splitlines() if trials.exists() else []
        if not lines:
            return AgentResult(answer="", terminate_reason=f"labrat_no_trials (rc={proc.returncode})")
        t = json.loads(lines[0])
        reason = t.get("reason", "")
        usage = (t.get("meta") or {}).get("usage", {})
        if reason.startswith("infra:") or not sub_path.exists():
            return AgentResult(answer="", terminate_reason=reason or "labrat_no_submission",
                               llm_calls=usage.get("requests"))
        sub = json.loads(sub_path.read_text())
        return AgentResult(answer=sub[0]["answer"] if sub else "", llm_calls=usage.get("requests"),
                           terminate_reason=reason or None, meta={"usage": usage})


Agent_ = LabratAgent
