"""Datus (Datus-ai/Datus-agent) as a DAB agent, using the stock PyPI wheel.

Setup (once):  python3.12 -m venv custom_agents/vendor/datus-venv &&
  custom_agents/vendor/datus-venv/bin/pip install datus-agent==0.4.7 datus-postgresql 'datus-mongodb[sql]==0.1.0'
Per task: generate an isolated agent.yml (one datasource per db_clients entry, same names as in
db_description.txt), run `datus --print` through launcher.py (Azure Responses patch + shared rate
limiter), keep the full event stream as the trace, take the final assistant message as the answer.

Isolation: agent.home, workspace and sessions live under task.trace_dir, so nothing (memory, KB,
sessions) carries over between trials. Bash runs in a strict, network-less sandbox rooted at that
workspace, filesystem tools are strict, SQL is read-only -> the agent cannot see ground truth.
Config (--config key=value): envfile=.env.luna6  timeout=1800  reasoning=<effort>  permission=dangerous
No hints and no knowledge-base seeding: the prompt is db_description.txt + the question.
"""
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

import yaml
from dotenv import dotenv_values

from custom_agents.base import ROOT, Agent, AgentResult, Task
from custom_agents.dbs import ensure_dbs

sys.path.insert(0, str(ROOT))
from common_scaffold.tools.db_utils.db_config import MONGO_URI  # noqa: E402

VENV = ROOT / "custom_agents" / "vendor" / "datus-venv"
LAUNCHER = Path(__file__).with_name("launcher.py")


def build_config(task: Task, home: Path, workspace: Path, cfg: dict, env: dict) -> tuple[dict, str]:
    db_clients = yaml.safe_load(task.db_config_path.read_text())["db_clients"]
    sources = {}
    for name, spec in db_clients.items():
        kind = str(spec["db_type"]).lower()
        if kind == "sqlite":
            sources[name] = {"type": "sqlite", "uri": f"sqlite:///{(task.db_dir / spec['db_path']).resolve()}",
                             "read_only": True}
        elif kind == "duckdb":
            sources[name] = {"type": "duckdb", "uri": f"duckdb:///{(task.db_dir / spec['db_path']).resolve()}",
                             "read_only": True, "enable_external_access": False}
        elif kind == "postgres":
            sources[name] = {"type": "postgresql", "host": "${PG_HOST}", "port": "${PG_PORT}",
                             "username": "${PG_USER}", "password": "${PG_PASSWORD}",
                             "database": spec["db_name"], "schema": "public"}
        elif kind == "mongo":
            from custom_agents.agents.datus.mongo_schema import write_schema

            schema_file = home / f"mongo_schema_{name}.json"
            write_schema(MONGO_URI, spec["db_name"], schema_file)
            sources[name] = {"type": "mongodb", "uri": "${MONGO_URI}", "database": spec["db_name"],
                             "schema_file": str(schema_file)}
        else:
            raise ValueError(f"unsupported db_type {kind!r} in {task.db_config_path}")
    default = next(iter(sources))
    sources[default]["default"] = True
    base = env["AZURE_API_BASE"].rstrip("/")
    model = {"type": "openai", "base_url": f"{base}/openai/v1/", "api_key": "${AZURE_API_KEY}", "model": task.llm}
    if cfg.get("reasoning"):
        model["reasoning_effort"] = cfg["reasoning"]
    conf = {"agent": {
        "home": str(home), "project_name": "dab", "target": "azure", "models": {"azure": model},
        "services": {"datasources": sources},
        "sql_read_only": True,
        "permissions": {"profile": cfg.get("permission", "dangerous")},
        "bash": {"enabled": True, "sandbox": {"enabled": True, "mode": "strict", "deny_network": True}},
        "filesystem": {"strict": True},
        "nodes": {"chat": {"workspace_root": str(workspace), "max_turns": task.max_iterations}},
    }}
    return conf, default


def parse_stream(stdout: str) -> dict:
    """`datus --print` emits one JSON event per line; content items have `type` + `payload`:
    call-tool / call-tool-result / usage (cumulative) / thinking / markdown (assistant text)."""
    out = {"answer": "", "usage": {}, "error": "", "tool_calls": 0}
    for ln in stdout.splitlines():
        try:
            ev = json.loads(ln)
        except ValueError:
            continue
        for item in ev.get("content") or []:
            kind, payload = item.get("type"), item.get("payload") or {}
            if kind == "markdown" and ev.get("depth", 0) == 0:
                out["answer"] = payload.get("content", "") or out["answer"]
            elif kind == "usage":
                out["usage"] = payload
            elif kind == "call-tool":
                out["tool_calls"] += 1
            elif kind == "thinking" and "failed" in str(payload.get("content", "")):
                out["error"] = str(payload["content"])[:300]
    return out


class DatusAgent(Agent):
    name = "datus"

    def solve(self, task: Task) -> AgentResult:
        py = VENV / "bin" / "python"
        if not py.exists():
            raise RuntimeError("Datus venv missing: see custom_agents/agents/datus/agent.py docstring")
        ensure_dbs(task)
        out = Path(task.trace_dir).resolve()
        home, workspace = out / "datus_home", out / "workspace"
        home.mkdir(parents=True, exist_ok=True)
        workspace.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "DATUS_LOG_LEVEL": "INFO"}
        if self.config.get("envfile"):  # per-model AZURE_API_* overrides, e.g. envfile=.env.luna6
            env.update({k: v for k, v in dotenv_values(ROOT / self.config["envfile"]).items() if v is not None})
        conf, default = build_config(task, home, workspace, self.config, env)
        (out / "agent.yml").write_text(yaml.safe_dump(conf, sort_keys=False))
        prompt = f"{task.db_description}\n\nQuestion:\n{task.question}"
        (out / "prompt.txt").write_text(prompt)
        timeout = int(self.config.get("timeout", 1800))
        cmd = [str(py), "-I", str(LAUNCHER), "--config", str(out / "agent.yml"), "--datasource", default,
               "--print", prompt, "--permission-mode", self.config.get("permission", "dangerous"),
               "--no_color"]
        try:
            proc = subprocess.run(cmd, cwd=workspace, env=env, capture_output=True, text=True, timeout=timeout)
            stdout, stderr, rc = proc.stdout or "", proc.stderr or "", proc.returncode
        except subprocess.TimeoutExpired as e:
            stdout = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            stderr, rc = "timeout", -1
        (out / "datus_stdout.jsonl").write_text(stdout)
        (out / "datus_stderr.log").write_text(stderr)
        res = parse_stream(stdout)
        reason = None if res["answer"] else (res["error"] or f"datus_no_answer (rc={rc})")
        return AgentResult(answer=res["answer"], llm_calls=res["usage"].get("requests"), terminate_reason=reason,
                           meta={"usage": res["usage"], "tool_calls": res["tool_calls"]})


Agent_ = DatusAgent
