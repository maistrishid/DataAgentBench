"""grounded: the stock DataAgent plus LabRat-derived grounding tools (see /NOTICE, AGPL-3.0).

The stock scaffold (common_scaffold/) is not modified: the extras are attached to the DataAgent
instance, like in react_validate.

  sql_hints    a failed SQL query_db call gets a "Schema check" suffix: unknown tables/columns with the
               closest real names; PostgreSQL mixed-case identifiers that need double quotes
  verify_join  new tool: key match rate, fan-out and key-format mismatch between two columns, across
               databases (SQL and Mongo)
  profile      a deterministic data profile (row counts, categorical values, ranges, code-vs-name columns,
               checked candidate join keys) is appended to the first user message; computed fresh in every run

Config (--config key=value, each 1|0, default 1): sql_hints  verify_join  profile
No hints, no per-query knowledge: everything is derived from the task's own databases at run time.
"""
from __future__ import annotations

import shutil
import sys
import tempfile

from custom_agents.base import ROOT, Agent, AgentResult, Task

sys.path.insert(0, str(ROOT))
from common_scaffold.DataAgent import DataAgent  # noqa: E402

SQL_KINDS = ("sqlite", "duckdb", "postgres")
PROFILE_HEADER = ("\n\nDATA PROFILE (computed automatically by read-only probes on the data; formats and join "
                  "notes are observed facts, not assumptions):\n")


def _on(config: dict, key: str) -> bool:
    return str(config.get(key, "1")).strip().lower() in ("1", "true", "yes")


def attach_sql_hints(agent: DataAgent) -> None:
    """Instance-level wrap of query_db: append schema hints to failed SQL calls."""
    from custom_agents.agents.grounded.tools.catalog import fetch_catalog
    from custom_agents.agents.grounded.tools.sql_hints import schema_hints

    q = agent.tools["query_db"]
    orig_check, orig_exec = q._check_args, q._exec
    state: dict = {"db": None}
    catalogs: dict = {}

    def _check_args(args):
        val = orig_check(args)
        state["db"] = args.get("db_name")
        return val

    def _exec(val_args):
        try:
            return orig_exec(val_args)
        except ValueError as e:
            kind, name = val_args["db_type"], state["db"]
            hint = ""
            if kind in SQL_KINDS and name in q.db_clients:
                try:
                    for n, c in q.db_clients.items():  # catalogs of all SQL databases of the task
                        if n not in catalogs and c["db_type"] in SQL_KINDS:
                            catalogs[n] = fetch_catalog(c)
                    others = {n: c for n, c in catalogs.items() if n != name}
                    hint = "; ".join(schema_hints(val_args["exec_args"]["sql"], catalogs[name], kind, others))
                except Exception:
                    hint = ""
            if hint:
                raise ValueError(f"{e}\n\nSchema check (from the real catalog): {hint}") from e
            raise

    q._check_args, q._exec = _check_args, _exec


class GroundedAgent(Agent):
    name = "grounded"

    def solve(self, task: Task) -> AgentResult:
        root_name = f"custom_{task.run}_{next(tempfile._get_candidate_names())}"
        agent = DataAgent(
            query_dir=task.query_dir,
            db_description=task.db_description,
            db_config_path=task.db_config_path,
            deployment_name=task.llm,
            exec_python_timeout=600,
            max_iterations=task.max_iterations,
            root_name=root_name,
        )
        notes = {}
        try:
            if _on(self.config, "sql_hints"):
                attach_sql_hints(agent)
            if _on(self.config, "verify_join"):
                from custom_agents.agents.grounded.tools.verify_join_tool import VerifyJoinTool
                agent.tools["verify_join"] = VerifyJoinTool(
                    log_path=agent.tool_log_path, name="verify_join", db_config_path=task.db_config_path)
            if _on(self.config, "profile"):
                try:
                    from custom_agents.agents.grounded.tools.profile import build_profile
                    profile = build_profile(agent.tools["query_db"].db_clients)
                    if profile:
                        agent.messages[1]["content"] += PROFILE_HEADER + profile
                        notes["profile_chars"] = len(profile)
                except Exception as e:  # the profile must never break a run
                    notes["profile_error"] = f"{type(e).__name__}: {e}"
            agent.run()
        finally:
            src = task.query_dir / "logs" / "data_agent" / root_name
            if task.trace_dir and src.exists():
                shutil.copytree(src, task.trace_dir, dirs_exist_ok=True)
                shutil.rmtree(src, ignore_errors=True)
        return AgentResult(answer=agent.final_result or "",
                           llm_calls=agent.llm_call_count,
                           terminate_reason=agent.terminate_reason,
                           meta=notes)


Agent_ = GroundedAgent  # entry point looked up by the runner
