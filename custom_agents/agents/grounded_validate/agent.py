"""grounded_validate: react_validate (main loop + adversarial validator with restart) on top of the
grounding tools of the `grounded` agent (LabRat-derived, AGPL-3.0, see /NOTICE).

What is combined (nothing in common_scaffold/, react_validate/ or grounded/ is modified):
  sql_hints    schema hints on failed SQL; shared by the main loop and the validator (same query_db instance)
  verify_join  available to the main loop AND to the validator (a reviewer can check a join mechanically)
  profile      deterministic data profile appended to the task text, so the main loop and the validator
               (which receives the same text) see the same observed facts

Config (--config key=value): the react_validate options (validator_steps=20 max_restarts=2 use_validator=1
lenient_exec=1 validator_llm= validator_env=) plus the grounded switches sql_hints=1 verify_join=1 profile=1,
and query_timeout=180 (seconds per database query, 0 = stock behaviour without a limit; custom_agents/query_timeout.py).
"""
from __future__ import annotations

import shutil
import tempfile

from custom_agents import query_timeout
from custom_agents.agents.grounded.agent import PROFILE_HEADER, _on, attach_sql_hints
from custom_agents.agents.react_validate.agent import ReactAgent, _b
from custom_agents.base import Agent, AgentResult, Task


class GroundedReactAgent(ReactAgent):
    def _tools_for(self, kind):
        tools = super()._tools_for(kind)
        if kind != "main" and "verify_join" in self.all_tools:   # the validator may check joins too
            tools["verify_join"] = self.all_tools["verify_join"]
        return tools


class GroundedValidateAgent(Agent):
    name = "grounded_validate"

    def solve(self, task: Task) -> AgentResult:
        c = self.config
        query_timeout.install(float(c.get("query_timeout", 180)))
        root_name = f"custom_{task.run}_{next(tempfile._get_candidate_names())}"
        agent = GroundedReactAgent(
            validator_steps=int(c.get("validator_steps", 20)),
            max_restarts=int(c.get("max_restarts", 2)),
            use_validator=_b(c.get("use_validator"), True),
            validator_llm=str(c.get("validator_llm", "")),
            validator_env=str(c.get("validator_env", "")),
            lenient_exec=_b(c.get("lenient_exec"), True),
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
            if _on(c, "sql_hints"):
                attach_sql_hints(agent)
            if _on(c, "verify_join"):
                from custom_agents.agents.grounded.tools.verify_join_tool import VerifyJoinTool
                agent.all_tools["verify_join"] = VerifyJoinTool(
                    log_path=agent.tool_log_path, name="verify_join", db_config_path=task.db_config_path)
            if _on(c, "profile"):
                try:
                    from custom_agents.agents.grounded.tools.profile import build_profile
                    profile = build_profile(agent.all_tools["query_db"].db_clients)
                    if profile:
                        agent.task_text += PROFILE_HEADER + profile   # used by every main thread and the validator
                        notes["profile_chars"] = len(profile)
                except Exception as e:  # the profile must never break a run
                    notes["profile_error"] = f"{type(e).__name__}: {e}"
            agent.run()
        finally:
            src = task.query_dir / "logs" / "data_agent" / root_name
            if task.trace_dir and src.exists():
                shutil.copytree(src, task.trace_dir, dirs_exist_ok=True)
                shutil.rmtree(src, ignore_errors=True)
        return AgentResult(answer=agent.final_result or "", llm_calls=agent.llm_call_count,
                           terminate_reason=agent.terminate_reason,
                           meta={**getattr(agent, "react_stats", {}), **notes})


Agent_ = GroundedValidateAgent  # entry point looked up by the runner
