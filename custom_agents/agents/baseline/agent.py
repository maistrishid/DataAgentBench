"""Baseline: the stock DataAgent scaffold (common_scaffold/DataAgent.py)."""
import json
import shutil
import sys
import tempfile

from custom_agents.base import ROOT, Agent, AgentResult, Task

sys.path.insert(0, str(ROOT))
from common_scaffold.DataAgent import DataAgent  # noqa: E402


class BaselineAgent(Agent):
    name = "baseline"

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
        try:
            agent.run()
        finally:
            src = task.query_dir / "logs" / "data_agent" / root_name
            if task.trace_dir and src.exists():
                shutil.copytree(src, task.trace_dir, dirs_exist_ok=True)
                shutil.rmtree(src, ignore_errors=True)
        return AgentResult(answer=agent.final_result or "",
                           llm_calls=agent.llm_call_count,
                           terminate_reason=agent.terminate_reason)


Agent_ = BaselineAgent  # entry point looked up by the runner
