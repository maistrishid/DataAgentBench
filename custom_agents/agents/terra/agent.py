"""terra: the stock DataAgent with a repaired execute_python and an extended system prompt.

Differences from the baseline (everything else -- tools, loop, logging -- is the stock DataAgent):
  1. lenient_exec: a successful execute_python run whose output has no `__RESULT__:` marker or is not JSON is
     returned as plain text instead of failing (the stock harness turns that into an error + a wasted step).
  2. prompt: generic guidelines appended to the system prompt (prompts.EXTRA): files for large results, the exact
     print format, fewer redundant probes, pre-answer checks of conditions / formats / duplicates.

Config (--config key=value): lenient_exec=1 prompt=1   (set to 0 to ablate)
"""
import shutil
import sys
import tempfile

from custom_agents.base import ROOT, Agent, AgentResult, Task
from custom_agents.agents.react_validate.agent import make_exec_lenient
from custom_agents.agents.terra import prompts as P

sys.path.insert(0, str(ROOT))
from common_scaffold.DataAgent import DataAgent  # noqa: E402


def _b(v, default):
    return default if v is None else str(v).strip().lower() in ("1", "true", "yes")


class TerraAgent(Agent):
    name = "terra"

    def solve(self, task: Task) -> AgentResult:
        c = self.config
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
        if _b(c.get("lenient_exec"), True):
            make_exec_lenient(agent.tools["execute_python"])
        if _b(c.get("prompt"), True):
            agent.messages[0]["content"] += P.EXTRA
        try:
            agent.run()
        finally:
            src = task.query_dir / "logs" / "data_agent" / root_name
            if task.trace_dir and src.exists():
                shutil.copytree(src, task.trace_dir, dirs_exist_ok=True)
                shutil.rmtree(src, ignore_errors=True)
        return AgentResult(answer=agent.final_result or "", llm_calls=agent.llm_call_count,
                           terminate_reason=agent.terminate_reason)


Agent_ = TerraAgent
