"""Agent interface for custom DAB harnesses.

An agent is a class with `solve(task) -> AgentResult`. Everything the agent may
legitimately see is in `Task` (see SUBMISSION_RUBRIC.md, section 1): question
text, db_description(+hints), db_config. Do NOT read ground_truth.csv / validate.py.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Task:
    dataset: str
    query: str
    use_hints: bool = False
    run: int = 0
    llm: str = ""
    max_iterations: int = 100
    trace_dir: Path | None = None   # agent must write its full trace here
    extra: dict = field(default_factory=dict)

    @property
    def query_dir(self) -> Path:
        return ROOT / f"query_{self.dataset}" / f"query{self.query}"

    @property
    def db_dir(self) -> Path:
        return ROOT / f"query_{self.dataset}"

    @property
    def db_config_path(self) -> Path:
        return self.db_dir / "db_config.yaml"

    @property
    def question(self) -> str:
        q = json.loads((self.query_dir / "query.json").read_text())
        return q if isinstance(q, str) else json.dumps(q, ensure_ascii=False)

    @property
    def db_description(self) -> str:
        text = (self.db_dir / "db_description.txt").read_text().strip()
        if self.use_hints:
            text += "\n\n" + (self.db_dir / "db_description_withhint.txt").read_text().strip()
        return text


@dataclass
class AgentResult:
    answer: str
    llm_calls: int | None = None
    terminate_reason: str | None = None
    meta: dict = field(default_factory=dict)


class Agent:
    """Subclass and implement solve(). `config` comes from --config key=value."""
    name = "agent"

    def __init__(self, **config):
        self.config = config

    def solve(self, task: Task) -> AgentResult:
        raise NotImplementedError
