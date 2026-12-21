"""Shared helper: make sure a dataset's Postgres/Mongo dumps are loaded (agents that read the
databases in place need them to exist; DataAgent loads/drops them per task, so do not run both
at the same time)."""
import sys

import yaml

from custom_agents.base import ROOT, Task

sys.path.insert(0, str(ROOT))
from common_scaffold.tools.db_utils import mongo_utils, postgres_utils  # noqa: E402


def ensure_dbs(task: Task) -> None:
    cfg = yaml.safe_load(task.db_config_path.read_text())
    for spec in (cfg.get("db_clients") or {}).values():
        kind = str(spec.get("db_type", "")).lower()
        if kind == "postgres" and not postgres_utils.check_db_exists(spec["db_name"]):
            postgres_utils.load_db(str(task.db_dir / spec["sql_file"]), spec["db_name"])
        elif kind == "mongo" and not mongo_utils.check_db_exists(spec["db_name"]):
            mongo_utils.load_db(str(task.db_dir / spec["dump_folder"]), spec["db_name"])
