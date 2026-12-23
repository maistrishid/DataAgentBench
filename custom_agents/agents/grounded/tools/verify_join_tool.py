# Portions adapted from LabRat (https://github.com/esagduyu/labrat, AGPL-3.0,
# Copyright (c) Ege Sagduyu), commit 4223caf: agent/tools/verify_join.py. See NOTICE.
from common_scaffold.tools.BaseTool import BaseTool
from common_scaffold.tools.db_utils.db_config import load_db_clients
from custom_agents.agents.grounded.tools.joins import analyze_join, fetch_keys


class VerifyJoinTool(BaseTool):
    """Probe a candidate join (match rate, fan-out, key-format mismatch) before relying on it."""

    def __init__(self, log_path, name, db_config_path):
        super().__init__(log_path, name)
        self.db_clients = load_db_clients(db_config_path)

    def get_spec(self):
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Mechanically verify a join BEFORE you trust it. Compares the key columns of two tables "
                    "(same or different databases, SQL tables or Mongo collections) and reports what fraction of "
                    "left keys exist on the right, whether either side is non-unique on the key (fan-out: "
                    "aggregates would double-count), and whether keys only match after a normalisation "
                    "(digits only, lower/trim, prefix stripped). Use it whenever an answer depends on a join, "
                    "especially across databases."),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "left_db": {"type": "string", "description": "Logical name of the left database."},
                        "left_table": {"type": "string", "description": "Left table (or Mongo collection)."},
                        "left_column": {"type": "string", "description": "Left key column (Mongo: field, dots allowed)."},
                        "right_db": {"type": "string", "description": "Logical name of the right database."},
                        "right_table": {"type": "string", "description": "Right table (or Mongo collection)."},
                        "right_column": {"type": "string", "description": "Right key column."},
                    },
                    "required": ["left_db", "left_table", "left_column", "right_db", "right_table", "right_column"],
                },
            },
        }

    def _check_args(self, args: dict):
        args = super()._check_args(args)
        for k in ("left_db", "left_table", "left_column", "right_db", "right_table", "right_column"):
            if not isinstance(args.get(k), str) or not args[k]:
                raise ValueError(f"Missing or invalid required argument: `{k}`")
        for k in ("left_db", "right_db"):
            if args[k] not in self.db_clients:
                raise ValueError(f"Unknown `{k}`: {args[k]}")
        return args

    def _exec(self, args):
        super()._exec(args)
        l_keys, l_tr = fetch_keys(self.db_clients[args["left_db"]], args["left_table"], args["left_column"])
        r_keys, r_tr = fetch_keys(self.db_clients[args["right_db"]], args["right_table"], args["right_column"])
        res = analyze_join(l_keys, r_keys, l_tr, r_tr)
        res["left"] = f"{args['left_db']}.{args['left_table']}.{args['left_column']}"
        res["right"] = f"{args['right_db']}.{args['right_table']}.{args['right_column']}"
        return res

    def clean_up(self):
        super().clean_up()
