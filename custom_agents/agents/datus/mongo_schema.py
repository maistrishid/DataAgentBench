"""Build the BSON `schema_file` that datus-mongodb needs for SQL: sample documents of every
collection and infer {bsonType, properties/items}. Mixed types become anyOf."""
import json
from datetime import datetime
from decimal import Decimal

from bson import Decimal128, ObjectId
from bson.int64 import Int64
from pymongo import MongoClient

SAMPLE = 300


def _type(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, Int64):
        return "long"
    if isinstance(v, int):
        return "int" if -2**31 <= v < 2**31 else "long"
    if isinstance(v, float):
        return "double"
    if isinstance(v, (Decimal128, Decimal)):
        return "decimal"
    if isinstance(v, str):
        return "string"
    if isinstance(v, datetime):
        return "date"
    if isinstance(v, ObjectId):
        return "objectId"
    if isinstance(v, (list, tuple)):
        return "array"
    if isinstance(v, dict):
        return "object"
    return "string"


def _merge(values):
    by_type = {}
    for v in values:
        by_type.setdefault(_type(v), []).append(v)
    schemas = []
    for t, vs in by_type.items():
        if t == "object":
            keys = {}
            for d in vs:
                for k, x in d.items():
                    keys.setdefault(k, []).append(x)
            schemas.append({"bsonType": "object", "properties": {k: _merge(x) for k, x in keys.items()},
                            "additionalProperties": True})
        elif t == "array":
            items = [x for a in vs for x in a]
            s = {"bsonType": "array"}
            if items:
                s["items"] = _merge(items)
            schemas.append(s)
        else:
            schemas.append({"bsonType": t})
    return schemas[0] if len(schemas) == 1 else {"anyOf": schemas}


def build_schema(uri: str, database: str) -> dict:
    client = MongoClient(uri)
    out = {}
    for coll in sorted(client[database].list_collection_names()):
        docs = list(client[database][coll].find().limit(SAMPLE))
        s = _merge(docs) if docs else {"bsonType": "object"}
        if s.get("bsonType") == "object":
            s["required"] = ["_id"]
        out[coll] = s
    return {database: out}


def write_schema(uri: str, database: str, path) -> None:
    path.write_text(json.dumps(build_schema(uri, database), indent=1))
