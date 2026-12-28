"""File conventions for the MIRT-Router adapter."""
import json
from pathlib import Path
import sys

from .stage3_rules import read, sha
from whoa.formats import material

BASE = Path(__file__).resolve().parent
MODELS = read(BASE.parent / "whoa/parameters.json")["models"]
RATES = read(BASE / "rates.json")["rates"]


def inputs(split):
    prefix = {"cal":"profiling", "eval":"evaluation"}[split]
    folder = BASE.parent / "materials"
    def load(part):
        with (folder / f"{prefix}_{part}.jsonl").open() as source:
            return {r["record_id"]:r for r in map(json.loads, source)}
    return load("inputs"), load("keys")


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def save_once(path, data):
    if path.exists():
        assert read(path) == data, path
    else:
        save(path,data)


def batches(items, n=120):
    items = list(items)
    for start in range(0,len(items),n):
        yield items[start:start+n]
