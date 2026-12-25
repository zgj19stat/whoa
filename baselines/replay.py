"""Reapply the three fitted baselines to the collected stances and blinded judgments."""
from pathlib import Path

from .offline import replay
from .stage3_rules import load_rows, read
from scripts.material_references import Vocabulary
from whoa.replay import equal

ROOT = Path(__file__).resolve().parents[1]


class Judgments:
    def __init__(self, records):
        self.pairs = {}
        self.answers = {}
        for name, rows in records.items():
            for row in rows:
                rid = row["record_id"]
                for result in row.get("answer_pair_judgments", []):
                    key = (rid, *sorted([result["left"], result["right"]]))
                    self.pairs[key] = {k:result[k] for k in ("equivalent","id")}
                for result in row["outcomes"].values():
                    if "grading" in result:
                        key = (rid, result["answer"])
                        grade = {k:result[k] for k in ("terminal","correct","grading")}
                        assert self.answers.setdefault(key, grade) == grade

    def equivalences(self, questions, options):
        return self.pairs

    def grades(self, keys, pairs):
        return self.answers


def verify(repeat):
    materials = ROOT / "materials"
    vocab = Vocabulary(materials)
    methods = ("irt_router", "ears", "ds_vote")
    records = {m:[vocab.decode(r) for r in load_rows(ROOT / "records/comparison" / m / f"r{repeat:02}.jsonl.gz")]
               for m in methods}
    keys = {r["record_id"]:r for r in load_rows(materials / "evaluation_keys.jsonl")}
    routes = read(ROOT / "baselines/irt_router/routing.json")
    params = read(ROOT / "baselines/ds_vote/parameters.json")
    results = replay(records["ds_vote"],routes,params,Judgments(records),keys,False)
    for method in methods:
        equal(records[method],results[method])
    return len(keys)
