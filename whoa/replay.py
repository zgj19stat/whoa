"""Reapply the deployed policy to the recorded, parsed responses in their original batch order."""
import gzip
import json
import math
from collections import Counter
from pathlib import Path

from .strategy import Strategy, initial, end
from .score import score
from scripts.material_references import Vocabulary

ROOT = Path(__file__).resolve().parents[1]


def equal(expected, observed, field=""):
    if isinstance(expected, dict):
        assert expected.keys()==observed.keys(), (field, expected.keys() ^ observed.keys())
        for k in expected:
            equal(expected[k],observed[k],k)
    elif isinstance(expected, list):
        assert len(expected)==len(observed), field
        for x,y in zip(expected,observed):
            equal(x,y,field)
    elif isinstance(expected, float) and field in {"pi","value","voi","evidence_lr"}:
        assert math.isclose(expected,observed,abs_tol=1e-12,rel_tol=0), (field,expected,observed)
    else:
        assert expected==observed, field


class Grades:
    def __init__(self, records):
        self.records = records

    def grade(self, cases, tag):
        result = []
        for case in cases:
            row = self.records[case["request_id"]]
            g = row["grading"]
            assert case["answer"] == row["answer"]
            correct = None if case["side"]=="U" else (True if g.get("em") else g.get("equivalence"))
            if g["delivery"]!="candidate":
                correct = row["correct"]
            result.append(dict(g,request_id=case["request_id"],side=case["side"],correct=correct))
        return result, None


def replay(price, repeat, *, records=None, materials=None):
    folder=Path(records) if records else ROOT/"records"
    materials=Path(materials) if materials else ROOT/"materials"
    vocabulary=Vocabulary(materials)
    data=json.loads((ROOT/"whoa/parameters.json").read_bytes())
    policy=Strategy(data["profile"],data["ab"],data["fit"],data["law"],data["reviewers"])
    keys={r["record_id"]:r for r in map(json.loads,(materials/"evaluation_keys.jsonl").open())}
    path=folder/"whoa/evaluation/prices"/price/f"r{repeat:02}.jsonl.gz"
    with gzip.open(path,"rt") as f:
        sequence=[vocabulary.decode(json.loads(line)) for line in f]
    observed={r["record_id"]:r for r in sequence}
    assert len(observed)==len(sequence)==3000 and keys.keys()==observed.keys()
    states=[]
    for r in sequence:
        rid=r["record_id"]
        s=initial(rid,keys[rid]["question"])
        policy.visit(s,r["visits"][0])
        states.append(s)
    for tick in range(1,24):
        active=[s for s in states if not s["terminal"]]
        if not active:
            break
        queue=[]
        for s in active:
            r=observed[s["record_id"]]
            kind,m,target=policy.decide(s,float(price))
            if s["terminal"]:
                continue
            if kind=="review":
                queue.append(s)
            elif kind=="stance":
                v=r["visits"][len(s["visits"])]
                assert v["model"]==m
                policy.visit(s,v)
            elif kind=="claim":
                claim=r["claims"][len(s["claims"])]
                assert claim["model"]==m and claim["object"]==target["id"]
                policy.claim(s,target,claim)
            elif kind=="force":
                v=r["forced"]
                assert v["model"]==m
                s["forced"]=v
                if v["unavailable"]:
                    end(s,"technical","force_technical")
                elif v["statement"].get("answer_invalid"):
                    end(s,"no_candidate","force_no_candidate")
                else:
                    s.update(answer=v["statement"]["answer"],picked=m,origin="FORCED")
                    end(s,"answer","force_answer")
            else:
                raise ValueError(kind)
        while queue:
            counts=Counter()
            later=[]
            for s in queue:
                eligible=[m for m in policy.reviewers["ranking"] if not s["counts"][m]]
                if not eligible:
                    end(s,"withhold","no_eligible_reviewer")
                    continue
                m=next((m for m in eligible if counts[m]<=20),None)
                if m is None:
                    later.append(s)
                    continue
                counts[m]+=1
                review=observed[s["record_id"]]["review"]
                assert review and review["model"]==m
                policy.apply_review(s,review)
            queue=later
    for s in states:
        assert s["terminal"]
        s["decision_terminal"]=s["terminal"]
        s["repeat"]=repeat
        s.update({k:keys[s["record_id"]][k] for k in ("side","family","pair","hops")})
        del s["candidates"],s["question"]
    score(Grades(observed),states,keys,"offline")
    for state in states:
        stored = observed[state["record_id"]]
        equal(stored, {key: state[key] for key in stored})
    return len(states)
