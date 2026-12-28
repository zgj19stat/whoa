"""Check the released ProloNg policy against the records: refit Stage 1 and replay every decision of WHOA.

    python3 -B scripts/replay_prolong.py [--jobs 6]

The replay feeds the recorded results to the Router and the Attributor, which must choose the recorded query at every
step and end every task as recorded. It covers five repeats and five values of the asking cost.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prolong.policy import Strategy, Task
from prolong.profiling import estimate

RECORDS = ROOT / "records/prolong"
PARAMETERS = json.loads((ROOT / "prolong/parameters.json").read_text())


def stream(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        yield from map(json.loads, source)


def replay(job):
    cost, repeat = job
    policy, tasks = Strategy(PARAMETERS, float(cost)), 0
    for row in stream(RECORDS / "whoa" / cost / f"r{repeat:02}.jsonl.gz"):
        task = Task(policy.agents)
        action, agent, claim = "stance", row["events"][0]["agent"], None
        for event in row["events"]:
            assert task.terminal is None and (action, agent, claim) == (event["action"], event["agent"], event.get("claim")), (job, row["task"])
            if action == "stance":
                policy.stance(task, agent, event["stance"], event.get("features"), event.get("fact"))
            elif action == "claim":
                policy.claim_review(task, claim, agent, event["result"], event.get("fact"))
            elif action == "review":
                policy.formal_review(task, agent, event["result"], event.get("features"))
            else:
                task.terminal, task.delivered = ("answer", agent) if event["path"] else ("abstain", None)
            if task.terminal is None:
                action, agent, claim = policy.decide(task)
                if action == "review" and agent is None:
                    task.terminal = "abstain"
        assert (task.terminal, task.delivered) == (row["terminal"], row["delivered"]), (job, row["task"])
        tasks += 1
    return tasks


def largest_difference(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return max((largest_difference(a[k], b[k]) for k in a), default=0.)
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        return max((largest_difference(x, y) for x, y in zip(a, b)), default=0.)
    return float(abs(a - b))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run this check with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=6)
    a = parser.parse_args()
    jobs = [(cost, repeat) for cost in ("0.01", "0.02", "0.03", "0.04", "0.05") for repeat in range(1, 6)]
    with ProcessPoolExecutor(a.jobs) as pool:
        print("Replayed tasks with identical decisions:", sum(pool.map(replay, jobs)))
    rows = [list(stream(RECORDS / f"profiling/{f}.jsonl.gz")) for f in ("stances", "claim_reviews", "formal_reviews")]
    fitted = estimate(*rows, len(PARAMETERS["agents"]))
    for key, value in fitted.items():
        difference = largest_difference(value, PARAMETERS[key])
        assert np.isfinite(difference) and difference < .01, (key, difference)
        print(f"Stage 1 {key}: largest difference from the released parameters {difference:.2g}")
