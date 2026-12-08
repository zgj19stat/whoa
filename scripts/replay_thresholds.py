"""Regenerate the profiling threshold grid from held-out stances and fold-specific profiles."""
import argparse
import csv
import gzip
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from whoa.profiling_tree import HistoryTree

MARKS = [i/1000 for i in range(500,976,25)] + [.99]
GAINS = [i/1000 for i in range(0,401,25)]
ACTIONS = ("TAKE","CANNOT_BE_DONE","CANNOT_DO")
CONDITIONS = list(product(range(3), repeat=3))


def replay_seed(*parts):
    # Both the scheduling and observation draws use the original experiment namespace.
    data = json.dumps(["online1650-five-20261121-v1", *parts], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


@lru_cache(maxsize=8192)
def draws(seed, pool, tick):
    rng = random.Random(replay_seed("schedule", seed, pool, tick))
    order = list(range(6))
    rng.shuffle(order)
    priority = [[rng.random() for _ in range(40)] for _ in order]
    explore = [rng.random() < .1 for _ in order]
    return order, priority, explore


def future_gain(tree, pi, gain, mark, levels):
    """Highest gain reachable strictly below each node before a posterior stop."""
    future = np.full(tree.size, -np.inf)
    for parents in reversed(levels[:-1]):
        for model in range(6):
            starts = tree.child[parents,model]
            eligible = starts >= 0
            children = starts[eligible,None] + np.arange(3)
            candidates = np.maximum(gain[children],future[children])
            candidates[pi[children] >= mark] = -np.inf
            selected = parents[eligible]
            future[selected] = np.maximum(future[selected],candidates.max(axis=1))
    return future


def replay_fold(fold):
    parameters = json.loads((ROOT/"whoa/parameters.json").read_bytes())
    folds = json.loads((ROOT/"whoa/folds.json").read_bytes())
    order = [json.loads(line)["record_id"] for line in
             (ROOT/"data/musique_audited/profiling_order.jsonl").read_text().splitlines()]
    observations = defaultdict(list)
    sides = {}
    with gzip.open(ROOT/"records/profiling/observations.jsonl.gz","rt") as src:
        for row in map(json.loads,src):
            if folds[row["family"]] != fold:
                continue
            rid = row["record_id"]
            model = parameters["models"].index(row["model"])
            if row["stance"] == "TAKE" and not row["answer"]:
                raise ValueError("Expected a candidate for each recorded TAKE stance.")
            observations[rid,model].append(row)
            sides[rid] = row["side"]
    held = [rid for rid in order if rid in sides]
    profile = json.loads((ROOT/"whoa/profiling_folds.json").read_bytes())[fold]
    tree = HistoryTree(profile)
    a,b = parameters["ab"]
    pi = expit(a*logit(np.clip(tree.pi,1e-15,1-1e-15))+b)
    q = np.clip((tree.gain+tree.pi[:,None])/(1-tree.pi[:,None]),0,1)
    eligible = (tree.takes[:,None] & (1 << np.arange(6))) > 0
    nodes = np.arange(1,tree.size)
    eligible[nodes,tree.last[nodes]] = True
    q[~eligible] = -np.inf
    best = q.argmax(axis=1)
    gain = (1-pi)*q[np.arange(tree.size),best]-pi
    depth = np.array([bin(i).count("1") for i in range(64)])[tree.used]
    levels = [np.flatnonzero(depth==d) for d in range(7)]

    @lru_cache(maxsize=None)
    def display(node):
        return display(int(tree.parent[node])) + (int(tree.action[node]),) if node else ()

    @lru_cache(maxsize=160000)
    def response(seed,rid,model,node):
        history = display(node)
        target = [history.count(digit) for digit in (1,2,0)]
        pool = observations[rid,model]
        distances = [sum(abs(a-b) for a,b in zip(target,CONDITIONS[row["condition"]])) for row in pool]
        nearest = min(distances)
        tied = sorted((row for row,d in zip(pool,distances) if d==nearest),key=lambda r:r["session"])
        row = random.Random(replay_seed(seed,rid,model,list(history),"nearest")).choice(tied)
        stance = row["stance"]
        child = int(tree.child[node,model])+ACTIONS.index(stance) if stance in ACTIONS else -1
        return child, bool(row["correct"])

    @lru_cache(maxsize=64000)
    def schedule(seed,pool,tick,state):
        order,priority,explore = draws(seed,pool,tick)
        available = {i for i,node in enumerate(state) if node>=0}
        assignments = []
        for model in order:
            candidates = [i for i in sorted(available) if not tree.used[state[i]] & (1<<model)]
            if not candidates:
                continue
            if not explore[model]:
                gains = [tree.ig[state[i],model] for i in candidates]
                highest = max(gains)
                candidates = [i for i,g in zip(candidates,gains) if g>=highest-1e-12]
            i = max(candidates,key=lambda i:priority[model][i])
            assignments.append((i,model))
            available.remove(i)
        return assignments

    result = {}
    for mark in MARKS:
        future = future_gain(tree,pi,gain,mark,levels)
        for cutoff in GAINS:
            counts = Counter()
            for rep in range(1,21):
                seed = f"whoa-p1-audited-six-displays-20261127-crossfit-{fold}-r{rep}"
                for start in range(0,len(held),40):
                    tasks = held[start:start+40]
                    state = [0]*len(tasks)
                    correct = [dict() for _ in tasks]
                    for tick in range(1,241):
                        if max(state)<0:
                            break
                        for i,model in schedule(seed,start//40,tick,tuple(state)):
                            rid = tasks[i]
                            node,grade = response(seed,rid,model,state[i])
                            correct[i][model] = grade
                            state[i] = -1
                            if node<0:
                                continue
                            side = sides[rid]
                            if pi[node]>=mark:
                                counts[side+"_mark"] += 1
                            elif gain[node]>=cutoff:
                                if side=="U":
                                    counts["U_delivered"] += 1
                                else:
                                    counts["A_correct"] += correct[i][best[node]]
                            elif future[node]>=cutoff:
                                state[i] = node
                            else:
                                counts[side+"_review"] += 1
                    if max(state)>=0:
                        raise RuntimeError("An unfinished profiling replay exceeded the tick limit.")
            counts["paths"] = len(held)*20
            result[mark,cutoff] = counts
    return result


def main(jobs):
    with (ROOT/"results/threshold_grid.csv").open() as src:
        published = list(csv.DictReader(src))
    points = {(float(row["mark"]), float(row["gain"])) for row in published}
    if len(points) != len(published) or points != set(product(MARKS, GAINS)):
        raise ValueError("The published threshold grid must contain all 357 distinct settings.")
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        folds = list(workers.map(replay_fold,range(5)))
    for row in published:
        key = float(row.pop("mark")),float(row.pop("gain"))
        counts = sum((fold[key] for fold in folds),Counter())
        for field,value in row.items():
            if counts[field] != int(value):
                raise ValueError(f"Thresholds {key}, {field}: replay {counts[field]}, published {value}")
    print(f"Matched all {len(published)} threshold settings across five held-out folds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=1,choices=range(1,6))
    main(parser.parse_args().jobs)
