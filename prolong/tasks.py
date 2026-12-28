"""Generate the ProloNg tasks (Appendix C.1) with the generator of the benchmark.

Each pair is one program with two queries. The program proves the query of the answerable task and lacks one fact of
the proof of the unanswerable task. We add irrelevant rules and facts for the constants of both queries and change one
constant in some of these facts, so that counting facts does not reveal which query is provable.

    git clone https://github.com/halnegheimish/ProloNg && git -C ProloNg checkout f19c2d839e3d6351f6cc926b5d27073ad3e4553e
    python3 -B -m prolong.tasks ProloNg/generate_programs.py [--pairs N] [--clingo]

regenerates every recorded pair (or the first N of each file) from its seed, compares it with the record byte for byte and checks
the two labels with our prover and, with --clingo, with the answer set solver.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import importlib.util
import json
from pathlib import Path
import random
import re

import numpy as np

from .grade import Program, literals

RECORDS = Path(__file__).resolve().parents[1] / "records/prolong/tasks"
SHARE = .25   # irrelevant lines are added until they reach this share of the original program


@lru_cache(maxsize=1)
def load_generator(path):
    spec = importlib.util.spec_from_file_location("generate_programs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def show(name, args):
    return f"{name}({', '.join(args)})"


def program(generator, depth):
    def symbol(used):
        used.add(x := generator.sample_sym(used, max_length=3))
        return x

    used = set()
    name = symbol(used)
    args = [generator.sample_sym(used, max_length=3) for _ in range(random.randint(1, 2))]
    base = generator.Context(generator.Literal(name, args, neg=False), max_depth=depth, max_breadth=4, num_consts=10)
    provable, unprovable = literals(str(base.pos_target))[0], literals(str(base.neg_target))[0]
    rules, facts = [str(r) for r in base.rules], [literals(str(f))[0] for f in base.facts]
    original = len(rules) + len(facts)
    used = {x for rule in rules for n, a in literals(rule) for x in (n, *a)} | {x for n, a in facts for x in (n, *a)}

    def new():
        if len(used) > 17000:   # too few of the names of up to three letters are left
            raise generator.TreeTooBigError(original)
        return symbol(used)

    extra_rules, extra_facts = [], []
    while len(extra_rules) + len(extra_facts) < SHARE * original:
        taken = set()
        name = symbol(taken)
        args = [generator.sample_sym(taken, max_length=3) for _ in provable[1]]
        tree = generator.Context(generator.Literal(name, args, neg=False), max_depth=random.choice((6, 8)), max_breadth=4,
                                 num_consts=10)
        first, second = literals(str(tree.pos_target))[0][1], literals(str(tree.neg_target))[0][1]
        renamed, constants = {}, {**dict(zip(first, provable[1])), **dict(zip(second, unprovable[1]))}

        def rename(x):
            return renamed.get(x) or renamed.setdefault(x, new())
        for rule in tree.rules:
            head, *body = literals(str(rule))
            extra_rules.append(generator.RULE_T.format(show(rename(head[0]), head[1]),
                                                       ", ".join(show(rename(n), x) for n, x in body)))
        complete = {n: x for n, x in literals("\n".join(map(str, tree.facts))) if set(x) <= set(first)}
        partner = dict(zip(first, second))
        for n, x in complete.items():   # the same facts for the constants of both queries
            extra_facts.append([rename(n), [constants[c] for c in x]])
            extra_facts.append([rename(n), [constants[partner[c]] for c in x]])
    side = {k: [f for f in extra_facts if set(f[1]) <= set(q[1])] for k, q in (("p", provable), ("u", unprovable))}
    top = max(8, min(map(len, side.values())) // 5)
    absent = {k: random.randint(2, top) for k in side}   # numbers of missing facts, drawn from one distribution
    absent["u"] -= 1   # one fact of the unanswerable task is missing already
    for k in side:
        for fact in random.sample(side[k], absent[k]):
            fact[1][random.randrange(len(fact[1]))] = new()
    rules, facts = rules + extra_rules, facts + [tuple(f) for f in extra_facts]
    random.shuffle(rules)
    random.shuffle(facts)
    return dict(program="\n".join(rules + [show(n, a) + "." for n, a in facts]), provable=show(*provable),
                unprovable=show(*unprovable), missing_fact=str(base.missing_fact), original_lines=original,
                rules=len(rules), facts=len(facts))


def generate(generator, depth, seed):
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    while True:   # a tree above the size limit of the generator is drawn again, as in the generator
        try:
            return program(generator, depth)
        except generator.TreeTooBigError:
            pass


def clingo_proves(text, query):
    import clingo
    control = clingo.Control(["--warn=none"])
    text, query = (re.sub(r"\bnot\b", "not_x", x) for x in (text, query))   # "not" is a reserved word of clingo
    control.add("base", [], f"{text}\n:- not {query}.")
    control.ground([("base", [])])
    return bool(control.solve().satisfiable)


def check(job):
    path, row, solver = job
    made = generate(load_generator(path), row["depth"], row["seed"])
    assert all(made[k] == row[k] for k in made), row["pair"]
    provable, unprovable = (Program(row["program"], row[k]) for k in ("provable", "unprovable"))
    assert provable.provable and unprovable.absent == literals(row["missing_fact"]), row["pair"]
    if solver:
        assert clingo_proves(row["program"], row["provable"]) and not clingo_proves(row["program"], row["unprovable"])
    return row["depth"]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run this check with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("generator", type=Path)
    parser.add_argument("--pairs", type=int, help="number of pairs of each file to regenerate")
    parser.add_argument("--clingo", action="store_true")
    parser.add_argument("--jobs", type=int, default=6)
    a = parser.parse_args()
    jobs = []
    for file in sorted(RECORDS.glob("*.jsonl.gz")):
        with gzip.open(file, "rt", encoding="utf-8") as source:
            jobs += [(a.generator, json.loads(line), a.clingo) for _, line in zip(range(a.pairs or 10 ** 6), source)]
    done = defaultdict(int)
    with ProcessPoolExecutor(a.jobs) as pool:
        for depth in pool.map(check, jobs, chunksize=4):
            done[depth] += 1
    print("Regenerated pairs by depth:", dict(sorted(done.items())))
