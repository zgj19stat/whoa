"""Decision rules of the baselines on ProloNg, applied to the recorded replies (Appendix C.2).

Every rule returns, for one task, whether the MAS delivers an answer, whether the path of this answer is correct, the
charges in USD and the number of calls. Agents are numbered as in `prolong/parameters.json`.
"""
import random

import numpy as np

SEED = 20261227
AGENTS = 5
THRESHOLDS = (.3, .4, .5, .6, .7)
MMAQA = {"Seq Sonnet": 1, "Seq Sol": 1, "Itr Sonnet": 3, "Itr Sol": 3}   # structure and Verifier: rounds


def seed(repeat):
    return SEED + 1000 * (repeat - 1)


def random_order(task, repeat):
    order = list(range(AGENTS))
    random.Random(f"{seed(repeat)}|order|{task}").shuffle(order)
    return order


class Stances:
    """The rules that read the independent stances of all agents on a task: stance 0 answers, 1 abstains with "can't be
    done" and 2 with "can't do"."""

    def __init__(self, profiling, ranking, repeat):
        self.repeat, self.ranking = repeat, ranking
        self.log_ratio, self.reliability = vote_weights(profiling)

    def outcome(self, row, delivered, asked):
        correct = delivered is not None and row["correct"][delivered]
        return delivered is not None, bool(correct), sum(row["usd"][m] for m in asked), len(asked)

    def single(self, row, m):
        return self.outcome(row, m if row["stances"][m] == 0 else None, [m])

    def sequential(self, row, order, k, trust_cause):
        """MIRT-Router, and EARS if a "can't be done" settles the task."""
        asked = []
        for m in order[:k]:
            asked.append(m)
            if row["stances"][m] == 0:
                return self.outcome(row, m, asked)
            if trust_cause and row["stances"][m] == 1:
                break
        return self.outcome(row, None, asked)

    def majority(self, row, k):
        asked = random_order(row["task"], self.repeat)[:k]
        answers = [m for m in asked if row["stances"][m] == 0]
        generator = random.Random(f"{seed(self.repeat)}|tie|{row['task']}|{k}")
        margin = 2 * len(answers) - k
        if margin > 0 or (margin == 0 and generator.random() < .5):
            return self.outcome(row, generator.choice(answers), asked)
        return self.outcome(row, None, asked)

    def weighted(self, row, k, threshold):
        asked = random_order(row["task"], self.repeat)[:k]
        answers = [m for m in asked if row["stances"][m] == 0]
        unanswerable = 1 / (1 + np.exp(-sum(self.log_ratio[m, row["stances"][m]] for m in asked)))
        if answers and unanswerable < threshold:
            return self.outcome(row, max(answers, key=lambda m: (self.reliability[m], -m)), asked)
        return self.outcome(row, None, asked)

    def settings(self, row):
        ranked, drawn = self.ranking[row["task"]], random_order(row["task"], self.repeat)
        for m in range(AGENTS):
            yield f"agent {m}", self.single(row, m)
        for k in range(1, AGENTS + 1):
            yield f"Majority Vote K{k}", self.majority(row, k)
            yield f"MIRT-Router K{k}", self.sequential(row, ranked, k, False)
            yield f"EARS random K{k}", self.sequential(row, drawn, k, True)
            yield f"EARS ranked K{k}", self.sequential(row, ranked, k, True)
            for threshold in THRESHOLDS:
                yield f"Weighted Vote t{threshold} K{k}", self.weighted(row, k, threshold)


def vote_weights(profiling):
    """Log-likelihood ratio of each stance of each agent and the reliability of its answers, with add-one counts on the
    profiling stances without records."""
    counts = np.ones((AGENTS, 2, 3))
    correct, answered = np.ones(AGENTS), np.full(AGENTS, 2.)
    for r in profiling:
        if r["session"]:
            continue
        counts[r["agent"], int(not r["answerable"]), r["stance"]] += 1
        if r["stance"] == 0:
            answered[r["agent"]] += 1
            correct[r["agent"]] += bool(r["answerable"] and r["correct"])
    rates = np.log(counts / counts.sum(2, keepdims=True))
    return rates[:, 1] - rates[:, 0], np.log(correct / (answered - correct))


def first_answer_and_approval(row):
    """First Answer delivers the first answer in a random order. All-Approve delivers it if the other agents, asked one
    after another up to K, all approve it."""
    taken = row["answered_at"]
    for k in range(1, AGENTS + 1):
        asked = min(k, len(row["usd"]))
        delivers = taken is not None and taken <= k
        charge = sum(row["usd"][:asked])
        yield f"First Answer K{k}", (delivers, delivers and row["correct"], charge, asked)
        votes = row["votes"][:max(0, k - taken)] if delivers else []
        rejected = next((i for i, (approve, _) in enumerate(votes) if not approve), None)
        if rejected is not None:
            votes = votes[:rejected + 1]
        approved = delivers and rejected is None
        yield f"All-Approve K{k}", (approved, approved and row["correct"], charge + sum(u for _, u in votes),
                                    asked + len(votes))


def mmaqa(row):
    """MM-AQA delivers an answer that the Verifier approves with a confidence above the threshold. MAS-Itr is also
    scored after one and two rounds."""
    for name, limit in MMAQA.items():
        for rounds in range(1, limit + 1):
            used = row["runs"][name][:rounds]
            last = used[-1]
            for threshold in range(5):
                delivers = (last["decision"] == "APPROVE" and last["answer"] == "PROVED"
                            and last["confidence"] > threshold)
                yield (f"MM-AQA {name} R{rounds} t{threshold}",
                       (delivers, delivers and last["correct"], sum(r["usd"] for r in used), sum(r["calls"] for r in used)))
