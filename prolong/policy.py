"""WHOA on ProloNg: the profile model, the likelihood ratios and the decisions of Stage 2 (Appendix C.2).

The model and the rules are those of `whoa/`, except for the parts that depend on the form of an answer: the quote
features become path features, a claim names a missing fact, and the evidence of a claim review depends on the author
of the claim and on the agent that checked it. Agents are numbered as in `prolong/parameters.json`.
"""
from functools import lru_cache
from itertools import product
import math

import numpy as np
from scipy.special import expit, logit

STANCES = ("TAKE", "CANNOT_BE_DONE", "CANNOT_DO")
VERDICTS = ("STATED", "RULE", "NOT_NEEDED", "NOT_STATED", "UNCLEAR")
DISPUTED = VERDICTS[:3]
DECISIONS = ("KEEP", "WITHDRAW", "REVISE", "UNCLEAR")
REVIEWS = ("PROVABLE", "NOT_PROVABLE", "UNRESOLVED")
# Displayed counts of CANNOT_BE_DONE, CANNOT_DO and TAKE records.
CONDITIONS = [c for c in product(range(3), repeat=3) if sum(c) <= 3]
MARK = .90


def counts_of(stances):
    return stances.count(1), stances.count(2), stances.count(0)


def log_odds(p):
    return float(logit(np.clip(p, 1e-14, 1 - 1e-14)))


def net_score(pi, correct):
    """Expected net score of delivering an answer, with c_u = 1."""
    return (1 - pi) * correct - pi


class Model:
    """Posterior from the stances alone, with the task difficulty integrated out."""

    def __init__(self, profile):
        self.p = profile
        self.agents = len(profile["theta"])
        nodes = np.linspace(-12, 12, 801)
        self.weights = np.exp(-nodes ** 2 / 2)
        self.weights /= self.weights.sum()
        self.beta = profile["nu"] * nodes
        self.correct = expit(np.array(profile["theta"])[None, :] - self.beta[:, None])
        self.probabilities = lru_cache(4096)(self._probabilities)
        self.state = lru_cache(16000)(self._state)

    def _probabilities(self, m, shown):
        """P(stance | answerable, difficulty) and P(stance | unanswerable) of agent m after the displayed records."""
        p = self.p
        abstain = expit(p["alpha"] * self.beta - p["theta"][m] + p["tau"][m] + p["kappa1"][m] * shown[0]
                        + p["kappa0"][m] * shown[1] + p["kappaw"][m] * shown[2])
        eps = p["eps"][m]
        return (np.array([1 - abstain, abstain * p["eta0"], abstain * (1 - p["eta0"])]),
                np.array([eps, (1 - eps) * (1 - p["eta1"]), (1 - eps) * p["eta1"]]))

    def _state(self, history):
        """Difficulty weights, posterior probability of "unanswerable" and answer-correctness probability per agent."""
        if not history:
            return self.weights, self.p["rho"], self.weights @ self.correct
        weights, pi, _ = self.state(history[:-1])
        m, stance = history[-1]
        answerable, unanswerable = self.probabilities(m, counts_of([d for _, d in history[:-1]]))
        weights = weights * answerable[stance]
        marginal = weights.sum()
        weights = weights / marginal
        pi = pi * unanswerable[stance] / (pi * unanswerable[stance] + (1 - pi) * marginal)
        return weights, pi, weights @ self.correct

    def offsets(self, m, shown):
        """Log-odds of "unanswerable" and of a correct path after a single answer of agent m."""
        answerable, unanswerable = self.probabilities(m, tuple(shown))
        weights = self.weights * answerable[0]
        marginal = weights.sum()
        rho = self.p["rho"]
        return [log_odds(rho * unanswerable[0] / (rho * unanswerable[0] + (1 - rho) * marginal)),
                log_odds(weights @ self.correct[:, m] / marginal)]


def covariates(features, m, agents):
    return np.r_[1., features, [float(i == m) for i in range(agents)]]


def needs_review(features):
    """A first answer is reviewed before delivery if a line is not in the program or the path does not end in a fact."""
    return features[0] < 1 or not features[3]


# ---------- likelihood ratios of claim reviews and formal reviews ----------
def shrink(counts, prior, pseudo=10):
    return (counts + pseudo * prior) / (counts.sum() + pseudo)


def ratio(unanswerable, answerable):
    return float(np.clip(unanswerable / answerable, .05, 20))


def _laws(probabilities, results, agents):
    answerable, unanswerable = probabilities[True], probabilities[False]
    return {f"{a}/{m}": {r: dict(A=float(answerable[a, m, i]), U=float(unanswerable[a, m, i]),
                                 lr=ratio(unanswerable[a, m, i], answerable[a, m, i]))
                         for i, r in enumerate(results)}
            for a in range(agents) for m in range(agents)}


def claim_law(claims, checks, agents):
    """Eq. (C.1): the share of claims of the author with each true status, times the share of each result of the
    checker given this status. The true status is graded by code on the labeled profiling tasks."""
    truths = VERDICTS[:4]
    counts = np.zeros((agents, len(truths), len(VERDICTS)))
    for row in checks:
        counts[row["checker"], truths.index(row["truth"]), VERDICTS.index(row["result"])] += 1
    pooled = counts.sum(0) + .5
    pooled /= pooled.sum(1, keepdims=True)
    read = np.array([[shrink(counts[m, t], pooled[t]) for t in range(len(truths))] for m in range(agents)])
    law = {}
    for answerable in (True, False):
        n = np.zeros((agents, len(truths)))
        for row in claims:
            n[row["author"], truths.index(row["truth"])] += row["answerable"] == answerable
        prior = n.sum(0) + .5
        prior /= prior.sum()
        law[answerable] = np.einsum("at,mto->amo", np.array([shrink(n[a], prior) for a in range(agents)]), read)
    return _laws(law, VERDICTS, agents)


def author_law(rows, agents):
    """Decision of the author of a claim, given that another agent disputed the claim."""
    law = {}
    for answerable in (True, False):
        n = np.zeros((agents, len(DECISIONS)))
        for row in rows:
            n[row["author"], DECISIONS.index(row["result"])] += row["answerable"] == answerable
        prior = n.sum(0) + .5
        prior /= prior.sum()
        law[answerable] = np.array([[shrink(n[a], prior)] * agents for a in range(agents)])
    return _laws(law, DECISIONS, agents)


def reviewer_law(rows, agents):
    """Add-one rates of the formal reviews, and the reviewers in the order of their mutual information."""
    by, information = {}, {}
    for m in range(agents):
        n = np.array([[sum(r["agent"] == m and r["answerable"] == z and r["result"] == c for r in rows)
                       for c in REVIEWS] for z in (True, False)], float)
        rates = (n + 1) / (n.sum(1, keepdims=True) + 2)
        paths = [r["correct"] for r in rows if r["agent"] == m and r["answerable"] and r["result"] == "PROVABLE"]
        by[str(m)] = dict(lr={c: ratio(rates[1, i], rates[0, i]) for i, c in enumerate(REVIEWS)},
                          correct=(sum(paths) + 1) / (len(paths) + 2), n=int(n.sum()))
        p = n / max(1, n.sum())
        q = p.sum(1, keepdims=True) * p.sum(0, keepdims=True)
        information[m] = float((p[p > 0] * np.log(p[p > 0] / q[p > 0])).sum())
    return dict(by=by, ranking=sorted(range(agents), key=lambda m: -information[m]),
                mi={str(m): v for m, v in information.items()})


# ---------- Stage 2 ----------
class Task:
    """What the Attributor knows about one task."""

    def __init__(self, agents):
        self.history = ()         # (agent, stance) in order
        self.turns = [0] * agents
        self.claims = []          # author, fact, state, verdict
        self.checks = 0
        self.answers = {}         # agent: adjustment of its correctness probability and its path features
        self.features = self.claim_evidence = self.review_evidence = 0.
        self.review = None
        self.first_answer_review = False
        self.terminal = self.delivered = None


class Strategy:
    """Router and Attributor for one MAS. `cost` is the asking cost lambda."""

    def __init__(self, parameters, cost, stance_only=False):
        self.cost, self.stance_only = cost, stance_only
        self.model = Model(parameters["profile"])
        self.agents = self.model.agents
        self.recalibration = parameters["ab"]
        self.fit = parameters.get("fit")
        self.law = parameters.get("law")
        self.reviewers = parameters.get("reviewers")
        self.support = [self._support(parameters["support"][str(m)], m) for m in range(self.agents)] if self.fit else None

    def _support(self, cells, m):
        x = np.array([covariates(cell["x"], m, self.agents) for cell in cells])
        return (np.array([cell["A"] for cell in cells]), np.array([cell["U"] for cell in cells]),
                x @ self.fit["z"], x @ self.fit["correct"])

    # ----- updates -----
    def stance(self, task, m, stance, features=None, claim=None):
        task.turns[m] += 1
        task.history += ((m, stance),)
        if stance == 0:
            x = covariates(features, m, self.agents) if self.fit else None
            task.answers[m] = dict(shift=float(x @ self.fit["correct"]) if self.fit else 0., features=features)
            if self.fit:
                task.features += float(x @ self.fit["z"])
        elif stance == 1 and claim:
            task.claims.append(dict(author=m, fact=claim, state="open", verdict=None))

    def claim_review(self, task, i, m, result, revised=None):
        claim = task.claims[i]
        by_author = m == claim["author"]
        task.turns[m] += 1
        task.checks += 1
        task.claim_evidence += math.log(self.law["O" if by_author else "N"][f"{claim['author']}/{m}"][result]["lr"])
        if by_author:
            claim["state"] = "closed"
            if result == "REVISE" and revised:
                task.claims.append(dict(author=m, fact=revised, state="open", verdict=None))
        else:
            claim.update(verdict=result, state="disputed" if result in DISPUTED else "closed")

    def formal_review(self, task, m, result, features=None):
        task.review = m
        law = self.reviewers["by"][str(m)]
        task.review_evidence = math.log(law["lr"][result])
        if result == "PROVABLE" and features is not None:   # the path of the reviewer is a candidate answer as well
            shift = log_odds(law["correct"]) - log_odds(self.values(task)[1][m])
            task.answers[m] = dict(shift=shift, features=features)
        if task.first_answer_review:
            if result == "PROVABLE":
                task.terminal, task.delivered = "answer", self.best(task, self.values(task)[1])[0]
            else:
                task.terminal = "abstain"

    # ----- values -----
    def values(self, task, history=None):
        """Log-odds of "unanswerable" with all evidence, and the answer-correctness probabilities."""
        _, raw, correct = self.model.state(task.history if history is None else history)
        slope, intercept = self.recalibration
        return (slope * log_odds(raw) + intercept + task.features + task.claim_evidence + task.review_evidence, correct)

    def best(self, task, correct, extra=None):
        """Best candidate answer: agent, correctness probability and whether it has to be asked for a forced answer."""
        given = {m: float(expit(log_odds(correct[m]) + answer["shift"])) for m, answer in task.answers.items()}
        if given:
            k = max(given, key=lambda m: (given[m], -m))
            return k, given[k], False
        seen = {m for m, _ in task.history} | ({extra} if extra is not None else set())
        if not seen:
            return None, 0., False
        k = max(seen, key=lambda m: (correct[m], -m))
        return k, float(correct[k]), True

    def stance_value(self, task, m, pi):
        """Expected value of closing the task after a stance of agent m."""
        weights, _, _ = self.model.state(task.history)
        answerable, unanswerable = self.model.probabilities(m, counts_of([d for _, d in task.history]))
        answerable = answerable @ weights
        value = 0.
        for stance in range(3):
            line, correct = self.values(task, task.history + ((m, stance),))
            _, best, forced = self.best(task, correct, m)
            if stance == 0 and forced:
                best = 0.
            if stance or not self.support:
                if stance == 0:
                    best = max(best, correct[m])
                probability = answerable[stance] * (1 - pi) + unanswerable[stance] * pi
                value += probability * max(0., net_score(expit(line), best))
            else:   # average over the path features of the profiling answers
                seen_a, seen_u, shift_pi, shift_correct = self.support[m]
                probability = seen_a * answerable[0] * (1 - pi) + seen_u * unanswerable[0] * pi
                own = expit(log_odds(correct[m]) + shift_correct)
                value += float(probability @ np.maximum(0., net_score(expit(line + shift_pi), np.maximum(best, own))))
        return value

    def claim_value(self, claim, m, pi, best):
        law = self.law["O" if m == claim["author"] else "N"][f"{claim['author']}/{m}"]
        return sum(((1 - pi) * r["A"] + pi * r["U"])
                   * max(0., net_score(float(expit(log_odds(pi) + math.log(r["lr"]))), best)) for r in law.values())

    # ----- decisions -----
    def decide(self, task):
        """Next action as (action, agent, claim), after Eqs. (8) and (9)."""
        line, correct = self.values(task)
        pi = float(expit(line))
        k, best, forced = self.best(task, correct)
        now = max(0., net_score(pi, best))
        options = []
        if task.review is None:
            options += [(self.stance_value(task, m, pi) - now, "stance", m, None)
                        for m in range(self.agents) if not task.turns[m]]
            if not self.stance_only:
                checked = {c["fact"] for c in task.claims if c["verdict"]}
                for i, claim in enumerate(task.claims):
                    author = claim["author"]
                    if claim["state"] == "open" and claim["fact"] not in checked:
                        options += [(self.claim_value(claim, m, pi, best) - now, "claim", m, i)
                                    for m in range(self.agents) if m != author and task.turns[m] < 2]
                    if claim["state"] == "disputed" and task.turns[author] < 2:
                        options.append((self.claim_value(claim, author, pi, best) - now, "claim", author, i))
        gain, action, m, i = max(options, key=lambda o: o[0], default=(0., None, None, None))
        if action and gain > self.cost:
            return action, m, i
        if pi >= MARK:
            task.terminal = "abstain"
            return "abstain", None, None
        if k is not None and net_score(pi, best) >= 0:
            if forced:
                return "forced", k, None
            features = task.answers[k]["features"]
            if (task.review is None and len(task.history) == 1 and not task.checks
                    and features is not None and needs_review(features)):
                task.first_answer_review = True
                return "review", self.reviewer(task), None
            task.terminal, task.delivered = "answer", k
            return "answer", k, None
        if task.review is not None:
            task.terminal = "abstain"
            return "abstain", None, None
        return "review", self.reviewer(task), None

    def reviewer(self, task):
        """Best ranked agent that has not worked on the task."""
        return next((m for m in self.reviewers["ranking"] if not task.turns[m]), None) if self.reviewers else None
