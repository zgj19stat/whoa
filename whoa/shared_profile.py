"""One profile shared by the six agents: the constrained Stage 1 fit and the deployed policy without agent identity.

The released policy resolves ties by agent index. With a shared profile, all agents that have not yet been asked have
the same expected gain, so an index rule would always favor the first agent. SharedStrategy resolves ties by a random
agent order drawn once per repeat and task.
"""
import random

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, xlogy
from scipy.stats import chi2

from .claims import target
from .profiling import aggregate, fit as fit_per_agent, objective
from .screen import first_screen
from .strategy import Strategy, end, gain

SHARED = ("theta", "tau", "kappa1", "kappa0", "kappaw", "eps")
TIE = 1e-9


def negative_loglik(profile, rows, models):
    """Negative log-likelihood of the profiling observations. The terms of eta0 and eta1, which the two fits have in common, are omitted."""
    data = aggregate(rows, models)
    u = data[5]
    # The correlation is not part of a released profile, so it is profiled out here.
    head = np.r_[tuple(np.asarray(profile[k]) for k in SHARED[:5])]
    dense = objective(data, 801)

    def loss(h):
        value, grad = dense(np.r_[head, np.log([profile["nu"], profile["alpha"]]), h])
        return value, grad[-1:]
    best = minimize(loss, [-1.], jac=True, method="L-BFGS-B", bounds=[(-8., 9.)], options=dict(ftol=1e-13, gtol=1e-6))
    take, total, eps = u[:, :, 0].sum(1), u.sum((1, 2)), np.asarray(profile["eps"])
    return float(best.fun - (xlogy(take, eps) + xlogy(total - take, 1 - eps)).sum())


def fit(rows, models):
    """Maximum likelihood with theta, tau, kappa1, kappa0, kappaw and eps constrained equal over the six agents."""
    data = aggregate(rows, models)
    refused, counts, correct, graded, a, u = data
    lo, hi = .01, .99
    eps = float(np.clip(u[:, :, 0].sum() / u.sum(), lo, hi))
    eta = np.clip([a[:, :, 1].sum() / a[:, :, 1:].sum(), u[:, :, 2].sum() / u[:, :, 1:].sum()], lo, hi)
    tie = np.zeros((33, 8))
    for k in range(5):
        tie[6 * k:6 * k + 6, k] = 1
    tie[30:, 5:] = np.eye(3)

    def tied(nodes):
        loss = objective(data, nodes)

        def constrained(p):
            value, grad = loss(tie @ p)
            return value, tie.T @ grad
        return constrained
    t = float(logit((correct.sum() + .5) / (graded.sum() + 1)))
    tau = t + float(logit((refused[:, :, 0].sum() + .5) / (counts[:, :, 0].sum() + 1)))
    bounds = [(-5., 5.)] * 5 + [(np.log(.1), np.log(5)), (np.log(.05), np.log(20)), (-8., 9.)]
    starts = [np.zeros(8)] + [np.r_[t, tau, 0, 0, 0, np.log(scale), h] for scale, h in (([1.5, 2.], -1.), ([4.9, .45], 2.), ([1., 4.], -1.))]
    options = dict(ftol=1e-13, gtol=1e-6, maxiter=700)
    fits = [minimize(tied(401), np.clip(s, *np.array(bounds).T), method="L-BFGS-B", jac=True, bounds=bounds, options=options)
            for s in starts]
    winner = min((f for f in fits if f.success), key=lambda f: f.fun)
    final = minimize(tied(801), winner.x, method="L-BFGS-B", jac=True, bounds=bounds, options=options)
    step = np.clip(final.x - final.jac, *np.array(bounds).T) - final.x
    assert final.success or np.abs(step).max() < 1e-4, final.message
    p = final.x
    return dict({k: [float(p[i])] * 6 for i, k in enumerate(SHARED[:5])}, eps=[eps] * 6, nu=float(np.exp(p[5])),
                alpha=float(np.exp(p[6])), eta0=float(eta[0]), eta1=float(eta[1]), rho=.5)


def likelihood_ratio(rows, models):
    """Shared against per-agent profiles: 25 constraints on the answerable side and 5 on eps."""
    statistic = 2 * (negative_loglik(fit(rows, models), rows, models) - negative_loglik(fit_per_agent(rows, models), rows, models))
    return dict(statistic=statistic, constraints=30, p=float(chi2.sf(statistic, 30)))


class SharedStrategy(Strategy):
    """Strategy whose ties are resolved by a random agent order per repeat and task instead of the agent index."""
    def __init__(self, profile, ab, fit, law, reviewers, repeat):
        super().__init__(profile, ab, fit, law, reviewers)
        self.repeat = repeat
        self.orders = {}

    def rank(self, s):
        key = s["record_id"]
        if key not in self.orders:
            order = list(range(6))
            random.Random(f"shared-profile-order-r{self.repeat:02}-{key}").shuffle(order)
            self.orders[key] = {m: i for i, m in enumerate(order)}
        return self.orders[key]

    def reviewer_order(self, s):
        return sorted(self.reviewers["ranking"], key=self.rank(s).get)

    def best_agent(self, s, values):
        if not values:
            return None
        top = max(values.values())
        return min((m for m, v in values.items() if v >= top - TIE), key=self.rank(s).get)

    def best_question(self, s, available):
        """Among tied questions, keep the first kind and target, then follow the random agent order."""
        if not available:
            return 0., None, None, None
        top = max(a[0] for a in available)
        tied = [a for a in available if a[0] >= top - TIE]
        same = [a for a in tied if a[1] == tied[0][1] and a[3] is tied[0][3]]
        _, kind, m, t = min(same, key=lambda a: self.rank(s)[a[2]])
        return top, kind, m, t

    def information(self, s, pi, m):
        w, _, _ = self.base.state(s["history"])
        display = [d for _, d in s["history"]]
        a, u = self.base.probs(m, tuple(display.count(i) for i in (1, 2, 0)))
        ma = (1 - pi) * (a @ w)
        mu = pi * u
        mass = ma + mu
        return float((ma * np.log(ma / mass / (1 - pi)) + mu * np.log(mu / mass / pi)).sum())

    def decide(self, s, eps):
        """Strategy.decide with the three choices among agents replaced by best_agent and best_question."""
        linear, qs, irt = self.values(s)
        pi = float(expit(linear))
        who = self.best_agent(s, qs)
        best = qs.get(who, 0.)
        force = self.force_model(s)
        forced = force is not None and (who is None or irt[force] > best)
        chosen, best = (force, irt[force]) if forced else (who, best)
        value = max(0., gain(pi, best))
        default = ("mark" if pi >= .9 else ("force" if forced else "answer")
                   if chosen is not None and gain(pi, best) >= 0 else "review")
        reviewer = (s["review"] or {}).get("model")
        available = [(self.ordinary_value(s, m, pi) - value, "stance", m, None)
                     for m in range(6) if s["counts"][m] == 0 and reviewer != m]
        candidate = s["candidates"].get(who)
        targets = [target("T1" if candidate else "T3", v, candidate["visit"] if candidate else None)
                   for v in s["visits"] if (v["statement"] or {}).get("missing")]
        if candidate and candidate["weak"]:
            targets.append(target("T2", candidate["visit"], candidate["visit"], candidate["weak"]))
        for t in targets:
            if self.key(t) in s["checked"]:
                continue
            available += [(self.claim_value(s, t, m, pi, qs) - value, "claim", m, t) for m in range(6)
                          if s["counts"][m] < 2 and (t["kind"] != "T3" or not s["counts"][m]) and reviewer != m]
        voi, kind, m, t = self.best_question(s, available)
        event = dict(pi=pi, default=default, default_model=chosen, value=float(value), voi=float(voi),
                     default_answer=s["candidates"][chosen]["visit"]["statement"]["answer"] if default == "answer" else None)
        if s["review"]:
            kind = None
            if default == "review":
                unused = tuple(i for i, n in enumerate(s["counts"]) if not n and i != reviewer)
                if unused and self.reachable(s, s["history"], unused):
                    m = self.best_agent(s, {i: self.information(s, pi, i) for i in unused})
                    kind, t = "stance", None
        if kind and (voi > eps or s["review"]):
            event.update(action=kind, model=m, target=t["id"] if t else None)
            s["decisions"].append(event)
            return kind, m, t
        event.update(action=default, model=chosen)
        s["decisions"].append(event)
        if default == "mark":
            end(s, "mark", "posterior_mark")
        elif default == "answer":
            c = s["candidates"][chosen]
            if (len(s["visits"]) == 1 and c["visit"]["id"] == s["visits"][0]["id"] and not s["review"]
                    and first_screen(c["visit"]["statement"])["send"]):
                s["first_screen"] = chosen
                return "review", None, None
            self.deliver(s, chosen)
        elif default == "review" and s["review"]:
            end(s, "withhold", "post_review_withhold")
        return default, chosen, None
