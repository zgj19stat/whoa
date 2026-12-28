"""Stage 1 on ProloNg: profiles, recalibration, path features and the likelihood ratios of the reviews (Appendix C.2).

`estimate` takes the recorded profiling observations of `records/prolong/profiling/`:
stances        task, pair, answerable, agent, session, shown, stance, correct, features, claim_status
claim_reviews  task, answerable, author, checker, result, truth (checker = author: the author's own decision)
formal_reviews task, answerable, agent, result, correct
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import random

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp

from .policy import CONDITIONS, Model, Strategy, Task, author_law, claim_law, counts_of, covariates, log_odds, reviewer_law

SEED, FOLDS, REPLAYS = 20261227, 5, 20


def draw(*key):
    return int(hashlib.sha256("|".join(map(str, (SEED, *key))).encode()).hexdigest()[:12], 16)


# ---------- profiles ----------
def aggregate(rows, agents):
    tasks = {t: j for j, t in enumerate(sorted({r["task"] for r in rows if r["answerable"]}))}
    shape = len(tasks), agents, len(CONDITIONS)
    abstained, shown = np.zeros(shape), np.zeros(shape)
    correct, graded = np.zeros(shape[:2]), np.zeros(shape[:2])
    answerable, unanswerable = (np.zeros((agents, len(CONDITIONS), 3), int) for _ in range(2))
    for r in rows:
        m, c, d = r["agent"], CONDITIONS.index(tuple(r["shown"])), r["stance"]
        if not r["answerable"]:
            unanswerable[m, c, d] += 1
            continue
        j = tasks[r["task"]]
        answerable[m, c, d] += 1
        shown[j, m, c] += 1
        abstained[j, m, c] += d > 0
        if r["correct"] is not None:
            graded[j, m] += 1
            correct[j, m] += r["correct"]
    return abstained, shown, correct, graded, answerable, unanswerable


def objective(data, nodes, agents):
    """Negative marginal log-likelihood of the answerable tasks and its gradient. The answers of one agent on one task
    follow a beta-binomial distribution, whose log-concentration is the last parameter."""
    x = np.linspace(-12., 12., nodes)
    log_w = -x * x / 2
    log_w -= logsumexp(log_w)
    design = np.asarray(CONDITIONS)
    abstained, shown, correct, graded = data[:4]
    abstained, shown = (v.reshape(len(v), -1) for v in (abstained, shown))
    k = np.arange(max(1, int(graded.max())))

    def steps(z):
        return (z[:, :, None] > k).reshape(len(correct), -1).astype(float)
    counts = np.stack([steps(correct), steps(graded - correct), -steps(graded)], axis=1).reshape(len(correct), -1)

    def loss(p):
        theta, tau, k1, k0, kw = p[:5 * agents].reshape(5, agents)
        nu, alpha, h = np.exp(p[5 * agents:])
        b = nu * x[:, None]
        u = theta - b
        v = (alpha * b + np.repeat(tau - theta, len(design)) + (np.stack([k1, k0, kw], axis=1) @ design.T).ravel())
        q, qc = expit(u), expit(-u)
        hq, hn = h * q[:, :, None], h * qc[:, :, None]
        good, bad = np.log(hq + k), np.log(hn + k)
        good[:, :, 0] = p[-1] - np.logaddexp(0, -u)
        bad[:, :, 0] = p[-1] - np.logaddexp(0, u)
        both = np.broadcast_to(np.log(h + k), good.shape)
        terms = (log_w + abstained @ v.T - shown @ np.logaddexp(0, v).T
                 + counts @ np.stack([good, bad, both], axis=1).reshape(nodes, -1).T)
        marginal = logsumexp(terms, axis=1)
        posterior = np.exp(terms - marginal[:, None])
        dr = (posterior.T @ abstained - (posterior.T @ shown) * expit(v)).reshape(nodes, agents, len(design))
        da, dc = dr.sum(2), dr.sum(0)
        fp, fn = hq / (hq + k), hn / (hn + k)
        co = (posterior.T @ counts).reshape(nodes, 3, agents, len(k))
        up, down = co[:, 0] * fp, co[:, 1] * fn
        dy = up.sum(2) * qc - down.sum(2) * q
        gradient = np.r_[(dy - da).sum(0), da.sum(0), (dc @ design).T.ravel(), ((alpha * da - dy) * b).sum(),
                         (alpha * da * b).sum(), (up + down + co[:, 2] * (h / (h + k))).sum()]
        return -marginal.sum(), -gradient
    return loss


def fit_profile(rows, agents):
    data = aggregate(rows, agents)
    abstained, shown, correct, graded, a, u = data
    eps = np.clip(u[:, :, 0].sum(1) / u.sum((1, 2)), .01, .99)
    eta = np.clip(np.array([a[:, :, 1].sum() / a[:, :, 1:].sum(), u[:, :, 2].sum() / u[:, :, 1:].sum()]), .01, .99)
    theta = np.clip(logit((correct.sum(0) + .5) / (graded.sum(0) + 1)), -4.5, 4.5)
    tau = theta + logit((abstained.sum((0, 2)) + .5) / (shown.sum((0, 2)) + 1))
    bounds = ([(-5., 5.)] * agents + [(-5., 12.)] * agents + [(-5., 5.)] * (3 * agents)
              + [(np.log(.1), np.log(5)), (np.log(.05), np.log(20)), (-8., 9.)])
    starts = [np.zeros(5 * agents + 3)] + [
        np.r_[theta, tau, np.zeros(3 * agents), np.log(scale), h]
        for scale, h in (([1.5, 2.], -1.), ([4.9, .45], 2.), ([1., 4.], -1.), ([.3, 8.], 0.))]
    settings = dict(method="L-BFGS-B", jac=True, bounds=bounds, options=dict(ftol=1e-13, gtol=1e-6, maxiter=1500))
    coarse = objective(data, 401, agents)
    fits = [minimize(coarse, np.clip(s, *np.array(bounds).T), **settings) for s in starts]
    best = minimize(objective(data, 801, agents), min((f for f in fits if f.success), key=lambda f: f.fun).x, **settings)
    assert best.success, best.message
    p = best.x
    names = ("theta", "tau", "kappa1", "kappa0", "kappaw")
    return dict(zip(names, p[:5 * agents].reshape(5, agents).tolist())) | dict(
        nu=float(np.exp(p[-3])), alpha=float(np.exp(p[-2])), eps=eps.tolist(), eta0=float(eta[0]), eta1=float(eta[1]),
        rho=.5, loss=float(best.fun))


# ---------- cross-fitting ----------
def folds_of(rows):
    """Five folds by pair, spread over the depths."""
    pairs = sorted({r["pair"] for r in rows}, key=lambda p: (p.split("_d")[1].split("_")[0], draw("fold", p)))
    return {p: i % FOLDS for i, p in enumerate(pairs)}


def replay(job):
    """Replay the held-out tasks: each stance is drawn from the recorded sessions whose displayed counts are closest."""
    profile, recalibration, rows, agents = job
    policy = Strategy(dict(profile=profile, ab=recalibration), cost=.02, stance_only=True)
    recorded, decided, out = defaultdict(list), {}, []
    for r in rows:
        recorded[r["task"], r["agent"]].append(r)
    for name in sorted({r["task"] for r in rows}):
        for repeat in range(REPLAYS):
            generator = random.Random(f"{SEED}|replay|{name}|{repeat}")
            task, m, path = Task(agents), generator.randrange(agents), []
            while True:
                want = counts_of([d for _, d in task.history])
                pool = recorded[name, m]
                far = [sum(abs(a - b) for a, b in zip(want, r["shown"])) for r in pool]
                row = generator.choice([r for r, f in zip(pool, far) if f == min(far)])
                policy.stance(task, m, row["stance"])
                path.append(policy.model.state(task.history)[1])
                if task.history not in decided:
                    decided[task.history] = policy.decide(task)[:2]
                action, m = decided[task.history]
                if action != "stance":
                    break
            out.append((pool[0]["answerable"], path))
    return out


def recalibrate(paths):
    """Logistic regression of "unanswerable" on the held-out log-odds, with equal weight per replay."""
    z = np.array([log_odds(v) for _, path in paths for v in path])
    y = np.array([float(not answerable) for answerable, path in paths for _ in path])
    w = np.array([1 / len(path) for _, path in paths for _ in path])

    def loss(c):
        e = c[0] * z + c[1]
        residual = (expit(e) - y) * w
        return np.dot(w, np.logaddexp(0, e) - y * e) / w.sum(), np.array([residual @ z, residual.sum()]) / w.sum()
    best = minimize(loss, [1., 0.], jac=True, method="BFGS", options=dict(gtol=1e-9))
    assert np.abs(best.jac).max() < 1e-6, best.message
    return tuple(map(float, best.x))


def fit_offset(x, y, offset, agents):
    """Logistic regression with an offset, a unit penalty and a free intercept."""
    penalty = np.r_[0, np.ones(x.shape[1] - 1)]

    def loss(b):
        e = offset + x @ b
        return np.logaddexp(0, e).sum() - y @ e + .5 * (penalty * b) @ b, x.T @ (expit(e) - y) + penalty * b
    best = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=3000))
    assert best.success, best.message
    return best.x.tolist()


def fit_path_features(rows, models, folds, agents):
    answers = [r for r in rows if r["stance"] == 0]
    x = np.array([covariates(r["features"], r["agent"], agents) for r in answers])
    offset = np.array([models[folds[r["pair"]]].offsets(r["agent"], r["shown"]) for r in answers])
    answerable = np.array([r["answerable"] for r in answers], bool)
    correct = np.array([float(r["correct"]) for r in answers if r["answerable"]])
    return dict(z=fit_offset(x, (~answerable).astype(float), offset[:, 0], agents),
                correct=fit_offset(x[answerable], correct, offset[answerable, 1], agents))


def path_feature_support(rows, agents):
    """Path features seen on the profiling tasks and their shares on answerable (A) and unanswerable (U) tasks."""
    out = {}
    for m in range(agents):
        seen = {z: Counter(tuple(r["features"]) for r in rows
                           if r["stance"] == 0 and r["agent"] == m and r["answerable"] == z) for z in (True, False)}
        every = seen[True] + seen[False] or Counter(tuple(r["features"]) for r in rows if r["stance"] == 0)
        seen = {z: c or every for z, c in seen.items()}
        out[str(m)] = [dict(x=x, A=seen[True][x] / sum(seen[True].values()), U=seen[False][x] / sum(seen[False].values()))
                       for x in sorted(set(seen[True]) | set(seen[False]))]
    return out


def estimate(stances, claim_reviews, formal_reviews, agents):
    folds = folds_of(stances)

    def part(f, held_out):
        return [r for r in stances if (folds[r["pair"]] == f) == held_out]
    with ProcessPoolExecutor(FOLDS + 1) as pool:
        jobs = [stances] + [part(f, False) for f in range(FOLDS)]
        profile, *fold_profiles = pool.map(fit_profile, jobs, [agents] * len(jobs))
        paths = [p for x in pool.map(replay, [(fold_profiles[f], (1., 0.), part(f, True), agents)
                                              for f in range(FOLDS)]) for p in x]
    models = [Model(p) for p in fold_profiles]
    claims = [dict(author=r["agent"], answerable=r["answerable"], truth=r["claim_status"])
              for r in stances if r["claim_status"]]
    others = [r for r in claim_reviews if r["checker"] != r["author"]]
    authors = [r for r in claim_reviews if r["checker"] == r["author"]]
    return dict(profile=profile, ab=recalibrate(paths), fit=fit_path_features(stances, models, folds, agents),
                support=path_feature_support(stances, agents),
                law=dict(N=claim_law(claims, others, agents), O=author_law(authors, agents)),
                reviewers=reviewer_law(formal_reviews, agents))
