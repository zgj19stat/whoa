"""Online variant of WHOA (Appendix B.5): every Stage 1 quantity re-estimated from deployment feedback.

Feedback concerns the decision of the MAS on a closed task. At the medium level (Table B.8):
  * the MAS abstained (mark, withhold)   -> whether the abstention was right, i.e. Z_j is revealed;
  * the MAS delivered, judged correct    -> Z_j = 0 and the delivered answer is correct;
  * the MAS delivered, judged wrong      -> Z_j unknown: unanswerable, or answerable with a wrong answer;
  * technical failure, no valid candidate -> no feedback.
whoa/online_feedback.py gives the strong and weak levels. Z_j is the latent variable of EM where the feedback does not
reveal it. The E-step computes w_j = P(Z_j = 1 | stances, feedback) under the profile model (Eqs. 1 and 2 of the
paper). The M-step maximizes the expected complete-data log-likelihood plus a weak prior centred on the cold start.
In the M-step the unanswerable part (eps, eta1) and eta0 have closed forms (weighted counts, as in whoa.profiling.fit
with known labels). theta, tau, kappa, nu and alpha are fitted numerically on the answerable part, integrating the
difficulty beta on a normal grid.

The other Stage 1 coefficients are fitted on the same feedback with the weights w_j, using values computed when
each task ran (with parameters fitted only on earlier tasks, so they are held-out values by construction):
  recalibration (a, b)  weighted logistic regression of Z on logit(raw pi at closing), as whoa.profiling.r1_fit;
  feature fits          weighted whoa.features.fit_offset on TAKE stances (z: all; correct: graded delivered answers);
  takes support         feature-cell frequencies by side and agent, shrunk to the pooled frequencies;
  formal reviewers      whoa.profiling.estimate on deployment reviews (likelihood ratios, correctness, MI ranking);
  claim checks          the response-law fields of whoa.response_law.build from deployment checks, shrunk to the pool.

The deployment harness that collects the task records is not part of this release. The per-wave estimates of every
run are in records/online/<setting>/rNN-parameters.jsonl.gz.
"""
import math
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit, log_expit, logsumexp, logit

M = 6
REVIEWERS = (0, 3, 4, 1)
CATEGORIES = ('SUPPORT', 'NEW', 'MISSING', 'UNCLEAR')
OWNER = ('O_KEEP_Q', 'O_KEEP_N', 'O_WITHDRAW', 'O_REVISE')
NEW = ('N_STATED', 'N_NOT', 'N_UNCLEAR')
COLD = dict(theta=[1.] * M, tau=[0.] * M, kappa1=[0.] * M, kappa0=[0.] * M, kappaw=[0.] * M, nu=1., alpha=1.,
            group_correlation=.5, eps=[.25] * M, eta0=.5, eta1=.5, rho=.5)
PRIOR_SD = dict(theta=2., tau=2., kappa=1., log_nu=1., log_alpha=1.)
PSEUDO = 2.  # Beta pseudo-observations for eps, eta and rho, centred on the cold start
BOUNDS = [(-5., 5.)] * (5 * M) + [(math.log(.1), math.log(5)), (math.log(.05), math.log(20))]
GRID = 201
X0 = [1., 1, 1, 0, 1]  # a placeholder feature cell for the cold start (all feature coefficients are 0 then)
MIN_ROWS = 30


def cold_start():
    return dict(profile=dict(COLD), ab=[1., 0.], fit=dict(z=[0.] * 12, correct=[0.] * 12),
                law=dict(claims=neutral_claims(), takes={str(m): [dict(x=X0, A=1., U=1.)] for m in range(M)}),
                reviewers=neutral_reviewers())


def neutral_claims():
    out = {}
    for typ in ('T1', 'T2', 'T3'):
        for role, cats in (('O', OWNER), ('N', NEW)):
            if typ == 'T3' and role == 'O':
                continue
            for m in range(M):
                p = 1 / len(cats)
                out[f'{typ}/{role}/{m}'] = {c: dict(candidate_q=dict(A=[.5], U=[.5]), A=p, U=p, lr=1., A_wrong=p, A_right=p,
                                                    q=.5, added=dict(A=0., U=0.), center=0., counts=dict(A=0, U=0), known=0)
                                            for c in cats}
    return out


def neutral_reviewers():
    by = {str(m): dict(lr={c: 1. for c in CATEGORIES}, correctness=dict(SUPPORT=.5, NEW=.5), mutual_information_nats=0.,
                       counts=dict(A={}, U={}), correctness_counts={}) for m in REVIEWERS}
    return dict(by_reviewer=by, ranking=list(REVIEWERS), fallback_all_stops=True, reviews=0)


# --------------------------------------------------------------------------- feedback rows

def display_counts(history, k):
    disp = [d for _, d in history[:k]]
    return disp.count(1), disp.count(2), disp.count(0)


def modeled_answer(s):
    """(agent, True) if the delivered answer is an ordinary or forced answer of an agent of the MAS, else (None, False)."""
    if s['terminal'] != 'answer':
        return None, False
    origin = s.get('origin')
    if origin in ('TAKE', 'FORCED', 'SUPPORT', 'O_KEEP_Q', 'O_KEEP_N'):
        return s['picked'], True
    return None, False


def feedback(s):
    """Feedback of a closed task: dict(z=0/1/None, y=True/False/None) or None for no feedback."""
    t = s['terminal']
    if t in ('mark', 'withhold'):
        return dict(z=int(s['side'] == 'U'), y=None)
    if t == 'answer':
        if s.get('correct') is True:
            return dict(z=0, y=True)
        return dict(z=None, y=False)
    return None


class Data:
    """Stances and graded answers of the tasks with feedback, as arrays for the likelihood."""
    def __init__(self, tasks):
        self.tasks = tasks
        st = [(j, m, *display_counts(t['history'], k), int(d > 0), int(d == 1), d)
              for j, t in enumerate(tasks) for k, (m, d) in enumerate(t['history'])]
        a = np.array(st, float).reshape(-1, 8)
        self.j = a[:, 0].astype(int); self.m = a[:, 1].astype(int); self.V = a[:, 2:5]
        self.A = a[:, 5]; self.S = a[:, 6]; self.d = a[:, 7].astype(int)
        ys = [(j, t['answerer'], float(t['fb']['y'])) for j, t in enumerate(tasks) if t['answerer'] is not None]
        b = np.array(ys, float).reshape(-1, 3)
        self.yj = b[:, 0].astype(int); self.ym = b[:, 1].astype(int); self.y = b[:, 2]
        J = len(tasks)
        self.Ms = csr_matrix((np.ones(len(self.j)), (self.j, np.arange(len(self.j)))), shape=(J, len(self.j)))
        self.My = csr_matrix((np.ones(len(self.yj)), (self.yj, np.arange(len(self.yj)))), shape=(J, len(self.yj)))
        self.z = np.array([np.nan if t['fb']['z'] is None else t['fb']['z'] for t in tasks])
        self.extra_wrong = np.array([t['answerer'] is None and t['fb']['z'] is None for t in tasks])
        self.other_q = np.array([t.get('other_q', .5) for t in tasks])
        self.x, self.lw = grid(GRID)


def grid(n):
    x = np.linspace(-12., 12., n)
    lw = -x * x / 2
    return x, lw - logsumexp(lw)


def pack(p):
    return np.r_[p['theta'], p['tau'], p['kappa1'], p['kappa0'], p['kappaw'], math.log(p['nu']), math.log(p['alpha'])]


def unpack(v, p):
    q = dict(p)
    for i, k in enumerate(('theta', 'tau', 'kappa1', 'kappa0', 'kappaw')):
        q[k] = [float(x) for x in v[i * M:(i + 1) * M]]
    q['nu'], q['alpha'] = float(math.exp(v[5 * M])), float(math.exp(v[5 * M + 1]))
    return q


def answerable_terms(D, v):
    """Per-task log of the integrand of L0^Y on the grid, and the pieces for the gradient."""
    th, ta, k1, k0, kw = v[:5 * M].reshape(5, M)
    nu, al = math.exp(v[5 * M]), math.exp(v[5 * M + 1])
    b = nu * D.x
    lin = -th[D.m] + ta[D.m] + k1[D.m] * D.V[:, 0] + k0[D.m] * D.V[:, 1] + kw[D.m] * D.V[:, 2]
    eta = al * b[None, :] + lin[:, None]
    ls = np.where(D.A[:, None] > 0, log_expit(eta), log_expit(-eta))
    u = th[D.ym][:, None] - b[None, :]
    ly = np.where(D.y[:, None] > 0, log_expit(u), log_expit(-u))
    T = D.lw[None, :] + D.Ms @ ls + D.My @ ly
    return T, eta, u, b, nu, al


def answerable_loss(v, D, a, center):
    T, eta, u, b, nu, al = answerable_terms(D, v)
    marg = logsumexp(T, axis=1)
    post = np.exp(T - marg[:, None]) * a[:, None]
    gs = post[D.j] * (D.A[:, None] - expit(eta))  # d/d eta of each stance term
    gy = post[D.yj] * (D.y[:, None] - expit(u))
    g = np.zeros_like(v)
    rs, ry = gs.sum(1), gy.sum(1)
    np.add.at(g, D.m, -rs)                 # theta
    np.add.at(g, D.ym, ry)                 # theta, answers
    np.add.at(g, M + D.m, rs)              # tau
    for i in range(3):
        np.add.at(g, (2 + i) * M + D.m, rs * D.V[:, i])
    g[5 * M] = nu * ((gs * al * D.x[None, :]).sum() - (gy * D.x[None, :]).sum())
    g[5 * M + 1] = al * (gs * b[None, :]).sum()
    nll = -(a * marg).sum()
    grad = -g
    pen, dpen = prior(v, center)
    return nll + pen, grad + dpen


def prior(v, center):
    sd = np.r_[np.full(M, PRIOR_SD['theta']), np.full(M, PRIOR_SD['tau']), np.full(3 * M, PRIOR_SD['kappa']),
               PRIOR_SD['log_nu'], PRIOR_SD['log_alpha']]
    d = (v - center) / sd
    return .5 * (d * d).sum(), d / sd


def unanswerable_loglik(D, p):
    """Per-task log L1 (no display effect on the unanswerable side)."""
    eps = np.asarray(p['eps']); e = eps[D.m]
    l = np.where(D.A > 0, np.log1p(-e) + np.where(D.S > 0, math.log(1 - p['eta1']), math.log(p['eta1'])), np.log(e))
    return D.Ms @ l


def eta0_loglik(D, p):
    l = np.where(D.A > 0, np.where(D.S > 0, math.log(p['eta0']), math.log(1 - p['eta0'])), 0.)
    return D.Ms @ l


def posterior_u(D, p, v):
    """w_j = P(Z_j = 1 | data); 0/1 where Z is revealed."""
    T, *_ = answerable_terms(D, v)
    l0 = logsumexp(T, axis=1) + eta0_loglik(D, p) + np.where(D.extra_wrong, np.log1p(-D.other_q), 0.)
    l1 = unanswerable_loglik(D, p)
    lr = l1 - l0 + math.log(p['rho']) - math.log(1 - p['rho'])
    w = expit(lr)
    return np.where(np.isnan(D.z), w, D.z)


def fit_profile(tasks, start, max_em=40, tol=1e-6):
    """EM for the profile; returns (profile, diagnostics)."""
    if not tasks:
        return dict(start), dict(tasks=0)
    D = Data(tasks)
    p = dict(start)
    center = pack(COLD)
    v = np.clip(pack(p), *np.array(BOUNDS).T)
    history = []
    for it in range(max_em):
        w = posterior_u(D, p, v); a = 1 - w
        # closed forms (weighted counts + Beta pseudo-observations at the cold start)
        wu = w[D.j]; wa = a[D.j]
        take = np.bincount(D.m, wu * (1 - D.A), M); seen = np.bincount(D.m, wu, M)
        eps = np.clip((take + PSEUDO * COLD['eps'][0]) / (seen + PSEUDO), .01, .99)
        cd = (wu * D.A * (1 - D.S)).sum(); ab = (wu * D.A).sum()
        eta1 = float(np.clip((cd + PSEUDO * COLD['eta1']) / (ab + PSEUDO), .01, .99))
        cbd = (wa * D.A * D.S).sum(); aa = (wa * D.A).sum()
        eta0 = float(np.clip((cbd + PSEUDO * COLD['eta0']) / (aa + PSEUDO), .01, .99))
        rho = float(np.clip((w.sum() + PSEUDO * COLD['rho']) / (len(w) + PSEUDO), .01, .99))
        res = minimize(answerable_loss, v, args=(D, a, center), jac=True, method='L-BFGS-B', bounds=BOUNDS,
                       options=dict(maxiter=500, ftol=1e-12, gtol=1e-7))
        v = res.x
        p = unpack(v, p); p.update(eps=eps.tolist(), eta0=eta0, eta1=eta1, rho=rho)
        obj = objective(D, p, v, center)
        history.append(obj)
        if it and abs(history[-2] - obj) < tol * max(1., abs(obj)):
            break
    at = [k for k, (lo, hi), x in zip(names(), BOUNDS, v) if min(x - lo, hi - x) < 1e-5]
    return p, dict(tasks=len(tasks), stances=len(D.j), answers=len(D.yj), ambiguous=int(np.isnan(D.z).sum()),
                   em_iterations=len(history), log_posterior=history[-1], boundary=at,
                   mean_w_ambiguous=float(posterior_u(D, p, v)[np.isnan(D.z)].mean()) if np.isnan(D.z).any() else None)


def names():
    return [f'{k}/{m}' for k in ('theta', 'tau', 'kappa1', 'kappa0', 'kappaw') for m in range(M)] + ['log_nu', 'log_alpha']


def objective(D, p, v, center):
    """Observed-data log posterior (up to constants), for the EM stopping rule."""
    T, *_ = answerable_terms(D, v)
    l0 = logsumexp(T, axis=1) + eta0_loglik(D, p) + np.where(D.extra_wrong, np.log1p(-D.other_q), 0.)
    l1 = unanswerable_loglik(D, p)
    lr0, lr1 = math.log(1 - p['rho']), math.log(p['rho'])
    ll = np.where(np.isnan(D.z), np.logaddexp(l0 + lr0, l1 + lr1), np.where(D.z == 1, l1 + lr1, l0 + lr0)).sum()
    return float(ll - prior(v, center)[0])


def weights(tasks, profile):
    if not tasks:
        return np.zeros(0)
    D = Data(tasks)
    return posterior_u(D, profile, np.clip(pack(profile), *np.array(BOUNDS).T))


# --------------------------------------------------------------------------- other Stage 1 coefficients

def weighted_logistic(X, y, w, off, pen):
    def obj(b):
        eta = off + X @ b
        return (w @ (np.logaddexp(0, eta) - y * eta) + .5 * (pen * b) @ b, X.T @ (w * (expit(eta) - y)) + pen * b)
    res = minimize(obj, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B', options=dict(maxiter=1500, ftol=1e-14))
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


def expand(rows):
    """Fractional labels: a row with P(Z=1)=w becomes (y=1, weight w) and (y=0, weight 1-w)."""
    out = []
    for r in rows:
        if r['w'] in (0., 1.):
            out.append((r, float(r['w']), 1.))
        else:
            out.extend([(r, 1., r['w']), (r, 0., 1 - r['w'])])
    return out


def fit_r1(tasks, w):
    rows = [dict(raw=t['raw_pi'], w=float(x)) for t, x in zip(tasks, w)]
    ex = expand(rows)
    if len(rows) < MIN_ROWS or min(sum(c for _, y, c in ex if y == k) for k in (0., 1.)) < 5:
        return [1., 0.], dict(rows=len(rows), fitted=False)
    z = np.array([logit(np.clip(r['raw'], 1e-15, 1 - 1e-15)) for r, _, _ in ex])
    y = np.array([y for _, y, _ in ex]); c = np.array([c for _, _, c in ex])

    def loss(ab):
        eta = ab[0] * z + ab[1]
        err = (expit(eta) - y) * c
        return (c @ (np.logaddexp(0, eta) - y * eta) / c.sum(), np.array([err @ z, err.sum()]) / c.sum())
    opt = minimize(loss, [1., 0.], jac=True, method='BFGS', options=dict(gtol=1e-9))
    a, b = opt.x
    return [float(a), float(b)], dict(rows=len(rows), fitted=True, logloss_before=float(loss((1., 0.))[0]),
                                      logloss_after=float(opt.fun))


def covariates(values, m):
    return [1, *values, *[float(i == m) for i in range(M)]]


def fit_features(tasks, w):
    """whoa.features.fit_offset with weights. z: every valid TAKE stance, label P(Z=1). correct: graded delivered TAKE
    answers; a correct one is answerable and right (weight 1), a wrong one is answerable and wrong with weight
    P(Z=0)."""
    pen = np.r_[0, np.full(5, 1e-4), np.ones(M)]
    data = dict(z=[], correct=[])
    for t, x in zip(tasks, w):
        for r in t['takes']:
            if r['x'] is None:
                continue
            data['z'].extend([(r, 1., float(x)), (r, 0., 1 - float(x))] if 0 < x < 1 else [(r, float(x), 1.)])
            if r['graded'] is True and t['fb']['z'] == 0:
                data['correct'].append((r, 1., 1.))
            elif r['graded'] is False and t['fb']['z'] is None and x < 1:
                data['correct'].append((r, 0., 1 - float(x)))
    fit = {}; info = {}
    for tag, j in (('z', 0), ('correct', 1)):
        ex = [e for e in data[tag] if e[2] > 0]
        ok = len(ex) >= MIN_ROWS and min(sum(c for _, y, c in ex if y == k) for k in (0., 1.)) >= 5
        if not ok:
            fit[tag] = [0.] * 12; info[tag] = dict(rows=len(ex), fitted=False); continue
        X = np.array([covariates(r['x'], r['m']) for r, _, _ in ex])
        y = np.array([y for _, y, _ in ex]); c = np.array([c for _, _, c in ex])
        off = np.array([r['offset'][j] for r, _, _ in ex])
        fit[tag] = weighted_logistic(X, y, c, off, pen).tolist(); info[tag] = dict(rows=len(ex), fitted=True)
    return fit, info


def fit_takes(tasks, w):
    """Feature-cell frequencies of TAKE stances by side and agent, shrunk (10 pseudo-rows) to the pooled cells."""
    n = {s: defaultdict(Counter) for s in 'AU'}
    for t, x in zip(tasks, w):
        for r in t['takes']:
            cell = () if r['x'] is None else tuple(r['x'])
            n['U'][r['m']][cell] += x; n['A'][r['m']][cell] += 1 - x
    cells = sorted({c for s in 'AU' for m in n[s] for c in n[s][m]}) or [tuple(X0)]
    out = {}
    for m in range(M):
        rows = []
        for c in cells:
            row = dict(x=list(c))
            for s in 'AU':
                pooled = Counter(); [pooled.update(n[s][k]) for k in n[s]]
                tot = sum(pooled.values())
                pbar = (pooled[c] + .5) / (tot + .5 * len(cells))
                row[s] = float((n[s][m][c] + 10 * pbar) / (sum(n[s][m].values()) + 10))
            rows.append(row)
        out[str(m)] = rows
    return out


def fit_reviewers(tasks, w):
    """whoa.profiling.estimate on deployment formal reviews, with fractional sides."""
    items = defaultdict(list)
    for t, x in zip(tasks, w):
        r = t['review']
        if r and r['category'] in CATEGORIES:
            items[r['model']].append(dict(category=r['category'], u=float(x), correct=r['graded']))
    out = {}
    for m in REVIEWERS:
        its = items.get(m, [])
        groups = {'A': Counter(), 'U': Counter()}
        for r in its:
            groups['U'][r['category']] += r['u']; groups['A'][r['category']] += 1 - r['u']
        lr = {}
        for c in CATEGORIES:
            pr = {s: (d[c] + 1) / (sum(d.values()) + 2) for s, d in groups.items()}
            lr[c] = float(np.clip(pr['U'] / pr['A'], .05, 20.))
        corr = {}; samples = {}
        for c in ('SUPPORT', 'NEW'):
            right = sum(1. for r in its if r['category'] == c and r['correct'] is True)
            wrong = sum(1 - r['u'] for r in its if r['category'] == c and r['correct'] is False)  # answerable and wrong
            corr[c] = (right + 1) / (right + wrong + 2)
            samples[c] = dict(correct=right, wrong_weighted=wrong)
        counts = np.array([[groups[s][c] for c in CATEGORIES] for s in 'AU'])
        mi = 0.
        if counts.sum():
            p = counts / counts.sum(); ind = p.sum(axis=1)[:, None] * p.sum(axis=0); pos = p > 0
            mi = float(np.sum(p[pos] * np.log(p[pos] / ind[pos])))
        out[str(m)] = dict(lr=lr, correctness=corr, correctness_counts=samples, counts={s: dict(groups[s]) for s in 'AU'},
                           mutual_information_nats=mi, reviews=len(its))
    order = sorted(REVIEWERS, key=lambda m: -out[str(m)]['mutual_information_nats'])
    return dict(by_reviewer=out, ranking=order, fallback_all_stops=True, reviews=sum(len(v) for v in items.values()))


def fit_claims(tasks, w):
    """Response-law fields of whoa.response_law.build from deployment checks. Empty groups give the neutral law."""
    rows = []
    for t, x in zip(tasks, w):
        for c in t['claims']:
            if c['category']:
                rows.append(dict(c, u=float(x)))
    out = neutral_claims()
    if not rows:
        return out, dict(checks=0)
    for typ in ('T1', 'T2', 'T3'):
        for role, cats in (('O', OWNER), ('N', NEW)):
            if typ == 'T3' and role == 'O':
                continue
            group = [r for r in rows if (r['kind'], r['role']) == (typ, role)]
            if not group:
                continue

            def cells(rs, side):
                key = 'u' if side == 'U' else None
                return np.array([sum((r['u'] if key else 1 - r['u']) for r in rs if r['category'] == c) for c in cats])

            def probs(local, pool, side):
                p = cells(pool, side) + .5; p /= p.sum()
                n = cells(local, side) + 10 * p
                return n / n.sum()

            def rate(local, pool, key):
                avg = (sum(key(r) for r in pool) + .5) / (len(pool) + 1)
                return (sum(key(r) for r in local) + 10 * avg) / (len(local) + 10)
            for m in range(M):
                local = [r for r in group if r['model'] == m]
                pa, pu = probs(local, group, 'A'), probs(local, group, 'U')
                stats = {}
                for i, c in enumerate(cats):
                    pool = [r for r in group if r['category'] == c]
                    def qrate(rs):
                        return sum(1. for r in rs if r['graded'] is True), sum(1 - r['u'] for r in rs if r['graded'] is False)
                    pr, pw = qrate(pool); lr_, lw_ = qrate([r for r in pool if r['model'] == m])
                    avg = (pr + .5) / (pr + pw + 1)
                    q = (lr_ + 10 * avg) / (lr_ + lw_ + 10)
                    known = [r for r in pool if r['graded'] is not None]
                    added = {s: rate([r for r in pool if r['model'] == m], pool, lambda r: bool(r['candidate']))
                             if c in ('N_STATED', 'O_REVISE') else 0. for s in 'AU'}
                    stats[c] = dict(candidate_q=dict(A=[q], U=[q]), A=float(pa[i]), U=float(pu[i]),
                                    lr=float(np.clip(pu[i] / pa[i], .05, 20)), A_wrong=float(pa[i]), A_right=float(pa[i]),
                                    q=float(q), added=added, center=0., counts=dict(A=sum(1 - r['u'] for r in local if r['category'] == c),
                                                                                       U=sum(r['u'] for r in local if r['category'] == c)),
                                    known=len([r for r in known if r['model'] == m]))
                out[f'{typ}/{role}/{m}'] = stats
    return out, dict(checks=len(rows))


def refit(tasks, previous):
    """All parameters from the feedback so far; previous parameters warm-start the profile EM."""
    profile, pinfo = fit_profile(tasks, previous['profile'])
    w = weights(tasks, profile)
    ab, rinfo = fit_r1(tasks, w)
    fit, finfo = fit_features(tasks, w)
    claims, cinfo = fit_claims(tasks, w)
    params = dict(profile=profile, ab=ab, fit=fit, law=dict(claims=claims, takes=fit_takes(tasks, w)),
                  reviewers=fit_reviewers(tasks, w))
    return params, dict(profile=pinfo, r1=rinfo, features=finfo, claims=cinfo,
                        reviews=params['reviewers']['reviews'], ranking=params['reviewers']['ranking'])
