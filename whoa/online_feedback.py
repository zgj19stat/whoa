"""Feedback levels of the online variant (Appendix B.5, Table B.8).

  level    the MAS abstains (mark, withhold)   correct delivery   wrong delivery
  strong   Z revealed                          Z = 0              Z revealed
  medium   Z revealed                          Z = 0              Z latent          (whoa/online_em.py as is)
  weak     nothing (Z latent)                  Z = 0              Z latent

The experiment records the medium level as "middle". Two estimator details depend on the level, and both reduce to
whoa/online_em.py at the medium level:
  * Data.extra_wrong (the factor of a wrong delivered answer that no agent model covers) applies to wrong
    deliveries only, not to abstentions under weak feedback, which have Z latent but no answer;
  * the correctness feature fit takes every graded wrong answer with weight P(Z=0) (under strong feedback a wrong
    answer on a revealed answerable task has weight 1, whereas online_em.py only sees wrong answers with Z latent).
Call bind(level) before the first re-estimation, as the runs of the strong and weak levels did.
"""
import numpy as np

from . import online_em as oe

MIDDLE = oe.feedback


def feedback_for(mode):
    def feedback(s):
        fb = MIDDLE(s)
        if fb is None or mode == 'middle':
            return fb
        t = s['terminal']
        if mode == 'strong' and t == 'answer' and fb['z'] is None:
            return dict(z=int(s['side'] == 'U'), y=False)
        if mode == 'weak' and t in ('mark', 'withhold'):
            return dict(z=None, y=None)
        return fb
    return feedback


_data_init = oe.Data.__init__


def data_init(self, tasks):
    _data_init(self, tasks)
    self.extra_wrong = np.array([t['answerer'] is None and t['fb']['z'] is None and t['fb']['y'] is False for t in tasks])


def fit_features(tasks, w):
    """online_em.fit_features, except that a graded wrong answer enters with weight P(Z=0) whenever Z is not known to be 1."""
    pen = np.r_[0, np.full(5, 1e-4), np.ones(oe.M)]
    data = dict(z=[], correct=[])
    for t, x in zip(tasks, w):
        for r in t['takes']:
            if r['x'] is None:
                continue
            data['z'].extend([(r, 1., float(x)), (r, 0., 1 - float(x))] if 0 < x < 1 else [(r, float(x), 1.)])
            if r['graded'] is True and t['fb']['z'] == 0:
                data['correct'].append((r, 1., 1.))
            elif r['graded'] is False and x < 1:
                data['correct'].append((r, 0., 1 - float(x)))
    fit = {}; info = {}
    for tag, j in (('z', 0), ('correct', 1)):
        ex = [e for e in data[tag] if e[2] > 0]
        ok = len(ex) >= oe.MIN_ROWS and min(sum(c for _, y, c in ex if y == k) for k in (0., 1.)) >= 5
        if not ok:
            fit[tag] = [0.] * 12; info[tag] = dict(rows=len(ex), fitted=False); continue
        X = np.array([oe.covariates(r['x'], r['m']) for r, _, _ in ex])
        y = np.array([y for _, y, _ in ex]); c = np.array([c for _, _, c in ex])
        off = np.array([r['offset'][j] for r, _, _ in ex])
        fit[tag] = oe.weighted_logistic(X, y, c, off, pen).tolist(); info[tag] = dict(rows=len(ex), fitted=True)
    return fit, info


def bind(mode):
    """Set the feedback level ('strong', 'medium' or 'weak') of this process. 'middle' is accepted for 'medium'."""
    mode = 'middle' if mode == 'medium' else mode
    assert mode in ('strong', 'middle', 'weak')
    oe.feedback = feedback_for(mode)
    if mode != 'middle':
        oe.Data.__init__ = data_init
        oe.fit_features = fit_features
