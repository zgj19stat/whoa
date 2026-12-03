from collections import Counter, defaultdict
from functools import lru_cache
import re
import unicodedata
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize
from .formats import tokens, window_match
from .screen import first_screen


STOP = set('a an and as at by for from in into is it its of on or that the then there therefore these they this those thus to was were when where which while who with he she his her however after before according born during following later originally formerly subsequently'.split())


WORDS = re.compile(r"[^\W_]+(?:['’.-][^\W_]+)*", re.UNICODE)


@lru_cache(maxsize=64000)
def entities(text):
    found=set()
    for word in WORDS.findall(unicodedata.normalize('NFKC',text)):
        key=word.casefold().replace('’',"'")
        if (word[0].isupper() or any(c.isdigit() for c in word)) and key not in STOP:
            found.add(key)
    return frozenset(found)


def bridge(left,right,question):
    return bool((entities(left)&entities(right))-{w.casefold().replace('’',"'") for w in WORDS.findall(unicodedata.normalize('NFKC',question))})


def features(s, question):
    evidence=s['evidence']
    steps=defaultdict(list)
    for i,entry in enumerate(evidence,1):
        k=entry.get('step'); steps[k if type(k) is int else i].append(entry)
    previous=None; linked=True; weak=None
    for k,group in sorted(steps.items()):
        valid=[e['quote'] for e in group if e.get('quote_valid')]
        bad=next((e for e in group if not e.get('quote_valid')),None)
        connected=previous is None or any(bridge(a,b,question) for a in previous for b in valid)
        linked &= connected
        if weak is None and (bad is not None or not connected):
            entry=bad if bad is not None else group[0]
            weak=dict(step=k,paragraph=entry.get('paragraph'),quote=entry.get('quote') or '',
                      previous=previous or [],has_previous=previous is not None)
        previous=valid
    screening=first_screen('P2.1',s)
    n=len(evidence)
    values=[sum(bool(e.get('quote_valid')) for e in evidence)/max(1,n),screening['distinct_paragraphs'],
            int(bool(steps) and linked),int(screening['gap']),
            int(any(isinstance(e.get('quote'),str) and window_match(s['answer'],tokens(e['quote']))
                    for e in (steps[max(steps)] if steps else [])))]
    return values,weak


class Model:
    """The P2 normal quadrature, with ordinary history conditioning."""
    def __init__(self,profile):
        self.p=p=profile
        self.nodes=np.linspace(-12,12,801)
        self.w=np.exp(-self.nodes**2/2); self.w/=self.w.sum()
        self.beta=p['nu']*self.nodes
        self.q=expit(np.array(p['theta'])[None,:]-self.beta[:,None])
        self.probs=lru_cache(maxsize=1024)(self._probs)
        self.state=lru_cache(maxsize=8000)(self._state)

    def _probs(self,m,counts):
        p=self.p; n1,n0,nw=counts
        r=expit(p['alpha']*self.beta-p['theta'][m]+p['tau'][m]+
                p['kappa1'][m]*n1+p['kappa0'][m]*n0+p['kappaw'][m]*nw)
        e=p['eps'][m]
        return (np.array([1-r,r*p['eta0'],r*(1-p['eta0'])]),
                np.array([e,(1-e)*(1-p['eta1']),(1-e)*p['eta1']]))
    def _state(self,history):
        if not history:return self.w,self.p['rho'],self.w@self.q
        w,pi,_=self.state(history[:-1]); m,d=history[-1]
        disp=tuple(t[1] for t in history[:-1]); a,u=self.probs(m,tuple(disp.count(i) for i in (1,2,0)))
        mass=w*a[d]; ma=mass.sum()
        w=mass/ma
        return w,pi*u[d]/(pi*u[d]+(1-pi)*ma),w@self.q
    def offset(self,m,display):
        # Randomized labels have no observed author or likelihood contribution.
        a,u=self.probs(m,tuple(display.count(i) for i in (1,2,0)))
        mass=self.w*a[0]; ma=mass.sum(); rho=self.p['rho']
        return [logit(rho*u[0]/(rho*u[0]+(1-rho)*ma)),logit(mass@self.q[:,m]/ma)]


def covariates(values,m):
    return [1,*values,*[float(i==m) for i in range(6)]]


def fit_offset(X,y,off):
    # Unit normal prior on agent intercept deviations. Tiny numerical penalty
    # keeps separated feature columns finite; the shared intercept is unpenalized.
    pen=np.r_[0,np.full(5,1e-4),np.ones(6)]
    def objective(b):
        eta=off+X@b
        return (np.logaddexp(0,eta).sum()-y@eta+.5*(pen*b)@b, X.T@(expit(eta)-y)+pen*b)
    res=minimize(objective,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=1500,ftol=1e-14))
    if not res.success:raise RuntimeError(res.message)
    return res.x.tolist()

