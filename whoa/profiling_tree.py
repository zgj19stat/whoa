"""Six-agent stance-history tree used for the cross-fitted profiling replay."""
import math

import numpy as np
from scipy.special import expit, xlogy


def entropy(p):
    return -xlogy(p, p) - xlogy(1-p, 1-p)


class HistoryTree:
    def __init__(self,p):
        self.size=sum(math.factorial(6)//math.factorial(6-d)*3**d for d in range(7))
        self.child=np.full((self.size,6),-1,dtype=np.int32)
        self.parent=np.full(self.size,-1,dtype=np.int32)
        self.last=np.full(self.size,-1,dtype=np.int8)
        self.action=np.full(self.size,-1,dtype=np.int8)
        self.used=np.zeros(self.size,dtype=np.uint8)
        self.takes=np.zeros(self.size,dtype=np.uint8)
        self.pi=np.empty(self.size)
        self.gain=np.empty((self.size,6))
        self.ig=np.full((self.size,6),-np.inf)
        nodes=np.linspace(-12,12,801)
        weights=np.exp(-nodes**2/2)
        weights/=weights.sum()
        beta=p['nu']*nodes
        correctness=expit(np.asarray(p['theta'])[None,:]-beta[:,None])
        refused={}
        for m in range(6):
            for v1 in range(6):
                for v0 in range(6-v1):
                    for vw in range(6-v1-v0):
                        refused[m,v1,v0,vw]=expit(p['alpha']*beta-p['theta'][m]+p['tau'][m]+
                                                 p['kappa1'][m]*v1+p['kappa0'][m]*v0+p['kappaw'][m]*vw)
        next_free=1
        def expand(ids,a,u,v1,v0,vw,remaining):
            nonlocal next_free
            mass=a.sum(axis=1)+u
            pi=u/mass
            self.pi[ids]=pi
            self.gain[ids]=(a@correctness)/mass[:,None]-pi[:,None]
            for m in remaining:
                n=len(ids)
                children=np.arange(next_free,next_free+3*n,dtype=np.int32).reshape(n,3)
                next_free+=3*n
                self.child[ids,m]=children[:,0]
                child=children.ravel()
                self.parent[child]=np.repeat(ids,3)
                self.last[child]=m
                self.action[child]=np.tile(np.arange(3),n)
                self.used[child]=np.repeat(self.used[ids]|(1<<m),3)
                take=np.repeat(self.takes[ids],3)
                take[::3]|=1<<m
                self.takes[child]=take
                r=np.array([refused[m,int(x),int(y),int(w)] for x,y,w in zip(v1,v0,vw)])
                ar=a*r
                ca=np.stack([a-ar,ar*p['eta0'],ar*(1-p['eta0'])],axis=1).reshape(-1,len(nodes))
                eps=p['eps'][m]
                cu=(u[:,None]*np.array([eps,(1-eps)*(1-p['eta1']),(1-eps)*p['eta1']])).ravel()
                cm=expand(child,ca,cu,np.repeat(v1,3)+(self.action[child]==1),
                          np.repeat(v0,3)+(self.action[child]==2),
                          np.repeat(vw,3)+(self.action[child]==0),tuple(k for k in remaining if k!=m))
                prob=cm.reshape(n,3)/mass[:,None]
                assert np.allclose(prob.sum(axis=1),1)
                self.ig[ids,m]=entropy(pi)-(prob*entropy(self.pi[children])).sum(axis=1)
            return mass
        empty=np.array([0])
        expand(empty,weights[None,:]*(1-p['rho']),np.array([p['rho']]),empty,empty,empty,tuple(range(6)))
        assert next_free==self.size and abs(self.pi[0]-p['rho'])<1e-12
