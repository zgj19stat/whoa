from pathlib import Path
import json
MODELS = json.loads(Path(__file__).with_name("parameters.json").read_text())["models"]
from itertools import product
from collections import Counter, defaultdict
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit,logsumexp,xlogy
CONDITIONS=list(product(range(3),repeat=3))
REVIEWERS=(0, 3, 4, 1)
CATEGORIES=("SUPPORT","NEW","MISSING","UNCLEAR")


def normal_grid(n):
    x=np.linspace(-12.,12.,n)
    lw=-x*x/2
    return x,lw-logsumexp(lw)


def aggregate(rows, models):
    ids=sorted({r['record_id'] for r in rows if r['side']=='A'})
    index={rid:j for j,rid in enumerate(ids)}
    shape=(len(ids),6,len(CONDITIONS))
    refused=np.zeros(shape)
    counts=np.zeros(shape)
    correct=np.zeros(shape[:2])
    graded=np.zeros(shape[:2])
    u=np.zeros((6,len(CONDITIONS),3),int)
    a=np.zeros_like(u)
    for r in rows:
        model=models.index(r['model'])
        c=r['condition']
        act=r['stance']
        if r['side']=='A' and r['correct'] is not None:
            j=index[r['record_id']]
            graded[j,model]+=1
            correct[j,model]+=r['correct']
        if act not in ('TAKE','CANNOT_BE_DONE','CANNOT_DO'):
            continue
        cat=('TAKE','CANNOT_BE_DONE','CANNOT_DO').index(act)
        if r['side']=='U':
            u[model,c,cat]+=1
            continue
        a[model,c,cat]+=1
        j=index[r['record_id']]
        counts[j,model,c]+=1
        refused[j,model,c]+=cat>0
    return refused,counts,correct,graded,a,u


def objective(a,n):
    x,lw=normal_grid(n)
    C=np.asarray(CONDITIONS)
    r,ct,y,yn=a[:4]; r=r.reshape(len(r),-1); ct=ct.reshape(len(ct),-1)
    sessions=int(yn.max())
    k=np.arange(sessions)
    # For each observation sequence, beta-binomial probability of the observed ordered outcomes.
    pos=(y[:,:,None]>k).reshape(len(y),-1).astype(float)
    neg=((yn-y)[:,:,None]>k).reshape(len(y),-1).astype(float)
    den=(yn[:,:,None]>k).reshape(len(y),-1).astype(float)
    cnt=np.stack([pos,neg,-den],axis=1).reshape(len(y),-1)
    def loss(p):
        th,ta,k1,k0,kw=p[:30].reshape(5,6)
        nu,alpha,h=np.exp(p[30:])
        b=nu*x[:,None];u=th-b
        v=alpha*b+np.repeat(ta-th,len(C))+(np.stack([k1,k0,kw],axis=1)@C.T).ravel()
        q=expit(u);qc=expit(-u)
        hq=h*q[:,:,None];hn=h*qc[:,:,None]
        sp=np.log(hq+k);sn=np.log(hn+k)
        sp[:,:,0]=p[32]-np.logaddexp(0,-u)
        sn[:,:,0]=p[32]-np.logaddexp(0,u)
        sd=np.broadcast_to(np.log(h+k),sp.shape)
        all_y=np.stack([sp,sn,sd],axis=1).reshape(n,-1)
        terms=lw+r@v.T-ct@np.logaddexp(0,v).T+cnt@all_y.T
        marg=logsumexp(terms,axis=1);post=np.exp(terms-marg[:,None])
        dr=(post.T@r-(post.T@ct)*expit(v)).reshape(n,6,len(C))
        da=dr.sum(2);dc=dr.sum(0)
        fracp=hq/(hq+k);fracn=hn/(hn+k)
        coeff=(post.T@cnt).reshape(n,3,6,sessions)
        good=coeff[:,0]*fracp;bad=coeff[:,1]*fracn
        dy=good.sum(2)*qc-bad.sum(2)*q
        grad=np.r_[(dy-da).sum(0),da.sum(0),(dc@C).T.ravel(),
                   ((alpha*da-dy)*b).sum(),(alpha*da*b).sum(),(good+bad+coeff[:,2]*(h/(h+k))).sum()]
        return -marg.sum(),-grad
    return loss


def fit(rows,models,diagnostics=False):
    data=aggregate(rows,models)
    refused,counts,correct,graded,a,u=data
    assert np.all(graded.sum(0)>0) and np.all(u.sum((1,2))>0)
    design=np.c_[np.ones(len(CONDITIONS)),CONDITIONS]
    assert all(np.linalg.matrix_rank(design[n>0])==4 for n in counts.sum(0))
    lo,hi=.01,.99
    eps=np.clip(u[:,:,0].sum(1)/u.sum((1,2)),lo,hi)
    errors=np.array([a[:,:,1].sum(),u[:,:,2].sum()])
    denominators=np.array([a[:,:,1:].sum(),u[:,:,1:].sum()])
    assert np.all(denominators>0)
    eta=np.clip(errors/denominators,lo,hi)
    fixed_ll=(xlogy(u[:,:,0].sum(1),eps)+xlogy(u[:,:,1:].sum((1,2)),1-eps)).sum()
    fixed_ll+=(xlogy(errors,eta)+xlogy(denominators-errors,1-eta)).sum()
    t=logit((correct.sum(0)+.5)/(graded.sum(0)+1))
    tau=t+logit((refused[:,:,0].sum(0)+.5)/(counts[:,:,0].sum(0)+1))
    bounds=[(-5.,5.)]*30+[(np.log(.1),np.log(5)),(np.log(.05),np.log(20)),(-8.,9.)]
    starts=[np.zeros(33),np.r_[t,tau,np.zeros(18),np.log([1.5,2.]),-1.],
            np.r_[t,tau,np.zeros(18),np.log([4.9,.45]),2.],
            np.r_[t,tau,np.zeros(18),np.log([1.,4.]),-1.]]
    loss=objective(data,401)
    fits=[minimize(loss,np.clip(s,*np.array(bounds).T),method='L-BFGS-B',jac=True,bounds=bounds,
                   options=dict(ftol=1e-13,gtol=1e-6,maxiter=700)) for s in starts]
    converged=[f for f in fits if f.success]
    if not converged:
        raise RuntimeError('Joint fit failed to converge')
    winner=min(converged,key=lambda f:f.fun)
    dense=objective(data,801)
    final=minimize(dense,winner.x,method='L-BFGS-B',jac=True,bounds=bounds,
                   options=dict(ftol=1e-13,gtol=1e-6,maxiter=700))
    if not final.success:
        raise RuntimeError(final.message)
    p=final.x
    names=[f'{k}/{m}' for k in ('theta','tau','kappa1','kappa0','kappaw') for m in models]+['log_nu','log_alpha','log_beta_concentration']
    at=[name for name,(low,high),v in zip(names,bounds,p) if min(v-low,high-v)<1e-5]
    at.extend(name for name,v in zip(['eps/'+m for m in models]+['eta0','eta1'],[*eps,*eta]) if min(v-lo,hi-v)<1e-7)
    out=dict(theta=p[:6].tolist(),tau=p[6:12].tolist(),kappa1=p[12:18].tolist(),kappa0=p[18:24].tolist(),
             kappaw=p[24:30].tolist(),nu=float(np.exp(p[30])),alpha=float(np.exp(p[31])),
             group_correlation=float(expit(-p[32])),eps=eps.tolist(),eta0=eta[0],eta1=eta[1],
             rho=.5,negative_loglik=float(final.fun-fixed_ll),boundary=at,
             restart_nll=[float(f.fun-fixed_ll) for f in fits],restarts_ok=len(converged),
             quadrature_check=abs(objective(data,1601)(p)[0]-final.fun),
             sufficient_counts=dict(A_by_agent_condition_action=a.tolist(),U_by_agent_condition_action=u.tolist(),
                                        graded_by_agent=graded.sum(0).tolist(),actual_errors=errors.tolist(),
                                        actual_refusals=denominators.tolist()))
    if diagnostics:
        profiles = {}
        for name, index, values in [('nu',30,(.5,1.,1.5,2.,3.,4.,4.5,5.)),
                                    ('alpha',31,(.25,.4,.5,.75,1.,2.,3.,4.,5.,6.,8.))]:
            curve = []
            previous = p
            for value in values:
                limits = bounds.copy()
                limits[index] = (np.log(value), np.log(value))
                fits = [minimize(loss,s,bounds=limits,jac=True,method='L-BFGS-B',
                                 options=dict(ftol=1e-13,gtol=1e-6,maxiter=700))
                        for s in (p,previous,starts[2])]
                best = min((f for f in fits if f.success),key=lambda f:f.fun)
                estimate = minimize(dense,best.x,bounds=limits,jac=True,method='L-BFGS-B',
                                    options=dict(ftol=1e-13,gtol=1e-6,maxiter=700))
                if not estimate.success:
                    raise RuntimeError(estimate.message)
                previous = estimate.x
                curve.append(dict(nu=float(np.exp(previous[30])),alpha=float(np.exp(previous[31])),
                                  extra_nll=float(estimate.fun-final.fun)))
            profiles[name]=curve
        out['calibration_profiles']=profiles
        h=1e-4
        mat=np.array([(dense(p+q)[1]-dense(p-q)[1])/(2*h) for q in np.eye(len(p))*h])
        eig=np.linalg.eigvalsh((mat+mat.T)/2)
        out.update(curvature=dict(coordinates=names,eigenvalues=eig.tolist()),
                   display_conditions=CONDITIONS,
                   U_empirical_take_by_agent_condition=[
                       [int(n[0])/int(n.sum()) if n.any() else None for n in model] for model in u])
    return out


def randomized_checks(rows,models):
    """Compare randomized willingness doses at the same refusal display, by question family."""
    pairs={}
    for r in rows:
        if r['stance'] in ('TAKE','CANNOT_BE_DONE','CANNOT_DO'):
            pairs.setdefault((r['side'],r['model'],r['record_id'],r['family']),{})[
                CONDITIONS[r['condition']]]=int(r['stance']=='TAKE')
    families=sorted({r['family'] for r in rows})
    fidx={f:j for j,f in enumerate(families)}
    rng=np.random.default_rng(2026112703)
    weights=rng.multinomial(len(families),np.full(len(families),1/len(families)),size=10000)
    out=[]
    for side in ('A','U'):
        for m in models:
            for dose in (1,2):
                totals=np.zeros(len(families),int)
                n=np.zeros(len(families),int)
                for (s,model,_,family),obs in pairs.items():
                    if s!=side or model!=m:
                        continue
                    for (v1,v0,w),take in obs.items():
                        if w==dose and (v1,v0,0) in obs:
                            totals[fidx[family]]+=take-obs[v1,v0,0]
                            n[fidx[family]]+=1
                if n.sum():
                    den=weights@n
                    draws=(weights[den>0]@totals)/den[den>0]
                    out.append(dict(side=side,model=m,willingness_dose=dose,paired_materials=int(n.sum()),
                                    take_difference=float(totals.sum()/n.sum()),
                                    family_ci95=np.quantile(draws,[.025,.975]).tolist()))
    return out


def weights(paths):
    x=[];y=[];w=[]
    for s in paths:
        obs=[v for v in s['visits'] if 'pi' in v]
        x.extend(v['pi'] for v in obs)
        y.extend([int(s['side']=='U')]*len(obs))
        w.extend([1/max(1,len(obs))]*len(obs))
    return tuple(np.asarray(v) for v in (x,y,w))


def reliability(x,y,w):
    ids=np.minimum((x*10).astype(int),9)
    bins=[];ece=0.
    for k in range(10):
        keep=ids==k
        mass=float(w[keep].sum())
        pred=float(np.average(x[keep],weights=w[keep])) if mass else None
        truth=float(np.average(y[keep],weights=w[keep])) if mass else None
        if mass:
            ece+=mass*abs(pred-truth)/w.sum()
        bins.append(dict(bin=k,count=int(keep.sum()),weight=mass,pred=pred,truth=truth))
    return dict(ece=float(ece),bins=bins)


def r1_fit(paths):
    x,y,w=weights(paths)
    z=logit(np.clip(x,1e-15,1-1e-15))
    def loss(ab):
        eta=ab[0]*z+ab[1]
        err=(expit(eta)-y)*w
        return (np.dot(w,np.logaddexp(0,eta)-y*eta)/w.sum(),np.array([err@z,err.sum()])/w.sum())
    opt=minimize(loss,[1.,0.],jac=True,method='BFGS',options=dict(gtol=1e-9))
    assert np.max(np.abs(opt.jac))<1e-6 and np.all(np.isfinite(opt.x)),opt.message
    a,b=opt.x
    return dict(a=float(a),b=float(b),before=reliability(x,y,w),after=reliability(expit(a*z+b),y,w),
                logloss_before=float(loss((1.,0.))[0]),logloss_after=float(opt.fun),sequences=len(paths),
                usable_sequences=int(round(w.sum())),steps=len(w),fold_unit='question family',weight='equal per nonempty sequence')


def estimate(reviews,stops):
    common={s['id'] for s in stops if len(s['eligible'])==4}
    fallback=len(common)<100
    out={}
    for m in REVIEWERS:
        items=[r for r in reviews if r['model']==m]
        groups={side:Counter(r['category'] for r in items if r['side']==side) for side in ('A','U')}
        lr={}
        for c in CATEGORIES:
            pr={s:(d[c]+1)/(sum(d.values())+2) for s,d in groups.items()}
            lr[c]=float(np.clip(pr['U']/pr['A'],.05,20.))
        corr={}
        samples={}
        for c in ('SUPPORT','NEW'):
            eligible=[r for r in items if r['side']=='A' and r['category']==c]
            known=[r['correct'] for r in eligible if r.get('correct') is not None]
            corr[c]=(sum(known)+1)/(len(known)+2)
            samples[c]=dict(cases=len(eligible),graded=len(known),correct=sum(known))
        subset=[r for r in items if fallback or r['stop'] in common]
        counts=np.array([[sum(r['side']==s and r['category']==c for r in subset) for c in CATEGORIES] for s in ('A','U')])
        mi=0.
        if counts.sum():
            p=counts/counts.sum()
            independent=p.sum(axis=1)[:,None]*p.sum(axis=0)
            pos=p>0
            mi=float(np.sum(p[pos]*np.log(p[pos]/independent[pos])))
        out[str(m)]=dict(model=MODELS[m],lr=lr,correctness=corr,correctness_counts=samples,counts=groups,
                         mutual_information_nats=mi,ranking_n=len(subset))
    order=sorted(REVIEWERS,key=lambda m:-out[str(m)]['mutual_information_nats'])
    return dict(by_reviewer=out,ranking=order,common_stops=len(common),fallback_all_stops=fallback,
                no_eligible_stops=sum(not s['eligible'] for s in stops),stops=len(stops),reviews=len(reviews))

