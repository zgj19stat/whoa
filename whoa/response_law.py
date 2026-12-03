from collections import Counter
import numpy as np
from scipy.special import expit, logit
from .claims import OWNER,NEW
from .features import covariates,features

def build(obs, check, targets, folds, fits, takes):
    by_id={r['request_id']:r for r in obs}
    targets={t['id']:t for t in targets}
    for r in check:
        if r['candidate']:
            question=by_id[targets[r['target']]['source']]['question']
            r['candidate_x']=features(r['candidate']['statement'],question)[0]
    full={}
    for fold in (-1,0,1,2,3,4):
        train=[r for r in check if folds[r['family']]!=fold and r['category']]
        fit=fits[str(fold)]; models={}
        for typ in ('T1','T2','T3'):
            for role,cats in [('O',OWNER),('N',NEW)]:
                if typ=='T3' and role=='O':continue
                group=[r for r in train if (r['kind'],r['role'])==(typ,role)]
                def cells(records):
                    return np.array([sum(r['category']==c for r in records) for c in cats],float)
                def probs(local,pool):
                    p=cells(pool)+0.5; p/=sum(p)
                    n=cells(local)+10*p
                    return n/n.sum()
                def original(r):
                    c=targets[r['target']]['candidate']
                    return by_id[c['id']]['correct'] if c else None
                for m in range(6):
                    local=[r for r in group if r['model']==m]
                    by_side={}
                    for side in ('U','A'):
                        by_side[side]=probs([r for r in local if r['side']==side],[r for r in group if r['side']==side])
                    by_truth=[]
                    for flag in (False,True):
                        pool=[r for r in group if r['side']=='A' and original(r) is flag]
                        by_truth.append(probs([r for r in pool if r['model']==m],pool))
                    def rate(pool,key):
                        local=[r for r in pool if r['model']==m]
                        avg=(sum(key(r) for r in pool)+.5)/(len(pool)+1)
                        return (sum(key(r) for r in local)+10*avg)/(len(local)+10)
                    stats={}
                    for i,c in enumerate(cats):
                        pool=[r for r in group if r['category']==c]
                        known=[r for r in pool if r['side']=='A' and r['correct'] is not None]
                        added={s:rate([r for r in pool if r['side']==s],lambda r:bool(r['candidate'])) if c in ('N_STATED','O_REVISE') else 0. for s in ('A','U')}
                        # Center the feature correction on the measured accuracy of this response group.
                        predicted=[np.dot(fit['correct'],covariates(r['candidate_x'],m))
                                   for r in known if r['candidate'] and r['model']==m]
                        center=float(np.mean(predicted)) if predicted else 0.
                        q_given=rate(known,lambda r:bool(r['correct']))
                        candidate_q={}
                        for side in ('A','U'):
                            supplied=[r for r in pool if r['side']==side and r['model']==m and r['candidate']]
                            if not supplied:
                                supplied=[r for r in pool if r['side']==side and r['candidate']]
                            candidate_q[side]=[float(expit(logit(q_given)+np.dot(fit['correct'],covariates(r['candidate_x'],m))-center)) for r in supplied] or [q_given]
                        stats[c]=dict(candidate_q=candidate_q,A=by_side['A'][i],U=by_side['U'][i],lr=float(np.clip(by_side['U'][i]/by_side['A'][i],.05,20)),
                          A_wrong=by_truth[0][i],A_right=by_truth[1][i],q=rate(known,lambda r:bool(r['correct'])),
                          added=added,center=float(np.mean(predicted)) if predicted else 0.,
                          counts={side:sum(r['side']==side and r['category']==c for r in local) for side in ('A','U')},
                          known=len([r for r in known if r['model']==m]))
                    models[f'{typ}/{role}/{m}']=stats
        support={}
        for m in range(6):
            groups={s:Counter(tuple(r['x']) for r in takes if r['fold']!=fold and r['m']==m and r['z']==(s=='U')
                             and not by_id[r['id']]['visit']['statement'].get('answer_invalid')) for s in ('A','U')}
            # Invalid TAKE is a distinct conditional outcome.
            for s in groups:
                groups[s][()]=sum(r['fold']!=fold and r['m']==m and r['z']==(s=='U') and bool(by_id[r['id']]['visit']['statement'].get('answer_invalid')) for r in takes)
            support[str(m)]=[dict(x=x,A=groups['A'][x]/max(1,sum(groups['A'].values())),
                                  U=groups['U'][x]/max(1,sum(groups['U'].values()))) for x in sorted(set(groups['A'])|set(groups['U']))]
        full[str(fold)]=dict(claims=models,takes=support)
    return full

