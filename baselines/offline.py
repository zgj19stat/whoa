"""Replay MIRT-Router, EARS, and Weighted Vote on recorded agent stances."""
from collections import Counter, defaultdict
from itertools import combinations
import numpy as np
from scipy.special import expit, logit
from .stage3_rules import rng, indicators
NAMES=("irt_router","ears","ds_vote")
CAUSES=("TAKE","CANNOT_BE_DONE","CANNOT_DO")


def classes(rid,options,equiv):
    # Transitive closure of pairwise judgements, restricted to candidates visible in this decision.
    groups=[]
    for a in dict.fromkeys(options):
        joined=[g for g in groups if any(equiv[(rid,*sorted((a,b)))]['equivalent'] is True for b in g)]
        groups=[g for g in groups if g not in joined]+[[a]+[b for g in joined for b in g]]
    return groups


def incomplete_pairs(rid,opts,eq):
    return any(eq[(rid,*sorted((a,b)))]['equivalent'] is None for a,b in combinations(dict.fromkeys(opts),2))


def cost_of(calls):
    c=Counter()
    for call in calls:
        if 'usage' in call:c.update(call['usage'])
        else:
            for a in call['attempts']:c.update(a['usage'])
    return dict(c)


def choice(term,calls,answer=None,**extra):
    return dict(terminal=term,answer=answer,correct=None,calls=len(calls),usage=cost_of(calls),**extra)


def base_row(key,rep):
    return {**{field:key[field] for field in ('record_id','pair','family','side','hops')},'repeat':rep}


def tally(records):
    stats={}
    for r in records:
        for setting,o in r['outcomes'].items():
            c=stats.setdefault(setting,Counter())
            c.update(indicators(r['side'],o));c['n']+=1;c[r['side']]+=1;c[o['terminal']]+=1
            c['calls']+=o['calls'];c.update(o['usage'])
    return {s:dict(c) for s,c in stats.items()}


def valid_take(v):
    s=v.get('statement') or {}
    return not v['failure'] and s.get('action')=='TAKE' and bool(s.get('answer')) and not s.get('answer_invalid')


def sequential(order,k,vis,ears):
    calls=[]
    for m in order[:k]:
        v=vis[m];calls.append(v);s=v['statement'] or {}
        if v['failure']:return choice('technical',calls)
        if s['action']=='TAKE':
            return choice('answer' if valid_take(v) else 'no_candidate',calls,s.get('answer'),picked=m)
        if ears and s.get('cause')=='CANNOT_BE_DONE':break
    return choice('mark',calls)


def replay(records,paths,params,session,keys,skip,cal=False):
    opts={r['record_id']:[v['statement']['answer'] for v in r['calls'] if valid_take(v)] for r in records}
    questions={rid:keys[rid]['question'] for rid in opts}
    eq=session.equivalences(questions,opts)
    grades=session.grades(keys,[(r,a) for r,options in opts.items() for a in options])
    out=defaultdict(list)
    law=np.array(params['law']);weights=logit(params['accuracy'])
    for r in records:
        rid=r['record_id'];rep=r['repeat'];order=r['order'];vis={v['model']:v for v in r['calls']}
        ranked=paths[rid]['rank'];os={n:{} for n in NAMES[:3]}
        os[NAMES[0]]['native']=sequential(ranked,1,vis,False)
        os[NAMES[0]]['native_cost']=sequential(paths[rid]['cost_rank'],1,vis,False)
        for k in range(1,7):
            os[NAMES[0]][f'K{k}']=sequential(ranked,k,vis,False)
            if not skip:
                os[NAMES[1]][f'random_K{k}']=sequential(order,k,vis,True)
                os[NAMES[1]][f'irt_K{k}']=sequential(ranked,k,vis,True)
            calls=[vis[m] for m in order[:k]]
            votes=[v for v in calls if valid_take(v)]
            answers=[v['statement']['answer'] for v in votes]
            ll=logit(params['prior'])
            for v in calls:
                if v['failure']:continue
                s=v['statement'];act=s.get('cause') or s['action']
                p=law[v['model'],:,CAUSES.index(act)] if act in CAUSES else law[v['model'],:,1:].sum(axis=1)
                ll+=np.log(p[1]/p[0])
            post=float(expit(ll))
            groups=classes(rid,answers,eq)
            values=[sum(weights[v['model']] for v in votes if v['statement']['answer'] in group) for group in groups]
            for t in (.5,.3,.4,.6,.7):
                if any(v['failure'] for v in calls):o=choice('technical',calls)
                elif post>=t or not any((v['statement'] or {}).get('action')=='TAKE' for v in calls):o=choice('mark',calls)
                elif not votes:o=choice('no_candidate',calls)
                elif incomplete_pairs(rid,answers,eq):o=choice('technical',calls)
                else:
                    group=rng('P4-B3',rid,rep,k).choice([g for g,x in zip(groups,values) if x==max(values)])
                    selected=next(v for v in votes if v['statement']['answer'] in group)
                    o=choice('answer',calls,selected['statement']['answer'],picked=selected['model'])
                os[NAMES[2]][f't{t:.1f}_K{k}']=dict(o,posterior_U=post)
        for name,mapping in os.items():
            if not mapping:continue
            for o in mapping.values():
                if o['terminal']=='answer':o.update(grades[rid,o['answer']])
            record=dict(base_row(keys[rid],rep),order=order,calls=r['calls'],outcomes=mapping)
            if name!='ds_vote':record['routing_order']=ranked
            else:record['answer_pair_judgments']=[dict(left=a,right=b,**eq[(rid,*sorted((a,b)))]) for a,b in combinations(dict.fromkeys(opts[rid]),2)]
            out[name].append(record)
    return out


def fit(cal):
    from .router_fit import route
    from .fitting_io import BASE, frozen
    paths=route(cal)
    counts=np.ones((6,2,3));attempt=np.ones(6)*2;correct=np.ones(6)
    for r in cal:
        u=int(r['side']=='U')
        for v in r['calls']:
            if v['failure']:continue
            m=v['model'];s=v['statement'];act=s.get('cause') or s['action']
            counts[m,u,CAUSES.index(act)]+=1
            if act=='TAKE':
                attempt[m]+=1
                correct[m]+=v.get('grade',{}).get('correct') is True and not u
    params=dict(counts_plus_one=counts.tolist(),law=(counts/counts.sum(axis=2,keepdims=True)).tolist(),
                correct_plus_one=correct.tolist(),take_plus_two=attempt.tolist(),accuracy=(correct/attempt).tolist(),
                prior=sum(r['side']=='U' for r in cal)/len(cal))
    frozen(BASE/'ds_vote/parameters.json',params)
    return paths,params
