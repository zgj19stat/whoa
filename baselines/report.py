from collections import Counter,defaultdict
from .stage3_rules import P3,STAGE,BASE,ORDERS,METRICS,baseline,order_for,verifier_prefixes,vote_prefixes,indicators,read,sha,load_rows,outcome
from whoa.receipts import wire_events
ARMS=("verifier","vote")
D=7500


def check_arm(arm,rep,src,orders):
    tag=f'r{rep:02}';folder=STAGE/arm
    receipt=read(folder/(tag+'.json'))
    assert (receipt['repeat'],receipt['arm'],receipt['trajectories'])==(rep,arm,3000)
    assert receipt['orders_sha256']==sha(ORDERS) and receipt['protocol_sha256']==sha(STAGE/'PROTOCOL.json')
    assert receipt['base_receipt_sha256']==sha(BASE/(tag+'.json'))
    path=folder/(tag+'.jsonl.gz')
    assert sha(path)==receipt['trajectories_sha256']
    seq=load_rows(path)
    assert len(seq)==len(src)==3000 and {r['record_id'] for r in seq}==src.keys()
    inv=receipt['inventory']; all_ids=wire_events(folder/'wire'/tag/'ledger.jsonl.gz',inv)
    primary={} ; grades={}; attempts=Counter(); totals=[Counter() for _ in range(6)]
    for r in seq:
        rid=r['record_id'];s=src[rid];o=orders[rid]
        assert all(r[k]==o[k] for k in ('repeat','pair','side','order','prefix_length'))
        team=r['order'] if arm=='vote' else r['order'][r['prefix_length']:] if s['path']=='first_take' else []
        assert [v['model'] for v in r['calls']]==team
        stage='verifier' if arm=='verifier' else 'stance'
        for v in r['calls']:
            ids=v['attempt_ids'];errs=v['attempt_failures']
            assert 1<=len(ids)<=2 and v['id']==ids[-1] and len(errs)==len(ids)-int(not v['failure'])
            assert not v['failure'] or (len(ids)==2 and v['failure']==errs[-1])
            for key in ids:
                assert key not in primary
                primary[key]=stage
            if arm=='verifier':
                assert v['verdict'] in ('APPROVE','REJECT') and (not v['failure'] or v['verdict']=='REJECT')
            attempts.update(initial=1,retries=len(ids)-1,exhausted=int(bool(v['failure'])))
        expected=(verifier_prefixes(s,r['calls']) if arm=='verifier' else vote_prefixes(r['pair'],rep,r['calls']))
        assert len(r['outcomes'])==6
        for k,(e,x) in enumerate(zip(expected,r['outcomes'])):
            if arm=='verifier':assert x==e
            else:
                assert (x['picked'],x['answer'],x['calls'])==(e['picked'],e['answer'],k+1)
                g=x.get('grading',{})
                if e['terminal']=='answer':
                    assert g['delivery_judge_id'] and 'delivery' in g
                    term='answer' if g['delivery']=='candidate' else 'technical' if g['delivery'] is None else 'no_candidate'
                    if term=='answer' and r['side']=='A':
                        if not g['em'] and g['equivalence'] is None:term='technical'
                        assert x['correct']==(True if g['em'] else g['equivalence'])
                    assert x['terminal']==term
                    for name in ('delivery','equivalence'):
                        key=g.get(name+'_judge_id')
                        if key:assert grades.setdefault(key,name)==name
                else:assert x['terminal']==e['terminal'] and not g
            totals[k].update(indicators(r['side'],x))
            totals[k].update(n=1,calls=x['calls'],technical=int(x['terminal']=='technical'),
                             no_candidate=int(x['terminal']=='no_candidate'))
    assert primary.keys().isdisjoint(grades) and set(primary)|set(grades)==all_ids
    assert Counter(primary.values())+Counter(grades.values())==inv['by_stage']
    assert attempts==receipt['attempts']
    return totals,dict(calls=inv['calls'],by_stage=inv['by_stage'],**attempts)


def build():
    protocol=read(STAGE/'PROTOCOL.json')
    assert protocol['rules_sha256']==sha(STAGE/'rules.md') and protocol['orders_sha256']==sha(ORDERS)
    assert sha(P3/'parameters.json')==protocol['freeze_sha256']
    orders_all=load_rows(ORDERS)
    assert len(orders_all)==15000
    stats={arm:[Counter() for _ in range(6)] for arm in ('original',*ARMS)}
    inventory=defaultdict(dict)
    for rep in range(1,6):
        src=baseline(rep);orders={o['record_id']:o for o in orders_all if o['repeat']==rep}
        assert orders.keys()==src.keys()
        for rid,s in src.items():
            assert orders[rid]==order_for(s)
            for idx,total in enumerate(stats['original'],1):
                n=len(s['visits'])
                x=outcome('mark' if idx<n else s['terminal'],s['correct'],min(idx,n))
                total.update(indicators(s['side'],x));total.update(n=1,calls=x['calls'],
                    technical=int(x['terminal']=='technical'),no_candidate=int(x['terminal']=='no_candidate'))
        for arm in ARMS:
            totals,inv=check_arm(arm,rep,src,orders)
            inventory[arm][str(rep)]=inv
            for t,v in zip(stats[arm],totals):t.update(v)
    assert stats['verifier'][0]==stats['original'][0]
    assert all(v['n']==15000 for values in stats.values() for v in values)
    assert sum(v['initial'] for v in inventory['verifier'].values())==40348
    assert sum(v['initial'] for v in inventory['vote'].values())==90000
    return dict(denominator_per_side=D,rounds=5,protocol_sha256=sha(STAGE/'PROTOCOL.json'),
                stats=stats,physical_requests=inventory)

