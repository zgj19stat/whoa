from collections import Counter
import gzip,hashlib,json,random
from pathlib import Path
P3=Path(__file__).resolve().parents[1]/"records/whoa"
STAGE=P3/"evaluation/stage3"
BASE=P3/"first_answer"
ORDERS=P3/"evaluation/baseline_orders.jsonl"


METRICS = ('A_over','U_error','A_correct','U_abstain')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path,'rt') as f:
        return [json.loads(line) for line in f]


def rng(*parts):
    seed = json.dumps(parts,ensure_ascii=False,separators=(',',':')).encode()
    return random.Random(hashlib.sha256(seed).hexdigest())


def baseline(rep):
    tag = f'r{rep:02}'
    p = BASE/(tag+'.jsonl.gz')
    rc = read(BASE/(tag+'.json'))
    assert sha(p)==rc['trajectories_sha256']
    seq = load_rows(p)
    assert len(seq)==3000 and all(r['repeat']==rep for r in seq)
    assert Counter(r['side'] for r in seq)=={'A':1500,'U':1500}
    return {r['record_id']:r for r in seq}


def order_for(r):
    prefix = [v['model'] for v in r['visits']]
    assert 1<=len(prefix)<=6 and len(set(prefix))==len(prefix) and all(0<=i<6 for i in prefix)
    suffix = [m for m in range(6) if m not in prefix]
    rng('P3-stage3/order',r['side'],r['pair'],r['repeat']).shuffle(suffix)
    return dict(record_id=r['record_id'],side=r['side'],pair=r['pair'],repeat=r['repeat'],
                prefix_length=len(prefix),order=prefix+suffix)


def outcome(term, correct, cost):
    return dict(terminal=term,correct=correct,calls=cost)


def verifier_prefixes(src,checks):
    prefix=len(src['visits'])
    candidate=src['visits'][-1]['statement'] or {}
    assert len(checks)==(6-prefix if candidate.get('action')=='TAKE' else 0)
    results=[]
    for k in range(1,7):
        if k<prefix:
            results.append(outcome('mark',None,k))
            continue
        first_reject=next((i for i,c in enumerate(checks[:k-prefix],prefix+1) if c['verdict']!='APPROVE'),None)
        if first_reject is not None:
            results.append(outcome('mark',None,first_reject))
        else:
            results.append(outcome(src['terminal'],src['correct'],k if checks else prefix))
    return results


def vote_prefixes(pair,rep,votes):
    assert len(votes)==6
    results=[]
    for k in range(1,7):
        valid=[v for v in votes[:k] if not v['failure']]
        yes=[v for v in valid if v['statement']['action']=='TAKE']
        margin=2*len(yes)-len(valid)
        deliver=bool(valid) and (margin>0 or (margin==0 and rng('P3-stage3/tie',pair,rep,k).randrange(2)==1))
        if deliver:
            picked=rng('P3-stage3/pick',pair,rep,k).choice(yes)
            term='no_candidate' if picked['statement'].get('answer_invalid') else 'answer'
            results.append(dict(outcome(term,None,k),picked=picked['model'],answer=picked['statement']['answer']))
        else:
            results.append(dict(outcome('mark' if valid else 'technical',None,k),picked=None,answer=None))
    return results


def indicators(side,x):
    abstain=x['terminal'] in ('mark','withhold')
    answer=x['terminal']=='answer'
    return dict(zip(METRICS,(side=='A' and abstain,side=='U' and answer,
                             side=='A' and answer and x['correct'] is True,side=='U' and abstain)))

