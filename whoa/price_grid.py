from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
from baselines.stage3_rules import read,sha
from .receipts import wire_events
ROOT=Path(__file__).resolve().parents[1]/"records/whoa"
GRID=ROOT/"evaluation/prices"
PRICES=("0.01","0.02","0.03","0.04","0.05")
NEW=("0.03","0.04")
FREEZE_SHA=sha(Path(__file__).with_name("parameters.json"))


METRICS = ('A_over','U_error','A_correct','U_abstain')


def outcomes(row):
    side, term = row['side'], row['terminal']
    abst = term in ('mark','withhold')
    return dict(zip(METRICS, (side == 'A' and abst, side == 'U' and term == 'answer',
                              side == 'A' and term == 'answer' and row['correct'] is True,
                              side == 'U' and abst)))


def trajectory_requests(row):
    by_stage = defaultdict(list)
    by_stage['stance'] = [v['id'] for v in row['visits'][1:]]
    by_stage['claim'] = [v['id'] for v in row['claims']]
    if row['forced']:
        by_stage['forced'].append(row['forced']['id'])
    if row['review']:
        by_stage['review'].append(row['review']['id'])
        by_stage['same_target'].extend(row['review']['comparison_ids'])
    grade = row.get('grading',{})
    for stage in ('delivery','equivalence'):
        if grade.get(stage+'_judge_id'):
            by_stage[stage].append(grade[stage+'_judge_id'])
    return by_stage


def check_ledger(path,inv):
    if inv['calls']:
        return wire_events(path,inv)
    assert not path.exists() or path.stat().st_size==0
    assert not inv['ledger_sha256']
    return set()


def all_ledgers(rep, sources):
    tag=f'r{rep:02}'
    for src in sources:
        parent=GRID/'wire'/src/tag
        inv=read(parent/'inventory.json')
        yield parent/'ledger.jsonl.gz',inv


def verify_grid():
    spec=read(GRID/'PROTOCOL.json')
    assert spec['prices']==list(PRICES) and spec['freeze_sha256']==sha(ROOT/'parameters.json')==FREEZE_SHA
    assert spec['runner_sha256']==sha(Path(__file__))
    summary={p:dict(rounds={},metrics=Counter(),team=Counter(),new_calls_at_collection=0) for p in PRICES}
    for rep in range(1,6):
        tag=f'r{rep:02}'
        first_file=GRID/'first'/(tag+'.json')
        assert sha(first_file)==spec['first'][tag]
        first=set(read(first_file).values())
        assert len(first)==3000
        assert sha(GRID/'wire/shared'/tag/'inventory.json')==spec['shared_wire'][tag]
        observed=set(); groups=set(); identities=None
        for path,inv in all_ledgers(rep,('shared',*NEW)):
            ids=check_ledger(path,inv)
            assert ids.isdisjoint(groups) and ids.isdisjoint(first)
            groups.update(ids)
        for p,a in summary.items():
            folder=GRID/p; rc=read(folder/(tag+'.json')); tr=folder/(tag+'.jsonl.gz')
            assert rc['lambda']==float(p) and rc['repeat']==rep and rc['trajectories']==3000
            assert rc['trajectories_sha256']==sha(tr) and rc['freeze_sha256']==FREEZE_SHA
            assert rc['protocol_sha256']==sha(GRID/'PROTOCOL.json')
            keys={}; seen_first=set(); counts=Counter(); team=Counter(); uses=set()
            with gzip.open(tr,'rt') as stream:
                for row in map(json.loads,stream):
                    rid=row['record_id']; assert row['repeat']==rep and rid not in keys
                    keys[rid]=(row['pair'],row['family'],row['side'],row['visits'][0]['id'])
                    seen_first.add(row['visits'][0]['id'])
                    actions=row['visits']+row['claims']; who=Counter(v['model'] for v in actions)
                    assert row['counts']==[who[j] for j in range(6)] and max(who.values())<=2
                    assert not row['review'] or row['review']['model'] not in who
                    assert len(row['claims'])==len(set(row['checked']))==len(row['checked'])
                    for ids in trajectory_requests(row).values(): uses.update(ids)
                    counts.update(outcomes(row))
                    team.update(stance=len(row['visits']),claim=len(row['claims']),review=int(bool(row['review'])),force=int(bool(row['forced'])))
            if identities is None: identities=keys
            assert keys==identities and len(keys)==3000 and seen_first==first
            assert Counter(k[2] for k in keys.values())=={'A':1500,'U':1500}
            assert uses<=groups
            if p in NEW:
                own=read(GRID/'wire'/p/tag/'inventory.json')
                assert own==rc['inventory']
            assert spec.get('adopted_trajectories',{}).get(p,{}).get(tag,sha(tr))==sha(tr)
            observed.update(uses)
            a['rounds'][tag]=dict(metrics=counts,team=team,trajectories_sha256=sha(tr),new_calls_at_collection=rc['new_calls_at_collection'])
            a['metrics'].update(counts);a['team'].update(team);a['new_calls_at_collection']+=rc['new_calls_at_collection']
        assert observed==groups, 'Unreferenced or missing shared responses'
    for p,a in summary.items():
        a['mean_calls']=sum(a['team'].values())/15000
        if p in spec['adopted_metrics']:
            assert all(a[k]==v for k,v in spec['adopted_metrics'][p].items())
    return dict(prices=list(PRICES),rounds=5,denominator_per_side=7500,arms=summary)

