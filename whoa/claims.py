import random
from collections import defaultdict
from .formats import material
from .features import features
from .common import uid


OWNER=('O_KEEP_Q','O_KEEP_N','O_WITHDRAW','O_REVISE')


NEW=('N_STATED','N_NOT','N_UNCLEAR')


def target(kind,source,candidate=None,weak=None):
    identifier=uid(kind,source['id'],candidate['id'] if candidate else None,weak)
    return dict(id=identifier,kind=kind,source=source['id'],author=candidate['model'] if candidate else None,
        candidate=candidate,missing=source['statement'].get('missing',''),weak=weak)


def targets_cal(obs, records):
    groups=defaultdict(list)
    for r in obs:groups[r['record_id']].append(r['visit'])
    out=[]
    for rid,vs in sorted(groups.items()):
        rng=random.Random(uid('P3-targets-20261128',rid))
        vs=list(vs); rng.shuffle(vs)
        good=[v for v in vs if v['statement'] and v['statement']['action']=='TAKE' and not v['statement'].get('answer_invalid')]
        missing=[v for v in vs if v['statement'] and v['statement'].get('missing')]
        for group,kind in [(missing,'T1'),(good,'T2')]:
            chosen=set()
            for v in group:
                if v['model'] in chosen:continue
                if kind=='T2':
                    weak=features(v['statement'],material(records[rid]['text'])[0])[1]
                    if not weak:continue
                    t=target('T2',v,v,weak)
                else:
                    others=[c for c in good if c['model']!=v['model']]
                    c=rng.choice(others or good) if good else None
                    t=target('T1' if c else 'T3',v,c)
                out.append(dict(t,record_id=rid));chosen.add(v['model'])
                if len(chosen)==2:break
    return out
