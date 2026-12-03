from collections import Counter
import gzip,hashlib,json
from pathlib import Path
from baselines.stage3_rules import sha


def wire_events(path,expected):
    assert sha(path)==expected['ledger_sha256']
    sent={};seen=set();models=Counter()
    with gzip.open(path,'rt') as f:
        for line in f:
            e=json.loads(line);rid=e['request_id']
            if e['event']=='sent':
                assert rid not in sent;sent[rid]=e;models[e['model']]+=1
            else:
                assert e['event']=='received' and rid in sent and rid not in seen
                assert e['body_sha256']==sent[rid]['body_sha256'] and e['response']['request_id']==rid
                assert e['model']==sent[rid]['model'];seen.add(rid)
    assert seen==set(sent) and len(seen)==expected['calls'] and models==Counter(expected['by_model'])
    return seen

