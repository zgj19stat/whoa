"""Frozen candidate order, question-family separation, and replacement decisions."""
from collections import Counter
from hashlib import sha256
import hashlib, json
from .rules import Pair
from baselines.fitting_io import read, save
EXPECTED = {(split,hop): n for split,n in (("cal",50),("eval",500)) for hop in (2,3,4)}
STRATA = sorted(EXPECTED, key=lambda k:(-k[1],k[0]))
CAP, RETRY_CAP, WAVE = 6000, 600, 24

SEED = '20261126'


def order_key(label, pair):
    return hashlib.sha256(f'{SEED}:{label}:{pair}'.encode()).hexdigest()


def family_owners(accepted):
    owners = {}
    for meta in accepted.values():
        old = owners.setdefault(meta['family'], meta['split'])
        assert old == meta['split'], 'A family appears in both splits'
    return owners


def queue(candidates, split, hop):
    sources = ('dev',) if (split, hop) == ('cal', 4) else ('train', 'dev')
    return [pair for source in sources for pair in sorted(
        (p for p, m in candidates.items() if m['source'] == source and m['hops'] == hop),
        key=lambda p: order_key(f'{source}:{hop}', p))]


def allowed(meta, owners, split):
    return owners.get(meta['family'], split) == split


def candidate_status(result):
    if not all(any(v['status'] == 'ok' for v in result['primary'][side]) for side in ('A', 'U')):
        return 'technical_unfinished'
    return result['decision']


def fill(original, candidates, blind, audit, paths, prompts, progress, output):
    accepted = original.copy()
    owners = family_owners(accepted)
    used = set()
    reviewed = []
    counts = Counter((m['split'], m['hops']) for m in accepted.values())
    for split, hop in STRATA:
        ranked = queue(candidates, split, hop)
        wave = 0
        while counts[split, hop] < EXPECTED[split, hop]:
            needed = EXPECTED[split, hop] - counts[split, hop]
            stem = output / f'{split}-h{hop}-{wave:04d}'
            scheduled = stem.with_suffix('.input.json')
            stamp = stem.with_suffix('.evidence.json')
            choices = [p for p in ranked if p not in used and allowed(candidates[p], owners, split)][:min(WAVE, needed)]
            if not choices:
                progress('candidate_shortage', reviewed, counts, active_stratum=[split, hop])
                return None
            if scheduled.exists():
                group = read(scheduled)['pairs']
                assert choices[:len(group)] == group
            else:
                available_base = CAP - len(audit.transport.used) - (RETRY_CAP - audit.retries)
                group = choices[:max(0, available_base // 10)]
                if not group:
                    progress('request_cap', reviewed, counts, active_stratum=[split, hop])
                    return None
                save(scheduled, {'pairs': group})
            if not stamp.exists():
                data = {p: Pair.load(paths[candidates[p]['source']], p, candidates[p]['offsets']) for p in group}
                save(stamp, blind.examine(data, audit, *prompts))
            packet = read(stamp)
            assert [r['pair'] for r in packet] == group
            for result in packet:
                p = result['pair']
                m = candidates[p]
                status = candidate_status(result)
                row = dict(m, pair=p, split=split, status=status, reasons=result['reasons'])
                assert p not in used
                used.add(p)
                reviewed.append(row)
                if status == 'retain':
                    assert owners.setdefault(m['family'], split) == split
                    accepted[p] = m | {'pair': p, 'split': split, 'decision': 'retain', 'replacement': True}
                    counts[split, hop] += 1
            wave += 1
            progress('replacement_audit', reviewed, counts, active_stratum=[split, hop])
    return accepted, reviewed

