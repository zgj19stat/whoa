"""Frozen candidate order, question-family separation, and replacement decisions."""
import hashlib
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
