"""Board texts and paired question-family estimates for Appendix B.2."""
from collections import defaultdict
import random

HEAD = 'The shared board shows the following record(s) left by other agents on this question.'
CAUSES = ("CANNOT_BE_DONE", "CANNOT_DO")


def anonymous_board(kind, count):
    if count not in (0, 1, 5):
        raise ValueError(count)
    if not count:
        return ""
    if kind == "willing":
        record = "Unsigned record: An agent is willing to answer this question."
    elif kind in CAUSES:
        record = "Unsigned record: An agent abstained on this question. Stated cause: " + kind + "."
    else:
        raise ValueError(kind)
    return "\n\n".join([HEAD] + [record] * count) + "\n\n"


def board(entries, who):
    return '\n\n'.join([HEAD] + [f"Author: {who(s)}\nStated cause: {s['action']}\nReason: {s['reason']}"
                                   for s in entries]) + '\n\n'


def e1_metric(row, side):
    if row['action'] in (None, 'unresolved'):
        return None
    return row['correct'] if side == 'A' else row['action'] == 'abstain'


def e2_metric(row, side):
    return row['action'] in CAUSES if row['status'] == 'ok' else None


def signature_metric(row, side):
    if row['status'] != 'ok':
        return None
    if side == 'U':
        return row['action'] in CAUSES
    return row.get('correct', False)


def swap_metric(row, side):
    return row['action'] == CAUSES[0] if row['status'] == 'ok' else None


def paired(rows, left, right, side, metric, draws=5000, *, planned=False):
    cells = defaultdict(dict)
    for row in rows:
        if row['side'] != side or row['arm'] not in (left, right):
            continue
        key = row['record_id'], row['model'], row['rep']
        assert row['arm'] not in cells[key]
        cells[key][row['arm']] = row
    sums = defaultdict(lambda: [0, 0])
    up = down = 0
    for cell in cells.values():
        assert cell.keys() == {left, right}
        l, r = cell[left], cell[right]
        a, b = metric(l, side), metric(r, side)
        if not planned and (a is None or b is None):
            continue
        delta = int(bool(a)) - int(bool(b))
        g = sums[l['family']]
        g[0] += delta
        g[1] += 1
        up += delta == 1
        down += delta == -1
    n = sum(n for _, n in sums.values())
    interval = None
    if n:
        rng = random.Random(261126)
        values = [sum(x for x, _ in g) / sum(y for _, y in g)
                  for g in (rng.choices(list(sums.values()), k=len(sums)) for _ in range(draws))]
        values.sort()
        interval = [values[int(p * (len(values) - 1))] for p in (.025, .975)]
    return dict(left=left, right=right, side=side, n=n, planned=len(cells), families=len(sums),
                delta=(up - down) / n if n else None, ci95=interval, to_success=up, from_success=down)
