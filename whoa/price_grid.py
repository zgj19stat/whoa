"""Check the five WHOA asking costs on the same evaluation tasks."""
from collections import Counter
from pathlib import Path
from baselines.stage3_rules import indicators, load_rows

GRID = Path(__file__).resolve().parents[1] / "records/whoa/evaluation/prices"
PRICES = ("0.01", "0.02", "0.03", "0.04", "0.05")


def verify_grid(expected):
    tasks = {}
    for price in PRICES:
        totals = Counter()
        for repeat in range(1, 6):
            rows = load_rows(GRID / price / f"r{repeat:02}.jsonl.gz")
            ids = {(r["record_id"], r["pair"], r["side"]) for r in rows}
            assert len(rows) == len(ids) == 3000 and tasks.setdefault(repeat, ids) == ids
            assert Counter(r["side"] for r in rows) == {"A": 1500, "U": 1500}
            for row in rows:
                assert row["repeat"] == repeat
                totals.update(indicators(row["side"], row))
        assert totals == expected["WHOA", price], price
