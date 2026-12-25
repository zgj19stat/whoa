"""Reapply the three common aggregation rules to the archived decisions."""
from collections import Counter
from .stage3_rules import STAGE, baseline, indicators, load_rows, order_for, verifier_prefixes, vote_prefixes


def verify_baselines(expected):
    totals = {(arm, f"K{k}"): Counter()
              for arm in ("original", "verifier", "vote") for k in range(1, 7)}
    for repeat in range(1, 6):
        first = baseline(repeat)
        for row in first.values():
            for k in range(1, 7):
                result = row if k >= len(row["visits"]) else {"terminal": "mark", "correct": None}
                totals["original", f"K{k}"].update(indicators(row["side"], result))
        for arm in ("verifier", "vote"):
            rows = load_rows(STAGE / arm / f"r{repeat:02}.jsonl.gz")
            assert len(rows) == 3000 and {r["record_id"] for r in rows} == first.keys()
            for row in rows:
                source = first[row["record_id"]]
                order = order_for(source)
                assert all(row[k] == order[k] for k in ("repeat","pair","side","order","prefix_length"))
                calls = row["calls"]
                if arm == "verifier":
                    decisions = verifier_prefixes(source, calls)
                    assert decisions == row["outcomes"]
                else:
                    assert [call["model"] for call in calls] == order["order"]
                    decisions = vote_prefixes(row["pair"], repeat, calls)
                    for decision, stored in zip(decisions, row["outcomes"]):
                        assert all(decision[k] == stored[k] for k in ("picked","answer","calls"))
                        if decision["terminal"] == "answer":
                            grade = stored["grading"]
                            terminal = {"candidate": "answer", None: "technical"}.get(grade["delivery"], "no_candidate")
                            if terminal == "answer" and row["side"] == "A" and not grade["em"]:
                                if grade["equivalence"] is None:
                                    terminal = "technical"
                                assert stored["correct"] == grade["equivalence"]
                            assert stored["terminal"] == terminal
                        else:
                            assert stored["terminal"] == decision["terminal"]
                assert len(row["outcomes"]) == len(decisions) == 6
                for k, stored in enumerate(row["outcomes"], 1):
                    totals[arm, f"K{k}"].update(indicators(row["side"], stored))
    for key, counts in totals.items():
        assert counts == expected[key], key
