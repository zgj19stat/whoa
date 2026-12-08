"""Compute the profiling-size ablation and the profiling-replay threshold contrasts."""
import csv
from collections import Counter, defaultdict
from itertools import product

import numpy as np

from scripts.running_cost import metered_cost, per_thousand


def verify_profiling_subsets(root, stream):
    data = root / "data/musique_audited"
    manifest = {row["pair"]: row["hops"] for row in stream(data / "profiling_pairs.jsonl")}
    with (data / "profiling_subsets.csv").open() as src:
        memberships = list(csv.DictReader(src))
    subsets = {row["pair"]: int(row["smallest_subset"]) for row in memberships}
    assert len(subsets) == len(memberships) == 75 and subsets.keys() <= manifest.keys()
    assert set(subsets.values()) == {15, 30, 75}
    for size in (15, 30, 75):
        hops = Counter(manifest[pair] for pair, first in subsets.items() if first <= size)
        assert hops == {2: size // 3, 3: size // 3, 4: size // 3}


def size_ablation(root, section, meta, reference, family_index, weights, family_sizes,
                  stream, flags, bootstrap, billing, rates):
    """Evaluate the fixed-size teams or the nested profiling subsets on the same tasks."""
    result = {}
    figure_counts = {}
    for size, bills in billing[section].items():
        rounds = np.zeros((5, 4), dtype=int)
        family_errors = np.zeros(len(family_index), dtype=int)
        paired = defaultdict(dict)
        seen = set()
        round_costs = []
        total_calls = 0
        assert [b["repeat"] for b in bills] == list(range(1, 6))
        for bill in bills:
            repeat = bill["repeat"]
            calls = 0
            first_agents = Counter()
            for row in stream(root / "records" / section / size / f"r{repeat:02}.jsonl.gz"):
                key = repeat, row["record_id"]
                assert key not in seen and row.get("repeat", repeat) == repeat
                seen.add(key)
                pair, side, family = meta[key]
                score = flags(side, row["terminal"], row["correct"])
                rounds[repeat-1] += score
                family_errors[family_index[family]] += sum(score[:2])
                assert side not in paired[repeat, pair]
                paired[repeat, pair][side] = score[2] if side == "A" else score[3]
                calls += row["calls"]
                if section == "team_size":
                    first_agents[row["first"]] += 1
            if size == "8":
                assert first_agents == {m:375 for m in range(8)}
            if size == "4":
                assert set(first_agents) == {1, 2, 4, 5}
            assert calls == bill["calls"]
            total_calls += calls
            usd = metered_cost(rates, bill["by_model"])
            round_costs.append(per_thousand(usd, calls, bill["missing"], 3000))
        assert seen == meta.keys() and len(paired) == 7500
        assert all(set(sides) == {"A", "U"} for sides in paired.values())
        ra, ru, ca, cu = rounds.T
        pacc = [sum(all(s.values()) for (r, _), s in paired.items() if r == repeat)/15
                for repeat in range(1, 6)]
        metrics = {"Err": (ra+ru)/30, "Acc": (ca+cu)/30, "PAcc": pacc}
        row = dict(R_A=ra.sum()/75, R_U=ru.sum()/75, usd_per_1000_tasks=float(np.mean(round_costs)))
        if section == "team_size":
            row.update({k:[float(np.mean(v)), float(np.std(v, ddof=1))] for k,v in metrics.items()})
            figure_counts[size] = rounds.sum(axis=0)
        else:
            row.update({k:float(np.mean(v)) for k,v in metrics.items()})
            row["calls_per_task"] = total_calls/15000
        if section == "team_size" or size == "75":
            difference = family_errors - reference[:, :2].sum(axis=1)
            row["paired_Err"] = [difference.sum()/150, *bootstrap(difference, weights, 2*family_sizes)]
        result[size] = row
    return result, figure_counts


def threshold_sensitivity(path):
    with path.open() as src:
        grid = list(csv.DictReader(src))
    marks = [i/1000 for i in range(500, 976, 25)] + [.99]
    gains = [i/1000 for i in range(0, 401, 25)]
    rates = {}
    for row in grid:
        point = float(row.pop("mark")), float(row.pop("gain"))
        count = {name: int(value) for name, value in row.items()}
        assert point not in rates and count["paths"] == 6000
        abstentions = {side: sum(count[f"{side}_{term}"] for term in ("mark", "review", "withhold"))
                       for side in ("A", "U")}
        assert 0 <= count["A_correct"] <= 3000-abstentions["A"]
        # Some replay paths terminate with a technical failure on either side.
        assert 0 <= count["U_delivered"] + abstentions["U"] <= 3000
        rates[point] = np.array([abstentions["A"]/30, count["U_delivered"]/30,
                                 (abstentions["A"]+count["U_delivered"])/60,
                                 (count["A_correct"]+abstentions["U"])/60])
    assert set(rates) == set(product(marks, gains))
    fixed = rates[.9, 0.]
    changes = {p: v-fixed for p, v in rates.items()}
    shown = [(m, 0.) for m in (.5, .8, .85, .875, .9, .925, .95, .99)]
    shown += [(.9, g) for g in (.1, .2, .3, .4)]
    labels = ("R_A", "R_U", "Err", "Acc")
    return dict(grid_settings=len(rates), replays_per_setting=6000,
                reference=dict(zip(labels, fixed)),
                table7=[dict(mark=m, gain=g, **dict(zip(labels, changes[m, g]))) for m, g in shown],
                max_Err_reduction=-min(v[2] for v in changes.values()),
                max_Acc_increase=max(v[3] for v in changes.values()))
