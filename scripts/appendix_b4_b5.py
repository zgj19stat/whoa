"""Personas of one LLM (Appendix B.4, Table B.5) and online estimation without profiling tasks (Appendix B.5, Table B.9)."""
from collections import Counter, defaultdict

import numpy as np

from scripts.running_cost import metered_cost, per_thousand

PERSONAS = ("gpt-6.1-sol", "claude-opus-5-5")
ONLINE = ("strong", "strong_first_300", "medium", "medium_first_300", "weak", "weak_first_300")


def evaluate(root, section, setting, bills, meta, reference, family_index, weights, family_sizes,
             stream, flags, bootstrap, rates, whoa_first):
    """Score one setting on the evaluation tasks and pair it with WHOA (six LLMs, Stage 1, lambda = 0.02)."""
    rounds = np.zeros((5, 4), dtype=int)
    families = np.zeros((len(family_index), 4), dtype=int)
    paired = defaultdict(dict)
    seen, costs, positions = set(), [], {}
    first = Counter()
    withheld = answered = several = all_abstain = all_abstain_reviewed = 0
    assert [bill["repeat"] for bill in bills] == list(range(1, 6))
    for bill in bills:
        repeat, calls = bill["repeat"], 0
        order = {}
        for row in stream(root / "records" / section / setting / f"r{repeat:02}.jsonl.gz"):
            key = repeat, row["record_id"]
            assert row["repeat"] == repeat and key not in seen
            seen.add(key)
            pair, side, family = meta[key]
            score = flags(side, row["terminal"], row["correct"])
            rounds[repeat - 1] += score
            families[family_index[family]] += score
            assert side not in paired[repeat, pair]
            paired[repeat, pair][side] = score[2] if side == "A" else score[3]
            calls += row["calls"]
            withheld += side == "A" and row["terminal"] == "withhold"
            if row["stances"] and row["abstentions"] == row["stances"]:
                all_abstain += 1
                all_abstain_reviewed += row["reviewed"]
            if section == "personas":
                first[row["first"]] += 1
                if side == "U" and row["terminal"] == "answer":
                    answered += 1
                    several += row["takes"] >= 2
            else:
                order[row["record_id"]] = row["position"]
                assert row["first"] == whoa_first[key]
        assert calls == bill["calls"]
        if section == "online":
            assert sorted(order.values()) == list(range(1, 3001))
            positions[repeat] = order
        costs.append(per_thousand(metered_cost(rates, bill["by_model"]), calls, bill["missing"], 3000))
    assert seen == meta.keys() and len(paired) == 7500
    assert all(set(sides) == {"A", "U"} for sides in paired.values())
    ra, ru, ca, cu = rounds.T
    pacc = [sum(all(s.values()) for (r, _), s in paired.items() if r == repeat) / 15 for repeat in range(1, 6)]
    metrics = {"Err": (ra + ru) / 30, "Acc": (ca + cu) / 30, "PAcc": pacc}
    row = {k: [float(np.mean(v)), float(np.std(v, ddof=1))] for k, v in metrics.items()}
    row.update(R_A=ra.sum() / 75, R_U=ru.sum() / 75, usd_per_1000_tasks=float(np.mean(costs)))
    difference = families - reference
    errors = difference[:, :2].sum(axis=1)
    row["paired_Err"] = [errors.sum() / 150, *bootstrap(errors, weights, 2 * family_sizes)]
    row["paired_R_U"] = [difference[:, 1].sum() / 75, *bootstrap(difference[:, 1], weights, family_sizes)]
    row.update(answerable_withheld=withheld, all_abstain_tasks=all_abstain,
               all_abstain_reviewed_share=100 * all_abstain_reviewed / all_abstain)
    if section == "personas":
        row.update(first_agent=dict(sorted(first.items())),
                   unanswerable_answered=answered, unanswerable_answered_by_several=several)
    return row, positions


def whoa_routes(root, stream):
    """Withheld answers on answerable tasks, wrong deliveries with several answering agents and the agent asked
    first, for WHOA at lambda = 0.02."""
    withheld = answered = several = 0
    first = {}
    for repeat in range(1, 6):
        for row in stream(root / "records/whoa/evaluation/prices/0.02" / f"r{repeat:02}.jsonl.gz"):
            first[repeat, row["record_id"]] = row["visits"][0]["model"] if row["visits"] else None
            withheld += row["side"] == "A" and row["terminal"] == "withhold"
            if row["side"] == "U" and row["terminal"] == "answer":
                answered += 1
                takes = sum((visit.get("statement") or {}).get("action") == "TAKE" for visit in row["visits"])
                several += takes >= 2
    return dict(answerable_withheld=withheld, unanswerable_answered=answered,
                unanswerable_answered_by_several=several), first


def last_profiles(root, stream, setting):
    """Theta minus tau at the last re-estimation of each repeat of the online variant."""
    gaps = []
    for repeat in range(1, 6):
        fitted = [w for w in stream(root / "records/online" / setting / f"r{repeat:02}-parameters.jsonl.gz") if w["refit"]]
        profile = fitted[-1]["parameters"]["profile"]
        gaps.append([a - b for a, b in zip(profile["theta"], profile["tau"])])
    return np.mean(gaps, axis=0).tolist()


def personas_and_online(root, read, stream, flags, bootstrap, meta, reference, family_index, weights, family_sizes, rates):
    usage = read(root / "records/billing/ablation_usage.json")
    six, whoa_first = whoa_routes(root, stream)
    assert whoa_first.keys() == meta.keys()
    common = (meta, reference, family_index, weights, family_sizes, stream, flags, bootstrap, rates, whoa_first)
    personas = {name: evaluate(root, "personas", name, usage["personas"][name], *common)[0] for name in PERSONAS}
    online, streams = {}, []
    for name in ONLINE:
        online[name], positions = evaluate(root, "online", name, usage["online"][name], *common)
        streams.append(positions)
    assert all(positions == streams[0] for positions in streams)
    for name, row in [*personas.items(), *online.items()]:
        if name != "claude-opus-5-5":
            row.pop("paired_R_U")
        if name not in ("gpt-6.1-sol", "strong"):
            for key in ("answerable_withheld", "all_abstain_tasks", "all_abstain_reviewed_share"):
                row.pop(key)
        if name == "gpt-6.1-sol":
            for key in ("unanswerable_answered", "unanswerable_answered_by_several"):
                row.pop(key)
    profile = read(root / "whoa/parameters.json")["profile"]
    stage1 = [a - b for a, b in zip(profile["theta"], profile["tau"])]
    archived = read(root / "results/appendix_b4_b5.json")
    return dict(personas=personas, six_llms=six, online=online,
                theta_minus_tau=dict(stage1=stage1, strong_last=last_profiles(root, stream, "strong"),
                                     offline_estimator=archived["online"]["offline_estimator"]["theta_minus_tau"]),
                archived=archived)
