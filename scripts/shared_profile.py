"""WHOA with one profile shared by the six agents (Appendix B.4, Table B.6), paired with WHOA by task and repeat."""
from collections import Counter

import numpy as np

from scripts.running_cost import metered_cost, per_thousand


def follow_up(count, side, history, terminal):
    """Answerable tasks on which an agent other than Claude Opus 5.5 (index 0) is asked first and abstains."""
    if side == "A" and history and history[0][0] != 0 and history[0][1] != 0:
        count["runs"] += 1
        count["over_abstentions"] += terminal in ("mark", "withhold")
        if len(history) > 1:
            count["next_is_opus"] += history[1][0] == 0
            count["next_answers"] += history[1][1] == 0


def summary(meta, scores):
    rounds, pairs = np.zeros((5, 4)), {}
    for key, score in scores.items():
        rounds[key[0] - 1] += score
        pairs.setdefault((key[0], meta[key][1]), []).append(score[2] + score[3])
    assert len(pairs) == 7500 and all(len(v) == 2 for v in pairs.values())
    ra, ru, ca, cu = rounds.T / 15
    pacc = [sum(all(v) for (r, _), v in pairs.items() if r == repeat) / 15 for repeat in range(1, 6)]
    metrics = dict(R_A=ra, R_U=ru, Err=(ra + ru) / 2, Acc=(ca + cu) / 2, PAcc=np.array(pacc))
    return {k: [float(v.mean()), float(v.std(ddof=1))] for k, v in metrics.items()}, pairs


def shared_profile(root, read, stream, flags, rates, best_baseline):
    meta, whoa, shared = {}, {}, {}
    reviews, follow, calls = Counter(), dict(one_per_agent=Counter(), shared=Counter()), Counter()
    for repeat in range(1, 6):
        for r in stream(root / "records/whoa/evaluation/prices/0.02" / f"r{repeat:02}.jsonl.gz"):
            key = repeat, r["record_id"]
            meta[key] = r["side"], r["pair"], r["family"], r["visits"][0]["model"]
            whoa[key] = np.array(flags(r["side"], r["terminal"], r["correct"]), int)
            reviews["one_per_agent"] += bool(r.get("review"))
            history = [(v["model"], int(v["statement"]["action"] != "TAKE")) for v in r["visits"] if v.get("statement")]
            follow_up(follow["one_per_agent"], r["side"], history, r["terminal"])
        for r in stream(root / "records/shared_profile" / f"r{repeat:02}.jsonl.gz"):
            key = repeat, r["record_id"]
            assert r["repeat"] == repeat and key not in shared and r["first"] == meta[key][3]
            shared[key] = np.array(flags(meta[key][0], r["terminal"], r["correct"]), int)
            reviews["shared"] += r["reviewed"]
            calls[repeat] += r["calls"]
            follow_up(follow["shared"], meta[key][0], r["history"], r["terminal"])
    assert shared.keys() == whoa.keys()
    own, own_pairs = summary(meta, whoa)
    row, row_pairs = summary(meta, shared)
    families = {f: i for i, f in enumerate(sorted({v[2] for v in meta.values()}))}
    change, size, pair_change = np.zeros((len(families), 4)), np.zeros(len(families)), np.zeros(len(families))
    for key, (side, pair, family, _) in meta.items():
        change[families[family]] += shared[key] - whoa[key]
        if side == "A":
            size[families[family]] += 1
            pair_change[families[family]] += int(all(row_pairs[key[0], pair])) - int(all(own_pairs[key[0], pair]))

    def interval(x, weights):
        return [100 * x.sum() / size.sum(), *np.percentile(100 * (weights @ x) / (weights @ size), [2.5, 97.5]).tolist()]
    weights = np.random.default_rng(20261129).multinomial(len(families), np.ones(len(families)) / len(families), size=2000)
    generator = np.random.default_rng(0)
    pair_weights = np.array([np.bincount(generator.integers(0, len(families), len(families)), minlength=len(families))
                             for _ in range(2000)])
    row["shared_minus_one_per_agent"] = dict(Err=interval((change[:, 0] + change[:, 1]) / 2, weights),
                                             R_A=interval(change[:, 0], weights), PAcc=interval(pair_change, pair_weights))
    costs = []
    for bill in read(root / "records/billing/shared_profile_usage.json"):
        assert bill["calls"] == calls[bill["repeat"]] and not bill["missing"]
        costs.append(per_thousand(metered_cost(rates, bill["by_model"]), bill["calls"], bill["missing"], 3000))
    row.update(calls_per_task=sum(calls.values()) / 15000, usd_per_1000_tasks=float(np.mean(costs)))
    lead = {k: abs(own[k][0] - best_baseline[k][0]) for k in ("Err", "PAcc")}
    return dict(shared=row, formal_reviews=dict(reviews), first_agent_abstains={k: dict(v) for k, v in follow.items()},
                additional_over_abstentions=int(change[:, 0].sum()),
                share_of_lead={k: 100 * abs(row[k][0] - own[k][0]) / lead[k] for k in lead})
