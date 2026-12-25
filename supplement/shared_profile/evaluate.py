"""Score the shared-profile setting against WHOA on the same evaluation tasks.

Install the release records first (scripts/download_trajectories.py), then run from the repository root:
    python3 -B supplement/shared_profile/evaluate.py            # recompute and compare with results.json
    python3 -B supplement/shared_profile/evaluate.py --write    # rewrite results.json
"""
import argparse
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from scripts.running_cost import metered_cost, per_thousand  # noqa: E402


def read(path):
    return json.loads(Path(path).read_text())


def stream(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        yield from map(json.loads, source)


def flags(side, terminal, correct):
    abstain, answer = terminal in ("mark", "withhold"), terminal == "answer"
    return np.array([side == "A" and abstain, side == "U" and answer, side == "A" and answer and correct is True,
                     side == "U" and abstain], dtype=int)


def route(terminal, review):
    """Terminal action, with abstentions at the posterior threshold split by whether a formal review came first."""
    return "mark after review" if terminal == "mark" and review else terminal


def follow_up(count, side, history, terminal):
    """Answerable tasks on which an agent other than Claude Opus 5.5 (index 0) is asked first and abstains."""
    if side == "A" and history and history[0][0] != 0 and history[0][1] != 0:
        count["tasks"] += 1
        count["over_abstention"] += terminal in ("mark", "withhold")
        if len(history) > 1:
            count["asked_again"] += 1
            count["asked_opus"] += history[1][0] == 0
            count["second_answers"] += history[1][1] == 0


def load_whoa():
    meta, scores, reviewed = {}, {}, 0
    routes, follow = Counter(), Counter()
    for repeat in range(1, 6):
        for r in stream(ROOT / "records/whoa/evaluation/prices/0.02" / f"r{repeat:02}.jsonl.gz"):
            key = repeat, r["record_id"]
            meta[key] = r["side"], r["pair"], r["family"], r["visits"][0]["model"]
            scores[key] = flags(r["side"], r["terminal"], r["correct"])
            routes[f"{r['side']}/{route(r['terminal'], r.get('review'))}"] += 1
            reviewed += bool(r.get("review"))
            history = [(v["model"], int(v["statement"]["action"] != "TAKE")) for v in r["visits"] if v.get("statement")]
            follow_up(follow, r["side"], history, r["terminal"])
    return meta, scores, dict(routes=dict(sorted(routes.items())), formal_reviews=reviewed, after_first_abstention=dict(follow))


def load_shared(meta):
    scores, routes, follow, reviewed, calls = {}, Counter(), Counter(), 0, Counter()
    for repeat in range(1, 6):
        for r in stream(HERE / "records" / f"r{repeat:02}.jsonl.gz"):
            key = repeat, r["record_id"]
            side = meta[key][0]
            assert r["repeat"] == repeat and key not in scores and r["first"] == meta[key][3]
            scores[key] = flags(side, r["terminal"], r["correct"])
            routes[f"{side}/{route(r['terminal'], r['reviewed'])}"] += 1
            reviewed += r["reviewed"]
            calls[repeat] += r["calls"]
            follow_up(follow, side, r["history"], r["terminal"])
    assert scores.keys() == meta.keys()
    return scores, dict(routes=dict(sorted(routes.items())), formal_reviews=reviewed, after_first_abstention=dict(follow)), calls


def summary(meta, scores):
    per = defaultdict(list)
    for repeat in range(1, 6):
        ra, ru, ca, cu = sum(v for k, v in scores.items() if k[0] == repeat) / 15
        pairs = defaultdict(list)
        for k, v in scores.items():
            if k[0] == repeat:
                pairs[meta[k][1]].append(v[2] if meta[k][0] == "A" else v[3])
        assert len(pairs) == 1500 and all(len(v) == 2 for v in pairs.values())
        for name, value in dict(R_A=ra, R_U=ru, C_A=ca, C_U=cu, Err=(ra + ru) / 2, Acc=(ca + cu) / 2,
                                PAcc=100 * np.mean([all(v) for v in pairs.values()])).items():
            per[name].append(value)
    return {k: [float(np.mean(v)), float(np.std(v, ddof=1))] for k, v in per.items()}


def paired(meta, whoa, shared, families, weights):
    """Shared minus WHOA with percentile intervals from 2,000 resamples of the task families."""
    F = len(families)
    delta, size = np.zeros((F, 4)), np.zeros((F, 2))
    both = {"whoa": defaultdict(int), "shared": defaultdict(int)}
    for key, (side, pair, family, _) in meta.items():
        delta[families[family]] += shared[key] - whoa[key]
        size[families[family], int(side == "U")] += 1
        for name, scores in (("whoa", whoa), ("shared", shared)):
            both[name][key[0], pair, families[family]] += scores[key][2] + scores[key][3]

    def rates(w):
        d, n = w @ delta, w @ size
        ra, ru, ca, cu = 100 * d[:, 0] / n[:, 0], 100 * d[:, 1] / n[:, 1], 100 * d[:, 2] / n[:, 0], 100 * d[:, 3] / n[:, 1]
        return dict(R_A=ra, R_U=ru, C_A=ca, C_U=cu, Err=(ra + ru) / 2, Acc=(ca + cu) / 2)
    point, draws = rates(np.ones((1, F))), rates(weights)
    out = {k: [float(point[k][0]), *map(float, np.percentile(draws[k], [2.5, 97.5]))] for k in point}
    pairs = np.zeros(F)                              # PAcc: a pair counts when both versions are handled correctly
    for key, n in both["shared"].items():
        pairs[key[2]] += int(n == 2) - int(both["whoa"][key] == 2)
    rng = np.random.default_rng(0)
    w = np.array([np.bincount(rng.integers(0, F, F), minlength=F) for _ in range(2000)])
    out["PAcc"] = [float(100 * pairs.sum() / size[:, 0].sum()), *map(float, np.percentile(100 * (w @ pairs) / (w @ size[:, 0]), [2.5, 97.5]))]
    return out


def compute():
    meta, whoa, whoa_routes = load_whoa()
    shared, shared_routes, calls = load_shared(meta)
    names = sorted({v[2] for v in meta.values()})
    families = {f: i for i, f in enumerate(names)}
    weights = np.random.default_rng(20261129).multinomial(len(names), np.ones(len(names)) / len(names), size=2000)
    prices, costs, tokens = read(ROOT / "baselines/rates.json")["rates"], [], 0
    for bill in read(HERE / "records/usage.json"):
        assert bill["calls"] == calls[bill["repeat"]] and not bill["missing"]
        costs.append(per_thousand(metered_cost(prices, bill["by_model"]), bill["calls"], bill["missing"], 3000))
        tokens += sum(map(sum, bill["by_model"].values()))
    reference = read(ROOT / "records/billing/model_usage.json")["deployment"]["WHOA/0.02"]
    share = reference["calls"] / (reference["calls"] - reference["missing"])
    whoa_cost = dict(calls_per_task=reference["calls"] / 15000,
                     tokens_per_task=reference["token_total"] * reference["calls"] / reference["token_observations"] / 15000,
                     usd_per_1000_tasks=1000 * metered_cost(prices, reference["by_model"]) * share / 15000)
    shared_cost = dict(calls_per_task=sum(calls.values()) / 15000, tokens_per_task=tokens / 15000, usd_per_1000_tasks=float(np.mean(costs)))
    return dict(whoa=dict(summary(meta, whoa), **whoa_routes, **whoa_cost),
                shared=dict(summary(meta, shared), **shared_routes, **shared_cost),
                shared_minus_whoa=paired(meta, whoa, shared, families, weights))


def compare(expected, actual, path=""):
    if isinstance(expected, dict):
        assert expected.keys() == actual.keys(), path
        for k in expected:
            compare(expected[k], actual[k], f"{path}/{k}")
    elif isinstance(expected, list):
        assert len(expected) == len(actual), path
        for i, (a, b) in enumerate(zip(expected, actual)):
            compare(a, b, f"{path}/{i}")
    elif isinstance(expected, float):
        assert math.isclose(expected, actual, abs_tol=1e-6), (path, expected, actual)
    else:
        assert expected == actual, (path, expected, actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true")
    write, result = parser.parse_args().write, compute()
    if write:
        (HERE / "results.json").write_text(json.dumps(result, indent=1) + "\n")
    else:
        compare(read(HERE / "results.json"), result)
    for name in ("whoa", "shared"):
        print(name, {k: "%.2f (%.2f)" % tuple(result[name][k]) for k in ("Err", "Acc", "PAcc", "R_A", "R_U")},
              {k: round(result[name][k], 2) for k in ("calls_per_task", "tokens_per_task", "usd_per_1000_tasks")})
    print("shared - WHOA", {k: "%+.2f [%+.2f, %+.2f]" % tuple(v) for k, v in result["shared_minus_whoa"].items()})
    print("results.json written" if write else "results.json matches")
