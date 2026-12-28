"""Reproduce Table 3, Appendix C and the points of Figure C.1 from the released ProloNg records, without network access.

    python3 -B scripts/reproduce_prolong.py [--output results/prolong.json]
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
from pathlib import Path
import re
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prolong import baselines
from prolong.grade import literals

RECORDS = ROOT / "records/prolong"
METRICS = ("R_A", "R_U", "Err", "Acc", "PAcc", "usd", "calls")
COSTS = ("0.01", "0.02", "0.03", "0.04", "0.05")
METHODS = ("First Answer", "All-Approve", "Majority Vote", "MM-AQA", "MIRT-Router", "EARS", "Weighted Vote")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stream(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        yield from map(json.loads, source)


def one_repeat(repeat):
    """Outcome (delivers, correct, usd, calls) of every setting on every task of one repeat, and counts for the text."""
    out, counts = defaultdict(dict), Counter()
    name = f"r{repeat:02}.jsonl.gz"
    for cost in COSTS:
        for row in stream(RECORDS / "whoa" / cost / name):
            out[f"WHOA {cost}"][row["task"]] = (row["terminal"] == "answer", bool(row["correct"]),
                                                sum(e["usd"] for e in row["events"]), len(row["events"]))
            if cost == "0.01":
                for event in row["events"]:
                    counts["action", event["action"]] += 1
                for author, verdict in claims_of(row["events"]):
                    counts["claim", author, verdict, row["task"][-1]] += 1
    for size in ("3", "7"):
        for row in stream(RECORDS / "team_size" / size / name):
            out[f"WHOA {size} agents"][row["task"]] = (row["terminal"] == "answer", bool(row["correct"]), row["usd"], row["calls"])
    profiling = list(stream(RECORDS / "profiling/stances.jsonl.gz"))
    rules = baselines.Stances(profiling, read(ROOT / "prolong/mirt_ranking.json"), repeat)
    for row in stream(RECORDS / "baselines/stances" / name):
        for setting, outcome in rules.settings(row):
            out[setting][row["task"]] = outcome
    for row in stream(RECORDS / "baselines/first_answer" / name):
        assert row["agents"] == baselines.random_order(row["task"], repeat)[:len(row["agents"])]
        for setting, outcome in baselines.first_answer_and_approval(row):
            out[setting][row["task"]] = outcome
    for row in stream(RECORDS / "baselines/mmaqa" / name):
        for setting, outcome in baselines.mmaqa(row):
            out[setting][row["task"]] = outcome
        first = row["runs"]["Itr Sonnet"][0]
        if first["correct"]:
            counts["verifier", first["decision"] == "APPROVE"] += 1
    pairs = sorted({task[:-2] for task in out["WHOA 0.01"]})
    table = {}
    for setting, results in out.items():
        assert len(results) == 2 * len(pairs), setting
        rows = []
        for pair in pairs:
            a, u = results[pair + "_P"], results[pair + "_U"]
            correct = bool(a[0] and a[1])
            rows.append([100 * (1 - a[0]), 100 * u[0], 50 * (1 - a[0] + u[0]), 50 * (correct + 1 - u[0]),
                         100 * (correct and not u[0]), (a[2] + u[2]) / 2, (a[3] + u[3]) / 2])
        table[setting] = np.array(rows, float)
    return pairs, table, counts


def claims_of(events):
    """Author and result of every claim review by another agent, with the claims numbered as in the policy."""
    authors = []
    for event in events:
        if event["action"] == "stance" and "fact" in event:
            authors.append(event["agent"])
        elif event["action"] == "claim":
            if event["agent"] != authors[event["claim"]]:
                yield authors[event["claim"]], event["result"]
            elif "fact" in event:
                authors.append(event["agent"])


def programs(path):
    rows = []
    for pair in stream(path):
        rules = {literals(line)[0][0]: [n for n, _ in literals(line)[1:]] for line in pair["program"].splitlines() if ":-" in line}
        todo, needed = [literals(pair["provable"])[0][0]], 0
        while todo:
            goal = todo.pop()
            needed += 1
            todo += rules.get(goal, [])
        rows.append((pair["depth"], pair["rules"], pair["facts"], needed, (pair["rules"] + pair["facts"]) / pair["original_lines"] - 1))
    return rows


def family(setting):
    return next((m for m in METHODS if setting.startswith(m)), None)


def evaluate():
    with ProcessPoolExecutor(5) as pool:
        repeats = list(pool.map(one_repeat, range(1, 6)))
        sizes = [r for rows in pool.map(programs, sorted((RECORDS / "tasks").glob("evaluation*"))) for r in rows]
    pairs = repeats[0][0]
    assert all(r[0] == pairs for r in repeats) and len(pairs) == 1000
    counts = sum((r[2] for r in repeats), Counter())
    outcomes = {k: np.stack([r[1][k] for r in repeats]) for k in repeats[0][1]}   # repeats x pairs x metrics
    depth = np.array([int(p.split("_d")[1].split("_")[0]) for p in pairs])
    resamples = np.random.default_rng(20261227).integers(0, len(pairs), (10000, len(pairs)))
    reference = outcomes["WHOA 0.01"].mean(0)
    methods = {}
    for setting, x in outcomes.items():
        means = x.mean(1)
        row = {m: [float(means[:, i].mean()), float(means[:, i].std(ddof=1))] for i, m in enumerate(METRICS)}
        row["Err_by_depth"] = {str(d): float(x[:, depth == d, 2].mean()) for d in (16, 18, 20)}
        if setting != "WHOA 0.01":
            change = x.mean(0) - reference
            row["minus_WHOA"] = {m: [float(change[:, i].mean()), *np.percentile(change[:, i][resamples].mean(1), [2.5, 97.5]).tolist()]
                                 for i, m in enumerate(METRICS[:5], 0)}
        methods[setting] = row
    settings = [s for s in methods if family(s)]
    best = {m: min((s for s in settings if family(s) == m), key=lambda s: methods[s]["Err"][0]) for m in METHODS}
    return methods, settings, best, counts, sizes


def tables(methods, settings, best, counts, sizes):
    """Every number of Table 3 and Tables C.1 to C.7, in the order of their columns, and the numbers of the text."""
    whoa, small, large = methods["WHOA 0.01"], methods["WHOA 3 agents"], methods["WHOA 7 agents"]
    shown = [*((m, methods[s]) for m, s in best.items()), ("WHOA", whoa)]
    out = {"Table 3": {m: [v for k in ("Err", "Acc", "PAcc") for v in r[k]] for m, r in shown}}
    profiling = Counter(r["depth"] for r in stream(RECORDS / "tasks/profiling.jsonl.gz"))
    out["Table C.1"] = {str(d): [profiling[d], sum(r[0] == d for r in sizes),
                                 *(median(r[i] for r in sizes if r[0] == d) for i in (1, 2, 3))] for d in (16, 18, 20)}
    out["Table C.2"] = {m: [r["R_A"][0], r["R_U"][0], 1000 * r["usd"][0],
                            *(v for k in ("Err", "Acc", "PAcc") for v in r.get("minus_WHOA", {}).get(k, []))] for m, r in shown}
    out["Table C.3"] = {m: list(r["Err_by_depth"].values()) for m, r in shown}
    rows = {"EARS (random order)": "EARS random", "EARS (MIRT-Router order)": "EARS ranked",
            **{m: m for m in ("First Answer", "All-Approve", "Majority Vote", "MIRT-Router")},
            **{f"Weighted Vote (threshold {t})": f"Weighted Vote t{t}" for t in baselines.THRESHOLDS}}
    out["Table C.4"] = {name: [methods[f"{key} K{k}"]["Err"][0] for k in range(1, 6)] for name, key in rows.items()}
    parameters = read(ROOT / "prolong/parameters.json")
    profile, agents = parameters["profile"], parameters["agents"]
    out["Table C.5"] = {}
    for i, name in enumerate(agents):
        r = methods[f"agent {i}"]
        over, under = r["R_A"][0], r["R_U"][0]
        out["Table C.5"][name] = [over, under, r["Err"][0], 100 * (100 - under) / (100 - under + over),
                                  profile["theta"][i] - profile["tau"][i], profile["eps"][i]]
    out["Table C.6"] = {c: [*(methods[f"WHOA {c}"][k][0] for k in ("R_A", "R_U", "Err", "Acc", "calls")), 1000 * methods[f"WHOA {c}"]["usd"][0],
                            *methods[f"WHOA {c}"].get("minus_WHOA", {}).get("Err", [])] for c in COSTS}
    out["Table C.7"] = {n: [*(v for k in ("R_A", "R_U", "Err", "Acc", "PAcc") for v in r[k]), 1000 * r["usd"][0]]
                        for n, r in (("3", small), ("5", whoa), ("7", large))}
    calls = sum(v for k, v in counts.items() if k[0] == "action")

    def answerable(agent):
        p, u = (counts["claim", agents.index(agent), "STATED", side] for side in "PU")
        return 100 * p / (p + u)
    approved, rejected = counts["verifier", True], counts["verifier", False]
    stage1 = sum(r["usd"] for f in ("stances", "claim_reviews", "formal_reviews") for r in stream(RECORDS / f"profiling/{f}.jsonl.gz"))
    out["Text"] = {
        "Irrelevant lines (%)": [100 * float(np.mean([r[4] for r in sizes]))],
        "Cost of Stage 1 (USD)": [stage1],
        "Baseline settings, with lower Err than WHOA, as low on both errors": [
            len(settings), sum(methods[s]["Err"][0] <= whoa["Err"][0] for s in settings),
            sum(methods[s]["R_A"][0] <= whoa["R_A"][0] and methods[s]["R_U"][0] <= whoa["R_U"][0] for s in settings)],
        "R_U of First Answer at K=1 and 5": [methods[f"First Answer K{k}"]["R_U"][0] for k in (1, 5)],
        "R_U of MIRT-Router at K=1 and 5": [methods[f"MIRT-Router K{k}"]["R_U"][0] for k in (1, 5)],
        "R_A of All-Approve at K=2 and 5": [methods[f"All-Approve K{k}"]["R_A"][0] for k in (2, 5)],
        "Correct first answers approved in MM-AQA (%)": [100 * approved / (approved + rejected)],
        "R_A of MM-AQA after one round, after three, with GPT-6.1 Sol": [
            methods[f"MM-AQA Itr {s} t0"]["R_A"][0] for s in ("Sonnet R1", "Sonnet R3", "Sol R3")],
        "Cost of Weighted Vote relative to WHOA": [methods[best["Weighted Vote"]]["usd"][0] / whoa["usd"][0]],
        "Claims found in the program, answerable tasks (%), Claude Sonnet 5.5 and GPT-6.1 Terra": [
            answerable("Claude Sonnet 5.5"), answerable("GPT-6.1 Terra")],
        "Claim reviews and formal reviews in all calls (%)": [100 * counts["action", a] / calls for a in ("claim", "review")],
        "Err of three agents minus five": small["minus_WHOA"]["Err"],
        "Err of seven agents minus five": large["minus_WHOA"]["Err"]}
    return out


def compare(computed):
    """Compare every number with its printed value at the printed precision."""
    comparisons = []
    for table, rows in read(ROOT / "prolong/printed_values.json").items():
        assert rows.keys() == computed[table].keys(), table
        for row, printed in rows.items():
            assert len(printed) == len(computed[table][row]), (table, row)
            for value, text in zip(computed[table][row], printed):
                digits = len(text.partition(".")[2])
                comparisons.append(dict(table=table, row=row, value=value, printed=text,
                                        match=abs(value - float(text)) <= .5 * 10 ** -digits + 1e-9))
    return comparisons


def points(methods, settings):
    """The points of Figure C.1, by method and setting."""
    def line(method, setting, r):
        over, under, err, acc, pacc, usd = (r[m][0] for m in METRICS[:6])
        return [method, setting, *(round(v, 4) for v in (over, under, 2 * acc - 100 + under, 100 - under, err, acc, pacc, 1000 * usd))]
    lines = [line("WHOA", c, methods[f"WHOA {c}"]) for c in COSTS]
    lines += [line(*re.fullmatch(r"(.*) (\S+)", s).groups(), methods[s]) for s in settings]
    lines += [line("WHOA-team", n, methods[f"WHOA {n} agents"]) for n in ("3", "7")]
    return {tuple(x[:2]): x[2:] for x in lines}


def check_figure(computed):
    with (ROOT / "figures/ProloNg/exp_prolong_points.csv").open(newline="") as source:
        next(rows := csv.reader(source))
        drawn = {tuple(x[:2]): [float(v) for v in x[2:]] for x in rows}
    assert drawn.keys() == computed.keys() and all(np.allclose(drawn[k], computed[k], atol=1e-4) for k in drawn)
    return len(drawn)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run this check with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path)
    a = parser.parse_args()
    methods, settings, best, counts, sizes = evaluate()
    computed = tables(methods, settings, best, counts, sizes)
    comparisons = compare(computed)
    wrong = [c for c in comparisons if not c["match"]]
    print(f"{len(comparisons) - len(wrong)} of {len(comparisons)} printed values of Table 3 and Appendix C reproduced")
    for c in wrong:
        print("  differs:", c)
    print(f"{check_figure(points(methods, settings))} points of Figure C.1 reproduced")
    if a.output:
        rates = {s: {m: row[m] for m in METRICS[:6]} for s, row in methods.items() if not s.startswith("agent ")}
        a.output.write_text(json.dumps(dict(tables=computed, best_settings=best, settings=rates), indent=1) + "\n")
    sys.exit(bool(wrong))
