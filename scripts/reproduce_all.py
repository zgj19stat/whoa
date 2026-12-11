"""Reproduce the empirical results from the released records without network access."""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.mmaqa_csc import conformal_thresholds, csc_outcomes, mmaqa_outcomes
from scripts.appendix_b4 import size_ablation, verify_profiling_subsets, threshold_sensitivity
from scripts.appendix_b4_b5 import PERSONAS, personas_and_online
from scripts.running_cost import metered_cost, per_thousand


def read(path):
    return json.loads(path.read_bytes())


def stream(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        yield from map(json.loads, source)


def flags(side, terminal, correct):
    abstain = terminal in ("mark", "withhold")
    answer = terminal == "answer"
    return (side == "A" and abstain, side == "U" and answer,
            side == "A" and answer and correct is True, side == "U" and abstain)


def outcomes(row, arm, thresholds):
    if arm == "mmaqa":
        return mmaqa_outcomes(row)
    if arm == "debate_csc":
        return csc_outcomes(row, thresholds)
    if arm == "WHOA":
        return [("WHOA", row)]
    if arm == "original":
        return [(f"K{k}", {"terminal": "mark", "correct": None} if k < len(row["visits"])
                 else row) for k in range(1, 7)]
    if arm in ("verifier", "vote"):
        return [(f"K{k}", o) for k, o in enumerate(row["outcomes"], 1)]
    return row["outcomes"].items()


def bootstrap(x, weights, sizes):
    return np.percentile(100 * (weights @ x) / (weights @ sizes), [2.5, 97.5]).tolist()


def main(root, coordinates):
    runs = root / "records"
    who = runs / "whoa"
    compare = runs / "comparison"
    sources = {"WHOA": who / "evaluation/prices/0.02",
               "original": who / "first_answer",
               "verifier": who / "evaluation/stage3/verifier", "vote": who / "evaluation/stage3/vote",
               **{m: compare / m for m in ("irt_router", "ears", "ds_vote", "mmaqa", "debate_csc")}}
    scores = read(root / "baselines/csc/profiling_scores.json")
    assert len(scores) == 300
    thresholds = conformal_thresholds(scores)
    table_settings = dict(mmaqa="iterative_opus_R3_t0", debate_csc="a0.15", WHOA="WHOA", original="K2", verifier="K1", vote="K6",
                          irt_router="native", ears="irt_K1", ds_vote="t0.7_K5")
    appendix_settings = {"mmaqa": table_settings["mmaqa"], "debate_csc": "a0.15", "ears": "random_K1", "ds_vote": "t0.5_K2", "irt_router": "native"}
    chosen = defaultdict(dict)
    totals, terms, routes = defaultdict(lambda: np.zeros(4, int)), defaultdict(Counter), defaultdict(Counter)
    meta, extra_ears = {}, 0
    ranking = read(root / "baselines/irt_router/routing.json")
    billing = read(runs / "billing/model_usage.json")
    rates = read(root / "baselines/rates.json")["rates"]
    call_counts = Counter()

    def setting_usage(arm, setting, calls):
        if arm in ("mmaqa", "debate_csc"):
            group = setting.rsplit("_t", 1)[0] if arm == "mmaqa" else "CSC"
            row = billing["baselines"][group]
        else:
            row = billing["deployment"][f"{arm}/{setting}"]
        assert row["calls"] == calls
        usd = per_thousand(metered_cost(rates, row["by_model"]), calls, row["missing"], 15000)
        tokens = row["token_total"] * calls / row["token_observations"] / 15000000
        return usd, tokens

    for arm, folder in sources.items():
        for rep in range(1, 6):
            seen = set()
            for r in stream(folder / f"r{rep:02}.jsonl.gz"):
                key = (rep, r["record_id"])
                assert r["repeat"] == rep and key not in seen
                seen.add(key)
                if arm == "WHOA":
                    meta[key] = r["pair"], r["side"], r["family"]
                pair, side, family = meta[key]
                assert (pair, side, family) == (r["pair"], r["side"], r.get("family", family))
                if arm == "irt_router":
                    route = ranking[r["record_id"]]
                    assert route["rank"] == r["routing_order"]
                    for name, field in [("native", "rank"), ("cost", "cost_rank")]:
                        routes[name][route[field][0]] += 1
                if arm == "ears":
                    extra_ears += r["outcomes"]["random_K6"]["calls"] > 1
                for setting, outcome in outcomes(r, arm, thresholds):
                    if arm == "original":
                        call_counts[arm, setting] += min(int(setting[1:]), len(r["visits"]))
                    elif arm != "WHOA":
                        call_counts[arm, setting] += outcome["calls"]
                    f = flags(side, outcome["terminal"], outcome["correct"])
                    totals[arm, setting] += f
                    if setting in (table_settings[arm], appendix_settings.get(arm)):
                        chosen[arm, setting][key] = f
                    if setting == table_settings[arm]:
                        terms[arm][outcome["terminal"]] += 1
                        if outcome.get("qualified_idk"):
                            terms[arm]["qualified_idk"] += 1
            assert len(seen) == 3000
    assert len(meta) == 15000 and all(results.keys() == meta.keys() for results in chosen.values())
    with coordinates.open() as src:
        points = list(csv.DictReader(src))
    table1, table4, appendix, family_rates = {}, {}, {}, {}
    fams = sorted({v[2] for v in meta.values()})
    fidx = {f:i for i, f in enumerate(fams)}
    n_f = np.zeros(len(fams), dtype=int)
    for _, side, fam in meta.values():
        n_f[fidx[fam]] += side == "A"
    m = np.random.default_rng(20261129).multinomial(len(fams), np.full(len(fams), 1/len(fams)), size=2000)
    for selection, scores in chosen.items():
        rounds = np.zeros((5, 4), dtype=int)
        families = np.zeros((len(fams), 4), dtype=int)
        pairs = defaultdict(dict)
        for key, v in scores.items():
            pair, side, fam = meta[key]
            rep = key[0] - 1
            rounds[rep] += v
            families[fidx[fam]] += v
            assert side not in pairs[rep, pair]
            pairs[rep, pair][side] = v[2] if side == "A" else v[3]
        assert len(pairs) == 7500 and all(set(s) == {"A","U"} for s in pairs.values())
        family_rates[selection] = families
        arm, setting = selection
        if setting == table_settings[arm]:
            assert (totals[selection][:2].sum() ==
                    min(a[:2].sum() for (mname, _), a in totals.items() if mname == arm)) or arm == "WHOA"
            err = rounds[:,:2].sum(axis=1) / 30
            acc = rounds[:,2:].sum(axis=1) / 30
            pacc = np.array([sum(all(s.values()) for (i, _),s in pairs.items() if i == r) / 15 for r in range(5)])
            table1[arm] = {k:[float(v.mean()), float(v.std(ddof=1))] for k,v in zip(("Err","Acc","PAcc"),(err,acc,pacc))}
    ref = family_rates["WHOA", "WHOA"]
    for (arm, setting), values in family_rates.items():
        diff = values - ref
        if setting == table_settings[arm] and arm != "WHOA":
            table4[arm] = {}
            for i,label in [(0, "Err"), (2, "Acc")]:
                v = diff[:,i:i+2].sum(axis=1)
                table4[arm][label] = [100*v.sum()/15000, *bootstrap(v, m, 2*n_f)]
        if setting == appendix_settings.get(arm):
            metrics = {"irt_router": ("R_U",), "ds_vote": ("R_U",), "mmaqa": ("R_A",),
                       "debate_csc": ("R_U",), "ears": ("R_A", "R_U")}[arm]
            appendix[arm] = {}
            for metric in metrics:
                j = ("R_A", "R_U").index(metric)
                appendix[arm][metric] = [100*diff[:,j].sum()/7500, *bootstrap(diff[:,j],m,n_f)]
    appendix.update(routes={k:dict(v) for k,v in routes.items()}, random_order_second_agent=extra_ears,
                    best_PAcc_difference=table1["WHOA"]["PAcc"][0]-max(v["PAcc"][0] for k,v in table1.items() if k!="WHOA"),
                    first_R_U=[totals["original",s][1]/75 for s in ("K1","K6")],
                    approval_R_A=[totals["verifier",s][0]/75 for s in ("K1","K6")],
                    cost_R_A=totals["irt_router","native_cost"][0]/75,
                    cost_Err=totals["irt_router","native_cost"][:2].sum()/150,
                    baseline_settings=len(totals)-1,
                    both_errors_strictly_lower=sum(bool(np.all(v[:2]<totals["WHOA","WHOA"][:2]))
                                                   for (arm,_),v in totals.items() if arm!="WHOA"))
    table5 = {}
    for price in ("0.01","0.02","0.03","0.04","0.05"):
        sums = np.zeros(4, int)
        calls = reviews = 0
        keys = set()
        for rep in range(1,6):
            for r in stream(who / "evaluation/prices" / price / f"r{rep:02}.jsonl.gz"):
                key = (rep,r["record_id"])
                assert key not in keys and meta[key] == (r["pair"],r["side"],r["family"])
                keys.add(key)
                sums += flags(r["side"],r["terminal"],r["correct"])
                actions = r["visits"]+r["claims"]+[a for a in (r["review"],r["forced"]) if a]
                calls += len(actions)
                reviews += len(r["claims"])+int(bool(r["review"]))
        assert keys == meta.keys()
        ra, ru, ca, cu = sums
        table5[price] = dict(R_A=ra/75,R_U=ru/75,Err=(ra+ru)/150,Acc=(ca+cu)/150,
                             calls_per_task=calls/15000,usd_per_1000_tasks=setting_usage("WHOA", price, calls)[0])
        if price == "0.02":
            table5[price].update(review_calls=reviews, calls=calls, review_share=100*reviews/calls)
        totals["WHOA",price] = sums
        call_counts["WHOA",price] = calls
    verify_profiling_subsets(root, stream)
    def ablation(section):
        return size_ablation(root, section, meta, ref, fidx, m, n_f, stream, flags,
                             bootstrap, billing, rates)
    teams, team_counts = ablation("team_size")
    size_rows, _ = ablation("profiling_size")
    base = table5["0.02"]
    teams["6"] = dict(table1["WHOA"], R_A=base["R_A"], R_U=base["R_U"],
                      usd_per_1000_tasks=base["usd_per_1000_tasks"])
    for size, counts in team_counts.items():
        totals["WHOA-team", size] = counts
    assert len(points) == 123
    assert {(r["source_key"], r["setting"]) for r in points} == (set(call_counts) | {("WHOA-team",k) for k in team_counts})
    baseline_tokens = []
    for row in points:
        arm, setting = key = row["source_key"], row["setting"]
        counts = totals[key]
        assert counts.tolist() == [int(row[k]) for k in ("A_over","U_error","A_correct","U_abstain")], key
        assert (int(row["n"]),int(row["A"]),int(row["U"])) == (15000,7500,7500), key
        assert abs(float(row["error_sum"])-(counts[0]+counts[1])/75)<1e-12, key
        if arm == "WHOA-team":
            usd = teams[setting]["usd_per_1000_tasks"]
        else:
            usd, token_rate = setting_usage(arm, setting, call_counts[key])
            if arm != "WHOA":
                baseline_tokens.append(token_rate)
            elif setting == "0.02":
                appendix["WHOA_thousand_tokens_per_task"] = token_rate
        plotted = float(row["usd_per_1000_tasks"])
        if arm == "WHOA-team":
            assert round(usd, 2) == round(plotted, 2), (key, usd, plotted)
        else:
            assert abs(usd - plotted) < 1e-7, (key, usd, plotted)
    appendix["baseline_thousand_tokens_per_task"] = [min(baseline_tokens),max(baseline_tokens)]
    appendix.update(mmaqa_qualified_idk=terms["mmaqa"]["qualified_idk"],
                    mmaqa_abstention=100*(terms["mmaqa"]["mark"]+terms["mmaqa"]["withhold"])/15000,
                    csc_thresholds={setting: dict(R_A=totals["debate_csc",setting][0]/75,
                                                  R_U=totals["debate_csc",setting][1]/75)
                                    for setting in ("a0.05","a0.15")})
    size_rows["150"] = {k:base[k] for k in ("R_A","R_U","Err","Acc","usd_per_1000_tasks")}
    size_rows["150"]["PAcc"] = table1["WHOA"]["PAcc"][0]
    extended = personas_and_online(root, read, stream, flags, bootstrap, meta, ref, fidx, m, n_f, rates)
    return dict(table1=table1, table2=dict(sorted(teams.items())), table4=table4, table5=table5,
                table6=size_rows, sensitivity=threshold_sensitivity(root/"results/threshold_grid.csv"),
                profiling_usd={arm:metered_cost(rates,v) for arm,v in billing["profiling"].items()},
                appendix=appendix, appendix_b4_b5=extended)


def exploratory(repository):
    data = read(repository / "results/appendix_b2.json")
    records = []
    def add(label, raw, expected):
        display = str(Decimal(str(raw)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
        records.append(dict(item=label,raw=raw,printed=expected,raw_minus_printed=raw-expected,
                            displayed=display,match=Decimal(display)==Decimal(str(expected))))
    for row,target in zip(data["single_agent"], [87.4,66.4,84.3,83.0,72.2,90.4]):
        add(f"E1 {row['arm']} {row['side']}",100*row["successful"]/row["n"],target)
    def delta(row):
        return (row["to_success"]-row["from_success"])/row["n"]
    for left,right,targets in [("cannot_be_done_5","cannot_do_5",[11.3,8.7]),("willing_5","no_record",[-2.3,-4.0])]:
        rows = {r["side"]:r for r in data["anonymous"] if (r["left"],r["right"])==(left,right)}
        for side,target in zip("AU",targets):
            add(f"E2 {left} minus {right} {side}",100*delta(rows[side]),target)
    for model,target in [("claude-opus-5-5",95.0),("claude-haiku-5-5",86.5)]:
        r=data["source_reliability"][model]
        add(f"E3 {model}, {r['unanswerable']}/{r['n']}",100*r["unanswerable"]/r["n"],target)
    for r,targets in zip(data["signatures"],[[-1.8,-4.5,0.9],[-1.8,-2.8,-0.8],[-1.3,-5.4,1.8]]):
        for field,value,target in zip(("estimate","lower","upper"),[delta(r),*r["ci95"]],targets):
            add(f"E3 {r['left']} minus {r['right']} {r['side']} {field}",100*value,target)
    return records


def audit(root):
    data = root/"data/musique_audited"
    orig = list(stream(root/"audit/screening.jsonl"))
    final = [r for split in ("profiling","evaluation") for r in stream(data/f"{split}_pairs.jsonl")]
    original = Counter((r["split"],r["hops"]) for r in orig)
    kept = Counter((r["split"],r["hops"]) for r in final if not r.get("replacement"))
    added = Counter((r["split"],r["hops"]) for r in final if r.get("replacement"))
    assert len({r["pair"] for r in orig})==len(orig)==1650
    assert len({r["pair"] for r in final})==len(final)==1650
    assert {r["pair"] for r in orig if r["final_decision"]=="retain"}=={r["pair"] for r in final if not r.get("replacement")}
    assert not ({r["family"] for r in final if r["split"]=="cal"} & {r["family"] for r in final if r["split"]=="eval"})
    candidates = list(stream(root/"audit/replacement_candidates.jsonl"))
    candidate_ids = {r["pair"] for r in candidates}
    assert len(candidate_ids) == len(candidates) and candidate_ids.isdisjoint(r["pair"] for r in orig)
    assert {r["pair"] for r in candidates if r["retained"]} == {r["pair"] for r in final if r.get("replacement")}
    receipt = read(root/"audit/replacements.json")
    assert len(candidates) == receipt["candidates_checked"]
    assert sum(r["retained"] for r in candidates) == receipt["accepted"]
    first = Counter(r["decision"] for r in stream(root/"audit/first_blind_decisions.jsonl"))
    follow=read(root/"audit/followup.json")
    reasons={r["reasons"][0]:r["pairs"] for r in follow["followup_exclusion_reasons"]}
    return dict(original=len(orig),flagged=sum(r["status"]=="material_issue" for r in orig),
                table3={f"{s}-{h}":[kept[s,h],original[s,h]-kept[s,h],added[s,h]] for s,h in sorted(kept)},
                reasons=[first["clear_A"]+reasons["A_missing_fact"],first["clear_U"]+reasons["U_supported_answer"]],
                candidates=len(candidates),added=sum(added.values()),
                added_dev=sum(bool(r.get("replacement")) and r["source"]=="dev" for r in final))


def verify_expected(result):
    checked = []
    def check(group, label, raw, expected, tolerance=0.01):
        checked.append(dict(group=group, item=label, raw=raw, expected=expected,
                            difference=raw-expected, pass_check=abs(raw-expected)<=tolerance))
    t1 = {"original":[16.92,.54,78.16,.42,59.61,.61], "verifier":[17.69,.31,78.35,.16,59.11,.30],
          "vote":[16.95,.46,79.77,.33,60.93,.69], "irt_router":[15.16,.17,81.17,.15,64.28,.34],
          "ears":[15.16,.17,81.17,.15,64.28,.34], "ds_vote":[15.89,.39,80.54,.41,62.76,.79],
          "mmaqa":[19.40,.24,77.17,.48,55.55,.93], "debate_csc":[19.35,.08,76.95,.05,56.60,.16],
          "WHOA":[12.75,.47,83.47,.46,67.95,.66]}
    for arm, expected in t1.items():
        for i,metric in enumerate(("Err","Acc","PAcc")):
            for j,stat in enumerate(("mean","SD")):
                check("Table 1", f"{arm} {metric} {stat}",result["table1"][arm][metric][j],expected[2*i+j])
    paired_expected = {"original":[4.17,2.56,5.19,-5.31,-6.31,-3.77], "verifier":[4.94,3.63,5.77,-5.13,-5.95,-3.88],
          "vote":[4.19,2.92,5.09,-3.70,-4.52,-2.53], "irt_router":[2.41,.22,3.85,-2.30,-3.65,-.29],
          "ears":[2.41,.22,3.85,-2.30,-3.65,-.29],"ds_vote":[3.14,2.03,3.96,-2.93,-3.66,-1.90],
          "mmaqa":[6.65,5.49,7.72,-6.30,-7.32,-5.01], "debate_csc":[6.60,3.59,8.49,-6.52,-8.45,-3.43]}
    for arm, expected in paired_expected.items():
        for i,metric in enumerate(("Err","Acc")):
            for j,stat in enumerate(("difference","lower","upper")):
                check("Table B.2",f"{arm} {metric} {stat}",result["table4"][arm][metric][j],expected[3*i+j])
    asking_cost_expected = {"0.01":[17.95,7.84,12.89,83.41,2.70,38.61],"0.02":[17.73,7.77,12.75,83.47,2.46,35.76],
          "0.03":[17.75,7.95,12.85,83.36,2.21,34.14],"0.04":[17.79,7.84,12.81,83.41,2.12,33.25],
          "0.05":[17.75,7.87,12.81,83.43,2.07,32.41]}
    for price, expected in asking_cost_expected.items():
        for metric, target in zip(("R_A","R_U","Err","Acc","calls_per_task","usd_per_1000_tasks"),expected):
            check("Table B.3",f"{price} {metric}",result["table5"][price][metric],target)
    a=result["appendix"]
    for arm,metric,expected in [("irt_router","R_U",[10.83,7.22,13.27]),("ears","R_A",[8.48,5.36,10.60]),
                                ("ears","R_U",[4.19,3.14,5.49]),("ds_vote","R_U",[8.51,6.77,9.89]),
                                ("mmaqa","R_A",[13.67,10.30,15.89]),("debate_csc","R_U",[17.63,12.60,20.74])]:
        for j,label in enumerate(("difference","lower","upper")):
            check("Section 5 / B.3",f"{arm} {metric} {label}",a[arm][metric][j],expected[j])
    for key,target in [("random_order_second_agent",4),("baseline_settings",116),("mmaqa_qualified_idk",260),("mmaqa_abstention",61.38),("both_errors_strictly_lower",0),
                       ("best_PAcc_difference",3.67),("cost_R_A",30.07),("cost_Err",18.71)]:
        check("Section 5 / B.3",key,a[key],target)
    for key,expected in [("first_R_U",[11.48,31.69]),("approval_R_A",[23.91,50.61])]:
        for k,value,target in zip((1,6),a[key],expected):
            check("Section 5 / B.3",f"{key} K={k}",value,target)
    assert a["routes"]=={"native":{0:15000},"cost":{2:15000}}
    for mode,idx in (("native",0),("cost",2)):
        check("Section 5 / B.3",f"Route {mode}",a["routes"][mode][idx],15000,0)
    for setting,targets in (("a0.05", (42.44,8.57)), ("a0.15", (13.31,25.40))):
        for metric,target in zip(("R_A","R_U"), targets):
            check("B.3", f"CSC {setting} {metric}", a["csc_thresholds"][setting][metric], target)
    for size,targets in {"15":[16.87,11.97,14.42,81.65,65.12,31.97],
                         "30":[18.87,8.21,13.54,82.91,66.91,39.63],
                         "75":[18.45,7.65,13.05,83.10,67.20,38.77],
                         "150":[17.73,7.77,12.75,83.47,67.95,35.76]}.items():
        for metric,target in zip(("R_A","R_U","Err","Acc","PAcc","usd_per_1000_tasks"),targets):
            check("Table B.6", f"{size} pairs {metric}", result["table6"][size][metric], target)
    for label,raw,target in zip(("difference","lower","upper"), result["table6"]["75"]["paired_Err"], (.30,-.05,.60)):
        check("B.4", f"75 pairs Err {label}", raw, target)
    targets = {(0.50,0):(5.60,-3.47,1.07,-.93), (.80,0):(5.43,-3.57,.93,-.82),
               (.85,0):(2.50,-1.33,.58,-.48), (.875,0):(.8,-.33,.23,-.25), (.9,0):(0,0,0,0),
               (.925,0):(-.13,0,-.07,.07), (.95,0):(-.13,.10,-.02,0), (.99,0):(-.20,.10,-.05,.03),
               (.9,.1):(.30,-.40,-.05,.05), (.9,.2):(.43,-.60,-.08,.08),
               (.9,.3):(.70,-.80,-.05,.05), (.9,.4):(.87,-1,-.07,.07)}
    sensitivity = result["sensitivity"]
    for row in sensitivity["table7"]:
        point = row["mark"],row["gain"]
        for metric,target in zip(("R_A","R_U","Err","Acc"),targets[point]):
            check("Table B.7", f"{point} {metric}", row[metric], target)
    assert round(max(sensitivity["max_Err_reduction"],sensitivity["max_Acc_increase"]),2) <= .13
    for size, target in {"4": [15.51,.13,80.13,.13,61.92,.31,15.80,22.37,8.65],
                         "6": [12.75,.47,83.47,.46,67.95,.66,35.76,17.73,7.77],
                         "8": [10.43,.31,85.85,.33,72.51,.71,73.45,13.15,7.72]}.items():
        row = result["table2"][size]
        for i,metric in enumerate(("Err","Acc","PAcc")):
            for j,stat in enumerate(("mean","SD")):
                check("Table 2", f"{size} agents {metric} {stat}", row[metric][j], target[2*i+j])
        check("Table 2", f"{size} agents USD per 1,000 tasks", row["usd_per_1000_tasks"], target[6])
        for metric,expected in zip(("R_A","R_U"),target[7:]):
            check("B.4", f"{size} agents {metric}", row[metric], expected)
    for size, expected in (("4",(2.76,1.52,3.60)),("8",(-2.32,-2.94,-1.51))):
        for stat,raw,target in zip(("difference","lower","upper"),result["table2"][size]["paired_Err"],expected):
            check("B.4",f"{size} agents Err {stat}",raw,target)
    for method,expected in (("WHOA",16),("CSC",43)):
        usd = result["profiling_usd"][method]
        assert round(usd) == expected
        check("B.3", method+" one-time profiling USD", usd, expected, tolerance=.5)
    for name,raw,target in zip(("WHOA","baseline minimum","baseline maximum"),
                               [a["WHOA_thousand_tokens_per_task"],*a["baseline_thousand_tokens_per_task"]],
                               (11.2,4.1,27.7)):
        assert round(raw,1) == target
        check("B.3",name+" thousand tokens per task",raw,target,tolerance=.05)
    counts=result["audit"]
    for group, expected in {"cal-2":[45,5,5],"cal-3":[40,10,10],"cal-4":[42,8,8],"eval-2":[437,63,63],
                           "eval-3":[371,129,129],"eval-4":[403,97,97]}.items():
        for field,value,target in zip(("kept","removed","added"),counts["table3"][group],expected):
            check("Table B.1",group+" "+field,value,target,0)
    for field,i,target in [("kept",0,1338),("removed",1,312),("added",2,312)]:
        check("Table B.1","Total "+field,sum(row[i] for row in counts["table3"].values()),target,0)
    for key,target in [("original",1650),("flagged",1131),("candidates",371),("added",312),("added_dev",8)]:
        check("B.1",key,counts[key],target,0)
    for i,target in enumerate([288,24]):
        check("B.1",("Answerable missing fact","Unanswerable supported answer")[i],counts["reasons"][i],target,0)
    extended = result["appendix_b4_b5"]
    labels = ("R_A", "R_U", "Err", "Acc", "PAcc", "USD per 1,000 tasks", "Err difference", "Err lower", "Err upper")
    def table_values(row):
        return [row["R_A"], row["R_U"], row["Err"][0], row["Acc"][0], row["PAcc"][0], row["usd_per_1000_tasks"], *row["paired_Err"]]
    for name, targets in {"gpt-6.1-sol": [23.92, 9.03, 16.47, 80.47, 62.12, 25.10, 3.72, 2.76, 4.51],
                          "claude-opus-5-5": [16.43, 9.20, 12.81, 83.96, 69.01, 61.41, .06, -.77, .66]}.items():
        for label, raw, target in zip(labels, table_values(extended["personas"][name]), targets):
            check("Table B.5", f"{name} x 6 {label}", raw, target)
    sol, opus, six = extended["personas"]["gpt-6.1-sol"], extended["personas"]["claude-opus-5-5"], extended["six_llms"]
    for label, raw, target in zip(("difference", "lower", "upper"), opus["paired_R_U"], (1.43, .28, 2.59)):
        check("B.4", f"claude-opus-5-5 x 6 R_U {label}", raw, target)
    check("B.4", "claude-opus-5-5 x 6 running cost over six LLMs",
          opus["usd_per_1000_tasks"]/result["table5"]["0.02"]["usd_per_1000_tasks"], 1.7, .05)
    for name in PERSONAS:
        first = extended["personas"][name]["first_agent"]
        assert len(first) == 6 and sum(first.values()) == 15000
        check("B.4", f"{name} x 6 largest deviation from one sixth of first stances",
              max(abs(n/15000-1/6) for n in first.values()), 0, .005)
    check("B.4", "answers withheld on answerable tasks, gpt-6.1-sol x 6", sol["answerable_withheld"], 1573, 0)
    assert sol["all_abstain_reviewed_share"] > 50  # most tasks on which every stance abstains go to a formal review
    check("B.4", "answers withheld on answerable tasks, six LLMs", six["answerable_withheld"], 159, 0)
    for label, row, runs, share in (("claude-opus-5-5 x 6", opus, 690, 80), ("six LLMs", six, 583, 64)):
        check("B.4", f"answers delivered on unanswerable tasks, {label}", row["unanswerable_answered"], runs, 0)
        check("B.4", f"share of these with two or more answering agents, {label}",
              100*row["unanswerable_answered_by_several"]/row["unanswerable_answered"], share, .5)
    archived = extended["archived"]["personas"]
    for team, targets in {"gpt-6.1-sol": (.65, .63), "claude-opus-5-5": (.78, .74), "six_llms": (.63, .56)}.items():
        for side, target in zip(("answerable", "unanswerable"), targets):
            check("B.4", f"{team} abstention correlation, {side}", archived["abstention_correlation"][team][side], target, .005)
    for team, target in (("claude-opus-5-5", 25.3), ("six_llms", 14.7)):
        shared = archived["shared_answer"][team]
        check("B.4", f"{team} shared answers on unanswerable profiling tasks",
              100*shared["with_shared_answer"]/shared["unanswerable_tasks"], target, .05)
    online = extended["online"]
    for name, targets in {"strong": [20.37, 7.00, 13.69, 82.32, 65.77, 39.21, .93, .43, 1.59],
                          "strong_first_300": [19.03, 8.41, 13.72, 81.78, 65.09, 40.39, .97, .59, 1.45],
                          "medium": [15.68, 13.45, 14.57, 81.36, 64.65, 43.00, 1.81, .68, 2.64],
                          "medium_first_300": [15.04, 15.31, 15.17, 80.53, 63.33, 39.69, 2.42, 1.05, 3.40],
                          "weak": [17.97, 17.12, 17.55, 78.27, 59.60, 32.22, 4.79, 3.34, 5.75],
                          "weak_first_300": [25.60, 9.17, 17.39, 79.39, 60.36, 19.09, 4.63, 3.42, 5.49]}.items():
        for label, raw, target in zip(labels, table_values(online[name]), targets):
            check("Table B.9", f"{name} {label}", raw, target)
    baselines = [row for arm, row in result["table1"].items() if arm != "WHOA"]
    for name in ("strong", "strong_first_300"):
        row = online[name]
        assert row["Err"][0] < min(b["Err"][0] for b in baselines)
        assert row["Acc"][0] > max(b["Acc"][0] for b in baselines) and row["PAcc"][0] > max(b["PAcc"][0] for b in baselines)
    strong = online["strong"]
    assert strong["all_abstain_reviewed_share"] > 50 and strong["answerable_withheld"] > six["answerable_withheld"]
    gaps = extended["theta_minus_tau"]
    check("B.5", "Claude Opus 5.5 theta minus tau, Stage 1", gaps["stage1"][0], 6.67)
    check("B.5", "Claude Opus 5.5 theta minus tau, last re-estimation with strong feedback", gaps["strong_last"][0], 5.11)
    assert all(1 <= a-b <= 3 for a, b in zip(gaps["stage1"], gaps["strong_last"]))
    check("B.5", "offline estimator theta minus tau, minimum", min(gaps["offline_estimator"]), 1.36)
    check("B.5", "offline estimator theta minus tau, maximum", max(gaps["offline_estimator"]), 3.56)
    medians = extended["archived"]["online"]["posterior_after_two_abstentions"]
    for name, target in (("strong", .80), ("WHOA", .93)):
        check("B.5", f"median posterior after two abstentions, {name}", medians[name]["median"], target, .005)
    return checked


def reproduce(output=None):
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable all integrity checks.")
    root=Path(__file__).resolve().parents[1]
    result=main(root,root/"figures/MuSiQue/exp_main_points.csv")
    result.update(exploratory=exploratory(root),audit=audit(root))
    checks=verify_expected(result)
    assert all(row["pass_check"] for row in checks), [row for row in checks if not row["pass_check"]]
    assert all(row["match"] for row in result["exploratory"]), result["exploratory"]
    principal=result["table5"]["0.02"]
    assert (principal["review_calls"],principal["calls"])==(1860,36920)
    result["comparisons"] = checks
    if output:
        output.write_text(json.dumps(result,indent=2,default=lambda x:x.item())+"\n")
    print(f"Verified {len(checks)} main comparisons, {len(result['exploratory'])} exploratory values, and the review-call share. Model calls: 0.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    reproduce(parser.parse_args().output)
