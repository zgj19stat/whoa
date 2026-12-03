"""Reproduce the empirical results from the released records without network access."""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np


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


def outcomes(row, arm):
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
               **{m: compare / m for m in ("irt_router", "ears", "ds_vote")}}
    table_settings = dict(WHOA="WHOA", original="K2", verifier="K1", vote="K6",
                          irt_router="native", ears="irt_K1", ds_vote="t0.7_K5")
    appendix_settings = {"ears": "random_K1", "ds_vote": "t0.5_K2", "irt_router": "native"}
    chosen = defaultdict(dict)
    totals, terms, routes = defaultdict(lambda: np.zeros(4, int)), defaultdict(Counter), defaultdict(Counter)
    meta, extra_ears = {}, 0
    ranking = read(root / "baselines/irt_router/routing.json")
    usage = {}
    for ledger in sorted(who.rglob("ledger.jsonl.gz")):
        for e in stream(ledger):
            if e["event"] != "received" or e["role"] == "judge":
                continue
            u = ((e.get("response") or {}).get("body") or {}).get("usage") or {}
            tokens = sum(u.get(k,0) for k in ("input_tokens","output_tokens","cache_read_input_tokens","cache_creation_input_tokens"))
            if tokens:
                assert usage.get(e["request_id"], tokens) == tokens
                usage[e["request_id"]] = tokens
    costs = defaultdict(lambda: [0, 0, 0])
    first_visits = {}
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
                if arm == "original":
                    first_visits[key] = [v["id"] for v in r["visits"]]
                if arm in ("irt_router", "ears", "ds_vote"):
                    by_model = {v["model"]:v["id"] for v in r["calls"]}
                for setting, outcome in outcomes(r, arm):
                    if arm != "WHOA":
                        if arm == "original":
                            ids = first_visits[key][:int(setting[1:])]
                        elif arm == "verifier":
                            ids = (first_visits[key] + [v["id"] for v in r["calls"]])[:outcome["calls"]]
                        elif arm == "vote":
                            ids = [v["id"] for v in r["calls"][:outcome["calls"]]]
                        else:
                            if setting == "native_cost":
                                order = ranking[r["record_id"]]["cost_rank"]
                            elif arm == "irt_router" or setting.startswith("irt_"):
                                order = r["routing_order"]
                            else:
                                order = r["order"]
                            ids = [by_model[m] for m in order[:outcome["calls"]]]
                        tokens = [usage.get(i,0) for i in ids]
                        cost = costs[arm,setting]
                        cost[0] += len(ids)
                        cost[1] += sum(tokens)
                        cost[2] += tokens.count(0)
                    f = flags(side, outcome["terminal"], outcome["correct"])
                    totals[arm, setting] += f
                    if setting in (table_settings[arm], appendix_settings.get(arm)):
                        chosen[arm, setting][key] = f
                    if setting == table_settings[arm] and side == "U":
                        terms[arm][outcome["terminal"]] += 1
            assert len(seen) == 3000
    assert len(meta) == 15000 and all(results.keys() == meta.keys() for results in chosen.values())
    with coordinates.open() as src:
        points = list(csv.DictReader(src))
    for row in points:
        arm, setting = row["source_key"], row["setting"]
        if arm == "WHOA" and setting != "0.02":
            continue
        fields = ["A_over", "U_error", "A_correct", "U_abstain"]
        assert totals[arm, "WHOA" if arm == "WHOA" else setting].tolist() == [int(row[f]) for f in fields]
    table1, table3, appendix, family_rates = {}, {}, {}, {}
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
            table3[arm] = {}
            for i,label in [(0, "Err"), (2, "Acc")]:
                v = diff[:,i:i+2].sum(axis=1)
                table3[arm][label] = [100*v.sum()/15000, *bootstrap(v, m, 2*n_f)]
        if setting == appendix_settings.get(arm):
            appendix[arm] = {k:[100*diff[:,j].sum()/7500, *bootstrap(diff[:,j],m,n_f)]
                             for j,k in enumerate(("R_A","R_U"))}
    appendix.update(routes={k:dict(v) for k,v in routes.items()}, random_order_second_agent=extra_ears,
                    best_PAcc_difference=table1["WHOA"]["PAcc"][0]-max(v["PAcc"][0] for k,v in table1.items() if k!="WHOA"),
                    first_R_U=[totals["original",s][1]/75 for s in ("K1","K6")],
                    approval_R_A=[totals["verifier",s][0]/75 for s in ("K1","K6")],
                    cost_R_A=totals["irt_router","native_cost"][0]/75,
                    cost_Err=totals["irt_router","native_cost"][:2].sum()/150,
                    baseline_settings=len(totals)-1,
                    both_errors_strictly_lower=sum(bool(np.all(v[:2]<totals["WHOA","WHOA"][:2]))
                                                   for (arm,_),v in totals.items() if arm!="WHOA"))
    table4 = {}
    for price in ("0.01","0.02","0.03","0.04","0.05"):
        sums = np.zeros(4, int)
        calls = reviews = tokens = unknown = 0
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
                for a in actions:
                    n = usage.get(a["id"],0)
                    tokens += n
                    unknown += n == 0
        assert keys == meta.keys()
        ra, ru, ca, cu = sums
        table4[price] = dict(R_A=ra/75,R_U=ru/75,Err=(ra+ru)/150,Acc=(ca+cu)/150,
                             calls_per_task=calls/15000,thousand_tokens=tokens/15000000*calls/(calls-unknown),
                             usage_missing=unknown,review_calls=reviews,calls=calls,review_share=100*reviews/calls)
        totals["WHOA",price] = sums
        costs["WHOA",price] = [calls,tokens,unknown]
    assert len(points) == len(costs) == 73
    for row in points:
        key = row["source_key"],row["setting"]
        counts = totals[key]
        assert counts.tolist() == [int(row[k]) for k in ("A_over","U_error","A_correct","U_abstain")], key
        calls,tokens,missing = costs[key]
        assert [calls,tokens,missing] == [int(row[k]) for k in ("calls","note_tokens","missing_token_receipts")], key
        assert abs(float(row["mean_tokens"])-tokens/15000*calls/(calls-missing))<1e-8, key
        assert abs(float(row["mean_calls"])-calls/15000)<1e-12, key
        assert abs(float(row["error_sum"])-(counts[0]+counts[1])/75)<1e-12, key
    for arm in ("irt_router","ds_vote"):
        del appendix[arm]["R_A"]
    return dict(table1=table1,table3=table3,table4=table4,appendix=appendix)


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
                table2={f"{s}-{h}":[kept[s,h],original[s,h]-kept[s,h],added[s,h]] for s,h in sorted(kept)},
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
          "WHOA":[12.75,.47,83.47,.46,67.95,.66]}
    for arm, expected in t1.items():
        for i,metric in enumerate(("Err","Acc","PAcc")):
            for j,stat in enumerate(("mean","SD")):
                check("Table 1", f"{arm} {metric} {stat}",result["table1"][arm][metric][j],expected[2*i+j])
    t3 = {"original":[4.17,2.56,5.19,-5.31,-6.31,-3.77], "verifier":[4.94,3.63,5.77,-5.13,-5.95,-3.88],
          "vote":[4.19,2.92,5.09,-3.70,-4.52,-2.53], "irt_router":[2.41,.22,3.85,-2.30,-3.65,-.29],
          "ears":[2.41,.22,3.85,-2.30,-3.65,-.29],"ds_vote":[3.14,2.03,3.96,-2.93,-3.66,-1.90]}
    for arm, expected in t3.items():
        for i,metric in enumerate(("Err","Acc")):
            for j,stat in enumerate(("difference","lower","upper")):
                check("Table 3",f"{arm} {metric} {stat}",result["table3"][arm][metric][j],expected[3*i+j])
    t4 = {"0.01":[17.95,7.84,12.89,83.41,2.70,12.25],"0.02":[17.73,7.77,12.75,83.47,2.46,11.19],
          "0.03":[17.75,7.95,12.85,83.36,2.21,10.23],"0.04":[17.79,7.84,12.81,83.41,2.12,9.87],
          "0.05":[17.75,7.87,12.81,83.43,2.07,9.62]}
    for price, expected in t4.items():
        for metric, target in zip(("R_A","R_U","Err","Acc","calls_per_task","thousand_tokens"),expected):
            check("Table 4",f"{price} {metric}",result["table4"][price][metric],target)
    a=result["appendix"]
    for arm,metric,expected in [("irt_router","R_U",[10.83,7.22,13.27]),("ears","R_A",[8.48,5.36,10.60]),
                                ("ears","R_U",[4.19,3.14,5.49]),("ds_vote","R_U",[8.51,6.77,9.89])]:
        for j,label in enumerate(("difference","lower","upper")):
            check("Section 5 / B.3",f"{arm} {metric} {label}",a[arm][metric][j],expected[j])
    for key,target in [("random_order_second_agent",4),("baseline_settings",68),("both_errors_strictly_lower",0),
                       ("best_PAcc_difference",3.67),("cost_R_A",30.07),("cost_Err",18.71)]:
        check("Section 5 / B.3",key,a[key],target)
    for key,expected in [("first_R_U",[11.48,31.69]),("approval_R_A",[23.91,50.61])]:
        for k,value,target in zip((1,6),a[key],expected):
            check("Section 5 / B.3",f"{key} K={k}",value,target)
    assert a["routes"]=={"native":{0:15000},"cost":{2:15000}}
    for mode,idx in (("native",0),("cost",2)):
        check("Section 5 / B.3",f"Route {mode}",a["routes"][mode][idx],15000,0)
    counts=result["audit"]
    for group, expected in {"cal-2":[45,5,5],"cal-3":[40,10,10],"cal-4":[42,8,8],"eval-2":[437,63,63],
                           "eval-3":[371,129,129],"eval-4":[403,97,97]}.items():
        for field,value,target in zip(("kept","removed","added"),counts["table2"][group],expected):
            check("Table 2",group+" "+field,value,target,0)
    for field,i,target in [("kept",0,1338),("removed",1,312),("added",2,312)]:
        check("Table 2","Total "+field,sum(row[i] for row in counts["table2"].values()),target,0)
    for key,target in [("original",1650),("flagged",1131),("candidates",371),("added",312),("added_dev",8)]:
        check("B.1",key,counts[key],target,0)
    for i,target in enumerate([288,24]):
        check("B.1",("Answerable missing fact","Unanswerable supported answer")[i],counts["reasons"][i],target,0)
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
    principal=result["table4"]["0.02"]
    assert (principal["review_calls"],principal["calls"])==(1860,36920)
    result["comparisons"] = checks
    if output:
        output.write_text(json.dumps(result,indent=2,default=lambda x:x.item())+"\n")
    print(f"Verified {len(checks)} main comparisons, {len(result['exploratory'])} exploratory values, and the review-call share. Model calls: 0.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    reproduce(parser.parse_args().output)
