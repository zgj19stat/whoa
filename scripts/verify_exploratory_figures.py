"""Compare all empirical plotting coordinates for Figures B.1 through B.3 with their archived counts."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures/MuSiQue"
DATA = ROOT / "results/appendix_b2.json"


def compare(values, source):
    expected = [100*(source["to_success"]-source["from_success"])/source["n"]] + [100*x for x in source["ci95"]]
    assert all(abs(float(left)-right)<=0.00051 for left,right in zip(values,expected)), (values,expected)


def verify():
    data = json.loads(DATA.read_text())
    pooled = defaultdict(Counter)
    seen = set()
    with (FIG / "exp_e1_points.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["model"],row["arm"]
            repeat = int(row["round"])
            assert (key,repeat) not in seen
            seen.add((key,repeat))
            pooled[key].update({k:int(row[k]) for k in ("A_n","U_n","A_abstain","U_wrong_delivery")})
    assert len(seen)==90
    for row in data["model_plot_counts"]:
        total = pooled[row["model"],row["arm"]]
        side = row["side"]
        assert total[side+"_n"] == row["total"]
        assert total["A_abstain" if side=="A" else "U_wrong_delivery"] == row["errors"]
    pattern = r"\\effect\{[\d.]+\}\{([-\d.]+)\}\{([-\d.]+)\}\{([-\d.]+)\}\{\w+\}"
    coords = re.findall(pattern,(FIG/"exp_e2_cause.tex").read_text())
    assert len(coords)==12
    contrasts = {(x["left"],x["side"]):x for x in data["anonymous"] if x["right"]=="no_record"}
    for values,(arm,side) in zip(coords,((f"{arm}_{n}",s) for s in "AU" for n in (1,5) for arm in ("cannot_be_done","cannot_do","willing"))):
        compare(values,contrasts[arm,side])
    points = re.findall(r"^\s*[.\d]+/([-\d.]+)/([-\d.]+)/([-\d.]+)[,}]",(FIG/"exp_e3_signature.tex").read_text(),re.M)
    assert len(points)==3
    for (low,est,high),source in zip(points,data["signatures"]):
        compare([est,low,high],source)
    print("Verified the 90 Figure B.1 cells against model totals and all 15 Figure B.2 and B.3 point estimates and intervals.")


if __name__ == "__main__":
    verify()
