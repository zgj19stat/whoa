"""Verify the released records and reproduce the WHOA and aggregation-rule counts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from baselines.report import verify_baselines
from baselines.stage3_rules import METRICS
from .price_grid import verify_grid

ROOT = Path(__file__).resolve().parents[1]


def verify():
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable all integrity checks.")
    members = json.loads((ROOT / "results/records_manifest.json").read_bytes())
    for name, digest in members.items():
        assert hashlib.sha256((ROOT / "records" / name).read_bytes()).hexdigest() == digest, name
    with (ROOT / "figures/MuSiQue/exp_main_points.csv").open() as handle:
        expected = {(row["source_key"], row["setting"]): {k:int(row[k]) for k in METRICS}
                    for row in csv.DictReader(handle)}
    verify_grid(expected)
    verify_baselines(expected)
    print(f"Verified {len(members)} files, 25 WHOA rounds and 18 baseline settings. Model calls: 0.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["verify"])
    parser.parse_args()
    verify()
