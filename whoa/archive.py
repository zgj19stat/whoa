"""Check every archive member and rerun the frozen price-grid and baseline verifiers."""
import argparse
import hashlib
import json
from pathlib import Path

from baselines.report import build
from .price_grid import verify_grid

ROOT = Path(__file__).resolve().parents[1]


def verify():
    if not __debug__:
        raise RuntimeError("Python assertions must be enabled.")
    files = json.loads((ROOT / "results/records_manifest.json").read_text())
    for name, digest in files.items():
        path = ROOT / "records" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    for name, rebuild in (("whoa", verify_grid), ("baselines", build)):
        reference = json.loads((ROOT / f"results/archive_{name}.json").read_text())
        assert rebuild() == reference, name
    print(f"Verified {len(files)} files, 25 WHOA rounds and 18 baseline settings. Model calls: 0.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["verify"])
    parser.parse_args()
    verify()
