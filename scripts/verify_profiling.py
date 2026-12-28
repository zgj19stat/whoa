"""Rebuild the claim-response laws and reviewer profiles from the profiling observations."""
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines.stage3_rules import load_rows, read
from scripts.material_references import Vocabulary
from whoa.claims import targets_cal
from whoa.profiling import estimate
from whoa.response_law import build


def compare(expected, actual, path=""):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for k in expected:
            compare(expected[k],actual[k],path+"/"+k)
    elif isinstance(expected, list):
        assert len(expected) == len(actual), path
        for i,(a,b) in enumerate(zip(expected,actual)):
            compare(a,b,f"{path}/{i}")
    elif isinstance(expected, float):
        assert math.isclose(expected,actual,abs_tol=1e-12,rel_tol=0), (path, expected, actual)
    else:
        assert expected == actual, (path, expected, actual)


def verify():
    vocabulary = Vocabulary(ROOT / "materials")
    def observations(name):
        return [vocabulary.decode(r) for r in load_rows(ROOT / "records/profiling" / f"{name}.jsonl.gz")]
    inputs = {r["record_id"]:r for r in load_rows(ROOT / "materials/profiling_inputs.jsonl")}
    obs = observations("observations")
    targets = targets_cal(obs, inputs)
    fits = read(ROOT / "whoa/feature_fits.json")
    model = read(ROOT / "whoa/parameters.json")
    law = build(obs,observations("claims"),targets,read(ROOT / "whoa/folds.json"),fits,observations("features"))
    compare(model["law"],law["-1"])
    assert fits["-1"] == model["fit"]
    compare(model["reviewers"],estimate(observations("reviews"),observations("stops")))
    print(f"Verified response laws, feature coefficients and reviewer profiles using {len(obs)} observations.")


if __name__ == "__main__":
    verify()
