"""Verify policy decisions after reconstructing the official materials."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baselines.replay import verify
from whoa.replay import replay


def main(jobs):
    if not __debug__:
        raise RuntimeError("Python assertions must be enabled.")
    rounds = list(product(("0.01","0.02","0.03","0.04","0.05"),range(1,6)))
    with ProcessPoolExecutor(jobs) as pool:
        whoa = sum(pool.map(replay,*zip(*rounds)))
        comparison = sum(pool.map(verify,range(1,6)))
    print(f"Matched {whoa} WHOA trajectories and {comparison} tasks for each of three fitted baselines.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=1)
    main(parser.parse_args().jobs)
