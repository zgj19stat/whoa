"""Run the archive verifier from the collection-compatible path."""
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
runpy.run_module("whoa.archive", run_name="__main__")
