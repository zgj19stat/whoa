"""Build the paper figures with Matplotlib and pdfLaTeX."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
MUS = FIG / "MuSiQue"
PRO = FIG / "ProloNg"


def build():
    with TemporaryDirectory() as tmp:
        env = dict(os.environ, MPLCONFIGDIR=os.environ.get("MPLCONFIGDIR", tmp), MPLBACKEND="Agg")
        for source in (FIG/"exp_motivation_frontier.py", MUS/"exp_main_scatter.py", MUS/"exp_e1_pareto.py",
                       PRO/"exp_prolong_scatter.py"):
            subprocess.run([sys.executable, "-B", source.name], cwd=source.parent, env=env, check=True)
        for source in (MUS/"exp_e2_cause.tex", MUS/"exp_e3_signature.tex", FIG/"whoa_motivation.tex", FIG/"whoa_framework.tex"):
            subprocess.run(["pdflatex", "-interaction=batchmode", "-halt-on-error", "-output-directory", tmp, source.name],
                           cwd=source.parent, check=True)
            (Path(tmp)/source.with_suffix(".pdf").name).replace(source.with_suffix(".pdf"))


if __name__ == "__main__":
    build()
