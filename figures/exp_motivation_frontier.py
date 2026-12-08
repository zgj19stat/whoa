"""Motivation figure, panel (b): baselines move along the Pareto frontier, WHOA pushes it.

Grey dots are the 116 baseline settings on MuSiQue. The frontier is a smooth curve fitted to the lower-left
envelope of these settings, shifted so that every setting lies on or above it. The WHOA path joins the measured
MAS of 4, 6 and 8 agents (lambda = 0.02), with the filled diamond at the main setting of 6 agents, and its arrow
points toward more running cost.
"""
import csv, subprocess, shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.patches import FancyArrowPatch
from scipy.optimize import curve_fit

HERE = Path(__file__).resolve().parent
for name in ('lmsans10-regular.otf', 'lmsans10-bold.otf', 'lmsans10-oblique.otf'):
    try:
        path = subprocess.run([shutil.which('kpsewhich') or '/Library/TeX/texbin/kpsewhich', name],
                              capture_output=True, text=True).stdout.strip()
        if path:
            font_manager.fontManager.addfont(path)
    except Exception:
        pass
family = 'Latin Modern Sans' if 'Latin Modern Sans' in {f.name for f in font_manager.fontManager.ttflist} else 'DejaVu Sans'
plt.rcParams.update({'font.family': family, 'pdf.fonttype': 42, 'font.size': 8.5, 'axes.labelcolor': '#25364A',
                     'text.color': '#25364A', 'mathtext.fontset': 'dejavusans'})
GREY, EDGE, WHOA, ERR = '#AEB8C2', '#56677A', '#8A3B6E', '#B8433A'

base, team = [], {}
with (HERE / 'MuSiQue' / 'exp_main_points.csv').open() as f:
    for r in csv.DictReader(f):
        x = 100 * float(r['A_over']) / float(r['A'])
        y = 100 * float(r['U_error']) / float(r['U'])
        if r['source_key'] == 'WHOA':
            if r['setting'] == '0.02':
                team[6] = (x, y)
        elif r['source_key'] == 'WHOA-team':
            team[int(r['setting'])] = (x, y)
        else:
            base.append((x, y))
whoa = team[6]
base = np.array(base)
pts = sorted(set(map(tuple, base.tolist())))


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


hull = []
for p in pts:
    while len(hull) >= 2 and _cross(hull[-2], hull[-1], p) <= 0:
        hull.pop()
    hull.append(p)
hull = np.array(hull)


def frontier(x, a, b, c):
    return c + a / (x - b)


par, _ = curve_fit(frontier, hull[:, 0], hull[:, 1], p0=(150, 0, 2), maxfev=20000)
par[2] += min(0.0, float(np.min(base[:, 1] - frontier(base[:, 0], *par))))  # every setting lies on or above the frontier


def main():
    fs = 7.6
    fig, ax = plt.subplots(figsize=(3.25, 1.9))
    xs = np.linspace(4.6, 56, 300)
    ys = frontier(xs, *par)
    ax.fill_between(xs, ys, 40, color='#EEF1F4', zorder=0, lw=0)
    ax.plot(xs, ys, color=EDGE, lw=6, alpha=.16, solid_capstyle='round', zorder=1)
    ax.plot(xs, ys, color=EDGE, lw=1.2, zorder=2)
    ax.scatter(base[:, 0], base[:, 1], s=8, color=GREY, edgecolor='white', linewidth=.3, zorder=3)
    for x0, x1, rad in ((19, 8.6, -.2), (31, 49, -.12)):
        ax.add_patch(FancyArrowPatch((x0, frontier(x0, *par) + 2.4), (x1, frontier(x1, *par) + 2.4),
                                     connectionstyle=f'arc3,rad={rad}', arrowstyle='-|>', mutation_scale=8,
                                     color=EDGE, lw=.9, zorder=4))
    ax.text(11.2, 31.5, 'Pareto Frontier', ha='left', va='center', fontsize=fs, color=EDGE, fontweight='bold')
    ax.text(25.5, 20.6, 'Baselines: More running cost,\nstill on the frontier', ha='left', va='bottom', fontsize=fs,
            color=EDGE, linespacing=1.12)
    path = np.array([team[4], team[6], team[8]])
    tip = (path[2, 0] - 5.2, path[2, 1] - .05)
    ax.plot([*path[:, 0], tip[0]], [*path[:, 1], tip[1]], color=WHOA, lw=6, alpha=.16, solid_capstyle='round',
            zorder=5)
    ax.plot(path[:, 0], path[:, 1], color=WHOA, lw=1.5, zorder=6)
    ax.add_patch(FancyArrowPatch(path[2], tip, arrowstyle='-|>', mutation_scale=13, color=WHOA, lw=1.5,
                                 shrinkA=0, shrinkB=0, zorder=6))
    for n, (px, py) in zip((4, 6, 8), path):
        if n == 6:
            ax.scatter([px], [py], marker='D', s=44, color=WHOA, edgecolor='white', linewidth=.6, zorder=7)
        else:
            ax.scatter([px], [py], marker='D', s=24, facecolor='white', edgecolor=WHOA, linewidth=1.0, zorder=7)
        label = f'{n} agents' if n == 4 else str(n)
        ax.text(px - .6 if n == 4 else px, py - 1.6, label, ha='left' if n == 4 else 'center', va='top',
                fontsize=fs - 1.4, color=WHOA, zorder=8)
    ax.text(17.2, 2.6, 'More running cost', ha='center', va='center', fontsize=fs - .3, color=WHOA,
            style='italic', fontweight='bold')
    ax.text(16.0, 9.6, 'WHOA', color=WHOA, fontsize=fs + 1, fontweight='bold', ha='right', va='bottom', zorder=8)
    ax.set_xlim(0, 54)
    ax.set_ylim(0, 34)
    ax.set_xlabel('Over-abstention rate (%)', fontsize=fs + .5, color=ERR)
    ax.set_ylabel('Under-abstention rate (%)', fontsize=fs + .5, color=ERR)
    ax.spines[['top', 'right']].set_visible(False)
    for sp in ax.spines.values():
        sp.set_color('#9AA6B2')
    ax.tick_params(colors=EDGE, labelsize=fs - .5, length=2.5)
    fig.tight_layout(pad=.25)
    fig.savefig(HERE / 'motivation_frontier.pdf')
    plt.close(fig)
    print('frontier parameters', par, 'font', family)


if __name__ == '__main__':
    main()
