"""Main comparison on ProloNg: error rates, correct rates and running cost (WHOA at lambda = 0.01).

exp_prolong_scatter.pdf (Appendix C) is drawn as exp_main_scatter.pdf (Figure 3), with the same colour, marker and
line style for each method. Lines trace the budget K from 1 to 5, stand-alone markers are fixed configurations, and
filled markers are the settings with the lowest Err. The WHOA curve joins the MAS of 3, 5 and 7 agents, filled at 5.
The running cost is in US dollars per 1,000 tasks. All values are read from exp_prolong_points.csv.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42,
                     'font.size': 9, 'axes.labelcolor': '#263846', 'text.color': '#192d3a'})

with (HERE / 'exp_prolong_points.csv').open() as f:
    data = {(row['method'], row['setting']): row for row in csv.DictReader(f)}

WHOA = '#a3214f'
KS = [f'K{k}' for k in range(1, 6)]
PANELS = [
    ('over_abstention', 'under_abstention', 'Over-abstention rate (%)', 'Under-abstention rate (%)'),
    ('correct_delivery', 'correct_abstention', 'Correct delivery rate (%)', 'Correct abstention rate (%)'),
    ('usd_per_1000_tasks', 'err', 'Running cost (USD/1k tasks)', 'Average error rate (%)'),
]
# label, points, colour, marker, line style (None: separate markers), index of the filled setting
SERIES = [
    ('First Answer', [('First Answer', k) for k in KS], '#33495a', 'o', '-', None),
    ('All-Approve', [('All-Approve', k) for k in KS], '#8496a4', 's', '--', None),
    ('Majority Vote', [('Majority Vote', k) for k in KS], '#5b7f97', '^', '-.', None),
    ('MIRT-Router', [('MIRT-Router', k) for k in KS], '#1c68a6', 's', '-', 0),
    ('Weighted Vote', [('Weighted Vote t0.4', k) for k in KS], '#6a3f8a', 'v', '-', 4),
    ('MM-AQA', [(f'MM-AQA {c}', 't0') for c in ('Seq Sonnet R1', 'Seq Sol R1', 'Itr Sonnet R3', 'Itr Sol R3')],
     '#9c4f1c', 'h', None, None),
]
TEAM = [(3, ('WHOA-team', '3')), (5, ('WHOA', '0.01')), (7, ('WHOA-team', '7'))]
LABEL_OFFSET = [((9, 3), (-9, 1), (8, 2)), ((8, -5), (9, -3), (-8, 1)), ((-1, -9), (5, 8), (-2, 8))]


def points(keys, x, y):
    return [(float(data[k][x]), float(data[k][y])) for k in keys]


fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
fig.subplots_adjust(left=.075, right=.99, bottom=.19, top=.79, wspace=.36)
for ax, (x, y, xlab, ylab), offset in zip(axes, PANELS, LABEL_OFFSET):
    for _, keys, colour, marker, ls, filled in SERIES:
        pts = points(keys, x, y)
        if ls is None:
            ax.plot(*zip(*pts), ls='none', marker=marker, ms=6.6, mfc=colour, mec='white', mew=.5, zorder=6)
            continue
        ax.plot(*zip(*pts), color=colour, ls=ls, lw=1.2, marker=marker, ms=3.8, mfc='white', mew=.9, zorder=3)
        if filled is not None:
            ax.plot(*pts[filled], ls='none', marker=marker, ms=5.2, mfc=colour, mec='white', mew=.5, zorder=6)
    ax.plot(*points([('EARS ranked', 'K5')], x, y)[0], ls='none', marker='o', ms=6.5, mfc='none', mec='#d0702c',
            mew=1.3, zorder=7)
    pts = points([k for _, k in TEAM], x, y)
    ax.plot(*zip(*pts), color=WHOA, lw=1.4, zorder=8)
    for (n, _), p, shift in zip(TEAM, pts, offset):
        if n == 5:
            ax.plot(*p, ls='none', marker='D', ms=7.5, color=WHOA, mec='white', mew=.6, zorder=9)
        else:
            ax.plot(*p, ls='none', marker='D', ms=5.6, mfc='white', mec=WHOA, mew=1.2, zorder=9)
        ax.annotate(str(n), p, xytext=shift, textcoords='offset points', fontsize=7, color=WHOA, ha='center',
                    va='center', zorder=9)
    ax.set(xlabel=xlab, ylabel=ylab)
    ax.set_axisbelow(True)
    ax.grid(color='#e1e7eb', lw=.6)
    ax.spines[['top', 'right']].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color('#b9c4cb')
    ax.tick_params(colors='#42545e', labelsize=8, length=2.5)
    ax.margins(x=.08, y=.10)

hs = []
for label, _, colour, marker, ls, filled in SERIES:
    if ls is None or filled is not None:
        hs.append(Line2D([], [], ls='none' if ls is None else ls, color=colour, lw=1.2, marker=marker,
                         ms=6.5 if ls is None else 5.2, mfc=colour, mec='white', mew=.5, label=label))
    else:
        hs.append(Line2D([], [], color=colour, ls=ls, lw=1.2, marker=marker, ms=4.5, mfc='white', mew=1., label=label))
hs.append(Line2D([], [], ls='none', marker='o', ms=6, mfc='none', mec='#d0702c', mew=1.2, label='EARS'))
hs.append(Line2D([], [], color=WHOA, marker='D', ms=6.5, lw=1.4, label='WHOA (3, 5, 7 agents)'))
fig.legend(handles=hs, loc='upper center', bbox_to_anchor=(.5, 1.), ncol=4, frameon=False, fontsize=8,
           columnspacing=1.8, handlelength=2., handletextpad=.5, labelspacing=.3)
fig.savefig(HERE / 'exp_prolong_scatter.pdf')
