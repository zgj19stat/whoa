"""Main comparison on MuSiQue: error rates, calls and tokens (WHOA at lambda = 0.02)."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, ticker
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42,
                     'font.size': 9, 'axes.labelcolor': '#263846', 'text.color': '#192d3a'})

data = defaultdict(dict)
with (HERE / 'exp_main_points.csv').open() as f:
    for row in csv.DictReader(f):
        data[row['source_key']][row['setting']] = {k: float(v) for k, v in row.items()
                                                   if k not in ('method', 'source_key', 'setting')}

WHOA = '#973251'
CURVES = [  # key, setting pattern, label, colour, marker, line style, filled point (K)
    ('original', 'K{}', 'First Answer', '#495f79', 'o', '-', None),
    ('verifier', 'K{}', 'All-Approve', '#a56225', 's', '--', None),
    ('vote', 'K{}', 'Majority Vote', '#18756b', '^', '-.', None),
    ('irt_router', 'K{}', 'MIRT-Router', '#1c68a6', 's', '-', 1),
    ('ds_vote', 't0.5_K{}', 'Weighted Vote', '#693e86', 'v', '-', 2),
    ('ears', 'random_K{}', 'EARS', '#cc5a25', 'o', '-', None),
]
PANELS = [
    ('error', 'Over-abstention rate (%)', 'Under-abstention rate (%)'),
    ('correct', 'Correct delivery rate (%)', 'Correct abstention rate (%)'),
    ('tokens', 'Tokens per task (thousands)', 'Average error rate (%)'),
]


def xy(r, kind):
    if kind == 'error':
        return 100 * r['A_over'] / r['A'], 100 * r['U_error'] / r['U']
    if kind == 'correct':
        return 100 * r['A_correct'] / r['A'], 100 * r['U_abstain'] / r['U']
    return (r['mean_calls'] if kind == 'calls' else r['mean_tokens'] / 1000), r['error_sum'] / 2


def style(ax, panel):
    kind, xlab, ylab = panel
    ax.set(xlabel=xlab, ylabel=ylab)
    ax.set_axisbelow(True)
    ax.grid(color='#e1e7eb', lw=.6)
    ax.spines[['top', 'right']].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color('#b9c4cb')
    ax.tick_params(colors='#42545e', labelsize=8, length=2.5)
    ax.margins(x=.08, y=.10)
    if kind == 'calls':
        ax.xaxis.set_major_locator(ticker.MultipleLocator(1))


def draw(ax, panel, curves, whoa=True, cost=True):
    kind = panel[0]
    for key, pattern, label, colour, marker, ls, filled in curves:
        pts = [xy(data[key][pattern.format(k)], kind) for k in range(1, 7)]
        hollow = key == 'ears'
        ax.plot(*zip(*pts), color=colour, ls=ls, lw=1.3, marker=marker, ms=6.5 if hollow else 3.8,
                mfc='none' if hollow else 'white', mew=1.3 if hollow else .9, zorder=5 if hollow else 3)
        if filled:
            ax.plot(*pts[filled - 1], ls='none', marker=marker, ms=5.2, mfc=colour, mec='white', mew=.5, zorder=6)
    if cost:
        ax.plot(*xy(data['irt_router']['native_cost'], kind), ls='none', marker='X', ms=6, color='#1c68a6',
                mec='white', mew=.5, zorder=6)
    if whoa:
        ax.plot(*xy(data['WHOA']['0.02'], kind), ls='none', marker='D', ms=7, color=WHOA, mec='white',
                mew=.6, zorder=9)
    style(ax, panel)


def handles(curves, cost=True):
    out = [Line2D([], [], color=c, ls=ls, lw=1.3, marker=m, ms=6 if k == 'ears' else 4.5,
                  mfc='none' if k == 'ears' else 'white', mew=1.1, label=label)
           for k, _, label, c, m, ls, _ in curves]
    if cost:
        out.append(Line2D([], [], color='#1c68a6', marker='X', ms=6, lw=0, label='MIRT-Router (cost)'))
    out.append(Line2D([], [], color=WHOA, marker='D', ms=6, lw=0, label='WHOA'))
    return out


def main_figure():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    fig.subplots_adjust(left=.075, right=.99, bottom=.18, top=.76, wspace=.36)
    for ax, panel in zip(axes, PANELS):
        draw(ax, panel, CURVES)
    fig.legend(handles=handles(CURVES), loc='upper center', bbox_to_anchor=(.5, 1.0), ncol=4, frameon=False,
               fontsize=8, columnspacing=1.6, handlelength=2.0, handletextpad=.5, labelspacing=.35)
    fig.savefig(HERE / 'exp_main_scatter.pdf')
    plt.close(fig)


def settings_figure():
    curves = [('ds_vote', f't{t:.1f}' + '_K{}', f'Weighted Vote (threshold {t:.1f})', c, 'v', ls, None)
              for t, c, ls in [(.3, '#1d6c92', '--'), (.4, '#218684', '--'), (.5, '#693e86', '-'),
                               (.6, '#b6783b', ':'), (.7, '#b84955', '-.')]]
    curves += [('ears', 'random_K{}', 'EARS (random order)', '#cc5a25', 'o', '-', None),
               ('ears', 'irt_K{}', 'EARS (MIRT-Router order)', '#1c68a6', 'o', '-', None)]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7))
    fig.subplots_adjust(left=.075, right=.99, bottom=.18, top=.74, wspace=.36)
    for ax, panel in zip(axes, PANELS):
        draw(ax, panel, curves, cost=False)
    fig.legend(handles=handles(curves, cost=False), loc='upper center', bbox_to_anchor=(.5, 1.0), ncol=3,
               frameon=False, fontsize=8, columnspacing=1.4, handlelength=2.0, handletextpad=.5, labelspacing=.35)
    fig.savefig(HERE / 'exp_baseline_settings.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main_figure()
    settings_figure()
