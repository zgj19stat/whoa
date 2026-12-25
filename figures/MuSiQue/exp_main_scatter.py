"""Main comparison on MuSiQue: error rates, correct rates and running cost (WHOA at lambda = 0.02).

exp_main_scatter.pdf (Figure 3) groups the eight baselines by colour family: common practices that ask more
agents (slate), MAS with their own abstention rules (warm) and baselines that model differences among agents
(blue and purple). Lines trace a budget or threshold (K, or the miscoverage level for CSC), stand-alone markers
are fixed configurations, and filled markers are main settings. The WHOA curve joins the MAS of 4, 6 and 8 agents
(source keys WHOA-team and WHOA), filled at the main setting with 6 agents. The running cost is in US dollars per
1,000 tasks (column usd_per_1000_tasks, judge calls excluded).
exp_baseline_settings.pdf (appendix) shows the other settings of EARS, Weighted Vote, MM-AQA and CSC.
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42,
                     'font.size': 9, 'axes.labelcolor': '#263846', 'text.color': '#192d3a'})

data = defaultdict(dict)
with (HERE / 'exp_main_points.csv').open() as f:
    for row in csv.DictReader(f):
        data[row['source_key']][row['setting']] = {k: float(v) for k, v in row.items()
                                                   if k not in ('method', 'source_key', 'setting')}

WHOA = '#a3214f'
KS = range(1, 7)
ALPHAS = ['a0.05', 'a0.10', 'a0.15', 'a0.20', 'a0.30', 'a0.40', 'a0.50']
MMAQA = ['sequential_sol_R1', 'sequential_opus_R1', 'iterative_sol_R3', 'iterative_opus_R3']
PANELS = [
    ('error', 'Over-abstention rate (%)', 'Under-abstention rate (%)'),
    ('correct', 'Correct delivery rate (%)', 'Correct abstention rate (%)'),
    ('cost', 'Running cost (USD/1k tasks)', 'Average error rate (%)'),
]


def xy(r, kind):
    if kind == 'error':
        return 100 * r['A_over'] / r['A'], 100 * r['U_error'] / r['U']
    if kind == 'correct':
        return 100 * r['A_correct'] / r['A'], 100 * r['U_abstain'] / r['U']
    return r['usd_per_1000_tasks'], r['error_sum'] / 2


def style(ax, panel):
    _, xlab, ylab = panel
    ax.set(xlabel=xlab, ylabel=ylab)
    ax.set_axisbelow(True)
    ax.grid(color='#e1e7eb', lw=.6)
    ax.spines[['top', 'right']].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color('#b9c4cb')
    ax.tick_params(colors='#42545e', labelsize=8, length=2.5)
    ax.margins(x=.08, y=.10)


# A series is (key, settings, label, colour, marker, line style, index of the filled main setting or None).
# A line style of None draws the settings as separate markers.
def series_points(key, settings, kind):
    return [xy(data[key][s], kind) for s in settings]


def draw_series(ax, kind, series, ms=3.8, lw=1.2):
    key, settings, _, colour, marker, ls, filled = series
    pts = series_points(key, settings, kind)
    if ls is None:
        ax.plot(*zip(*pts), ls='none', marker=marker, ms=ms + 2.8, mfc=colour, mec='white', mew=.5, zorder=6)
        return
    ax.plot(*zip(*pts), color=colour, ls=ls, lw=lw, marker=marker, ms=ms, mfc='white', mew=.9, zorder=3)
    if filled is not None:
        ax.plot(*pts[filled], ls='none', marker=marker, ms=ms + 1.4, mfc=colour, mec='white', mew=.5, zorder=6)


def draw_ears(ax, kind, setting='random_K1', colour='#d0702c'):
    ax.plot(*xy(data['ears'][setting], kind), ls='none', marker='o', ms=6.5, mfc='none', mec=colour, mew=1.3,
            zorder=5)


TEAM = [(4, data['WHOA-team']['4']), (6, data['WHOA']['0.02']), (8, data['WHOA-team']['8'])]
LABEL_OFFSET = {'error': (0, -10), 'correct': (0, 7), 'cost': (6, -8)}


def draw_whoa(ax, kind):
    pts = [xy(r, kind) for _, r in TEAM]
    ax.plot(*zip(*pts), color=WHOA, lw=1.4, zorder=8)
    for (n, _), (x, y) in zip(TEAM, pts):
        if n == 6:
            ax.plot(x, y, ls='none', marker='D', ms=7.5, color=WHOA, mec='white', mew=.6, zorder=9)
        else:
            ax.plot(x, y, ls='none', marker='D', ms=5.6, mfc='white', mec=WHOA, mew=1.2, zorder=9)
        dx, dy = LABEL_OFFSET[kind]
        ax.annotate(str(n), (x, y), xytext=(dx, dy), textcoords='offset points', fontsize=7, color=WHOA,
                    ha='center', va='center', zorder=9)


def handle(label, colour, marker, ls, hollow=False, filled=False):
    if hollow:
        return Line2D([], [], ls='none', marker=marker, ms=6, mfc='none', mec=colour, mew=1.2, label=label)
    if ls is None or filled:
        return Line2D([], [], ls='none' if ls is None else ls, color=colour, lw=1.2, marker=marker,
                      ms=6.5 if ls is None else 5.2, mfc=colour, mec='white', mew=.5, label=label)
    return Line2D([], [], color=colour, ls=ls, lw=1.2, marker=marker, ms=4.5, mfc='white', mew=1.0, label=label)


BLANK = Line2D([], [], ls='none', label=' ')


def main_figure():
    practice = [
        ('original', [f'K{k}' for k in KS], 'First Answer', '#33495a', 'o', '-', None),
        ('verifier', [f'K{k}' for k in KS], 'All-Approve', '#8496a4', 's', '--', None),
        ('vote', [f'K{k}' for k in KS], 'Majority Vote', '#5b7f97', '^', '-.', None),
    ]
    own = [
        ('mmaqa', [f'{c}_t0' for c in MMAQA], 'MM-AQA', '#9c4f1c', 'h', None, None),
        ('debate_csc', ALPHAS, 'CSC', '#c49a1c', 'p', ':', 0),
    ]
    agents = [
        ('irt_router', [f'K{k}' for k in KS], 'MIRT-Router', '#1c68a6', 's', '-', 0),
        ('ds_vote', [f't0.5_K{k}' for k in KS], 'Weighted Vote', '#6a3f8a', 'v', '-', 1),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.75))
    fig.subplots_adjust(left=.075, right=.99, bottom=.17, top=.74, wspace=.36)
    for ax, panel in zip(axes, PANELS):
        kind = panel[0]
        for s in practice + agents + own:
            draw_series(ax, kind, s)
        draw_ears(ax, kind)
        ax.plot(*xy(data['irt_router']['native_cost'], kind), ls='none', marker='X', ms=6, color='#1c68a6',
                mec='white', mew=.5, zorder=6)
        draw_whoa(ax, kind)
        style(ax, panel)
    hs = [handle(s[2], s[3], s[4], s[5]) for s in practice]
    hs += [handle('EARS', '#d0702c', 'o', None, hollow=True)]
    hs += [handle(s[2], s[3], s[4], s[5], filled=s[6] is not None) for s in own]
    hs += [handle('MIRT-Router', '#1c68a6', 's', '-', filled=True),
           Line2D([], [], color='#1c68a6', marker='X', ms=6, lw=0, label='MIRT-Router (cost)'),
           handle('Weighted Vote', '#6a3f8a', 'v', '-', filled=True)]
    hs += [Line2D([], [], color=WHOA, marker='D', ms=6.5, lw=1.4, label='WHOA (4, 6, 8 agents)'), BLANK, BLANK]
    fig.legend(handles=hs, loc='upper center', bbox_to_anchor=(.5, 1.0), ncol=4, frameon=False, fontsize=8,
               columnspacing=1.8, handlelength=2.0, handletextpad=.5, labelspacing=.3)
    fig.savefig(HERE / 'exp_main_scatter.pdf')
    plt.close(fig)


def settings_figure():
    fig = plt.figure(figsize=(7.0, 5.5))
    top, bottom = fig.subfigures(2, 1, hspace=.02)

    # Top row: posterior thresholds of Weighted Vote and asking orders of EARS, each curve over K.
    wv = [('ds_vote', [f't{t:.1f}_K{k}' for k in KS], f'Weighted Vote (threshold {t:.1f})', c, 'v', ls, None)
          for t, c, ls in [(.3, '#1d6c92', '--'), (.4, '#218684', '--'), (.5, '#6a3f8a', '-'),
                           (.6, '#b6783b', ':'), (.7, '#b84955', '-.')]]
    ears = [('random', 'EARS (random order)', '#d0702c'), ('irt', 'EARS (MIRT-Router order)', '#1c68a6')]
    axes = top.subplots(1, 3)
    top.subplots_adjust(left=.075, right=.99, bottom=.2, top=.72, wspace=.36)
    for ax, panel in zip(axes, PANELS):
        kind = panel[0]
        for s in wv:
            draw_series(ax, kind, s)
        for order, _, colour in ears:
            pts = [xy(data['ears'][f'{order}_K{k}'], kind) for k in KS]
            ax.plot(*zip(*pts), color=colour, lw=1.2, marker='o', ms=6.5, mfc='none', mew=1.3, zorder=5)
        draw_whoa(ax, kind)
        style(ax, panel)
    hs = [handle(s[2], s[3], s[4], s[5]) for s in wv]
    hs += [Line2D([], [], color=c, lw=1.2, marker='o', ms=6, mfc='none', mew=1.1, label=l) for _, l, c in ears]
    hs += [Line2D([], [], color=WHOA, marker='D', ms=6.5, lw=1.4, label='WHOA (4, 6, 8 agents)')]
    top.legend(handles=hs, loc='upper center', bbox_to_anchor=(.5, 1.0), ncol=3, frameon=False, fontsize=8,
               columnspacing=1.4, handlelength=2.0, handletextpad=.5, labelspacing=.3)

    # Bottom row: confidence thresholds of MM-AQA (curves over thresholds 0 to 4, filled at 0) and
    # miscoverage levels of CSC (curve over levels, filled at 0.05), with the consensus setting of CSC.
    mm = [(f'{c}', label, colour, marker, ls) for c, label, colour, marker, ls in [
        ('sequential_sol_R1', 'MM-AQA (MAS-Seq, GPT-6.1 Sol as Verifier)', '#d9963f', '<', '--'),
        ('sequential_opus_R1', 'MM-AQA (MAS-Seq, Claude Opus 5.5 as Verifier)', '#9c4f1c', '<', '-'),
        ('iterative_sol_R3', 'MM-AQA (MAS-Itr, GPT-6.1 Sol as Verifier)', '#d9963f', 'h', '--'),
        ('iterative_opus_R3', 'MM-AQA (MAS-Itr, Claude Opus 5.5 as Verifier)', '#9c4f1c', 'h', '-')]]
    csc = ('debate_csc', ALPHAS, 'CSC (miscoverage level from 0.05 to 0.50)', '#c49a1c', 'p', ':', 0)
    axes = bottom.subplots(1, 3)
    bottom.subplots_adjust(left=.075, right=.99, bottom=.2, top=.68, wspace=.36)
    for ax, panel in zip(axes, PANELS):
        kind = panel[0]
        for c, _, colour, marker, ls in mm:
            draw_series(ax, kind, ('mmaqa', [f'{c}_t{t}' for t in range(5)], '', colour, marker, ls, 0))
        draw_series(ax, kind, csc)
        ax.plot(*xy(data['debate_csc']['consensus'], kind), ls='none', marker='*', ms=8, mfc='#c49a1c',
                mec='white', mew=.5, zorder=6)
        if kind in ('error', 'correct'):
            for a, dx, dy, ha in (('a0.05', 0, 1.6, 'center'), ('a0.15', -1.2, 0, 'right'), ('a0.50', 1.2, 0, 'left')):
                x, y = xy(data['debate_csc'][a], kind)
                if kind == 'correct' and a == 'a0.05':
                    dx, dy, ha = 1.0, -2.2, 'left'
                ax.annotate(a[1:], (x + dx, y + dy), fontsize=6.5, color='#8a6c10', ha=ha,
                            va='center', zorder=7)
        draw_whoa(ax, kind)
        style(ax, panel)
    hs = [handle(label, colour, marker, ls, filled=True) for _, label, colour, marker, ls in mm]
    hs += [handle(csc[2], csc[3], csc[4], csc[5], filled=True),
           Line2D([], [], ls='none', marker='*', ms=8, mfc='#c49a1c', mec='white', mew=.5, label='CSC (consensus setting)'),
           Line2D([], [], color=WHOA, marker='D', ms=6.5, lw=1.4, label='WHOA (4, 6, 8 agents)')]
    bottom.legend(handles=hs, loc='upper center', bbox_to_anchor=(.5, 1.0), ncol=2, frameon=False, fontsize=8,
                  columnspacing=2.4, handlelength=2.0, handletextpad=.5, labelspacing=.3)
    fig.savefig(HERE / 'exp_baseline_settings.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main_figure()
    settings_figure()
