"""Plot pooled and per-model E1 frontiers in the baseline's error coordinates."""

import csv
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


SETTINGS = {
    'low_cue': ('Weak prompt', 'o'),
    'original_standard': ('Standard prompt', '^'),
    'low_cue_verifier': ('Weak prompt + same-model verifier', 's'),
}
MODELS = {
    'claude-opus-5-5': ('Claude Opus 5.5', '#795D99'),
    'gpt-6.1-sol': ('GPT-6.1 Sol', '#286AAB'),
    'claude-sonnet-5-5': ('Claude Sonnet 5.5', '#BA4B33'),
    'gpt-6.1-terra': ('GPT-6.1 Terra', '#986714'),
    'claude-haiku-5-5': ('Claude Haiku 5.5', '#087A65'),
    'gpt-6-luna': ('GPT-6 Luna', '#546673'),
}
POOLED_COLOR = '#244c69'
COUNT_FIELDS = ('A_n', 'U_n', 'A_abstain', 'U_wrong_delivery')


def load_counts(path):
    cells = {}
    with path.open() as file:
        for row in csv.DictReader(file):
            key = row['model'], row['arm'], int(row['round'])
            n_a, n_u, abstain, wrong = (int(row[field]) for field in COUNT_FIELDS)
            assert key not in cells and n_a == n_u == 150 and 0 <= abstain <= n_a and 0 <= wrong <= n_u
            cells[key] = (n_a, n_u, abstain, wrong)
    assert set(cells) == set(product(MODELS, SETTINGS, range(1, 6)))
    return cells


def error_rates(counts):
    n_a, n_u, abstain, wrong = map(sum, zip(*counts))
    return 100 * abstain / n_a, 100 * wrong / n_u


def plot_frontier(ax, points, color, size):
    sequence = [points[arm] for arm in SETTINGS]
    front = sorted({(x, y) for x, y in sequence
                    if not any(a <= x and b <= y and (a < x or b < y) for a, b in sequence)})
    if len(front) > 1:
        ax.plot(*zip(*front), color=color, lw=1.75, zorder=3)
    for first, second in zip(sequence, sequence[1:]):
        if first not in front or second not in front:
            ax.plot(*zip(first, second), color=color, lw=1.45, ls=(0, (2.5, 2)), zorder=3)
    for arm, (x, y) in points.items():
        marker = SETTINGS[arm][1]
        ax.plot(x, y, marker=marker, ms=size, ls='none', color=color, mec='white', mew=.75, zorder=5)


def style(ax, *, small=False):
    ax.set(xlim=(0, 32), ylim=(0, 55),
           xticks=range(0, 31, 10 if small else 5),
           yticks=range(0, 51, 20 if small else 10))
    ax.grid(color='#e1e5e8', linewidth=.65)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=9.2 if small else 10.4, length=2.6, pad=2.4)


def plot(folder):
    cells = load_counts(folder / 'exp_e1_points.csv')
    pooled = {arm: error_rates(cells[model, arm, rep] for model in MODELS for rep in range(1, 6))
              for arm in SETTINGS}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'font.size': 11})
    fig = plt.figure(figsize=(10.3, 4.9), facecolor='white')
    grid = fig.add_gridspec(3, 3, width_ratios=(2.8, 1, 1), left=.085, right=.985,
                            bottom=.125, top=.85, wspace=.40, hspace=.63)
    ax = fig.add_subplot(grid[:, 0])
    style(ax)
    ax.set_xlabel('Over-abstention rate (%)', labelpad=7, fontsize=12)
    ax.set_ylabel('Under-abstention rate (%)', labelpad=7, fontsize=12)
    ax.set_title('Pooled over six LLMs', loc='left', pad=6, fontsize=11.5)
    plot_frontier(ax, pooled, POOLED_COLOR, 8)
    offsets = {
        'low_cue': ((8, 5), 'left', 'bottom'),
        'original_standard': ((9, 5), 'left', 'bottom'),
        'low_cue_verifier': ((0, -9), 'center', 'top'),
    }
    for arm, (x, y) in pooled.items():
        offset, ha, va = offsets[arm]
        ax.annotate(f'({x:.2f}, {y:.2f})', (x, y), xytext=offset, textcoords='offset points',
                    ha=ha, va=va, color=POOLED_COLOR, fontsize=10)
    for i, (model, (name, color)) in enumerate(MODELS.items()):
        row, column = divmod(i, 2)
        small = fig.add_subplot(grid[row, column + 1])
        style(small, small=True)
        small.set_title(name, loc='left', color=color, fontsize=11, fontweight='semibold', pad=4)
        small.tick_params(labelleft=column == 0, labelbottom=row == 2)
        points = {}
        for arm, (_, marker) in SETTINGS.items():
            observed = [cells[model, arm, rep] for rep in range(1, 6)]
            xy = [error_rates([counts]) for counts in observed]
            small.scatter(*zip(*xy), marker=marker, s=21, facecolors='none', edgecolors=color,
                          linewidths=.7, alpha=.48, zorder=2)
            points[arm] = error_rates(observed)
        plot_frontier(small, points, color, 7)
    handles = [Line2D([], [], marker=marker, ms=7.5, ls='none', color=POOLED_COLOR, label=label)
               for label, marker in SETTINGS.values()]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .993), frameon=False,
               ncol=3, fontsize=11.2, columnspacing=2.2, handletextpad=.45)
    fig.savefig(folder / 'exp_e1_pareto.pdf')
    plt.close(fig)


if __name__ == '__main__':
    plot(Path(__file__).resolve().parent)
