"""Redraw the README figures from the reports in results/, so no number is typed by hand.

    python scripts/make_figures.py        (needs matplotlib)

docs/figures/early_training_loss.png is not redrawn here: it needs the per-update training losses,
which are in NB9's output and not in this repository.
"""

import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patheffects import withStroke

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs' / 'figures'
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e6e5e1'
BLUE, ORANGE, GREEN, GRAY, RED = '#2a78d6', '#eb6834', '#1baf7a', '#8a8984', '#d03b3b'
METHODS = {'sequential': 'Plain training', 'random_q': 'Random directions\n(control)', 'protected': 'Protection',
           'replay': 'Replay (10%)', 'protected_replay': 'Protection + replay'}
HALO = [withStroke(linewidth=3, foreground='white')]   # keeps labels readable over lines
CI = r'([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK,
                     'axes.labelcolor': MUTED, 'axes.titlesize': 10.5, 'axes.titlelocation': 'left'})


def read(name):
    return (ROOT / 'results' / name).read_text(encoding='utf-8')


def numbers(match):
    return tuple(float(x) for x in match)


def pooled(report):
    return {(m, s): numbers(v) for m, s, *v in re.findall(r'^\| (\w+)/([AB]) \| ' + CI, report, re.M)}


def style(ax, grid='both'):
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, labelcolor=MUTED)


def signed(v):
    return f'{v:+.1f}'.replace('-', '\u2212')


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('wrote', name)


def retention_by_round():
    one, three = pooled(read('round1/report.md')), pooled(read('round3/report.md'))
    gate = numbers(re.search(r'\| kept_A \| \w+ \| ' + CI, read('round3/summary.md')).groups())
    labels = list(METHODS.values()) + ['The model the\ngate judged']
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3), sharey=True, gridspec_kw={'wspace': 0.06})
    for ax, data, title in [(axes[0], one, 'Round 1: aerospace \u2192 aerospace'),
                            (axes[1], three, 'Round 3: aerospace \u2192 Python output')]:
        for i, method in enumerate(METHODS):
            if (method, 'A') not in data:
                ax.text(-7, i, 'not run in this round', ha='center', va='center', fontsize=8.5, color=MUTED,
                        path_effects=HALO)
                continue
            point(ax, i, data[method, 'A'], BLUE if method == 'protected_replay' else GRAY)
        style(ax, 'x')
        ax.axvline(0, color=GRAY, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.axvline(-2, color=RED, lw=1.2, zorder=1)
        ax.text(-2.2, -0.75, '\u22122 limit', ha='right', va='center', fontsize=8.5, color=MUTED)
        ax.set_xlim(-12, 4)
        ax.set_xticks(range(-10, 3, 2))
        ax.set_title(title)
    point(axes[1], 5, gate, BLUE)
    candidate = re.search(r'^\| protected_s0 \| ' + CI, read('round1/report.md').split('## Change vs reference')[1], re.M)
    point(axes[0], 5, numbers(candidate.groups()), GRAY)
    axes[0].text(-3.9, 5, 'rejected', ha='right', va='center', fontsize=8.5, color=MUTED)
    axes[1].text(0.5, 5, 'accepted', ha='right', va='center', fontsize=8.5, color=BLUE,
                 path_effects=HALO, zorder=6)
    axes[0].set_yticks(range(6), labels)
    for t in axes[0].get_yticklabels():
        t.set_color(INK)
    axes[0].set_ylim(5.6, -1.1)
    for ax in axes:
        ax.axhline(4.5, color=GRID, lw=1.2)
    fig.text(0.5, 0.0, 'Change in the old skill, percentage points. Dots: 3-seed average (last row: one model). Bars: 95% intervals.',
             ha='center', fontsize=8.5, color=MUTED)
    save(fig, 'retention_by_round.png')


def point(ax, y, value, color):
    v, lo, hi = value
    ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle='round', zorder=3)
    ax.plot(v, y, 'o', ms=9, color=color, mec='white', mew=2, zorder=4)
    ax.annotate(signed(v), (v, y), xytext=(0, 8), textcoords='offset points', ha='center', fontsize=9,
                fontweight='bold' if color == BLUE else 'normal', path_effects=HALO, zorder=6)


def learning_vs_retention_round3():
    mean = pooled(read('round3/report.md'))
    colors = {'sequential': GRAY, 'random_q': GRAY, 'protected': GREEN, 'replay': ORANGE, 'protected_replay': BLUE}
    places = {'sequential': ('Plain training', -10, -3, 'right'), 'random_q': ('Random directions\n(control)', 12, -8, 'left'),
              'protected': ('Protection', 0, -18, 'center'), 'replay': ('Replay (10%)', -2, -18, 'center'),
              'protected_replay': ('Protection + replay', 4, 12, 'center')}
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    style(ax)
    for m, (text, dx, dy, ha) in places.items():
        x, y = mean[m, 'B'][0], mean[m, 'A'][0]
        ax.plot(x, y, 'D' if m == 'random_q' else 'o', ms=11, color=colors[m], mec='white', mew=2, zorder=4)
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords='offset points', ha=ha, fontsize=9.5, path_effects=HALO, zorder=6,
                    fontweight='bold' if m == 'protected_replay' else 'normal')
    ax.axhline(0, color=GRAY, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.axhline(-2, color=RED, lw=1.2, zorder=1)
    ax.text(25.8, -1.9, '\u22122 limit', fontsize=8.5, color=MUTED, ha='right', va='bottom')
    ax.set_xlim(14, 26)
    ax.set_ylim(-10, 2)
    ax.set_xlabel('New skill learned (Python output), points. Dots: 3-seed average.')
    ax.set_ylabel('Change in the old skill (aerospace), points')
    save(fig, 'learning_vs_retention_round3.png')


def gradient_overlap():
    rows = [[float(x) for x in re.findall(r'([\d.]+)%', line)] for line in read('round3/probe_report.md').splitlines()
            if re.match(r'\| \d \|', line)]
    # per row: dev200, well-formatted, batch agreement, code in Q, aerospace B, (NB7), A memory, random
    data = [('Old skill itself\n(memory examples)', 6, GRAY), ('Aerospace new skill\n(same field)', 4, GRAY),
            ('Python output\n(different field)', 3, BLUE), ('Random directions,\nsame number', 7, GRAY)]
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    style(ax, 'x')
    for i, (_, column, color) in enumerate(data):
        values = [r[column] for r in rows]
        ax.barh(i, sum(values) / len(values), height=0.55, color=color, zorder=2)
        low, high = min(values), max(values)
        text = f'{low:.1f}%' if high == low else f'{low:.1f}\u2013{high:.1f}%'
        ax.text(high + 1.5, i, text, va='center', fontsize=9.5, fontweight='bold' if color == BLUE else 'normal')
        ax.plot(values, [i] * len(values), 'o', ms=5, color=INK, mec='white', mew=0.8, zorder=3)
    ax.set_yticks(range(len(data)), [d[0] for d in data])
    for t in ax.get_yticklabels():
        t.set_color(INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the gradient inside the old skill's protected directions (%)\nBars: average. Dots: the 3 seeds (median layer of each).")
    save(fig, 'gradient_overlap.png')


def learning_vs_retention_dev():
    table = read('round2_dev/report.md').split('## Dev accuracy')[1].split('\n## ')[0]
    runs = {}
    for line in table.splitlines():
        cells = [c.strip() for c in line.strip('|').split('|')]
        if len(cells) == 6 and cells[1].isdigit():
            b, a = ([float(x) for x in c.split('\u2192')] for c in cells[2:4])
            runs.setdefault(cells[0], []).append((b[-1] - b[0], a[-1] - a[0]))
    main = ('sequential', 'protected', 'random_q', 'replay')
    places = {'sequential': (9, 5, 'left'), 'random_q': (-2, 11, 'center'), 'protected': (-9, 5, 'right'), 'replay': (9, 4, 'left'),
              'protected_k256': (-9, -11, 'right'), 'protected_replay': (0, 11, 'center'), 'protected_replay_svd': (10, -4, 'left'),
              'protected_svd': (9, -12, 'left'), 'sequential_svd': (10, -16, 'left')}
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    style(ax)
    for name, points in runs.items():
        color = BLUE if name in main else ORANGE
        x, y = (sum(p[k] for p in points) / len(points) for k in (0, 1))
        ax.plot(x, y, 'o', ms=10, color=color, mec='white', mew=2, zorder=4)
        dx, dy, ha = places[name]
        ax.annotate(name, (x, y), xytext=(dx, dy), textcoords='offset points', ha=ha, fontsize=9, path_effects=HALO, zorder=6)
    ax.plot([], [], 'o', color=BLUE, label='Round 1 methods')
    ax.plot([], [], 'o', color=ORANGE, label='Round 2 additions')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.1), ncols=2, frameon=False, fontsize=9)
    ax.axhline(-2, color=RED, lw=1.2, zorder=1)
    ax.text(26.1, -1.85, '\u22122 limit', fontsize=8.5, color=MUTED, va='bottom')
    ax.set_xlim(26, 32)
    ax.set_ylim(-14, 0)
    ax.set_xlabel('New skill learned at the final update (dev), points. Dots: 3-seed average.')
    ax.set_ylabel('Change in the old skill (dev), points')
    save(fig, 'learning_vs_retention.png')


def gradient_concentration():
    seeds = read('round2_dev/spectrum_report.md').split('## Seed ')[1:]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2), sharey=True, gridspec_kw={'wspace': 0.08})
    names = ['after projection', 'before projection', 'random directions']
    for ax, text in zip(axes, seeds):
        rows = [[float(x) for x in m] for m in
                re.findall(r'^\| (\d+) \| ([\d.]+)% \| ([\d.]+)% \| ([\d.]+)% \|', text, re.M)]
        for k, color in enumerate((BLUE, ORANGE, GRAY), 1):
            ax.plot([r[0] for r in rows], [r[k] for r in rows], '-o', color=color, lw=2, ms=6, mec='white', mew=1,
                    label=names[k - 1])
        ax.set_xscale('log', base=2)
        ax.set_xticks([r[0] for r in rows], [str(int(r[0])) for r in rows])
        ax.minorticks_off()
        style(ax)
        ax.set_ylim(0, 105)
        ax.set_title(f'Seed {text[0]}')
    axes[0].set_ylabel('Share of gradient energy (%)')
    axes[1].set_xlabel('Number of top directions kept')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, 1.07), ncols=3, frameon=False, fontsize=9)
    save(fig, 'gradient_concentration.png')


if __name__ == '__main__':
    retention_by_round()
    learning_vs_retention_round3()
    gradient_overlap()
    learning_vs_retention_dev()
    gradient_concentration()
