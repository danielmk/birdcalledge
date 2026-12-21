# -*- coding: utf-8 -*-
"""
One look for every figure in the paper: fonts, sizes, colours and saving.

Every fig_<n>_<name>.py imports this first. Text stays text in the vector
files (pdf.fonttype 42, svg.fonttype none), so labels can be edited in a
drawing program and the journal's font check passes.

Colours are fixed per entity and never change between figures:

  v18 (final model)      blue    #257de0
  BirdNET                orange  #f47230

and per outcome, where a figure shows what happened to a call:

  found                  green   #008a17
  missed                 red     #ec4647
  false alarm            violet  #6a4ce2

Both sets pass the dataviz palette validator on a white surface with all
pairs compared (worst colour-blind separation 12.6 and 8.3 OKLab dE). The two
sets are never drawn in the same panel. Orange sits below 3:1
against white, so every line that uses it carries a direct label or legend.

Written with Claude (Anthropic, Claude Opus 5.5), an LLM coding assistant; reviewed by the author.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
EVAL = DATA / 'evaluation'
OUT = DATA / 'figures'

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

#: the final model: v18, the 128-wide first layer that fits XyloAudio 3,
#: trained in the chip's own arithmetic (bit-exact with XyloSim)
RUN = 'synnetqatv18_stitch4'
NET = f'{RUN}_epoch_2500.pt'
NAME = 'v18'
#: its field evaluation (evaluate_annotated.py)
ANNOTATED = EVAL / f'annotated_{Path(NET).stem}.csv'

#: the operating threshold (xylo_deploy.THRESHOLD): the tune-fold stream
#: threshold with the best balanced accuracy at epoch 2500 of v18 (run
#: history). The chip runs it as readout threshold 851 at scale 755.149, and
#: the readout fires and resets there, so an output spike is an alarm
THRESHOLD = 1.126

#: the readout threshold the network was trained at; shown for reference
#: where thresholds are swept
TRAINED_THRESHOLD = 1.0

#: the matching rule of evaluate_annotated.py: an alarm finds a call when it
#: starts between EARLY s before the call and LATE s after it ends; alarms
#: closer than MERGE s are one alarm
EARLY, LATE, MERGE = 0.25, 1.0, 0.5

#: a call counts as audible from this dataset SNR (compare_birdnet_annotated.py)
AUDIBLE_DB = 21.0

C = {
    'net': '#257de0',
    'birdnet': '#f47230',
    'found': '#008a17',
    'missed': '#ec4647',
    'false': '#6a4ce2',
    'text': '#191919',
    'muted': '#666666',
    'grid': '#e3e3e3',
    'fill': '#efefef',
    'line': '#999999',
}

#: figure widths in inches: one column and the full page (88 and 180 mm)
SINGLE = 88 / 25.4
DOUBLE = 180 / 25.4

FONT = 7


def setup():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': FONT,
        'axes.titlesize': FONT,
        'axes.labelsize': FONT,
        'xtick.labelsize': FONT - 1,
        'ytick.labelsize': FONT - 1,
        'legend.fontsize': FONT - 1,
        'axes.titleweight': 'normal',
        'axes.titlelocation': 'left',
        'axes.edgecolor': C['line'],
        'axes.labelcolor': C['text'],
        'axes.linewidth': 0.6,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': False,
        'grid.color': C['grid'],
        'grid.linewidth': 0.5,
        'xtick.color': C['muted'],
        'ytick.color': C['muted'],
        'xtick.labelcolor': C['text'],
        'ytick.labelcolor': C['text'],
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.major.size': 2.5,
        'ytick.major.size': 2.5,
        'xtick.minor.size': 1.5,
        'ytick.minor.size': 1.5,
        'lines.linewidth': 1.2,
        'lines.markersize': 4,
        'legend.frameon': False,
        'legend.handlelength': 1.6,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'savefig.dpi': 300,
        'figure.dpi': 150,
    })


def label(ax, letter, x=-0.02, y=1.0, **kw):
    """The panel letter, bold, at the top left outside the axes."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=FONT + 2,
            fontweight='bold', va='bottom', ha='right', color=C['text'], **kw)


def fig_label(fig, letter, x, y):
    """A panel letter placed in figure coordinates, for schematic panels."""
    fig.text(x, y, letter, fontsize=FONT + 2, fontweight='bold', va='top',
             ha='left', color=C['text'])


def fa_axis(ax, top=1000):
    """False alarms per hour on a log axis that still shows zero."""
    ax.set_xscale('symlog', linthresh=1, linscale=0.4)
    ax.set_xlim(0, top)
    ticks = [t for t in (0, 1, 10, 100, 1000) if t <= top]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{t:g}' for t in ticks])
    ax.set_xlabel('false alarms per hour')


def save(fig, name):
    """data/figures/<name>.pdf, .svg and .png. Written without a date and with
    fixed SVG ids, so a rerun with the same inputs gives the same bytes."""
    import matplotlib as mpl
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {'pdf': {'CreationDate': None, 'ModDate': None}, 'svg': {'Date': None}, 'png': {}}
    with mpl.rc_context({'svg.hashsalt': 'birdcalledge'}):
        for ext in ('pdf', 'svg', 'png'):
            fig.savefig(OUT / f'{name}.{ext}', dpi=300 if ext == 'png' else None,
                        bbox_inches='tight', pad_inches=0.02, metadata=meta[ext])
    print(f'written {OUT / name}.pdf/.svg/.png')


def wilson(k, n, z=1.96):
    """95% Wilson interval for k successes in n."""
    import numpy as np
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    den = 1 + z ** 2 / n
    mid = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return mid - half, mid + half


def recording_mean(shares, n_boot=10000, seed=0):
    """Mean of per-recording shares, each recording counted once, with a 95 %
    interval from a bootstrap over recordings (resampled with replacement).
    shares: [recordings] or [recordings x points], no NaN (pass only the
    recordings the share is defined for). Returns mean, lo, hi."""
    import numpy as np
    x = np.asarray(shares, float)
    one = x.ndim == 1
    x = x[:, None] if one else x
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(x), np.full(len(x), 1 / len(x)), size=n_boot)
    boot = w @ x / len(x)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    mean = x.mean(axis=0)
    return (mean[0], lo[0], hi[0]) if one else (mean, lo, hi)
