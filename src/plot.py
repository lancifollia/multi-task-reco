"""Reliability diagram built on metric.calibration_bins.

Draft, agent-assisted (charts are agent-assisted per the project brief).
"""
from pickle import MARK
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from metric import calibration_bins

# Reference palette (light mode). Only the first three categorical slots are
# distinguishable for all pairs in a scatter-like chart, so the plot is capped
# at three models; compare more models in separate figures.
SERIES_COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#b0479a']   # blue, orange, aqua, plum
MARKERS = ['o', 's', '^', 'D']
SURFACE = '#fcfcfb'
TEXT_PRIMARY = '#0b0b0b'
TEXT_SECONDARY = '#52514e'
GRID = '#e1e0d9'


def wilson_interval(rate, count, z=1.96):
    """95% Wilson interval for a binomial rate.

    Assumes independent rows. Rows within a search page are correlated,
    so the true interval is wider than this; treat it as a lower bound
    on the uncertainty.
    """
    rate = np.asarray(rate, dtype=np.float64)
    count = np.asarray(count, dtype=np.float64)
    denom = 1.0 + z**2 / count
    center = (rate + z**2 / (2 * count)) / denom
    half = z * np.sqrt(rate * (1 - rate) / count + z**2 / (4 * count**2)) / denom
    return center - half, center + half


def plot_reliability_diagram(curves, n_bins=10, scale='log', title=None,
                             ax=None, show_intervals=True, save_path=None):
    """Plot observed rate vs. mean prediction per bin for up to three models.

    Args:
        curves: list of (name, labels, preds) tuples.
        n_bins: number of equal-frequency bins (same bins as metric.ece).
        scale: 'log' (default; CTR/CVR values are small) or 'linear'.
        title: figure title. Defaults to 'Reliability diagram'.
        ax: optional matplotlib Axes to draw on.
        show_intervals: draw 95% Wilson intervals for each bin's observed rate.
        save_path: if given, save the figure there (PNG/SVG/PDF by extension).
            Saved with bbox_inches='tight' so the legend below the plot
            isn't cut off.

    Returns:
        (fig, ax, stats), where stats maps each name to a dict with
        'ece', 'pcoc', and the per-bin arrays 'obs', 'pred', 'count'.

    On a log scale, a bin with an observed rate of exactly 0 can't be drawn
    at its true position. It is drawn as a hollow marker on the bottom edge.
    """
    if not 1 <= len(curves) <= len(SERIES_COLORS):
        raise ValueError(f'plot_reliability_diagram: 1 to {len(SERIES_COLORS)} '
                         f'curves are supported (got {len(curves)})')
    if scale not in ('log', 'linear'):
        raise ValueError(f"plot_reliability_diagram: scale must be 'log' or 'linear' (got {scale!r})")

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.4, 7.0))
    else:
        fig = ax.figure
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    # Per-model bins and summary metrics, all from the same bins.
    stats = {}
    for name, labels, preds in curves:
        obs, pred, count = calibration_bins(labels, preds, n_bins=n_bins)
        n = count.sum()
        ece = float(np.sum(count / n * np.abs(pred - obs)))
        positives = float(np.sum(count * obs))
        pcoc = float(np.sum(count * pred) / positives) if positives > 0 else float('nan')
        stats[name] = {'ece': ece, 'pcoc': pcoc, 'obs': obs, 'pred': pred, 'count': count}

    # Axis range: shared by x and y so the diagonal is a true 45° line.
    values = np.concatenate([np.r_[s['pred'], s['obs']] for s in stats.values()])
    if scale == 'log':
        positive = values[values > 0]
        lo, hi = positive.min() / 1.6, positive.max() * 1.6
        ax.set_xscale('log')
        ax.set_yscale('log')
    else:
        pad = 0.05 * values.max()
        lo, hi = 0.0, values.max() + pad
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect('equal')

    # Perfect-calibration reference.
    # Labeled through the legend: a label on the line itself collides with
    # well-calibrated curves, which run along it.
    ax.plot([lo, hi], [lo, hi], color=TEXT_SECONDARY, linewidth=1, zorder=1,
            label='Perfect calibration')

    for color, marker, (name, s) in zip(SERIES_COLORS, MARKERS, stats.items()):
        pred, obs, count = s['pred'], s['obs'], s['count']
        zero = obs <= 0 if scale == 'log' else np.zeros_like(obs, dtype=bool)
        y = np.where(zero, lo, obs)

        if show_intervals:
            ci_lo, ci_hi = wilson_interval(obs, count)
            if scale == 'log':
                ci_lo = np.maximum(ci_lo, lo)
            ax.vlines(pred, ci_lo, ci_hi, color=color, linewidth=1.5, alpha=0.45, zorder=2)

        label = f"{name}   ECE {s['ece']:.4f} · PCOC {s['pcoc']:.2f}"
        ax.plot(pred[~zero], y[~zero], color=color, linewidth=2,
                solid_capstyle='round', solid_joinstyle='round',
                marker=marker, markersize=8, markerfacecolor=color,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=label, zorder=3)
        if zero.any():
            ax.plot(pred[zero], y[zero], linestyle='none', marker='o', markersize=8,
                    markerfacecolor=SURFACE, markeredgecolor=color, markeredgewidth=1.5,
                    clip_on=False, zorder=3)

    # Recessive axes and grid.
    ax.grid(True, which='major', color=GRID, linewidth=1, linestyle='-')
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9, which='both')
    ax.set_xlabel('Mean predicted probability (per bin)', color=TEXT_SECONDARY)
    ax.set_ylabel('Observed rate (per bin)', color=TEXT_SECONDARY)
    ax.set_title(title or 'Reliability diagram', color=TEXT_PRIMARY, loc='left',
                 fontsize=12, pad=12)

    subtitle = f'{n_bins} equal-frequency bins'
    if show_intervals:
        subtitle += ' · vertical lines: 95% interval (independent rows)'
    ax.text(0, 1.005, subtitle, transform=ax.transAxes, color=TEXT_SECONDARY,
            fontsize=8.5, va='bottom')

    # Percent tick labels read more easily than 1e-3 for small rates.
    fmt = FuncFormatter(lambda v, _: f'{v * 100:g}%')
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)

    # Legend below the plot: under- and over-predicting curves can reach
    # either upper-left or lower-right, so no corner inside the axes is safe.
    # A single curve still gets an entry, because it carries ECE and PCOC.
    # Legend order: the models first, then the reference line.
    handles, labels = ax.get_legend_handles_labels()
    handles, labels = handles[1:] + handles[:1], labels[1:] + labels[:1]
    legend = ax.legend(handles, labels, loc='upper left', bbox_to_anchor=(0, -0.12),
                       frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(TEXT_PRIMARY)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
    return fig, ax, stats
