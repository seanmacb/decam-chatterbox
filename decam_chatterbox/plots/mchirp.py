"""Bar chart of LVK's binned source-frame chirp-mass probabilities."""

import logging
from pathlib import Path

import numpy as np

from ..models import ChirpMassBins
from .style import use_headless_backend

__all__ = ["plot_chirp_mass_bins", "bin_label"]

logger = logging.getLogger(__name__)

#: Single series: categorical slot 1 of the shared palette.
BAR_COLOR = "#257de0"
INK = "#191919"
MUTED = "#666666"

#: Ranges LVK's user guide calls out, shaded behind the bars and named.
#: (lower edge, upper edge, label), in Msun.
#: Short labels sit above the axes; the caption spells them out.
_REGIONS = (
    (0.0, 0.87, "SSM", 0.06),
    (44.0, 88.0, "M>100", 0.06),
    (88.0, np.inf, "m>100", 0.12),
)


def bin_label(low: float, high: float) -> str:
    """Compact label for a bin, e.g. ``1.1-1.2`` or ``88-1000``."""

    def fmt(x: float) -> str:
        return f"{x:g}"

    return f"{fmt(low)}-{fmt(high)}"


def plot_chirp_mass_bins(
    bins: ChirpMassBins,
    out_path: str | Path,
    title: str,
    source: str = "",
) -> Path:
    """Probability per chirp-mass bin, bins evenly spaced and labelled.

    The bins span four decades with very unequal widths (0.1 Msun near a
    neutron-star binary, hundreds at the top), so each is drawn as an equal
    category rather than on a mass axis: the quantity is probability per
    bin, and a true mass axis would hide every narrow bin. Bars with at
    least 1% are labelled with their value.

    Parameters
    ----------
    bins : `ChirpMassBins`
        The binned probabilities.
    out_path : `str` or `pathlib.Path`
        PNG destination.
    title : `str`
        What the plot shows.
    source : `str`
        Where the bins came from (``notice`` or ``GraceDB``), for the caveat.

    Returns
    -------
    path : `pathlib.Path`
    """
    use_headless_backend()
    from matplotlib import pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    edges = np.asarray(bins.bin_edges, dtype=float)
    probs = bins.normalized
    x = np.arange(probs.size)

    fig, ax = plt.subplots(figsize=(8.0, 3.6), dpi=110)

    for low, high, label, alpha in _REGIONS:
        inside = np.flatnonzero((edges[:-1] >= low) & (edges[1:] <= high))
        if inside.size == 0:
            continue
        ax.axvspan(inside[0] - 0.5, inside[-1] + 0.5, color=INK, alpha=alpha, linewidth=0)
        ax.text(
            (inside[0] + inside[-1]) / 2.0,
            1.01,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=6.5,
            color=MUTED,
        )

    ax.bar(x, probs * 100.0, width=0.8, color=BAR_COLOR, edgecolor="white", linewidth=1.0)
    for xi, p in zip(x, probs):
        if p >= 0.01:
            ax.text(xi, p * 100.0, f"{p:.0%}", ha="center", va="bottom", fontsize=8, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [bin_label(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])], rotation=45, ha="right", fontsize=7
    )
    ax.set_xlim(-0.6, probs.size - 0.4)
    ax.set_ylim(0, max(100.0 * probs.max() * 1.25, 5.0))
    ax.set_xlabel("Source-frame chirp mass bin (Msun)")
    ax.set_ylabel("Probability (%)")
    ax.grid(axis="y", color=MUTED, alpha=0.2, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, fontsize=9, loc="left", pad=14)
    caveat = (
        "Shaded: SSM, a sub-solar-mass component (<0.87); M>100, total mass >~100 Msun (>=44); m>100, a "
        "component >~100 Msun (>=88).\nAssumes the event is astrophysical. Bins are LVK's own, drawn at "
        "equal width."
    )
    if source:
        caveat += f" From the {source}."
    ax.text(0.0, -0.42, caveat, transform=ax.transAxes, fontsize=7, color=MUTED, va="top")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s", out_path)
    return out_path
