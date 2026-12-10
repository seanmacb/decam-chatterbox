"""Observing-strategy plots: DECam pointings over the localization."""

import logging
from pathlib import Path

import numpy as np

from ..deps import require
from ..models import Localization
from .footprint import add_footprints
from .style import localization_levels, sky_projection, use_headless_backend

__all__ = ["PASS_COLORS", "skymap_axes", "plot_pointings"]

logger = logging.getLogger(__name__)

#: Footprint colour per pass: categorical slots 1 and 2 of the shared
#: palette (blue, orange), chosen to stay distinct under colour-vision
#: deficiency. Identity is never colour alone: the legend names each pass.
PASS_COLORS = {1: "#257de0", 2: "#f47230"}

#: Probability map colour scale. A single-hue sequential ramp, so the
#: footprints drawn over it keep their own colours.
PROB_CMAP = "Greys"


def skymap_axes(localization: Localization, figsize=(7.5, 6.5), dpi: int = 110, zoom_pad: float = 1.0):
    """A figure and sky axes framed on the localization, with the map drawn.

    The probability is drawn as a grey ramp and the 50% and 90% credible
    regions as black contours (solid and dashed), so coloured marks drawn on
    top stand out.

    Returns
    -------
    fig, ax : matplotlib figure and ``ligo.skymap`` axes
    """
    use_headless_backend()
    require("ligo.skymap.plot")
    import astropy.units as u
    from matplotlib import pyplot as plt

    projection, kwargs = sky_projection(localization)
    if "radius" in kwargs:
        kwargs["radius"] = kwargs["radius"] * zoom_pad + 1.2 * u.deg
    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(projection=projection, **kwargs)
    ax.imshow_hpx(localization.prob_map, nested=False, cmap=PROB_CMAP, alpha=0.8)
    levels = localization_levels(localization)
    if levels:
        # localization_levels is ascending in density, i.e. 90% then 50%.
        styles = ["--", "-"] if len(levels) == 2 else ["-"]
        ax.contour_hpx(
            localization.prob_map,
            nested=False,
            levels=levels,
            colors="black",
            linewidths=0.9,
            linestyles=styles,
            zorder=3,
        )
    ax.grid(alpha=0.3)
    if hasattr(ax, "coords"):
        ax.coords[0].set_axislabel("RA")
        ax.coords[1].set_axislabel("Dec")
    return fig, ax


def plot_pointings(
    localization: Localization,
    ra_deg,
    dec_deg,
    out_path: str | Path,
    title: str,
    label_numbers: bool | None = None,
) -> Path:
    """DECam footprints at a set of pointings, over the localization.

    Parameters
    ----------
    localization : `Localization`
        Map to draw underneath.
    ra_deg, dec_deg : array-like
        Pointing centres.
    out_path : `str` or `pathlib.Path`
        PNG destination.
    title : `str`
        Plot title.
    label_numbers : `bool`, optional
        Number the pointings in the order given. Defaults to doing so only
        when there are few enough to read.

    Returns
    -------
    path : `pathlib.Path`
    """
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    ra = np.atleast_1d(np.asarray(ra_deg, dtype=float))
    dec = np.atleast_1d(np.asarray(dec_deg, dtype=float))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = skymap_axes(localization)
    if ra.size:
        add_footprints(ax, ra, dec, edgecolor=PASS_COLORS[1], linewidth=0.35, zorder=4)
    if label_numbers is None:
        label_numbers = ra.size <= 40
    if label_numbers:
        for i, (r, d) in enumerate(zip(ra, dec)):
            ax.text(
                r,
                d,
                str(i + 1),
                transform=ax.get_transform("world"),
                fontsize=7,
                ha="center",
                va="center",
                color="#191919",
                zorder=5,
            )
    handles = [
        Line2D([], [], color=PASS_COLORS[1], lw=1.2, label=f"DECam pointing ({ra.size})"),
        Line2D([], [], color="black", lw=0.9, ls="-", label="50% credible region"),
        Line2D([], [], color="black", lw=0.9, ls="--", label="90% credible region"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=7, framealpha=0.85)
    ax.set_title(title, fontsize=9)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s", out_path)
    return out_path
