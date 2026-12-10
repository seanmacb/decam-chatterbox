"""Template coverage per band, drawn with DECam's CCD layout."""

import logging
from pathlib import Path

import numpy as np

from ..astro.decam import ccd_polygons
from ..astro.templates import TemplateCoverage
from ..deps import require
from ..models import Localization
from .style import sky_projection, use_headless_backend

__all__ = ["plot_template_coverage"]

logger = logging.getLogger(__name__)

#: Templates: categorical slot 1 (blue) of the shared palette, translucent,
#: so overlapping exposures read darker -- deeper coverage.
TEMPLATE_COLOR = "#257de0"
#: The credible regions behind them: two steps of one neutral ramp.
REGION_90 = "#e3e3e3"
REGION_50 = "#bdbdbd"
INK = "#191919"
MUTED = "#666666"


def _ccd_collection(ax, ra, dec, max_exposures: int):
    """A PolyCollection of every CCD of the given pointings.

    Vertices are projected to pixel coordinates in one vectorized call
    rather than handing matplotlib world coordinates: WCSAxes would
    otherwise transform each of the (exposures x 60) polygons separately,
    which for a thousand exposures takes the better part of a minute.
    """
    from matplotlib.collections import PolyCollection

    if len(ra) > max_exposures:
        # Draw a random subset: coverage statistics use every exposure, and
        # past a few thousand footprints the picture no longer changes.
        pick = np.random.default_rng(0).choice(len(ra), max_exposures, replace=False)
        ra, dec = np.asarray(ra)[pick], np.asarray(dec)[pick]
    corners = ccd_polygons(ra, dec).reshape(-1, 4, 2)
    x, y = ax.wcs.world_to_pixel_values(corners[..., 0].ravel(), corners[..., 1].ravel())
    verts = np.stack([np.reshape(x, (-1, 4)), np.reshape(y, (-1, 4))], axis=-1)
    # Off the projection, or split by an all-sky map's seam: not drawable.
    span = np.ptp(verts, axis=1).max(axis=1)
    good = np.isfinite(verts).all(axis=(1, 2)) & (span < 0.05 * max(ax.get_xlim()[1] - ax.get_xlim()[0], 1))
    return PolyCollection(
        verts[good],
        transform=ax.transData,
        facecolor=TEMPLATE_COLOR,
        edgecolor="none",
        alpha=0.18,
        zorder=3,
    )


def plot_template_coverage(
    localization: Localization,
    coverage: TemplateCoverage,
    out_path: str | Path,
    title: str,
    max_exposures_drawn: int = 3000,
) -> Path:
    """One panel per band: template CCDs over the 50% and 90% regions.

    Parameters
    ----------
    localization : `Localization`
        Map whose credible regions are shaded behind the templates.
    coverage : `TemplateCoverage`
        Output of `decam_chatterbox.astro.templates.template_coverage`.
    out_path : `str` or `pathlib.Path`
        PNG destination.
    title : `str`
        Figure title.
    max_exposures_drawn : `int`
        Per band; a random subset is drawn beyond this (the numbers in each
        panel's title always count every exposure).

    Returns
    -------
    path : `pathlib.Path`
    """
    use_headless_backend()
    require("ligo.skymap.plot")
    import astropy.units as u
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    projection, kwargs = sky_projection(localization)
    if "radius" in kwargs:
        kwargs["radius"] = kwargs["radius"] + 1.2 * u.deg

    prob = np.asarray(localization.prob_map, dtype=float)
    order = np.argsort(prob)[::-1]
    cumulative = np.cumsum(prob[order]) / prob.sum()
    region = np.zeros(prob.size)
    region[order[: int(np.searchsorted(cumulative, 0.9)) + 1]] = 1.0
    region[order[: int(np.searchsorted(cumulative, 0.5)) + 1]] = 2.0
    region[region == 0] = np.nan
    cmap = ListedColormap([REGION_90, REGION_50])

    n = len(coverage.bands)
    cols = 2 if n > 1 else 1
    rows = int(np.ceil(n / cols))
    # An all-sky panel is twice as wide as tall; a zoomed one is about square.
    panel_h = 3.0 if "radius" not in kwargs else 4.8
    fig = plt.figure(figsize=(5.2 * cols, panel_h * rows), dpi=100)
    for i, band in enumerate(coverage.bands):
        ax = fig.add_subplot(rows, cols, i + 1, projection=projection, **kwargs)
        ax.imshow_hpx(region, nested=False, cmap=cmap, vmin=1, vmax=2, zorder=1)
        if band.n_exposures:
            ax.add_collection(_ccd_collection(ax, band.ra, band.dec, max_exposures_drawn), autolim=False)
        ax.grid(alpha=0.3)
        if hasattr(ax, "coords"):
            ax.coords[0].set_axislabel("RA")
            ax.coords[1].set_axislabel("Dec")
        p50 = band.prob_covered.get(0.5, 0.0)
        p90 = band.prob_covered.get(0.9, 0.0)
        ax.set_title(
            f"{band.band}: {band.n_exposures} exposures; covers {p50:.0%} of the 50% and "
            f"{p90:.0%} of the 90% probability",
            fontsize=8,
        )
    handles = [
        Patch(facecolor=TEMPLATE_COLOR, alpha=0.4, label="template CCDs (darker = more exposures)"),
        Patch(facecolor=REGION_50, label="50% credible region"),
        Patch(facecolor=REGION_90, label="90% credible region"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.subplots_adjust(bottom=0.08)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s", out_path)
    return out_path
