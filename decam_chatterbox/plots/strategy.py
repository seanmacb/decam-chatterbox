"""Observing-strategy plots: DECam pointings over the localization."""

import logging
from pathlib import Path

import numpy as np

from ..deps import require
from ..models import Localization
from .footprint import add_footprints
from .style import localization_levels, sky_projection, use_headless_backend

__all__ = ["PASS_COLORS", "skymap_axes", "plot_pointings", "animate_plan"]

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


def animate_plan(
    localization: Localization,
    visits: list[dict],
    out_path: str | Path,
    title: str,
    max_frames: int = 60,
    fps: float = 4.0,
    hold_frames: int = 8,
) -> Path:
    """Animated GIF of a plan's visits appearing in order over the map.

    Each visit is drawn as DECam's CCD layout, coloured by pass. A plan with
    more visits than `max_frames` adds several per frame, so a long plan
    still loops in about 15 s.

    Parameters
    ----------
    localization : `Localization`
        Map to draw underneath.
    visits : `list` [`dict`]
        In order, each with ``ra``, ``dec``, ``pass`` and (optionally)
        ``mjd``.
    out_path : `str` or `pathlib.Path`
        GIF destination.
    title : `str`
        First line of each frame's title; the second gives progress and the
        time of the latest visit.
    max_frames : `int`
        Upper limit on drawing frames, before the final hold.
    fps : `float`
        Frames per second.
    hold_frames : `int`
        Extra copies of the final frame, so the complete plan is visible
        before the loop restarts.

    Returns
    -------
    path : `pathlib.Path`
    """
    from astropy.time import Time
    from matplotlib import animation
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = skymap_axes(localization, figsize=(6.5, 6.0), dpi=90)

    groups = []
    for visit in visits:
        color = PASS_COLORS.get(int(visit.get("pass", 1)), PASS_COLORS[1])
        patches = add_footprints(ax, visit["ra"], visit["dec"], edgecolor=color, linewidth=0.4, zorder=4)
        for patch in patches:
            patch.set_visible(False)
        groups.append(patches)

    passes = sorted({int(v.get("pass", 1)) for v in visits}) or [1]
    handles = [Line2D([], [], color=PASS_COLORS[p], lw=1.2, label=f"Pass {p}") for p in passes]
    handles += [
        Line2D([], [], color="black", lw=0.9, ls="-", label="50% credible region"),
        Line2D([], [], color="black", lw=0.9, ls="--", label="90% credible region"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=7, framealpha=0.85)
    heading = ax.set_title(title, fontsize=8)

    n = len(visits)
    step = max(1, int(np.ceil(n / max_frames)))
    ends = list(range(step, n, step)) + [n]
    ends += [n] * hold_frames
    shown = [0]

    def draw(end):
        for group in groups[shown[0] : end]:
            for patch in group:
                patch.set_visible(True)
        shown[0] = max(shown[0], end)
        when = visits[end - 1].get("mjd") if end else None
        stamp = Time(when, format="mjd").utc.strftime("%Y-%m-%d %H:%M UTC") if when else ""
        heading.set_text(f"{title}\nvisit {end}/{n}  {stamp}")
        return []

    anim = animation.FuncAnimation(fig, draw, frames=ends, blit=False, repeat=False)
    anim.save(str(out_path), writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    logger.info("Wrote %s (%d frames)", out_path, len(ends))
    return out_path
