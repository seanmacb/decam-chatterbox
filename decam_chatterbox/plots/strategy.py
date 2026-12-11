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


def _sky_axes_kwargs(localization: Localization, zoom_pad: float = 1.0):
    """Projection and framing for sky axes on `localization`."""
    import astropy.units as u

    projection, kwargs = sky_projection(localization)
    if "radius" in kwargs:
        kwargs["radius"] = kwargs["radius"] * zoom_pad + 1.2 * u.deg
    return projection, kwargs


def _draw_map(ax, localization: Localization) -> None:
    """The probability as a grey ramp, and the 50% and 90% regions as black
    contours (solid and dashed), so coloured marks drawn on top stand out."""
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


def skymap_axes(localization: Localization, figsize=(7.5, 6.5), dpi: int = 110, zoom_pad: float = 1.0):
    """A figure and sky axes framed on the localization, with the map drawn.

    Returns
    -------
    fig, ax : matplotlib figure and ``ligo.skymap`` axes
    """
    use_headless_backend()
    require("ligo.skymap.plot")
    from matplotlib import pyplot as plt

    projection, kwargs = _sky_axes_kwargs(localization, zoom_pad)
    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(projection=projection, **kwargs)
    _draw_map(ax, localization)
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


def _exposure_frames(visits, exposures, bands, seconds_per_exposure):
    """Each exposure in plan order: its band, position, pass and start time.

    Exposure ``j`` belongs to visit ``j // len(bands)`` (as
    `decam_chatterbox.strategy.onering.expand_exposures` builds them), and
    starts ``j % len(bands)`` exposures after its visit does.
    """
    nb = len(bands)
    frames = []
    for j, exposure in enumerate(exposures):
        visit = visits[j // nb] if j // nb < len(visits) else {}
        mjd = visit.get("mjd")
        if mjd is not None:
            mjd = float(mjd) + (j % nb) * seconds_per_exposure / 86400.0
        frames.append(
            {
                "band": exposure["filter"],
                "ra": float(exposure["RA"]),
                "dec": float(exposure["dec"]),
                "pass": int(visit.get("pass", 1)),
                "mjd": mjd,
            }
        )
    return frames


def animate_plan(
    localization: Localization,
    visits: list[dict],
    out_path: str | Path,
    title: str,
    exposures: list[dict] | None = None,
    bands: str = "",
    seconds_per_exposure: float = 0.0,
    max_frames: int = 60,
    fps: float = 4.0,
    hold_frames: int = 8,
) -> Path:
    """Animated GIF of a plan's exposures in order, one panel per band.

    Each exposure is drawn as DECam's CCD layout in its band's panel,
    coloured by pass; each panel's title counts that band's exposures so
    far. A plan with more exposures than `max_frames` adds several per frame,
    so a long plan still loops in about 15 s.

    Parameters
    ----------
    localization : `Localization`
        Map to draw underneath.
    visits : `list` [`dict`]
        OneRing visits in order, each with ``ra``, ``dec``, ``pass`` and
        (optionally) ``mjd``.
    out_path : `str` or `pathlib.Path`
        GIF destination.
    title : `str`
        First line of the figure title; the second gives progress and the
        time of the latest exposure.
    exposures : `list` [`dict`], optional
        The plan's exposures in order, as
        `decam_chatterbox.strategy.onering.expand_exposures` makes them (one
        per band per visit). Without them, a single panel shows the visits.
    bands : `str`
        The plan's bands, e.g. ``"griz"``: one panel each, in this order.
    seconds_per_exposure : `float`
        Exposure time plus overheads, to time the exposures within a visit.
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
    use_headless_backend()
    require("ligo.skymap.plot")
    from astropy.time import Time
    from matplotlib import animation
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if exposures and bands:
        items = _exposure_frames(visits, exposures, bands, seconds_per_exposure)
        panels = list(dict.fromkeys(bands))
        unit = "exposure"
    else:
        items = [dict(v, band="") for v in visits]
        panels = [""]
        unit = "visit"

    n_panels = len(panels)
    rows, cols = (1, n_panels) if n_panels <= 3 else (2, int(np.ceil(n_panels / 2)))
    fig = plt.figure(figsize=(4.0 * cols, 3.9 * rows + 0.9), dpi=80)
    projection, kwargs = _sky_axes_kwargs(localization)
    axes = {}
    for i, band in enumerate(panels):
        ax = fig.add_subplot(rows, cols, i + 1, projection=projection, **kwargs)
        _draw_map(ax, localization)
        if hasattr(ax, "coords"):
            for coord in ax.coords:
                coord.set_ticklabel(size=7)
        axes[band] = ax

    groups = []
    for item in items:
        color = PASS_COLORS.get(int(item.get("pass", 1)), PASS_COLORS[1])
        patches = add_footprints(
            axes[item["band"]], item["ra"], item["dec"], edgecolor=color, linewidth=0.4, zorder=4
        )
        for patch in patches:
            patch.set_visible(False)
        groups.append(patches)

    totals = {band: sum(item["band"] == band for item in items) for band in panels}
    panel_titles = {band: axes[band].set_title("", fontsize=9) for band in panels}

    passes = sorted({int(item.get("pass", 1)) for item in items}) or [1]
    handles = [Line2D([], [], color=PASS_COLORS[p], lw=1.2, label=f"Pass {p}") for p in passes]
    handles += [
        Line2D([], [], color="black", lw=0.9, ls="-", label="50% credible region"),
        Line2D([], [], color="black", lw=0.9, ls="--", label="90% credible region"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=7, frameon=False)
    heading = fig.suptitle(title, fontsize=9)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.11, wspace=0.35, hspace=0.3)

    n = len(items)
    step = max(1, int(np.ceil(n / max_frames)))
    ends = list(range(step, n, step)) + [n]
    ends += [n] * hold_frames
    shown = [0]

    def draw(end):
        for group in groups[shown[0] : end]:
            for patch in group:
                patch.set_visible(True)
        shown[0] = max(shown[0], end)
        for band in panels:
            done = sum(item["band"] == band for item in items[:end])
            label = f"{band} band: " if band else ""
            panel_titles[band].set_text(f"{label}{done}/{totals[band]} {unit}s")
        when = items[end - 1].get("mjd") if end else None
        stamp = Time(when, format="mjd").utc.strftime("%Y-%m-%d %H:%M UTC") if when else ""
        heading.set_text(f"{title}\n{unit} {end}/{n}  {stamp}")
        return []

    anim = animation.FuncAnimation(fig, draw, frames=ends, blit=False, repeat=False)
    anim.save(str(out_path), writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    logger.info("Wrote %s (%d frames)", out_path, len(ends))
    return out_path
