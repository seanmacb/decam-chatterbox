"""Airmass of a strategy's pointings from CTIO over the next few nights."""

import logging
from pathlib import Path

import numpy as np
from astropy.time import Time

from ..astro.airmass import AirmassTrack, best_times
from ..astro.almanac import CTIO_TZ
from .style import use_headless_backend

__all__ = ["plot_airmass"]

logger = logging.getLogger(__name__)

#: Shared palette: the median in categorical slot 1 (blue), its spread as a
#: lighter tint of the same hue, and OneRing's planned window in slot 2
#: (orange), so the two read as different things.
MEDIAN_COLOR = "#257de0"
SPREAD_COLOR = "#257de0"
PLAN_COLOR = "#f47230"
#: Text and reference ink.
INK = "#191919"
MUTED = "#666666"


def _clt(when: Time) -> str:
    """``HH:MM`` in Chile local time."""
    return when.to_datetime(timezone=CTIO_TZ).strftime("%H:%M")


def plot_airmass(
    track: AirmassTrack,
    out_path: str | Path,
    title: str,
    airmass_limit: float = 2.0,
    sun_alt_limit_deg: float = -12.0,
    plan_window: tuple[Time, Time] | None = None,
    max_airmass: float = 3.0,
    windows: list[dict] | None = None,
    window_sun_alt_deg: float = -18.0,
) -> Path:
    """Median and spread of the pointings' airmass over time, nights shaded.

    Parameters
    ----------
    track : `AirmassTrack`
        Airmass on a time grid, from
        `decam_chatterbox.astro.airmass.airmass_track`.
    out_path : `str` or `pathlib.Path`
        PNG destination.
    title : `str`
        What the plot shows.
    airmass_limit : `float`
        Drawn as a dashed reference line.
    sun_alt_limit_deg : `float`
        Night is shaded where the Sun is below this (darker below -18).
    plan_window : `tuple` [`~astropy.time.Time`], optional
        When the plan as scheduled starts and ends (its first exposure to its
        last), shaded and labelled.
    max_airmass : `float`
        Bottom of the (inverted) airmass axis.
    windows : `list` [`dict`], optional
        The best window each night to observe the whole plan, from
        `decam_chatterbox.astro.airmass.best_windows`, drawn on the median
        line with its start and end times. Without them, the lowest median
        airmass each night is marked instead.
    window_sun_alt_deg : `float`
        The Sun altitude the windows were chosen below, for the caption.

    Returns
    -------
    path : `pathlib.Path`
    """
    use_headless_backend()
    import matplotlib.dates as mdates
    from matplotlib import pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t = track.times.utc.datetime
    q10, q50, q90 = track.quantiles([0.1, 0.5, 0.9])

    fig, ax = plt.subplots(figsize=(9.0, 4.2), dpi=110)

    # Night first, so everything else sits on top of it.
    for limit, alpha in ((sun_alt_limit_deg, 0.10), (-18.0, 0.12)):
        dark = track.sun_alt_deg < limit
        ax.fill_between(
            t,
            0,
            1,
            where=dark,
            transform=ax.get_xaxis_transform(),
            color=INK,
            alpha=alpha,
            linewidth=0,
            step="mid",
        )

    if plan_window is not None:
        ax.axvspan(
            plan_window[0].utc.datetime,
            plan_window[1].utc.datetime,
            color=PLAN_COLOR,
            alpha=0.25,
            linewidth=0,
        )
        ax.text(
            plan_window[1].utc.datetime,
            0.03,
            f" plan as scheduled\n {plan_window[0].utc.strftime('%H:%M')}-"
            f"{plan_window[1].utc.strftime('%H:%M')} UTC",
            transform=ax.get_xaxis_transform(),
            fontsize=7,
            color=INK,
            va="bottom",
            ha="left",
        )

    ax.fill_between(t, q10, q90, color=SPREAD_COLOR, alpha=0.18, linewidth=0)
    ax.plot(t, q50, color=MEDIAN_COLOR, linewidth=2.0)
    ax.axhline(airmass_limit, color=MUTED, linestyle="--", linewidth=0.8)
    ax.text(t[0], airmass_limit, f" airmass {airmass_limit:g}", fontsize=7, color=MUTED, va="bottom")

    if windows is not None:
        for window in windows:
            start, end = window["start"], window["end"]
            inside = (track.times >= start) & (track.times <= end)
            ax.plot(
                np.asarray(t)[inside],
                np.asarray(q50)[inside],
                color=MEDIAN_COLOR,
                linewidth=6.0,
                alpha=0.45,
                solid_capstyle="butt",
                zorder=4,
            )
            mid = start + (end - start) / 2
            label = (
                f"{start.utc.strftime('%H:%M')}-{end.utc.strftime('%H:%M')} UTC\n"
                f"({_clt(start)}-{_clt(end)} CLT)\nmean X={window['mean']:.2f}"
            )
            if not window.get("fits", True):
                label += f"\n(longer than the night at Sun < {window_sun_alt_deg:g})"
            y = float(np.nanmin(np.asarray(q50)[inside])) if inside.any() else window["mean"]
            ax.annotate(
                label,
                (mid.utc.datetime, y),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
                color=INK,
            )
    else:
        for index, value in best_times(track, sun_alt_limit_deg):
            when = track.times[index]
            local = when.to_datetime(timezone=CTIO_TZ).strftime("%H:%M")
            ax.plot(
                t[index],
                value,
                marker="o",
                markersize=8,
                color=MEDIAN_COLOR,
                markeredgecolor="white",
                markeredgewidth=1.5,
                zorder=5,
            )
            ax.annotate(
                f"{when.utc.strftime('%H:%M')} UTC\n({local} CLT)\nX={value:.2f}",
                (t[index], value),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
                color=INK,
            )

    ax.set_ylim(max_airmass, 1.0)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylabel("Airmass")
    ax.set_xlabel("UTC")
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax.xaxis.set_minor_locator(mdates.HourLocator(interval=3))
    ax.grid(axis="y", color=MUTED, alpha=0.2, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, fontsize=9, loc="left")
    ax.text(
        0.0,
        -0.22,
        "Line: median airmass of the plan's pointings; band: 10-90% of them. Shading: Sun below "
        f"{sun_alt_limit_deg:g} deg (darker below -18).\n"
        + (
            "Thick segments: the best window each night to observe the whole plan (lowest mean airmass, "
            f"Sun below {window_sun_alt_deg:g} deg throughout)."
            if windows is not None
            else "Dots: lowest median airmass each night."
        )
        + (
            "\nOrange: the plan as scheduled, from its first exposure to its last."
            if plan_window is not None
            else ""
        ),
        transform=ax.transAxes,
        fontsize=7,
        color=MUTED,
        va="top",
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s", out_path)
    return out_path
