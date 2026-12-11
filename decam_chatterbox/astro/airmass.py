"""Airmass of a set of pointings from CTIO over the coming nights.

Altitudes use the same hour-angle formula as the dark-hours map
(`decam_chatterbox.astro.darkhours.fast_altitude_deg`), with apparent
sidereal time from astropy once per time step; airmass is ``1 / sin(alt)``,
the plane-parallel relation the airmass limit is defined with elsewhere in
decam-chatterbox.
"""

from dataclasses import dataclass

import numpy as np
from astropy.time import Time, TimeDelta

from .almanac import ctio_observer
from .darkhours import fast_altitude_deg

__all__ = ["AirmassTrack", "airmass_track", "best_times", "best_windows"]


@dataclass
class AirmassTrack:
    """Airmass of several pointings on a common time grid."""

    times: Time
    #: Shape (n_pointings, n_times); NaN while a pointing is below the horizon.
    airmass: np.ndarray
    #: Sun altitude at each time, degrees.
    sun_alt_deg: np.ndarray
    #: Weight of each pointing in the summary statistics (sums to 1).
    weights: np.ndarray

    def quantiles(self, q) -> np.ndarray:
        """Weighted quantiles of airmass across pointings, per time step.

        A pointing below the horizon counts as infinitely high airmass, so
        the median is "the airmass half the (weighted) pointings are
        better than".

        Returns
        -------
        values : `numpy.ndarray`
            Shape (len(q), n_times); NaN where the quantile is below the
            horizon.
        """
        q = np.atleast_1d(q)
        am = np.where(np.isfinite(self.airmass), self.airmass, np.inf)
        order = np.argsort(am, axis=0)
        sorted_am = np.take_along_axis(am, order, axis=0)
        cum = np.cumsum(self.weights[order], axis=0)
        out = np.empty((q.size, am.shape[1]))
        for i, level in enumerate(q):
            idx = np.argmax(cum >= level - 1e-12, axis=0)
            out[i] = sorted_am[idx, np.arange(am.shape[1])]
        out[~np.isfinite(out)] = np.nan
        return out


def airmass_track(
    ra_deg,
    dec_deg,
    start: Time,
    days: float = 3.0,
    step_minutes: float = 5.0,
    weights=None,
) -> AirmassTrack:
    """Airmass of each pointing from CTIO, from `start` for `days`.

    Parameters
    ----------
    ra_deg, dec_deg : array-like
        Pointing centres, degrees.
    start : `~astropy.time.Time`
        First time step.
    days : `float`
        Length of the grid.
    step_minutes : `float`
        Grid spacing.
    weights : array-like, optional
        Weight per pointing (e.g. its probability). Uniform by default.

    Returns
    -------
    track : `AirmassTrack`
    """
    from astropy.coordinates import AltAz, get_sun

    observer = ctio_observer()
    ra = np.atleast_1d(np.asarray(ra_deg, dtype=float))
    dec = np.atleast_1d(np.asarray(dec_deg, dtype=float))
    n_steps = max(2, int(round(days * 1440.0 / step_minutes)) + 1)
    mjds = start.utc.mjd + np.arange(n_steps) * step_minutes / 1440.0
    times = Time(mjds, format="mjd", scale="utc", location=observer.location)

    lst = times.sidereal_time("apparent").deg
    alt = fast_altitude_deg(ra[:, None], dec[:, None], lst[None, :], float(observer.location.lat.deg))
    with np.errstate(divide="ignore", invalid="ignore"):
        airmass = np.where(alt > 0.0, 1.0 / np.sin(np.radians(alt)), np.nan)

    sun_alt = get_sun(times).transform_to(AltAz(obstime=times, location=observer.location)).alt.deg

    w = np.ones(ra.size) if weights is None else np.clip(np.asarray(weights, dtype=float), 0.0, None)
    if w.sum() <= 0:
        w = np.ones(ra.size)
    return AirmassTrack(times=times, airmass=airmass, sun_alt_deg=np.asarray(sun_alt), weights=w / w.sum())


def best_times(track: AirmassTrack, sun_alt_limit_deg: float = -12.0) -> list[tuple[int, float]]:
    """The lowest median airmass in each night's dark time.

    Returns
    -------
    best : `list` [`tuple` [`int`, `float`]]
        One ``(time index, median airmass)`` per night (a contiguous run of
        time steps with the Sun below `sun_alt_limit_deg`) in which the
        median pointing is above the horizon at all.
    """
    median = track.quantiles(0.5)[0]
    dark = track.sun_alt_deg < sun_alt_limit_deg
    edges = np.flatnonzero(np.diff(np.concatenate([[0], dark.astype(int), [0]])))
    best = []
    for begin, end in zip(edges[::2], edges[1::2]):
        segment = median[begin:end]
        if np.isfinite(segment).any():
            i = int(np.nanargmin(segment))
            best.append((begin + i, float(segment[i])))
    return best


def best_windows(track: AirmassTrack, duration_s: float, sun_alt_limit_deg: float = -12.0) -> list[dict]:
    """The best time each night to start a plan lasting `duration_s`.

    For each night (a contiguous run of time steps with the Sun below
    `sun_alt_limit_deg`), every start time is tried and the one whose
    window has the lowest mean median airmass is kept. The window must lie
    within the night, with the median pointing above the horizon
    throughout. A plan longer than the night is fitted to the whole night.

    Returns
    -------
    windows : `list` [`dict`]
        Per night: ``start`` and ``end`` (`~astropy.time.Time`), ``mean``
        and ``max`` median airmass over the window, and ``fits`` (False
        when the plan is longer than the night).
    """
    median = track.quantiles(0.5)[0]
    dark = track.sun_alt_deg < sun_alt_limit_deg
    step_s = float(np.median(np.diff(track.times.mjd))) * 86400.0 if len(track.times) > 1 else 300.0
    # Samples spanning duration_s (tolerating float error in the step).
    length = max(1, int(np.ceil(duration_s / step_s - 1e-6)) + 1)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], dark.astype(int), [0]])))
    windows = []
    for begin, end in zip(edges[::2], edges[1::2]):
        segment = median[begin:end]
        n = min(length, segment.size)
        finite = np.isfinite(segment)
        best = None
        for i in range(segment.size - n + 1):
            if not finite[i : i + n].all():
                continue
            mean = float(segment[i : i + n].mean())
            if best is None or mean < best[1]:
                best = (i, mean)
        if best is None:
            continue
        i, mean = best
        start = track.times[begin + i]
        windows.append(
            {
                "start": start,
                "end": (
                    start + TimeDelta(duration_s, format="sec")
                    if n == length
                    else track.times[begin + i + n - 1]
                ),
                "mean": mean,
                "max": float(segment[i : i + n].max()),
                "fits": n == length,
            }
        )
    return windows
