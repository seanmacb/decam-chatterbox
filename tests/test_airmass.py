"""Tests for decam_chatterbox.astro.airmass and its plot."""

import numpy as np
import pytest
from astropy.time import Time

from decam_chatterbox.astro.airmass import AirmassTrack, airmass_track, best_times
from decam_chatterbox.plots.airmass import plot_airmass

START = Time("2026-12-11T00:00:00", scale="utc")


def test_airmass_matches_astropy_altaz():
    from astropy.coordinates import AltAz, SkyCoord

    from decam_chatterbox.astro.almanac import ctio_observer

    track = airmass_track([60.0], [-40.0], START, days=0.5, step_minutes=60.0)
    frame = AltAz(obstime=track.times, location=ctio_observer().location)
    alt = SkyCoord(60.0, -40.0, unit="deg").transform_to(frame).alt.deg
    expected = np.where(alt > 0, 1.0 / np.sin(np.radians(alt)), np.nan)
    up = alt > 20  # refraction differs near the horizon; irrelevant to planning
    np.testing.assert_allclose(track.airmass[0][up], expected[up], rtol=0.01)


def test_quantiles_treat_set_pointings_as_unobservable():
    times = Time([START.mjd, START.mjd + 0.1], format="mjd")
    airmass = np.array([[1.2, np.nan], [1.4, np.nan], [1.6, 1.5]])
    track = AirmassTrack(times, airmass, np.array([-30.0, -30.0]), np.full(3, 1 / 3))
    q50 = track.quantiles(0.5)[0]
    assert q50[0] == pytest.approx(1.4)
    assert np.isnan(q50[1])  # two of three pointings are down


def test_best_times_one_per_night():
    track = airmass_track([60.0, 62.0], [-40.0, -42.0], START, days=3.0)
    best = best_times(track)
    assert len(best) == 3
    for index, value in best:
        assert track.sun_alt_deg[index] < -12.0
        assert 1.0 <= value < 2.0


def test_plot_airmass_writes_png(tmp_path):
    track = airmass_track([60.0], [-40.0], START, days=1.0)
    window = (Time(START.mjd + 0.1, format="mjd"), Time(START.mjd + 0.15, format="mjd"))
    path = plot_airmass(track, tmp_path / "a.png", "test", plan_window=window)
    assert path.is_file() and path.stat().st_size > 0
