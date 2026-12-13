"""Tests for decam_chatterbox.astro.airmass and its plot."""

import numpy as np
import pytest
from astropy.time import Time

from decam_chatterbox.astro.airmass import AirmassTrack, airmass_track, best_times, best_windows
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


def test_plot_airmass_draws_the_moon(tmp_path):
    from decam_chatterbox.astro.almanac import moon_track

    track = airmass_track([60.0], [-40.0], START, days=1.0)
    moon = moon_track(track.times, reference=(60.0, -40.0))
    assert moon.separation_deg.shape == track.times.shape
    path = plot_airmass(track, tmp_path / "m.png", "test", moon=moon)
    assert path.is_file() and path.stat().st_size > 0


def _toy_track(median, sun):
    """One pointing with the given airmass and Sun altitude, 5 min steps."""
    times = Time(START.mjd + np.arange(len(median)) * 5 / 1440.0, format="mjd")
    return AirmassTrack(times, np.array([median], dtype=float), np.array(sun, dtype=float), np.ones(1))


def test_best_window_minimises_mean_airmass_over_the_plan():
    # One night of 12 steps (55 min); the airmass dips at steps 6-7.
    median = [2.0, 1.8, 1.6, 1.5, 1.4, 1.3, 1.1, 1.1, 1.4, 1.6, 1.8, 2.0]
    track = _toy_track(median, [-30.0] * 12)
    (w,) = best_windows(track, duration_s=10 * 60.0)  # three steps
    # Steps 5-7 (mean 1.17) and 6-8 (mean 1.2): the first wins.
    assert w["start"].mjd == pytest.approx(track.times[5].mjd)
    assert (w["end"] - w["start"]).sec == pytest.approx(600.0)
    assert w["mean"] == pytest.approx(np.mean([1.3, 1.1, 1.1]))
    assert w["max"] == pytest.approx(1.3) and w["fits"]
    # A longer plan is pulled earlier or later to stay balanced around the dip.
    (long,) = best_windows(track, duration_s=30 * 60.0)
    assert long["start"] < w["start"] and long["mean"] > w["mean"]


def test_best_window_stays_in_the_night_and_above_the_horizon():
    median = [1.1, 1.1, 1.2, 1.3, np.nan, 1.5, 1.6, 1.7]
    sun = [5.0, -20, -20, -20, -20, -20, -20, -20]  # step 0 is daytime
    track = _toy_track(median, sun)
    (w,) = best_windows(track, duration_s=5 * 60.0)
    assert w["start"].mjd == pytest.approx(track.times[1].mjd)
    # Too long for the stretch before the pointing sets: only after it.
    (w,) = best_windows(track, duration_s=10 * 60.0)
    assert w["start"].mjd == pytest.approx(track.times[5].mjd)


def test_best_window_longer_than_the_night_takes_the_whole_night():
    track = _toy_track([1.3, 1.2, 1.4], [-20.0] * 3)
    (w,) = best_windows(track, duration_s=3600.0)
    assert not w["fits"]
    assert w["start"].mjd == pytest.approx(track.times[0].mjd)
    assert w["end"].mjd == pytest.approx(track.times[2].mjd)


def test_best_windows_one_per_night_on_a_real_track():
    track = airmass_track([60.0, 62.0], [-40.0, -42.0], START, days=3.0)
    windows = best_windows(track, duration_s=2 * 3600.0)
    assert len(windows) == 3
    for w in windows:
        i = int(np.argmin(np.abs(track.times.mjd - w["start"].mjd)))
        assert track.sun_alt_deg[i] < -12.0 and w["fits"]
        assert 1.0 <= w["mean"] <= w["max"] < 3.0


def test_plot_airmass_draws_windows(tmp_path):
    track = airmass_track([60.0], [-40.0], START, days=1.0)
    windows = best_windows(track, duration_s=3600.0)
    path = plot_airmass(track, tmp_path / "w.png", "test", windows=windows)
    assert path.is_file() and path.stat().st_size > 0


def test_best_windows_keep_the_sun_below_the_given_limit():
    # The airmass falls all night, but the last three steps are twilight.
    median = [1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.2, 1.1]
    sun = [-30, -30, -30, -30, -30, -15, -15, -15]
    track = _toy_track(median, sun)
    (dark,) = best_windows(track, duration_s=10 * 60.0, sun_alt_limit_deg=-18.0)
    assert dark["start"].mjd == pytest.approx(track.times[1].mjd)  # steps 1-4
    (twilight,) = best_windows(track, duration_s=10 * 60.0, sun_alt_limit_deg=-12.0)
    assert twilight["start"].mjd == pytest.approx(track.times[4].mjd)  # steps 4-7
