"""Tests for the plan GIF: a panel per band, exposures timed in visits."""

import healpy as hp
import numpy as np
import pytest
from PIL import Image

from decam_chatterbox.config import OneRingConfig
from decam_chatterbox.models import Localization
from decam_chatterbox.plots.strategy import _exposure_frames, animate_plan
from decam_chatterbox.strategy.onering import expand_exposures

VISITS = [
    {"ra": 60.0, "dec": -40.0, "hex_ra": 60.0, "hex_dec": -40.0, "pass": 1, "mjd": 61000.10},
    {"ra": 62.0, "dec": -40.0, "hex_ra": 62.0, "hex_dec": -40.0, "pass": 1, "mjd": 61000.11},
    {"ra": 60.06389, "dec": -39.712564, "hex_ra": 60.0, "hex_dec": -40.0, "pass": 2, "mjd": 61000.12},
]


def blob(nside=64):
    vec = hp.ang2vec(61.0, -40.0, lonlat=True)
    dist = np.degrees(
        np.arccos(np.clip(np.dot(np.stack(hp.pix2vec(nside, np.arange(hp.nside2npix(nside)))).T, vec), -1, 1))
    )
    prob = np.exp(-0.5 * (dist / 1.5) ** 2)
    return Localization(prob / prob.sum(), nside, 0.9, "test")


def test_exposure_frames_follow_visits_and_band_order():
    exposures = expand_exposures(VISITS, "gri", OneRingConfig(), "S1")
    frames = _exposure_frames(VISITS, exposures, "gri", seconds_per_exposure=120.0)
    assert [f["band"] for f in frames] == list("gri") + list("irg") + list("gri")
    assert [f["pass"] for f in frames] == [1] * 6 + [2] * 3
    # Each starts one exposure-length after the one before it in its visit.
    assert frames[1]["mjd"] - frames[0]["mjd"] == pytest.approx(120.0 / 86400.0)
    assert frames[3]["mjd"] == pytest.approx(61000.11)


@pytest.mark.parametrize("bands, size_ratio", [("gi", "wide"), ("griz", "grid")])
def test_animate_plan_draws_a_panel_per_band(tmp_path, bands, size_ratio):
    exposures = expand_exposures(VISITS, bands, OneRingConfig(), "S1")
    path = animate_plan(
        blob(),
        VISITS,
        tmp_path / "plan.gif",
        "test",
        exposures=exposures,
        bands=bands,
        seconds_per_exposure=120.0,
    )
    with Image.open(path) as im:
        width, height = im.size
        # One frame per exposure; Pillow merges the identical hold frames
        # into the last one, which is shown longer.
        assert im.n_frames == len(exposures)
        im.seek(im.n_frames - 1)
        last = im.info["duration"]
        im.seek(0)
        assert last > im.info["duration"]
    # Two bands sit side by side; four make a 2x2 grid.
    assert (width > 1.4 * height) if size_ratio == "wide" else (height > 0.9 * width)


def test_animate_plan_without_exposures_shows_visits(tmp_path):
    path = animate_plan(blob(), VISITS, tmp_path / "plan.gif", "test")
    with Image.open(path) as im:
        assert im.n_frames == len(VISITS)
