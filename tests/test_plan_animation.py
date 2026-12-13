"""Tests for the plan GIF: a panel per band, exposures in schedule order."""

import healpy as hp
import numpy as np
import pytest
from PIL import Image

from decam_chatterbox.config import OneRingConfig
from decam_chatterbox.models import Localization
from decam_chatterbox.plots.strategy import animate_plan
from decam_chatterbox.strategy.onering import plan_schedule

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


@pytest.mark.parametrize("bands, size_ratio", [("gi", "wide"), ("griz", "grid")])
def test_animate_plan_draws_a_panel_per_band(tmp_path, bands, size_ratio):
    schedule, _ = plan_schedule(VISITS, bands, OneRingConfig())
    path = animate_plan(blob(), VISITS, tmp_path / "plan.gif", "test", schedule=schedule, bands=bands)
    with Image.open(path) as im:
        width, height = im.size
        # One frame per exposure; Pillow merges the identical hold frames
        # into the last one, which is shown longer.
        assert im.n_frames == len(schedule)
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
