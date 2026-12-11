"""Tests for template coverage: exposure list, night cut, and posting."""

import csv

import healpy as hp
import numpy as np
import pytest
from astropy.time import Time
from conftest import make_notice

from decam_chatterbox.app import process_notice
from decam_chatterbox.astro.decam import pixels_in_footprint
from decam_chatterbox.astro.templates import event_nite, load_exposures, template_coverage
from decam_chatterbox.models import Localization
from decam_chatterbox.plots.templates import plot_template_coverage

NSIDE = 128
COLUMNS = ["expnum", "ra", "dec", "band", "nite", "t_eff", "exptime"]


def blob(ra=150.0, dec=-30.0, sigma_deg=1.5, nside=NSIDE) -> np.ndarray:
    """A compact Gaussian localization."""
    center = hp.ang2vec(ra, dec, lonlat=True)
    dist = np.arccos(
        np.clip(np.dot(np.stack(hp.pix2vec(nside, np.arange(hp.nside2npix(nside)))).T, center), -1, 1)
    )
    prob = np.exp(-0.5 * (np.degrees(dist) / sigma_deg) ** 2)
    return prob / prob.sum()


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for i, (ra, dec, band, nite, teff) in enumerate(rows):
            writer.writerow(dict(expnum=i, ra=ra, dec=dec, band=band, nite=nite, t_eff=teff, exptime=90))
    return path


def test_event_nite_uses_the_chilean_evening_date():
    # 03:00 UTC on 15 Aug is 23:00 on 14 Aug in Chile: the night of the 14th.
    assert event_nite(Time("2026-08-15T03:00:00")) == 20260814
    # 10:00 UTC on 15 Aug is 06:00 local, still the night of the 14th.
    assert event_nite(Time("2026-08-15T10:00:00")) == 20260814
    # 20:00 UTC on 15 Aug is 16:00 local: the coming night, the 15th.
    assert event_nite(Time("2026-08-15T20:00:00")) == 20260815


def test_load_exposures_reads_and_caches(tmp_path):
    path = write_csv(
        tmp_path / "e.csv", [(-10.0, -30.0, "g", 20200101, 0.5), (150.0, -30.0, "r", 20200102, "")]
    )
    exposures = load_exposures(path)
    assert len(exposures) == 2
    assert exposures.ra[0] == pytest.approx(350.0)
    assert np.isnan(exposures.t_eff[1])
    assert load_exposures(path) is exposures


def test_load_exposures_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("ra,dec\n1,2\n")
    with pytest.raises(ValueError, match="lacks column"):
        load_exposures(path)


def test_template_coverage_counts_only_earlier_nights_and_ccds(tmp_path):
    rows = [
        (150.0, -30.0, "g", 20200101, 0.5),  # a template on the centre
        (150.0, -30.0, "r", 20260814, 0.5),  # the event's own night: excluded
        (150.0, -30.0, "i", 20200101, 0.1),  # cut by min_teff
        (30.0, 20.0, "z", 20200101, 0.5),  # nowhere near
    ]
    exposures = load_exposures(write_csv(tmp_path / "e.csv", rows))
    prob = blob()
    coverage = template_coverage(exposures, prob, Time("2026-08-15T03:00:00"), min_teff=0.2)
    by_band = {b.band: b for b in coverage.bands}
    assert coverage.cutoff_nite == 20260814
    assert [by_band[b].n_exposures for b in "griz"] == [1, 0, 0, 0]

    # The g coverage is exactly the probability on that one footprint.
    covered = np.zeros(prob.size, bool)
    covered[pixels_in_footprint(NSIDE, 150.0, -30.0)] = True
    order = np.argsort(prob)[::-1]
    region = np.zeros(prob.size, bool)
    region[order[: np.searchsorted(np.cumsum(prob[order]), 0.9) + 1]] = True
    expected = prob[region & covered].sum() / prob[region].sum()
    assert by_band["g"].prob_covered[0.9] == pytest.approx(expected)
    assert 0.05 < by_band["g"].prob_covered[0.9] < 1.0  # one footprint of a ~30 deg2 region
    assert by_band["r"].prob_covered[0.9] == 0.0


def test_plot_template_coverage(tmp_path):
    exposures = load_exposures(write_csv(tmp_path / "e.csv", [(150.0, -30.0, "g", 20200101, 0.5)]))
    prob = blob()
    coverage = template_coverage(exposures, prob, Time("2026-08-15"))
    path = plot_template_coverage(
        Localization(prob, NSIDE, 0.9, "test"), coverage, tmp_path / "t.png", "test"
    )
    assert path.is_file() and path.stat().st_size > 0


def test_process_notice_attaches_template_coverage(config, skymap_bytes, tmp_path):
    path = write_csv(tmp_path / "e.csv", [(150.0, -30.0, b, 20200101, 0.5) for b in "griz"])
    config.templates.enabled = True
    config.templates.catalog_path = str(path)
    report = process_notice(make_notice(skymap_bytes=skymap_bytes), config)
    assert report.templates is not None
    assert [p.name for p in report.plots][-1] == "S260814a_templates.png"
    from decam_chatterbox.slackbot.client import render_blocks_as_text

    assert "DECam template coverage" in render_blocks_as_text(report.blocks)


def test_process_notice_warns_when_the_exposure_list_is_missing(config, notice, tmp_path):
    config.templates.enabled = True
    config.templates.catalog_path = str(tmp_path / "nope.csv")
    report = process_notice(notice, config)
    assert report.templates is None
    assert any("exposure list" in w for w in report.warnings)
