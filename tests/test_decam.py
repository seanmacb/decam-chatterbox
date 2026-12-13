"""Tests for decam_chatterbox.astro.decam: the CCD layout on the sky."""

import healpy as hp
import numpy as np
import pytest

from decam_chatterbox.astro.decam import (
    CCD_CORNERS_DEG,
    CCD_NUMBERS,
    FOOTPRINT_RADIUS_DEG,
    ccd_polygons,
    footprint_coverage_map,
    offsets_from_boresight,
    pixels_in_footprint,
)


def test_layout_has_the_sixty_working_science_ccds():
    assert CCD_CORNERS_DEG.shape == (60, 4, 2)
    assert 2 not in CCD_NUMBERS and 61 not in CCD_NUMBERS
    assert 1.0 < FOOTPRINT_RADIUS_DEG < 1.2


@pytest.mark.parametrize("ra, dec", [(100.0, -50.0), (359.8, 0.5), (12.0, -85.0)])
def test_polygons_round_trip_to_the_layout(ra, dec):
    corners = ccd_polygons(ra, dec)[0]
    x, y = offsets_from_boresight(ra, dec, corners[..., 0].ravel(), corners[..., 1].ravel())
    np.testing.assert_allclose(x, CCD_CORNERS_DEG[..., 0].ravel(), atol=1e-9)
    np.testing.assert_allclose(y, CCD_CORNERS_DEG[..., 1].ravel(), atol=1e-9)


def test_north_is_up():
    corners = ccd_polygons(100.0, -50.0)[0]
    top = corners[list(CCD_NUMBERS).index(1), :, 1].mean()
    bottom = corners[list(CCD_NUMBERS).index(62), :, 1].mean()
    assert top > -50.0 > bottom


def test_footprint_area_matches_decam():
    # 60 CCDs of 2k x 4k 0.263" pixels: about 2.7 deg^2 of silicon.
    nside = 1024
    area = pixels_in_footprint(nside, 100.0, -50.0).size * hp.nside2pixarea(nside, degrees=True)
    assert 2.5 < area < 2.8


def _ccd_centre(ra, dec, ccd=41):
    """Sky position of the middle of one CCD, clear of any chip gap."""
    corners = ccd_polygons(ra, dec)[0, list(CCD_NUMBERS).index(ccd)]
    vec = hp.ang2vec(corners[:, 0], corners[:, 1], lonlat=True).mean(axis=0)
    return hp.vec2ang(vec, lonlat=True)


def test_coverage_map_counts_overlaps():
    nside = 512
    counts = footprint_coverage_map(nside, [100.0, 100.0, 140.0], [-50.0, -50.0, -20.0])
    assert counts[hp.ang2pix(nside, *_ccd_centre(100.0, -50.0), lonlat=True)] == 2
    assert counts[hp.ang2pix(nside, *_ccd_centre(140.0, -20.0), lonlat=True)] == 1
    assert counts[hp.ang2pix(nside, 0.0, 60.0, lonlat=True)] == 0


def test_filling_the_chip_gaps_closes_them_and_only_them():
    from decam_chatterbox.astro.decam import pixels_in_footprint

    nside = 4096
    ccds = pixels_in_footprint(nside, 150.0, -30.0)
    outline = pixels_in_footprint(nside, 150.0, -30.0, fill_gaps=True)
    assert np.isin(ccds, outline).all()
    # The gaps are ~13% of the outline; the 30 arcsec margin adds a little.
    assert 1.10 < outline.size / ccds.size < 1.20


def test_chip_gaps_are_about_an_eighth_of_the_ccd_area():
    from decam_chatterbox.astro.decam import _focal_plane_raster

    on_ccd, in_gap, _ = _focal_plane_raster()
    assert 0.10 < in_gap.sum() / on_ccd.sum() < 0.15


def test_gap_recovery_by_direction():
    from decam_chatterbox.astro.decam import gap_recovery

    assert gap_recovery(0.0, 0.0) == 0.0
    # Moving along RA slides along the long row gaps; along Dec crosses them.
    assert gap_recovery(0.29, 0.0) < 0.35
    assert gap_recovery(0.0, 0.29) > 0.7


def test_best_dither_beats_every_axis_direction_and_keeps_its_size():
    from decam_chatterbox.astro.decam import best_dither, gap_recovery

    size = float(np.hypot(0.06389, 0.287436))
    choice = best_dither(size, (0.06389, 0.287436))
    assert np.hypot(choice.x_deg, choice.y_deg) == pytest.approx(size)
    for x, y in ((size, 0), (-size, 0), (0, size), (0, -size)):
        assert choice.recovered >= gap_recovery(x, y)
    assert choice.recovered >= choice.reference_recovered > 0.8


def test_offset_position_round_trips():
    from decam_chatterbox.astro.decam import offset_position, offsets_from_boresight

    ra, dec = offset_position(30.0, -60.0, -0.138, -0.26)
    x, y = offsets_from_boresight(30.0, -60.0, ra, dec)
    assert (x[0], y[0]) == pytest.approx((-0.138, -0.26), abs=1e-9)


def test_integrated_coverage_counts_the_union_once():
    from decam_chatterbox.astro.decam import best_dither, integrated_coverage, offset_position

    nside = 64
    uniform = np.full(hp.nside2npix(nside), 1.0 / hp.nside2npix(nside))
    prob, area = integrated_coverage(uniform, [30.0], [-30.0])
    assert 2.6 < area < 3.1, "DECam's 60 working CCDs cover about 2.7 deg^2"
    assert prob == pytest.approx(area / (4 * np.pi * (180 / np.pi) ** 2), rel=1e-6)
    # The same pointing twice covers nothing more.
    assert integrated_coverage(uniform, [30.0, 30.0], [-30.0, -30.0]) == (prob, area)
    # A dither fills chip gaps and shifts the edge: a little more, not double.
    choice = best_dither(0.3, (0.06, 0.03))
    ra2, dec2 = offset_position([30.0], [-30.0], choice.x_deg, choice.y_deg)
    prob2, area2 = integrated_coverage(uniform, [30.0, ra2[0]], [-30.0, dec2[0]])
    assert area < area2 < 1.3 * area
    assert integrated_coverage(uniform, [], []) == (0.0, 0.0)
