"""Existing DECam template coverage of a localization.

A *template* here is any DECam exposure taken before the GW event, from an
exposure list such as DELVE DR3's (``templates.catalog_path``): a CSV with at
least ``expnum``, ``ra``, ``dec``, ``band`` and ``nite`` columns (``t_eff``
is used when `TemplatesConfig.min_teff` is set). Coverage is computed with
DECam's CCD layout (`decam_chatterbox.astro.decam`), so chip gaps and the
two dead CCDs count as uncovered.

"Before the event" is decided by night, since the list carries no exposure
time: an exposure counts only if its whole night (``nite``, the local date
the night began) ended before the night the event happened in at CTIO.
Exposures from the event's own night are left out even if some were taken
earlier that night -- a template from after the event would be no template
at all, and nothing distinguishes the two.
"""

import csv
import logging
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import healpy as hp
import numpy as np
from astropy.time import Time

from .almanac import CTIO_TZ
from .decam import FOOTPRINT_RADIUS_DEG, pixels_in_footprint

__all__ = [
    "ExposureList",
    "BandCoverage",
    "TemplateCoverage",
    "load_exposures",
    "event_nite",
    "template_coverage",
]

logger = logging.getLogger(__name__)

_REQUIRED = ("expnum", "ra", "dec", "band", "nite")


@dataclass
class ExposureList:
    """Columns of an exposure list, as arrays."""

    expnum: np.ndarray
    ra: np.ndarray
    dec: np.ndarray
    band: np.ndarray
    nite: np.ndarray
    t_eff: np.ndarray

    def __len__(self) -> int:
        return int(self.ra.size)


_cache: dict[tuple[str, float], ExposureList] = {}


def load_exposures(path: str | Path) -> ExposureList:
    """Read an exposure-list CSV, once per file version.

    The list (210k rows for DELVE DR3) takes a couple of seconds to parse,
    so it is cached by path and modification time: a long-running ``serve``
    reads it once, and picks up a replaced file on the next alert.
    """
    path = Path(path).expanduser()
    key = (str(path), path.stat().st_mtime)
    if key in _cache:
        return _cache[key]
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in _REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} lacks column(s) {missing}")
        has_teff = "t_eff" in reader.fieldnames
        cols: dict[str, list] = {c: [] for c in (*_REQUIRED, "t_eff")}
        for row in reader:
            for c in _REQUIRED:
                cols[c].append(row[c])
            cols["t_eff"].append(row["t_eff"] if has_teff and row["t_eff"] != "" else "nan")
    exposures = ExposureList(
        expnum=np.asarray(cols["expnum"], dtype=np.int64),
        ra=np.asarray(cols["ra"], dtype=float) % 360.0,
        dec=np.asarray(cols["dec"], dtype=float),
        band=np.asarray([b.strip() for b in cols["band"]]),
        nite=np.asarray(cols["nite"], dtype=np.int64),
        t_eff=np.asarray(cols["t_eff"], dtype=float),
    )
    _cache.clear()
    _cache[key] = exposures
    logger.info("Read %d exposures from %s", len(exposures), path)
    return exposures


def event_nite(when: Time) -> int:
    """The DECam ``nite`` (YYYYMMDD, local date the night began) of a time.

    A night is labelled by the Chilean date of its evening; shifting local
    time back by 12 hours maps every moment from noon to the next noon onto
    that date.
    """
    local = when.to_datetime(timezone=CTIO_TZ) - timedelta(hours=12)
    return int(local.strftime("%Y%m%d"))


@dataclass
class BandCoverage:
    """Template coverage of the localization in one band."""

    band: str
    #: Exposures used (before the event, near the region, passing cuts).
    n_exposures: int
    #: Their pointings, for drawing.
    ra: np.ndarray
    dec: np.ndarray
    #: Fraction of the probability in each credible region that falls on a
    #: template CCD, keyed by level (0.5, 0.9).
    prob_covered: dict[float, float] = field(default_factory=dict)
    #: Fraction of each credible region's *area* covered.
    area_covered: dict[float, float] = field(default_factory=dict)


@dataclass
class TemplateCoverage:
    """Template coverage in every band, for one localization."""

    catalog: str
    cutoff_nite: int
    bands: list[BandCoverage]
    levels: tuple[float, ...] = (0.5, 0.9)


def _region_masks(prob: np.ndarray, levels) -> dict[float, np.ndarray]:
    order = np.argsort(prob)[::-1]
    cumulative = np.cumsum(prob[order]) / prob.sum()
    masks = {}
    for level in levels:
        mask = np.zeros(prob.size, dtype=bool)
        mask[order[: int(np.searchsorted(cumulative, level)) + 1]] = True
        masks[level] = mask
    return masks


def _near_region(ra: np.ndarray, dec: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Which pointings could put a CCD on the region."""
    nside = hp.npix2nside(region.size)
    coarse = min(64, nside)
    coarse_region = hp.ud_grade(region.astype(float), coarse, order_in="RING", order_out="RING") > 0
    grown = np.zeros_like(coarse_region)
    radius = np.radians(FOOTPRINT_RADIUS_DEG) + hp.nside2resol(coarse)
    for pix in np.flatnonzero(coarse_region):
        grown[hp.query_disc(coarse, hp.pix2vec(coarse, pix), radius, inclusive=True)] = True
    return grown[hp.ang2pix(coarse, ra, dec, lonlat=True)]


def template_coverage(
    exposures: ExposureList,
    prob_map: np.ndarray,
    event_time: Time,
    bands=("g", "r", "i", "z"),
    levels=(0.5, 0.9),
    min_teff: float = 0.0,
    catalog: str = "",
) -> TemplateCoverage:
    """How much of each credible region pre-event DECam exposures cover.

    Parameters
    ----------
    exposures : `ExposureList`
        Candidate templates.
    prob_map : `numpy.ndarray`
        Localization probability, RING ordering. Coverage is computed at its
        resolution (512 for a decoded notice: 7 arcmin pixels, fine enough
        that most of each chip gap is resolved).
    event_time : `~astropy.time.Time`
        Exposures from this night or later are excluded.
    bands : sequence of `str`
        Bands to report, in order.
    levels : sequence of `float`
        Credible levels to report coverage of.
    min_teff : `float`
        Drop exposures with a lower effective-time ratio ``t_eff`` (0 keeps
        all, including ones without a value).
    catalog : `str`
        Name of the exposure list, for labels.

    Returns
    -------
    coverage : `TemplateCoverage`
    """
    prob = np.asarray(prob_map, dtype=float)
    nside = hp.npix2nside(prob.size)
    masks = _region_masks(prob, levels)
    widest = masks[max(levels)]

    cutoff = event_nite(event_time)
    keep = exposures.nite < cutoff
    if min_teff > 0:
        keep &= exposures.t_eff >= min_teff
    keep[keep] &= _near_region(exposures.ra[keep], exposures.dec[keep], widest)

    result = TemplateCoverage(catalog=catalog, cutoff_nite=cutoff, bands=[], levels=tuple(levels))
    for band in bands:
        sel = keep & (exposures.band == band)
        ra, dec = exposures.ra[sel], exposures.dec[sel]
        covered = np.zeros(prob.size, dtype=bool)
        for r, d in zip(ra, dec):
            covered[pixels_in_footprint(nside, float(r), float(d))] = True
        coverage = BandCoverage(band=band, n_exposures=int(sel.sum()), ra=ra, dec=dec)
        for level, mask in masks.items():
            total = prob[mask].sum()
            coverage.prob_covered[level] = float(prob[mask & covered].sum() / total) if total > 0 else 0.0
            coverage.area_covered[level] = float((mask & covered).sum() / max(mask.sum(), 1))
        result.bands.append(coverage)
    return result
