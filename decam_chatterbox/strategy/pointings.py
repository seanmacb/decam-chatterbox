"""Choose DECam pointings that cover a GW localization, with gwemopt.

gwemopt (https://github.com/skyportal/gwemopt) supplies everything
telescope-specific: DECam's fixed sky tessellation (``DECam.tess``, the grid
of field centres DECam is pointed at), the footprint of each field as a MOC
-- with chip gaps, by default, from gwemopt's own DECam CCD model -- and the
skymap rasterized at the resolution the selection works at.

What gwemopt is *not* used for here is scheduling. Its schedulers decide when
to take each field as well as which fields, and the "when" is OneRing's job
in this pipeline (`decam_chatterbox.strategy.onering`). So this module stops
at "which fields": a greedy maximum-coverage selection over gwemopt's DECam
tiles, each step taking the field that adds the most *not yet covered*
probability -- overlapping fields are never double-counted -- until the
covered probability reaches the requested credible level.

Fields north of `max_dec_deg` are excluded up front, since DECam cannot
reach them at a useful airmass; a localization with most of its probability
up there simply ends with less covered, and the plan says so.
"""

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import healpy as hp
import numpy as np

from ..astro.decam import FOOTPRINT_RADIUS_DEG

__all__ = ["PointingPlan", "select_pointings"]

logger = logging.getLogger(__name__)


@dataclass
class PointingPlan:
    """DECam fields chosen to cover a localization, in greedy order.

    The order is the order fields were *selected* (most new probability
    first), not an observing order.
    """

    superevent_id: str
    alert_type: str
    skymap_path: str
    credible_level: float
    nside: int
    chip_gaps: bool
    ra_deg: list[float] = field(default_factory=list)
    dec_deg: list[float] = field(default_factory=list)
    #: gwemopt tessellation field ids.
    field_ids: list[int] = field(default_factory=list)
    #: Probability each field adds over the fields before it.
    added_prob: list[float] = field(default_factory=list)
    #: Total probability covered by all fields.
    covered_prob: float = 0.0
    #: Probability north of the declination limit, which no field can cover.
    unreachable_prob: float = 0.0
    max_dec_deg: float = 30.0
    elapsed_s: float = 0.0

    @property
    def n_pointings(self) -> int:
        return len(self.ra_deg)

    @property
    def reached_target(self) -> bool:
        return self.covered_prob >= self.credible_level - 1e-9

    def write_hex_file(self, path: str | Path) -> Path:
        """Write the field centres as a two-column ``RA DEC`` text file.

        This is the format Main-Injector's ``hexalate.getHexCenters`` reads
        (comments with ``#``), so it can be handed to OneRing as its
        ``hexFile`` in place of the all-sky hex list. RA is written in
        (-180, 180], the convention of OneRing's own hex list and of the
        skymap pixels it compares them with (``hp2np``): a field at RA 194
        written as 194 would match no probability at all.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# DECam pointings for {self.superevent_id} ({self.alert_type}) chosen with gwemopt",
            f"# covering {self.covered_prob:.3f} of the probability; {self.n_pointings} fields",
            "# RA            DEC",
        ]
        for ra, dec in zip(self.ra_deg, self.dec_deg):
            wrapped = ra - 360.0 if ra > 180.0 else ra
            lines.append(f"{wrapped:.6f} {dec:.6f}")
        path.write_text("\n".join(lines) + "\n")
        return path

    def write_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))
        return path


def _gwemopt_params(skymap_path: Path, nside: int, chip_gaps: bool) -> dict:
    """A gwemopt params structure for DECam tiling of one skymap."""
    from ..deps import require

    require("gwemopt", install="gwemopt")
    from gwemopt.args import parse_args
    from gwemopt.params import params_struct

    argv = ["-t", "DECam", "-e", str(skymap_path), "--nside", str(nside), "--doTiles", "--tilesType", "moc"]
    if chip_gaps:
        argv.append("--doChipGaps")
    params = params_struct(parse_args(argv))
    params["skymap"] = Path(skymap_path)
    return params


def _read_probability(params: dict) -> tuple[dict, np.ndarray]:
    """gwemopt's rasterized probability: a RING map at ``params['nside']``."""
    from gwemopt.io import read_skymap

    params, map_struct = read_skymap(params)
    nside = int(params["nside"])
    prob_nest = np.asarray(map_struct["skymap_raster"]["PROB"], dtype=float)
    if prob_nest.size != hp.nside2npix(nside):
        raise ValueError(f"gwemopt rasterized {prob_nest.size} pixels, expected {hp.nside2npix(nside)}")
    prob = hp.reorder(prob_nest, n2r=True)
    prob = np.clip(prob, 0.0, None)
    return params, prob / prob.sum()


def _candidate_fields(tessellation: np.ndarray, region: np.ndarray, nside: int, max_dec_deg: float):
    """Tessellation rows whose footprint can touch the region."""
    keep = tessellation[:, 2] <= max_dec_deg
    tess = tessellation[keep]
    if tess.size == 0:
        return tess
    # A field can touch the region only if its centre is within one
    # footprint radius of a region pixel: grow the region by that much at a
    # coarse resolution and test the centres against it.
    coarse = 64
    while coarse > 1 and hp.nside2resol(coarse, arcmin=True) / 60.0 < 0.5:
        coarse //= 2
    coarse_region = hp.ud_grade(region.astype(float), coarse, order_in="RING", order_out="RING") > 0
    grown = np.zeros_like(coarse_region)
    for pix in np.flatnonzero(coarse_region):
        vec = hp.pix2vec(coarse, pix)
        radius = np.radians(FOOTPRINT_RADIUS_DEG) + hp.nside2resol(coarse)
        grown[hp.query_disc(coarse, vec, radius, inclusive=True)] = True
    centre_pix = hp.ang2pix(coarse, tess[:, 1], tess[:, 2], lonlat=True)
    return tess[grown[centre_pix]]


def _field_pixels(params: dict, tess: np.ndarray, nside: int) -> list[np.ndarray]:
    """RING pixels (at `nside`) whose centres each field's MOC covers."""
    import astropy.units as u
    import gwemopt.moc

    config = params["config"]["DECam"]
    original = config["tesselation"]
    config["tesselation"] = tess
    try:
        moc_structs = gwemopt.moc.create_moc(params)
    finally:
        config["tesselation"] = original
    mocs = moc_structs["DECam"]

    pixels = []
    for row in tess:
        moc = mocs[int(row[0])]["moc"]
        vec = hp.ang2vec(row[1], row[2], lonlat=True)
        cand = hp.query_disc(nside, vec, np.radians(FOOTPRINT_RADIUS_DEG * 1.05), inclusive=True)
        ra, dec = hp.pix2ang(nside, cand, lonlat=True)
        inside = moc.contains_lonlat(ra * u.deg, dec * u.deg)
        pixels.append(cand[np.asarray(inside, dtype=bool)])
    return pixels


def select_pointings(
    skymap_path: str | Path,
    superevent_id: str = "",
    alert_type: str = "",
    credible_level: float = 0.9,
    nside: int = 256,
    chip_gaps: bool = True,
    max_dec_deg: float = 30.0,
    max_pointings: int = 500,
) -> PointingPlan:
    """Greedily choose gwemopt DECam fields covering a localization.

    Parameters
    ----------
    skymap_path : `str` or `pathlib.Path`
        The notice's skymap FITS file (multi-order or flat).
    superevent_id, alert_type : `str`
        Labels for the plan.
    credible_level : `float`
        Stop once this much probability is covered. Fields are only drawn
        from the neighbourhood of this credible region.
    nside : `int`
        Resolution the selection works at. 256 (0.23 deg pixels) is a good
        match to DECam's 2.2 deg field.
    chip_gaps : `bool`
        Use gwemopt's CCD-level DECam footprint rather than its 1.1 deg
        radius circle.
    max_dec_deg : `float`
        Fields north of this are never chosen. CTIO's latitude is -30.2 deg,
        so +30 is where a field transits at airmass 2.
    max_pointings : `int`
        Hard limit on the number of fields.

    Returns
    -------
    plan : `PointingPlan`
    """
    started = time.monotonic()
    skymap_path = Path(skymap_path)
    params = _gwemopt_params(skymap_path, nside, chip_gaps)
    params, prob = _read_probability(params)

    order = np.argsort(prob)[::-1]
    cumulative = np.cumsum(prob[order])
    # A little beyond the target level, so fields at the region's edge that
    # pick up probability just outside it are still candidates.
    region = np.zeros(prob.size, dtype=bool)
    region[order[: int(np.searchsorted(cumulative, min(credible_level + 0.05, 0.999))) + 1]] = True

    _, pix_dec = hp.pix2ang(nside, np.arange(prob.size), lonlat=True)
    unreachable = float(prob[pix_dec > max_dec_deg + FOOTPRINT_RADIUS_DEG].sum())

    tess = _candidate_fields(np.asarray(params["config"]["DECam"]["tesselation"]), region, nside, max_dec_deg)
    plan = PointingPlan(
        superevent_id=superevent_id,
        alert_type=alert_type,
        skymap_path=str(skymap_path),
        credible_level=credible_level,
        nside=nside,
        chip_gaps=chip_gaps,
        unreachable_prob=unreachable,
        max_dec_deg=max_dec_deg,
    )
    if tess.size == 0:
        logger.warning("No DECam field can reach the localization of %s", superevent_id)
        plan.elapsed_s = time.monotonic() - started
        return plan

    logger.info("Building gwemopt footprints for %d candidate DECam fields", len(tess))
    field_pixels = _field_pixels(params, tess, nside)

    from scipy.sparse import csr_matrix

    rows = np.repeat(np.arange(len(field_pixels)), [p.size for p in field_pixels])
    cols = np.concatenate(field_pixels) if field_pixels else np.array([], dtype=int)
    cover = csr_matrix((np.ones(cols.size), (rows, cols)), shape=(len(field_pixels), prob.size))

    remaining = prob.copy()
    covered = 0.0
    chosen: list[int] = []
    while covered < credible_level and len(chosen) < max_pointings:
        gains = cover @ remaining
        best = int(np.argmax(gains))
        gain = float(gains[best])
        if gain <= 1e-6:
            break
        chosen.append(best)
        covered += gain
        remaining[field_pixels[best]] = 0.0
        plan.ra_deg.append(float(tess[best, 1]))
        plan.dec_deg.append(float(tess[best, 2]))
        plan.field_ids.append(int(tess[best, 0]))
        plan.added_prob.append(gain)

    plan.covered_prob = float(covered)
    plan.elapsed_s = time.monotonic() - started
    logger.info(
        "Chose %d DECam fields covering %.1f%% of %s in %.1f s",
        plan.n_pointings,
        100 * plan.covered_prob,
        superevent_id or skymap_path.name,
        plan.elapsed_s,
    )
    return plan
