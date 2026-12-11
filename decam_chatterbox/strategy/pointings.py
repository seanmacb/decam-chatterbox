"""Choose DECam pointings that cover a GW credible region, with gwemopt.

gwemopt (https://github.com/skyportal/gwemopt) supplies DECam's fixed sky
tessellation (``DECam.tess``, the grid of field centres DECam is pointed at)
and the skymap rasterized at the resolution the selection works at. Each
field's footprint is DECam's CCD layout from
`decam_chatterbox.astro.decam` (the same CCD model gwemopt uses).

What gwemopt is *not* used for here is scheduling. Its schedulers decide when
to take each field as well as which fields, and the "when" is OneRing's job
in this pipeline (`decam_chatterbox.strategy.onering`). So this module stops
at "which fields": a greedy maximum-coverage selection over DECam's tiles,
each step taking the field that adds the most *not yet covered* probability
-- overlapping fields are never double-counted.

The aim is to image the credible region drawn on every map (90% by
default), not merely to collect that much probability. So:

- Only probability *inside* the region counts. A field on the region's
  edge earns nothing for the sky just outside it, which would otherwise let
  the selection reach its target while leaving the faint parts inside the
  contour unimaged.
- Selection stops when `region_fill` (99% by default) of the region's
  reachable probability is covered, rather than at a total.
- Fields are chosen with the chip gaps filled in: a field whose gaps happen
  to fall on pixels is not penalized, so the selection does not add fields
  to chase thin gaps that the dithered second pass fills anyway. The
  coverage reported afterwards uses the real CCD layout.

Fields north of `max_dec_deg` are excluded up front, since DECam cannot
reach them at a useful airmass; a region with much of its probability up
there ends with less covered, and the plan says so.
"""

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import healpy as hp
import numpy as np

from ..astro.decam import FOOTPRINT_RADIUS_DEG, pixels_in_footprint

__all__ = ["PointingPlan", "select_pointings"]

#: Stop adding fields once one adds less than this share of the region's
#: probability: slivers on the contour's edge are not worth a pointing.
_MIN_GAIN_FRACTION = 1e-4

logger = logging.getLogger(__name__)


@dataclass
class PointingPlan:
    """DECam fields chosen to cover a credible region, in greedy order.

    The order is the order fields were *selected* (most new probability
    first), not an observing order. Coverage fractions are of the fields'
    outlines (chip gaps filled, as a dithered second pass leaves them);
    `region_prob_single_pass` is what one undithered pass images.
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
    #: Probability inside the region each field adds over the fields before
    #: it, as selected (chip gaps filled).
    added_prob: list[float] = field(default_factory=list)
    #: The share of the region's reachable probability selection aimed for.
    region_fill: float = 0.99
    #: Area of the credible region, deg^2.
    region_area_deg2: float = 0.0
    #: Share of the region's probability within the chosen fields' outlines.
    region_prob_covered: float = 0.0
    #: Share of the region's area within the chosen fields' outlines.
    region_area_covered: float = 0.0
    #: Share of the region's probability on a CCD in one undithered pass
    #: (chip gaps uncovered); equal to `region_prob_covered` without
    #: `chip_gaps`.
    region_prob_single_pass: float = 0.0
    #: Share of the region's probability north of the declination limit,
    #: which no field can cover.
    region_unreachable: float = 0.0
    #: Share of the region's reachable probability covered as selected (chip
    #: gaps filled): what `region_fill` is compared against.
    selected_fill: float = 0.0
    #: Total probability within the chosen fields' outlines, inside the
    #: region or not.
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
        """Whether `region_fill` of the reachable region was covered."""
        return self.selected_fill >= self.region_fill - 1e-9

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
            f"# covering {self.region_prob_covered:.3f} of the {self.credible_level:.0%} region's "
            f"probability; {self.n_pointings} fields",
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


def _gwemopt_params(skymap_path: Path, nside: int) -> dict:
    """A gwemopt params structure for DECam tiling of one skymap."""
    from ..deps import require

    require("gwemopt", install="gwemopt")
    from gwemopt.args import parse_args
    from gwemopt.params import params_struct

    argv = ["-t", "DECam", "-e", str(skymap_path), "--nside", str(nside), "--doTiles", "--tilesType", "moc"]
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


def _field_pixels(tess: np.ndarray, nside: int, fill_gaps: bool) -> list[np.ndarray]:
    """RING pixels (at `nside`) whose centres each field's CCDs cover."""
    return [pixels_in_footprint(nside, float(row[1]), float(row[2]), fill_gaps=fill_gaps) for row in tess]


def _coverage_matrix(field_pixels: list[np.ndarray], npix: int):
    """Sparse fields x pixels matrix of ones where a field covers a pixel."""
    from scipy.sparse import csr_matrix

    rows = np.repeat(np.arange(len(field_pixels)), [p.size for p in field_pixels])
    cols = np.concatenate(field_pixels) if field_pixels else np.array([], dtype=int)
    return csr_matrix((np.ones(cols.size), (rows, cols)), shape=(len(field_pixels), npix))


def select_pointings(
    skymap_path: str | Path,
    superevent_id: str = "",
    alert_type: str = "",
    credible_level: float = 0.9,
    nside: int = 256,
    chip_gaps: bool = True,
    max_dec_deg: float = 30.0,
    max_pointings: int = 500,
    region_fill: float = 0.99,
) -> PointingPlan:
    """Greedily choose DECam fields covering a credible region.

    Parameters
    ----------
    skymap_path : `str` or `pathlib.Path`
        The notice's skymap FITS file (multi-order or flat).
    superevent_id, alert_type : `str`
        Labels for the plan.
    credible_level : `float`
        The credible region to cover. Probability outside it does not count.
    nside : `int`
        Resolution the selection works at. 256 (0.23 deg pixels) is a good
        match to DECam's 2.2 deg field.
    chip_gaps : `bool`
        Also report what one undithered pass images, with the chip gaps
        uncovered. Selection always fills them in (see the module
        docstring).
    max_dec_deg : `float`
        Fields north of this are never chosen. CTIO's latitude is -30.2 deg,
        so +30 is where a field transits at airmass 2.
    max_pointings : `int`
        Hard limit on the number of fields.
    region_fill : `float`
        Stop once this share of the region's reachable probability (the part
        south of `max_dec_deg`) is covered.

    Returns
    -------
    plan : `PointingPlan`
    """
    started = time.monotonic()
    skymap_path = Path(skymap_path)
    params = _gwemopt_params(skymap_path, nside)
    params, prob = _read_probability(params)

    order = np.argsort(prob)[::-1]
    cumulative = np.cumsum(prob[order])
    region = np.zeros(prob.size, dtype=bool)
    region[order[: int(np.searchsorted(cumulative, credible_level)) + 1]] = True
    weight = np.where(region, prob, 0.0)
    region_prob = float(weight.sum())

    _, pix_dec = hp.pix2ang(nside, np.arange(prob.size), lonlat=True)
    north = pix_dec > max_dec_deg + FOOTPRINT_RADIUS_DEG
    unreachable = float(prob[north].sum())
    region_unreachable = float(weight[north].sum()) / region_prob if region_prob > 0 else 0.0

    tess = _candidate_fields(np.asarray(params["config"]["DECam"]["tesselation"]), region, nside, max_dec_deg)
    plan = PointingPlan(
        superevent_id=superevent_id,
        alert_type=alert_type,
        skymap_path=str(skymap_path),
        credible_level=credible_level,
        nside=nside,
        chip_gaps=chip_gaps,
        region_fill=region_fill,
        region_area_deg2=float(region.sum() * hp.nside2pixarea(nside, degrees=True)),
        region_unreachable=region_unreachable,
        unreachable_prob=unreachable,
        max_dec_deg=max_dec_deg,
    )
    if tess.size == 0 or region_prob <= 0:
        logger.warning("No DECam field can reach the localization of %s", superevent_id)
        plan.elapsed_s = time.monotonic() - started
        return plan

    logger.info("Building DECam footprints for %d candidate fields", len(tess))
    filled = _field_pixels(tess, nside, fill_gaps=True)
    cover = _coverage_matrix(filled, prob.size)

    reachable = region_prob * (1.0 - region_unreachable)
    target = region_fill * reachable
    min_gain = _MIN_GAIN_FRACTION * region_prob
    remaining = weight.copy()
    selected = 0.0
    chosen: list[int] = []
    while selected < target and len(chosen) < max_pointings:
        gains = cover @ remaining
        best = int(np.argmax(gains))
        gain = float(gains[best])
        if gain < min_gain:
            break
        chosen.append(best)
        selected += gain
        remaining[filled[best]] = 0.0
        plan.ra_deg.append(float(tess[best, 1]))
        plan.dec_deg.append(float(tess[best, 2]))
        plan.field_ids.append(int(tess[best, 0]))
        plan.added_prob.append(gain)
    plan.selected_fill = selected / reachable if reachable > 0 else 0.0

    outline = np.zeros(prob.size, dtype=bool)
    for i in chosen:
        outline[filled[i]] = True
    plan.covered_prob = float(prob[outline].sum())
    plan.region_prob_covered = float(weight[outline].sum()) / region_prob
    plan.region_area_covered = float((region & outline).sum()) / float(region.sum())
    plan.region_prob_single_pass = plan.region_prob_covered
    if chip_gaps:
        ccds = np.zeros(prob.size, dtype=bool)
        for i in chosen:
            ccds[pixels_in_footprint(nside, float(tess[i, 1]), float(tess[i, 2]))] = True
        plan.region_prob_single_pass = float(weight[ccds].sum()) / region_prob

    plan.elapsed_s = time.monotonic() - started
    logger.info(
        "Chose %d DECam fields covering %.1f%% of the probability and %.1f%% of the area of the "
        "%.0f%% region of %s in %.1f s",
        plan.n_pointings,
        100 * plan.region_prob_covered,
        100 * plan.region_area_covered,
        100 * credible_level,
        superevent_id or skymap_path.name,
        plan.elapsed_s,
    )
    return plan
