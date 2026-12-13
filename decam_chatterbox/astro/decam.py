"""The DECam focal plane: CCD outlines on the sky and the pixels they cover.

The layout is the 60 science CCDs of DECam (CCD 2 and CCD 61 have been dead
for most of the survey, and are left out, as the DES/DESGW footprint plots
do). Each CCD is given by its four corners as offsets, in degrees, from the
boresight in a tangent-plane frame with North up and East to the left:
``(x, y)`` where ``x`` is the offset along the great circle through the
boresight in the direction of increasing RA and ``y`` toward the North
celestial pole.

The table was generated once from the chip-gap model in gwemopt
(``gwemopt.chipgaps.decam.get_decam_ccds(0, 0)``; Mohite 2019), which is the
same geometry gwemopt itself uses for DECam tiling, so footprints drawn here
agree with the pointings it chooses. It is embedded rather than imported so
that drawing a footprint does not need gwemopt installed.

All functions here work on any number of pointings at once and never call
astropy's coordinate machinery: placing a footprint is a fixed rotation of
the unit sphere, and doing it in ``numpy`` keeps a few thousand footprints
(the template-coverage plot draws that many) fast.
"""

from dataclasses import dataclass
from functools import lru_cache

import healpy as hp
import numpy as np

__all__ = [
    "CCD_CORNERS_DEG",
    "CCD_NUMBERS",
    "FOOTPRINT_RADIUS_DEG",
    "GAP_FILL_DEG",
    "ccd_polygons",
    "offsets_from_boresight",
    "offset_position",
    "DitherChoice",
    "gap_recovery",
    "best_dither",
    "pixels_in_footprint",
    "footprint_coverage_map",
]

#: Corners of each science CCD, degrees, in the boresight frame described in
#: the module docstring. Keyed by DECam CCD number (1-62, without 2 and 61).
_CCD_CORNERS = {
    1: ((-0.45746, 0.97960), (-0.15918, 0.97903), (-0.15952, 0.82999), (-0.45778, 0.83056)),
    3: ((0.16369, 0.97845), (0.46196, 0.97788), (0.46163, 0.82884), (0.16336, 0.82941)),
    4: ((-0.61320, 0.81575), (-0.31494, 0.81517), (-0.31527, 0.66613), (-0.61352, 0.66671)),
    5: ((-0.30262, 0.81563), (-0.00435, 0.81506), (-0.00469, 0.66602), (-0.30294, 0.66659)),
    6: ((0.00817, 0.81499), (0.30643, 0.81441), (0.30610, 0.66537), (0.00785, 0.66595)),
    7: ((0.31863, 0.81396), (0.61689, 0.81338), (0.61656, 0.66434), (0.31830, 0.66492)),
    8: ((-0.76883, 0.65157), (-0.47058, 0.65099), (-0.47091, 0.50195), (-0.76916, 0.50253)),
    9: ((-0.45851, 0.65159), (-0.16026, 0.65101), (-0.16059, 0.50197), (-0.45884, 0.50255)),
    10: ((-0.14761, 0.65110), (0.15064, 0.65052), (0.15031, 0.50148), (-0.14794, 0.50206)),
    11: ((0.16322, 0.65035), (0.46148, 0.64978), (0.46115, 0.50074), (0.16290, 0.50131)),
    12: ((0.47371, 0.64914), (0.77196, 0.64856), (0.77163, 0.49952), (0.47338, 0.50010)),
    13: ((-0.92446, 0.48722), (-0.62622, 0.48664), (-0.62655, 0.33760), (-0.92479, 0.33818)),
    14: ((-0.61453, 0.48730), (-0.31629, 0.48672), (-0.31662, 0.33768), (-0.61485, 0.33826)),
    15: ((-0.30360, 0.48709), (-0.00536, 0.48651), (-0.00569, 0.33747), (-0.30392, 0.33805)),
    16: ((0.00761, 0.48626), (0.30585, 0.48568), (0.30552, 0.33664), (0.00728, 0.33722)),
    17: ((0.31847, 0.48552), (0.61672, 0.48494), (0.61639, 0.33590), (0.31815, 0.33648)),
    18: ((0.62873, 0.48433), (0.92697, 0.48375), (0.92664, 0.33471), (0.62840, 0.33529)),
    19: ((-0.92489, 0.32310), (-0.62665, 0.32252), (-0.62698, 0.17348), (-0.92522, 0.17406)),
    20: ((-0.61502, 0.32263), (-0.31678, 0.32205), (-0.31711, 0.17301), (-0.61535, 0.17359)),
    21: ((-0.30405, 0.32239), (-0.00582, 0.32181), (-0.00615, 0.17277), (-0.30438, 0.17335)),
    22: ((0.00731, 0.32183), (0.30554, 0.32125), (0.30522, 0.17221), (0.00698, 0.17279)),
    23: ((0.31848, 0.32096), (0.61672, 0.32038), (0.61639, 0.17134), (0.31815, 0.17192)),
    24: ((0.62848, 0.32000), (0.92672, 0.31942), (0.92639, 0.17038), (0.62815, 0.17096)),
    25: ((-1.08033, 0.15863), (-0.78209, 0.15805), (-0.78242, 0.00901), (-1.08065, 0.00959)),
    26: ((-0.77063, 0.15834), (-0.47239, 0.15777), (-0.47272, 0.00873), (-0.77096, 0.00930)),
    27: ((-0.45997, 0.15765), (-0.16174, 0.15707), (-0.16207, 0.00803), (-0.46030, 0.00861)),
    28: ((-0.14845, 0.15723), (0.14979, 0.15665), (0.14946, 0.00761), (-0.14877, 0.00819)),
    29: ((0.16263, 0.15644), (0.46086, 0.15586), (0.46053, 0.00682), (0.16230, 0.00740)),
    30: ((0.47348, 0.15579), (0.77171, 0.15521), (0.77138, 0.00617), (0.47315, 0.00675)),
    31: ((0.78304, 0.15524), (1.08128, 0.15466), (1.08095, 0.00562), (0.78272, 0.00620)),
    32: ((-1.08082, -0.00574), (-0.78258, -0.00632), (-0.78291, -0.15536), (-1.08115, -0.15478)),
    33: ((-0.77106, -0.00641), (-0.47283, -0.00699), (-0.47316, -0.15603), (-0.77139, -0.15545)),
    34: ((-0.46044, -0.00712), (-0.16220, -0.00770), (-0.16253, -0.15674), (-0.46077, -0.15616)),
    35: ((-0.14910, -0.00774), (0.14914, -0.00832), (0.14881, -0.15736), (-0.14943, -0.15678)),
    36: ((0.16203, -0.00837), (0.46026, -0.00895), (0.45993, -0.15799), (0.16170, -0.15741)),
    37: ((0.47274, -0.00875), (0.77097, -0.00933), (0.77064, -0.15837), (0.47241, -0.15779)),
    38: ((0.78255, -0.00936), (1.08078, -0.00994), (1.08046, -0.15898), (0.78222, -0.15840)),
    39: ((-0.92627, -0.17058), (-0.62803, -0.17116), (-0.62836, -0.32020), (-0.92660, -0.31962)),
    40: ((-0.61623, -0.17149), (-0.31799, -0.17206), (-0.31832, -0.32110), (-0.61656, -0.32053)),
    41: ((-0.30510, -0.17214), (-0.00687, -0.17271), (-0.00720, -0.32175), (-0.30543, -0.32118)),
    42: ((0.00628, -0.17287), (0.30452, -0.17345), (0.30419, -0.32249), (0.00595, -0.32191)),
    43: ((0.31725, -0.17327), (0.61549, -0.17385), (0.61516, -0.32289), (0.31693, -0.32231)),
    44: ((0.62725, -0.17361), (0.92548, -0.17419), (0.92515, -0.32323), (0.62692, -0.32265)),
    45: ((-0.92645, -0.33482), (-0.62822, -0.33539), (-0.62854, -0.48443), (-0.92678, -0.48386)),
    46: ((-0.61664, -0.33594), (-0.31840, -0.33652), (-0.31872, -0.48556), (-0.61697, -0.48498)),
    47: ((-0.30549, -0.33689), (-0.00725, -0.33746), (-0.00757, -0.48650), (-0.30582, -0.48593)),
    48: ((0.00554, -0.33751), (0.30378, -0.33809), (0.30346, -0.48713), (0.00521, -0.48655)),
    49: ((0.31669, -0.33777), (0.61493, -0.33835), (0.61460, -0.48739), (0.31636, -0.48681)),
    50: ((0.62672, -0.33783), (0.92496, -0.33841), (0.92463, -0.48745), (0.62639, -0.48687)),
    51: ((-0.77151, -0.49977), (-0.47326, -0.50035), (-0.47359, -0.64939), (-0.77184, -0.64881)),
    52: ((-0.46117, -0.50076), (-0.16293, -0.50134), (-0.16325, -0.65038), (-0.46150, -0.64980)),
    53: ((-0.15010, -0.50149), (0.14815, -0.50207), (0.14782, -0.65111), (-0.15043, -0.65053)),
    54: ((0.16072, -0.50212), (0.45897, -0.50270), (0.45864, -0.65174), (0.16039, -0.65116)),
    55: ((0.47110, -0.50212), (0.76934, -0.50270), (0.76902, -0.65174), (0.47077, -0.65116)),
    56: ((-0.61650, -0.66441), (-0.31824, -0.66499), (-0.31857, -0.81403), (-0.61683, -0.81345)),
    57: ((-0.30614, -0.66535), (-0.00788, -0.66592), (-0.00821, -0.81496), (-0.30647, -0.81439)),
    58: ((0.00481, -0.66599), (0.30306, -0.66657), (0.30274, -0.81561), (0.00448, -0.81503)),
    59: ((0.31526, -0.66614), (0.61352, -0.66672), (0.61320, -0.81576), (0.31493, -0.81518)),
    60: ((-0.46147, -0.82893), (-0.16321, -0.82950), (-0.16353, -0.97854), (-0.46181, -0.97797)),
    62: ((0.15966, -0.83014), (0.45792, -0.83072), (0.45760, -0.97976), (0.15932, -0.97918)),
}

#: CCD numbers, in the order of `CCD_CORNERS_DEG`'s first axis.
CCD_NUMBERS = np.array(sorted(_CCD_CORNERS), dtype=int)

#: Shape (60, 4, 2): CCD, corner, (x, y) in degrees.
CCD_CORNERS_DEG = np.array([_CCD_CORNERS[n] for n in CCD_NUMBERS], dtype=float)

#: Smallest radius around the boresight that contains every CCD corner.
FOOTPRINT_RADIUS_DEG = float(np.hypot(CCD_CORNERS_DEG[..., 0], CCD_CORNERS_DEG[..., 1]).max())

# Per-CCD bounds in the boresight frame. The CCDs are rotated by under 0.2
# arcmin relative to the frame's axes, far below a HEALPix pixel at any
# resolution used here, so an axis-aligned box per CCD is exact enough for
# deciding which pixels a CCD covers.
_X_MIN = CCD_CORNERS_DEG[..., 0].min(axis=1)
_X_MAX = CCD_CORNERS_DEG[..., 0].max(axis=1)
_Y_MIN = CCD_CORNERS_DEG[..., 1].min(axis=1)
_Y_MAX = CCD_CORNERS_DEG[..., 1].max(axis=1)

#: Half-width added to each CCD to close the chip gaps (40-47 arcsec between
#: columns, 52-55 between rows): 30 arcsec a side closes every gap. The
#: filled outline is ~15% larger than the CCDs alone (~13% is the gaps, the
#: rest the 30 arcsec added around the edge). The two dead CCDs, on the
#: outer edge, stay as notches -- no dither fills them.
GAP_FILL_DEG = 30.0 / 3600.0


def _rotation_matrices(ra_deg, dec_deg) -> np.ndarray:
    """Rotations taking the boresight frame's origin to each (RA, Dec).

    The boresight frame's origin is the point (1, 0, 0) with North along +z.
    Rotating about the y axis by -dec and then about the z axis by +ra takes
    it to the pointing while keeping North up, which is how DECam is
    normally mounted.

    Returns
    -------
    matrices : `numpy.ndarray`
        Shape (n, 3, 3).
    """
    ra = np.radians(np.atleast_1d(np.asarray(ra_deg, dtype=float)))
    dec = np.radians(np.atleast_1d(np.asarray(dec_deg, dtype=float)))
    cr, sr = np.cos(ra), np.sin(ra)
    cd, sd = np.cos(dec), np.sin(dec)
    zero, one = np.zeros_like(ra), np.ones_like(ra)
    # R_z(ra) @ R_y(-dec)
    rz = np.stack(
        [np.stack([cr, -sr, zero], -1), np.stack([sr, cr, zero], -1), np.stack([zero, zero, one], -1)], -2
    )
    ry = np.stack(
        [np.stack([cd, zero, -sd], -1), np.stack([zero, one, zero], -1), np.stack([sd, zero, cd], -1)], -2
    )
    return rz @ ry


def _offsets_to_vectors(x_deg: np.ndarray, y_deg: np.ndarray) -> np.ndarray:
    """Unit vectors for boresight-frame offsets, treated as lon/lat."""
    x = np.radians(x_deg)
    y = np.radians(y_deg)
    return np.stack([np.cos(y) * np.cos(x), np.cos(y) * np.sin(x), np.sin(y)], axis=-1)


def ccd_polygons(ra_deg, dec_deg) -> np.ndarray:
    """RA/Dec of every CCD corner for one or more pointings.

    Parameters
    ----------
    ra_deg, dec_deg : `float` or array-like
        Boresight position(s), degrees.

    Returns
    -------
    corners : `numpy.ndarray`
        Shape (n_pointings, 60, 4, 2): pointing, CCD, corner, (RA, Dec) in
        degrees, RA in [0, 360).
    """
    rot = _rotation_matrices(ra_deg, dec_deg)  # (n, 3, 3)
    vec = _offsets_to_vectors(CCD_CORNERS_DEG[..., 0], CCD_CORNERS_DEG[..., 1])  # (60, 4, 3)
    sky = np.einsum("nij,ckj->ncki", rot, vec)
    ra = np.degrees(np.arctan2(sky[..., 1], sky[..., 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(sky[..., 2], -1.0, 1.0)))
    return np.stack([ra, dec], axis=-1)


def offsets_from_boresight(ra_deg, dec_deg, point_ra_deg, point_dec_deg) -> tuple[np.ndarray, np.ndarray]:
    """Boresight-frame offsets (x, y), degrees, of sky positions.

    The inverse of the placement `ccd_polygons` uses, for a single pointing.

    Parameters
    ----------
    ra_deg, dec_deg : `float`
        Boresight position.
    point_ra_deg, point_dec_deg : array-like
        Positions to transform.

    Returns
    -------
    x, y : `numpy.ndarray`
        Degrees.
    """
    rot = _rotation_matrices(ra_deg, dec_deg)[0]
    vec = hp.ang2vec(np.asarray(point_ra_deg), np.asarray(point_dec_deg), lonlat=True)
    local = np.atleast_2d(vec) @ rot  # rot.T @ v for each row
    x = np.degrees(np.arctan2(local[:, 1], local[:, 0]))
    y = np.degrees(np.arcsin(np.clip(local[:, 2], -1.0, 1.0)))
    return x, y


def pixels_in_footprint(
    nside: int, ra_deg: float, dec_deg: float, nest: bool = False, fill_gaps: bool = False
) -> np.ndarray:
    """HEALPix pixels whose centres fall on a DECam CCD for one pointing.

    Chip gaps and the two missing CCDs are respected, unless `fill_gaps`.

    Parameters
    ----------
    nside : `int`
        Map resolution. At 256 (0.23 deg pixels) the chip gaps are below the
        pixel scale and the result is effectively the filled outline; at
        1024 and above they are resolved.
    ra_deg, dec_deg : `float`
        Boresight position.
    nest : `bool`
        Return NESTED rather than RING indices.
    fill_gaps : `bool`
        Treat the chip gaps as covered: the outline a dithered pair of
        exposures fills, for choosing fields without chasing the gaps.

    Returns
    -------
    pixels : `numpy.ndarray`
    """
    m = GAP_FILL_DEG if fill_gaps else 0.0
    vec = hp.ang2vec(ra_deg, dec_deg, lonlat=True)
    radius = np.radians(FOOTPRINT_RADIUS_DEG + 2 * m)
    candidates = hp.query_disc(nside, vec, radius, inclusive=True, nest=nest)
    if candidates.size == 0:
        return candidates
    pra, pdec = hp.pix2ang(nside, candidates, nest=nest, lonlat=True)
    x, y = offsets_from_boresight(ra_deg, dec_deg, pra, pdec)
    inside = (
        (x[:, None] >= _X_MIN - m)
        & (x[:, None] <= _X_MAX + m)
        & (y[:, None] >= _Y_MIN - m)
        & (y[:, None] <= _Y_MAX + m)
    ).any(axis=1)
    return candidates[inside]


def footprint_coverage_map(nside: int, ra_deg, dec_deg) -> np.ndarray:
    """Number of pointings covering each pixel, RING ordering.

    Parameters
    ----------
    nside : `int`
        Map resolution.
    ra_deg, dec_deg : array-like
        Boresight positions.

    Returns
    -------
    counts : `numpy.ndarray`
        Integer count per pixel, full sky.
    """
    counts = np.zeros(hp.nside2npix(nside), dtype=np.int32)
    for ra, dec in zip(np.atleast_1d(ra_deg), np.atleast_1d(dec_deg)):
        np.add.at(counts, pixels_in_footprint(nside, float(ra), float(dec)), 1)
    return counts


#: Resolution the covered probability is integrated at: 0.057 deg pixels,
#: fine enough to resolve the chip gaps a single pass leaves.
COVERAGE_NSIDE = 1024


def integrated_coverage(
    prob_map: np.ndarray, ra_deg, dec_deg, nside: int = COVERAGE_NSIDE
) -> tuple[float, float]:
    """Probability and area under the union of a set of DECam footprints.

    Each sky pixel is counted once however many exposures cover it, and chip
    gaps are left out, so a dithered second pass adds only what it newly
    images.

    Parameters
    ----------
    prob_map : `numpy.ndarray`
        Normalized probability per pixel, RING ordering, at any resolution
        no finer than `nside`.
    ra_deg, dec_deg : array-like
        Boresight of every exposure; repeats are harmless.
    nside : `int`
        Resolution the footprints are drawn at.

    Returns
    -------
    probability : `float`
        Integrated probability covered.
    area_deg2 : `float`
        Sky area covered.
    """
    prob_map = np.asarray(prob_map, dtype=float)
    nside_map = hp.npix2nside(prob_map.size)
    if nside < nside_map:
        nside = nside_map
    positions = {
        (round(float(r), 6), round(float(d), 6))
        for r, d in zip(np.atleast_1d(ra_deg), np.atleast_1d(dec_deg))
    }
    if not positions:
        return 0.0, 0.0
    covered = np.unique(
        np.concatenate([pixels_in_footprint(nside, ra, dec, nest=True) for ra, dec in positions])
    )
    # In NESTED order a pixel's parent at the map's resolution is a bit shift.
    shift = 2 * (int(np.log2(nside)) - int(np.log2(nside_map)))
    parents = hp.nest2ring(nside_map, covered >> shift)
    probability = float(prob_map[parents].sum()) / 4 ** (shift // 2)
    area = covered.size * hp.nside2pixarea(nside, degrees=True)
    return probability, float(area)


def offset_position(ra_deg, dec_deg, x_deg, y_deg) -> tuple[np.ndarray, np.ndarray]:
    """Sky position of a boresight-frame offset (x, y) from a pointing.

    ``x`` runs toward increasing RA along the great circle through the
    boresight and ``y`` toward the North pole, as everywhere in this module,
    so a dither given as (x, y) moves the footprint by the same amount on
    the sky at any declination.

    Returns
    -------
    ra, dec : `numpy.ndarray`
        Degrees, RA in [0, 360).
    """
    rot = _rotation_matrices(ra_deg, dec_deg)
    vec = _offsets_to_vectors(np.asarray(x_deg, dtype=float), np.asarray(y_deg, dtype=float))
    sky = np.einsum("nij,j->ni", rot, vec)
    ra = np.degrees(np.arctan2(sky[:, 1], sky[:, 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(sky[:, 2], -1.0, 1.0)))
    return ra, dec


#: Resolution of the focal-plane raster that dithers are scored on, degrees
#: (3 arcsec: the narrowest chip gap is ~14 cells wide).
GAP_RASTER_DEG = 3.0 / 3600.0

#: How far either side of an off-chip point to look for CCDs when deciding
#: whether it is in a chip gap (wider than the widest gap, 55 arcsec).
_GAP_REACH_DEG = 60.0 / 3600.0


@lru_cache(maxsize=1)
def _focal_plane_raster():
    """The CCDs and the chip gaps between them, rasterized.

    Returns
    -------
    on_ccd, in_gap : `numpy.ndarray`
        Boolean images on a square grid of `GAP_RASTER_DEG` cells centred on
        the boresight, wide enough for every CCD plus any dither. A gap cell
        is off every CCD but has a CCD within `_GAP_REACH_DEG` on both sides
        -- left and right, above and below, or along either diagonal -- so
        the outer edge of the footprint and the dead CCDs' notches are not
        gaps.
    half : `float`
        Half-width of the grid, degrees.
    """
    half = FOOTPRINT_RADIUS_DEG + 0.05
    n = int(np.ceil(2 * half / GAP_RASTER_DEG))
    centres = -half + (np.arange(n) + 0.5) * GAP_RASTER_DEG
    on_ccd = np.zeros((n, n), dtype=bool)  # [y, x]
    for x0, x1, y0, y1 in zip(_X_MIN, _X_MAX, _Y_MIN, _Y_MAX):
        xs = (centres >= x0) & (centres <= x1)
        ys = (centres >= y0) & (centres <= y1)
        on_ccd[np.ix_(ys, xs)] = True

    k = int(round(_GAP_REACH_DEG / GAP_RASTER_DEG))

    def shifted(img, dy, dx):
        """img moved by (dy, dx) cells; uncovered cells are False."""
        out = np.zeros_like(img)
        ys = slice(max(dy, 0), n + min(dy, 0))
        yd = slice(max(-dy, 0), n + min(-dy, 0))
        xs = slice(max(dx, 0), n + min(dx, 0))
        xd = slice(max(-dx, 0), n + min(-dx, 0))
        out[ys, xs] = img[yd, xd]
        return out

    def reach(dy, dx):
        """A CCD within k cells in direction (dy, dx), for every cell."""
        any_ = np.zeros_like(on_ccd)
        for step in range(1, k + 1):
            any_ |= shifted(on_ccd, -dy * step, -dx * step)
        return any_

    between = (reach(0, 1) & reach(0, -1)) | (reach(1, 0) & reach(-1, 0))
    between |= (reach(1, 1) & reach(-1, -1)) | (reach(1, -1) & reach(-1, 1))
    in_gap = ~on_ccd & between
    return on_ccd, in_gap, half


@lru_cache(maxsize=1)
def _gap_cells():
    """The CCD raster and the row and column indices of its gap cells."""
    on_ccd, in_gap, _ = _focal_plane_raster()
    gap_y, gap_x = np.nonzero(in_gap)
    return on_ccd, gap_y, gap_x


def gap_recovery(x_deg: float, y_deg: float) -> float:
    """Fraction of one pointing's chip-gap area a dithered pass puts on a CCD.

    Parameters
    ----------
    x_deg, y_deg : `float`
        The second pass's offset from the first, in the boresight frame.

    Returns
    -------
    fraction : `float`
        Of the first pass's chip-gap area, the share the second pass images.
    """
    on_ccd, gap_y, gap_x = _gap_cells()
    n = on_ccd.shape[0]
    # A point at (x, y) from the first boresight sits at (x - dx, y - dy)
    # from the second: look the gap cells up on the CCDs at that offset.
    iy = gap_y - int(round(y_deg / GAP_RASTER_DEG))
    ix = gap_x - int(round(x_deg / GAP_RASTER_DEG))
    inside = (iy >= 0) & (iy < n) & (ix >= 0) & (ix < n)
    return float(on_ccd[iy[inside], ix[inside]].sum() / gap_y.size)


@dataclass(frozen=True)
class DitherChoice:
    """The second-pass offset chosen by `best_dither`."""

    #: Offset in the boresight frame, degrees (x to higher RA, y North).
    x_deg: float
    y_deg: float
    #: Share of the first pass's chip-gap area the second pass images.
    recovered: float
    #: The same share for the reference offset `best_dither` was given.
    reference_recovered: float
    #: Direction of the offset, degrees anticlockwise from +x (increasing RA).
    angle_deg: float


@lru_cache(maxsize=32)
def best_dither(
    size_deg: float, reference: tuple[float, float] | None = None, step_deg: float = 1.0
) -> DitherChoice:
    """The direction for a dither of `size_deg` that best fills the chip gaps.

    Every direction is tried, `step_deg` apart, at the same size: the
    offsets along x and y, and all those between. The one whose CCDs cover
    the most of the first pass's chip gaps (`gap_recovery`) wins; ties go to
    the direction nearest `reference`.

    Parameters
    ----------
    size_deg : `float`
        Length of the dither, degrees.
    reference : `tuple` [`float`, `float`], optional
        An offset (x, y) to compare with and to break ties toward, such as
        the default dither.
    step_deg : `float`
        Spacing of the directions tried.

    Returns
    -------
    choice : `DitherChoice`
    """
    angles = np.arange(0.0, 360.0, step_deg)
    scores = np.array(
        [gap_recovery(size_deg * np.cos(np.radians(a)), size_deg * np.sin(np.radians(a))) for a in angles]
    )
    ref_angle = 0.0 if reference is None else float(np.degrees(np.arctan2(reference[1], reference[0])))
    distance = np.abs((angles - ref_angle + 180.0) % 360.0 - 180.0)
    best = np.flatnonzero(scores >= scores.max() - 1e-9)
    i = int(best[np.argmin(distance[best])])
    ref_score = gap_recovery(*reference) if reference is not None else float("nan")
    return DitherChoice(
        x_deg=float(size_deg * np.cos(np.radians(angles[i]))),
        y_deg=float(size_deg * np.sin(np.radians(angles[i]))),
        recovered=float(scores[i]),
        reference_recovered=float(ref_score),
        angle_deg=float(angles[i]),
    )
