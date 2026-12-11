"""Drawing DECam's CCD layout on a ``ligo.skymap`` sky axes."""

import numpy as np

from ..astro.decam import ccd_polygons

__all__ = ["footprint_patches", "add_footprints"]


def _unwrap(ra: np.ndarray) -> np.ndarray:
    """Make a polygon's RAs continuous, so one straddling RA 0 is not drawn
    as a band across the whole sky."""
    ref = ra[..., :1]
    return ref + ((ra - ref + 180.0) % 360.0 - 180.0)


def footprint_patches(ax, ra_deg, dec_deg, **kwargs) -> list:
    """Matplotlib polygons for every CCD of one or more pointings.

    Parameters
    ----------
    ax : `matplotlib.axes.Axes`
        A ``ligo.skymap`` WCS axes; the polygons use its world transform.
    ra_deg, dec_deg : `float` or array-like
        Boresight position(s), degrees.
    **kwargs
        Passed to `matplotlib.patches.Polygon` (e.g. ``edgecolor``,
        ``facecolor``, ``linewidth``, ``alpha``).

    Returns
    -------
    patches : `list` [`matplotlib.patches.Polygon`]
        Not yet added to `ax`.
    """
    from matplotlib.patches import Polygon

    style = {"fill": False, "linewidth": 0.4}
    style.update(kwargs)
    corners = ccd_polygons(ra_deg, dec_deg)  # (n, 60, 4, 2)
    transform = ax.get_transform("world")
    patches = []
    for pointing in corners:
        ra = _unwrap(pointing[..., 0])
        for ccd_ra, ccd_dec in zip(ra, pointing[..., 1]):
            patches.append(
                Polygon(np.column_stack([ccd_ra, ccd_dec]), closed=True, transform=transform, **style)
            )
    return patches


def add_footprints(ax, ra_deg, dec_deg, **kwargs) -> list:
    """Draw DECam footprints on `ax`; see `footprint_patches`.

    Returns
    -------
    patches : `list`
        The patches added, so an animation can restyle them later.
    """
    patches = footprint_patches(ax, ra_deg, dec_deg, **kwargs)
    for patch in patches:
        ax.add_patch(patch)
    return patches
