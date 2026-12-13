"""Host-galaxy candidates for an alert, ranked with ``gwhost``.

``gwhost`` (in LSSTDESC/Cat_NERSC_LSDB) takes the notice's 3D skymap, queries
a galaxy catalogue inside its sky credible region through LSDB (REGALADE by
default, over VizieR or from a HATS copy), and ranks the galaxies by the
posterior probability per unit volume at each one, marginalised over the
galaxy's own distance error, times host-prior weights -- by default linear
stellar mass. ``prob_host`` is normalised over the galaxies returned: it is
the chance a galaxy is the host *given* that the host is in the catalogue,
which makes it a ranking rather than an absolute probability.

This module runs that ranking on the skymap decam-chatterbox saved for a
notice, and draws the two figures posted with it: the top galaxies as a
ranked bar chart, and their positions over the localization (gwhost's own sky
plot).
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import HostsConfig
from .deps import require

__all__ = ["HostRanking", "rank_hosts", "plot_top_hosts", "plot_host_sky", "write_hosts_csv"]

logger = logging.getLogger(__name__)

#: Bar colour of the ranked chart: slot 1 of the shared categorical palette.
BAR_COLOR = "#257de0"
INK = "#191919"
MUTED = "#6b6b6b"


@dataclass
class HostRanking:
    """A host-galaxy ranking, cut to what is posted."""

    superevent_id: str
    catalog: str
    weights: tuple[str, ...]
    credible_level: float
    area_deg2: float
    dist_mean_mpc: float
    dist_std_mpc: float
    #: Galaxies of the catalogue in the region (and distance range) ranked.
    n_galaxies: int
    #: The top `HostsConfig.top_list` rows of gwhost's output table, in rank
    #: order: rank, name, ra, dec, dist, dist_err, z, logmass, prob_host,
    #: cum_prob_host, rank_3d_only, ...
    table: object = None
    #: Of `n_galaxies`, those without a stellar mass (ranked at the median).
    n_missing_mass: int = 0
    #: The skymap, as gwhost holds it, for the sky plot.
    skymap: object = field(default=None, repr=False)

    def share_of_top(self, n: int) -> float:
        """Share of the ranking the top `n` galaxies carry."""
        if self.table is None or len(self.table) == 0:
            return 0.0
        return float(self.table["cum_prob_host"].iloc[min(n, len(self.table)) - 1])


def rank_hosts(skymap_path: Path, superevent_id: str, config: HostsConfig) -> HostRanking | None:
    """Rank the catalogue's galaxies in a notice's localization.

    Parameters
    ----------
    skymap_path : `pathlib.Path`
        The notice's multi-order skymap, with distance layers.
    superevent_id : `str`
        For labels.
    config : `HostsConfig`
        Catalogue, weights, region and how many to keep.

    Returns
    -------
    ranking : `HostRanking` or None
        None when the skymap has no distances (a burst, say) or its credible
        region is larger than `HostsConfig.max_area_deg2`; why is logged.
    """
    require("gwhost")
    require("lsdb")
    from gwhost import GWSkymap, RankingConfig, get_spec, open_region_catalog, rank_galaxies
    from gwhost.ranking import output_columns

    try:
        skymap = GWSkymap.from_file(skymap_path, event_id=superevent_id)
    except ValueError as exc:
        logger.info("No host ranking for %s: %s", superevent_id, exc)
        return None
    level = float(config.credible_level)
    area = float(skymap.credible_area_deg2(level))
    if area > config.max_area_deg2:
        logger.info(
            "No host ranking for %s: its %.0f%% region is %.0f deg^2, above hosts.max_area_deg2 (%.0f)",
            superevent_id,
            100 * level,
            area,
            config.max_area_deg2,
        )
        return None

    spec = get_spec(config.catalog)
    catalog = open_region_catalog(
        spec,
        skymap.credible_moc(level),
        dist_range=skymap.distance_range() if spec.has_distance else None,
        hats_path=config.catalog_path or None,
        margin_cache=config.margin_cache or None,
        server=config.vizier_server or None,
    )
    galaxies = catalog.compute()
    ranking = HostRanking(
        superevent_id=superevent_id,
        catalog=spec.name.upper(),
        weights=tuple(config.weights),
        credible_level=level,
        area_deg2=area,
        dist_mean_mpc=float(skymap.dist_mean),
        dist_std_mpc=float(skymap.dist_std),
        n_galaxies=len(galaxies),
        skymap=skymap,
    )
    if len(galaxies) == 0:
        logger.info("No %s galaxies in the region of %s", spec.name, superevent_id)
        return ranking
    ranked = rank_galaxies(
        galaxies, skymap, spec, RankingConfig(credible_level=level, weights=tuple(config.weights))
    )
    table = output_columns(ranked, spec).reset_index(drop=True)
    if "logmass" in table.columns:
        ranking.n_missing_mass = int(table["logmass"].isna().sum())
    ranking.n_galaxies = len(table)
    ranking.table = table.head(int(config.top_list))
    logger.info(
        "Ranked %d %s galaxies for %s; the top %d carry %.1f%%",
        ranking.n_galaxies,
        spec.name,
        superevent_id,
        min(config.top_plot, len(table)),
        100 * ranking.share_of_top(config.top_plot),
    )
    return ranking


def write_hosts_csv(ranking: HostRanking, path: Path) -> Path:
    """The listed galaxies, every column gwhost gives, as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ranking.table.to_csv(path, index=False, float_format="%.6g")
    return path


def plot_top_hosts(ranking: HostRanking, path: Path, top: int = 50) -> Path:
    """The top galaxies as a ranked bar chart of ``prob_host``.

    One bar per galaxy, best at the top, labelled with its rank and name and,
    at the bar's end, its stellar mass and distance.
    """
    from .plots.style import use_headless_backend

    use_headless_backend()
    from matplotlib.figure import Figure

    table = ranking.table.head(top)
    n = len(table)
    # A bare Figure: this runs on a background thread (pyplot is not
    # thread-safe).
    fig = Figure(figsize=(8.0, 1.6 + 0.2 * n), dpi=110)
    ax = fig.add_subplot()
    y = np.arange(n)
    share = 100.0 * table["prob_host"].to_numpy(dtype=float)
    ax.barh(y, share, height=0.62, color=BAR_COLOR, linewidth=0)
    labels = [f"{int(r)}. {str(name)[:28]}" for r, name in zip(table["rank"], table["name"])]
    ax.set_yticks(y, labels, fontsize=7, color=INK)
    ax.invert_yaxis()
    ax.set_ylim(n - 0.5, -0.5)
    xmax = share.max() if n else 1.0
    ax.set_xlim(0, xmax * 1.45)
    for yi, s, logm, dist in zip(
        y, share, table.get("logmass", [np.nan] * n), table.get("dist", [np.nan] * n)
    ):
        mass = f"log M* {logm:.2f}" if np.isfinite(logm) else "log M* --"
        far = f", {dist:.0f} Mpc" if np.isfinite(dist) else ""
        ax.text(s + xmax * 0.01, yi, f"{mass}{far}", va="center", fontsize=6, color=MUTED)
    ax.set_xlabel("Share of the host ranking, prob_host (%)", fontsize=8, color=INK)
    ax.tick_params(axis="x", labelsize=7, colors=INK)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=MUTED, alpha=0.2, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    weights = " x ".join(ranking.weights) or "none"
    ax.set_title(
        f"{ranking.superevent_id}: top {n} of {ranking.n_galaxies} {ranking.catalog} galaxies in the "
        f"{ranking.credible_level:.0%} region\nranked by 3D localization x {weights}",
        fontsize=9,
        loc="left",
        color=INK,
    )
    fig.text(
        0.01,
        0.005,
        f"The top {n} carry {ranking.share_of_top(n):.1%} of the ranking. prob_host is conditional on "
        "the host being in the catalogue,\nso it ranks galaxies rather than giving the chance any one "
        "is the host.",
        fontsize=6.5,
        color=MUTED,
        va="bottom",
    )
    fig.subplots_adjust(
        left=0.36, right=0.98, top=1 - 0.75 / fig.get_figheight(), bottom=0.9 / fig.get_figheight()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    logger.info("Wrote %s", path)
    return path


def plot_host_sky(ranking: HostRanking, path: Path, top: int = 50, label_top: int = 10) -> Path:
    """The top galaxies over the localization's credible contours (gwhost's
    sky plot), coloured by ``prob_host``."""
    from gwhost.plotting import plot_ranking

    path.parent.mkdir(parents=True, exist_ok=True)
    plot_ranking(
        ranking.skymap,
        ranking.table.head(top),
        path,
        contour_levels=(0.5, ranking.credible_level),
        plot_top=top,
        label_top=label_top,
        dpi=110,
        subtitle=f"{ranking.catalog}, top {top} by 3D localization x {' x '.join(ranking.weights) or 'none'}",
    )
    logger.info("Wrote %s", path)
    return path
