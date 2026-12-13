"""Order the strategy's pointings with OneRing, for several band/pass plans.

Main-Injector's OneRing decides *when* to take each pointing -- by its
"awesomeness factor": probability, airmass, time left before the pointing
sets, slew from the previous one, Moon separation -- and takes a second,
dithered pass of each pointing at least three minutes after the first. This
module runs it on the pointings gwemopt chose
(`decam_chatterbox.strategy.pointings`), once per configuration in
`OneRingConfig.bands` x `OneRingConfig.passes`, in parallel separate
processes (see `decam_chatterbox.strategy.onering_runner` for why, and for
exactly what is done around ``run_or``).

OneRing plans in a single band, or one band per pass, so it orders the
*pointings*; `plan_schedule` then lays out the exposures in every band, in
one of two orders (`OneRingConfig.order`):

``band`` (default)
    Pass 1 at every pointing in the first band, along the route with the
    least slew (`shortest_route`), starting from the end nearer OneRing's
    first pick; then pass 1 in each further band, back and forth along the
    same route; then pass 2 along it again, at the dithered positions. The
    plan is re-timed
    (exposure, readout, filter changes, slews; each second pass at least
    three minutes after the first in its band) and cut at sunrise. A night
    cut short so loses second passes first, then colours, and keeps one
    complete band.
``visit``
    Every band at one pointing before the next. OneRing is handed one
    *visit* per pointing as long as all its bands together, so its timing
    is kept. Consecutive visits alternate the band order (``griz``, then
    ``zirg``) so no filter change is spent between pointings.

Each plan is written as a CTIO observing-script JSON (the same keys the
DESGW observing notebooks send to the telescope), ready to check and edit.
"""

import json
import logging
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.time import Time

from ..config import OneRingConfig
from ..models import Trigger

__all__ = [
    "PlanConfiguration",
    "OneRingResult",
    "plan_configurations",
    "visit_seconds",
    "plan_schedule",
    "expand_exposures",
    "plan_duration",
    "write_flat_skymap",
    "run_onering",
    "run_onering_plans",
]

logger = logging.getLogger(__name__)

RUNNER = Path(__file__).with_name("onering_runner.py")

#: OneRing's own second-pass dither, which its pass logic is keyed on.
ONERING_DITHER = (0.06389, 0.287436)

#: The exposure orders `plan_schedule` knows.
ORDERS = ("band", "visit")

#: OneRing's rule: a pointing's second pass at least this long after its
#: first, seconds.
SECOND_PASS_GAP_S = 180.0


@dataclass(frozen=True)
class PlanConfiguration:
    """One band set and number of passes."""

    bands: str
    passes: int

    @property
    def name(self) -> str:
        return f"{self.bands}_{self.passes}pass"


@dataclass
class OneRingResult:
    """One OneRing plan, ready to post."""

    configuration: PlanConfiguration
    #: OneRing visits in order: ra, dec, hex_ra, hex_dec, pass, mjd.
    visits: list[dict] = field(default_factory=list)
    #: The exposures in order, timed; see `plan_schedule`.
    schedule: list[dict] = field(default_factory=list)
    #: CTIO JSON records, one per exposure of `schedule`.
    exposures: list[dict] = field(default_factory=list)
    #: The exposure order used (`OneRingConfig.order`).
    order: str = "visit"
    #: Exposures left out because they would end after sunrise.
    n_dropped: int = 0
    #: How far the schedule was moved from OneRing's timing, seconds
    #: (`shift_schedule`).
    shift_s: float = 0.0
    #: Localization probability OneRing reports the plan covers.
    local_prob: float | None = None
    #: The skymap's probability integrated over the union of every
    #: exposure's CCD footprint (both passes, dithers included, chip gaps
    #: left out), and that union's area: `decam.integrated_coverage`.
    prob_integrated: float | None = None
    area_deg2: float | None = None
    #: Probability inside the supplied pointings, as OneRing measures it.
    prob_in_hexes: float | None = None
    #: The outer probability level actually used (capped at prob_in_hexes).
    prob_outer: float | None = None
    error: str | None = None
    #: Total observing time and its parts; see `plan_duration`.
    duration: dict = field(default_factory=dict)
    json_path: Path | None = None
    log_path: Path | None = None
    gif_path: Path | None = None
    elapsed_s: float = 0.0

    @property
    def name(self) -> str:
        return self.configuration.name

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.visits)

    @property
    def n_pointings(self) -> int:
        # Rounded: a pointing comes back with float noise between passes.
        return len({(round(v["hex_ra"] % 360.0, 4), round(v["hex_dec"], 4)) for v in self.visits})

    @property
    def hours(self) -> float:
        """Open-shutter time, hours."""
        return sum(e["expTime"] for e in self.exposures) / 3600.0

    @property
    def total_s(self) -> float | None:
        """T_tot: exposures, filter changes and slews, seconds."""
        return self.duration.get("total_s")

    @property
    def span_s(self) -> float | None:
        """Seconds from the first exposure's start to the last one's end:
        T_tot plus the readouts and any waits before second passes."""
        timed = [e for e in self.schedule if e.get("mjd") is not None]
        if not timed:
            return None
        return (max(e["end_mjd"] for e in timed) - min(e["mjd"] for e in timed)) * 86400.0

    def shift_schedule(self, start: Time) -> float:
        """Move the whole schedule so it starts at `start`; returns the shift,
        seconds. The order and spacing of the exposures are kept."""
        timed = [e for e in self.schedule if e.get("mjd") is not None]
        if not timed:
            return 0.0
        delta = float(start.utc.mjd) - min(e["mjd"] for e in timed)
        for e in timed:
            e["mjd"] += delta
            e["end_mjd"] += delta
        self.shift_s += delta * 86400.0
        return delta * 86400.0

    @property
    def window(self) -> tuple[Time, Time] | None:
        """Start of the first exposure and end of the last.

        From `schedule`, or without one, the first and last visit starts.
        """
        timed = [e for e in self.schedule if e.get("mjd") is not None]
        if timed:
            first, last = min(e["mjd"] for e in timed), max(e["end_mjd"] for e in timed)
        else:
            mjds = [v["mjd"] for v in self.visits if v.get("mjd") is not None]
            if not mjds:
                return None
            first, last = min(mjds), max(mjds)
        return Time(first, format="mjd", scale="utc"), Time(last, format="mjd", scale="utc")

    def summary(self) -> dict:
        window = self.window
        return {
            "name": self.name,
            "bands": self.configuration.bands,
            "passes": self.configuration.passes,
            "n_pointings": self.n_pointings,
            "n_visits": len(self.visits),
            "n_exposures": len(self.exposures),
            "order": self.order,
            "n_dropped_after_sunrise": self.n_dropped,
            "shifted_s": self.shift_s,
            "open_shutter_hours": self.hours,
            "duration": self.duration,
            "local_prob": self.local_prob,
            "prob_integrated": self.prob_integrated,
            "area_deg2": self.area_deg2,
            "prob_in_hexes": self.prob_in_hexes,
            "prob_outer_used": self.prob_outer,
            "start_utc": window[0].isot if window else None,
            "end_utc": window[1].isot if window else None,
            "json": str(self.json_path) if self.json_path else None,
            "error": self.error,
        }


def plan_configurations(config: OneRingConfig) -> list[PlanConfiguration]:
    """Every band set x number of passes, in config order."""
    configurations = []
    for passes in config.passes:
        for bands in config.bands:
            bands = str(bands).strip()
            if not bands or int(passes) not in (1, 2):
                logger.warning("Skipping strategy configuration %r x %r passes", bands, passes)
                continue
            configurations.append(PlanConfiguration(bands=bands, passes=int(passes)))
    return configurations


def visit_seconds(n_bands: int, config: OneRingConfig) -> float:
    """Length of one visit (`n_bands` bands at one pointing), as handed to
    OneRing: all the plan's bands with ``order: visit``, one with ``band``.

    OneRing adds its own per-visit overhead (readout plus a filter change)
    and the slew on top, so only the overheads *between* bands are counted.
    """
    return n_bands * config.exptime_s + (n_bands - 1) * (config.readout_s + config.filter_change_s)


def _separation_deg(ra1, dec1, ra2, dec2) -> float:
    """Great-circle separation, degrees."""
    ra1, dec1, ra2, dec2 = np.radians([ra1, dec1, ra2, dec2])
    hav = np.sin((dec2 - dec1) / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    return float(np.degrees(2 * np.arcsin(np.sqrt(np.clip(hav, 0.0, 1.0)))))


#: The second-pass offsets `second_pass_offset` knows.
DITHER_MODES = ("optimize", "fixed")


def second_pass_offset(config: OneRingConfig):
    """The second pass's offset when `OneRingConfig.dither_mode` is
    ``optimize``, else None.

    Returns
    -------
    choice : `decam_chatterbox.astro.decam.DitherChoice` or None
        The direction, at the size of `OneRingConfig.dither_deg`, whose CCDs
        image the most of the first pass's chip gaps; compared with
        `dither_deg` itself, read as a focal-plane offset. Worked out once
        per process and cached.
    """
    from ..astro.decam import best_dither

    mode = str(config.dither_mode).strip().lower()
    if mode not in DITHER_MODES:
        raise ValueError(
            f"onering.dither_mode must be one of {', '.join(DITHER_MODES)}, not {config.dither_mode!r}"
        )
    if mode == "fixed":
        return None
    dither = tuple(float(x) for x in config.dither_deg)
    return best_dither(float(np.hypot(*dither)), dither)


def _pass_position(visit: dict, config: OneRingConfig) -> tuple[float, float]:
    """Where a visit points: OneRing's position, or the chosen dither."""
    from ..astro.decam import offset_position

    ra, dec = float(visit["ra"]), float(visit["dec"])
    if visit.get("pass") != 2:
        return ra, dec
    choice = second_pass_offset(config)
    if choice is not None:
        ra2, dec2 = offset_position(
            float(visit["hex_ra"]), float(visit["hex_dec"]), choice.x_deg, choice.y_deg
        )
        return float(ra2[0]), float(dec2[0])
    dither = tuple(float(x) for x in config.dither_deg)
    if not np.allclose(dither, ONERING_DITHER):
        ra, dec = float(visit["hex_ra"]) + dither[0], float(visit["hex_dec"]) + dither[1]
    return ra, dec


#: Up to this many pointings, `shortest_route` is exact.
EXACT_ROUTE_MAX = 10


def shortest_route(ra_deg, dec_deg, first: int = 0) -> list[int]:
    """An order to visit positions in with the least total slew.

    The route is open (it need not return to where it began), and is exact
    for up to `EXACT_ROUTE_MAX` positions (Held-Karp). Above that it is a
    nearest-neighbour route improved by 2-opt until no reversal of a stretch
    shortens it.

    Parameters
    ----------
    ra_deg, dec_deg : array-like
        Positions, degrees.
    first : `int`
        The position the route should start nearest to: of the route's two
        ends, the one nearer it, counted in steps along the route, comes
        first. OneRing's top pick goes here.

    Returns
    -------
    order : `list` [`int`]
        Indices into the positions.
    """
    ra = np.radians(np.asarray(ra_deg, dtype=float))
    dec = np.radians(np.asarray(dec_deg, dtype=float))
    n = ra.size
    if n <= 2:
        order = list(range(n))
    else:
        hav = (
            np.sin((dec[:, None] - dec[None, :]) / 2) ** 2
            + np.cos(dec[:, None]) * np.cos(dec[None, :]) * np.sin((ra[:, None] - ra[None, :]) / 2) ** 2
        )
        dist = 2 * np.arcsin(np.sqrt(np.clip(hav, 0.0, 1.0)))
        order = _exact_route(dist) if n <= EXACT_ROUTE_MAX else _two_opt(dist, _nearest_route(dist, first))
    if order and order.index(first) > (len(order) - 1) / 2:
        order = order[::-1]
    return order


def _exact_route(dist: np.ndarray) -> list[int]:
    """Shortest open path through every point (Held-Karp, any two ends)."""
    n = len(dist)
    full = (1 << n) - 1
    cost = np.full((1 << n, n), np.inf)
    back = np.full((1 << n, n), -1, dtype=int)
    for j in range(n):
        cost[1 << j, j] = 0.0
    for mask in range(1, full + 1):
        for j in range(n):
            c = cost[mask, j]
            if not np.isfinite(c):
                continue
            for k in range(n):
                if mask & (1 << k):
                    continue
                m2 = mask | (1 << k)
                if c + dist[j, k] < cost[m2, k]:
                    cost[m2, k] = c + dist[j, k]
                    back[m2, k] = j
    j = int(np.argmin(cost[full]))
    mask, order = full, []
    while j >= 0:
        order.append(j)
        mask, j = mask ^ (1 << j), int(back[mask, j])
    return order[::-1]


def _nearest_route(dist: np.ndarray, first: int) -> list[int]:
    """Nearest-neighbour route from `first`."""
    order, left = [first], set(range(len(dist))) - {first}
    while left:
        here = order[-1]
        order.append(min(left, key=lambda k: dist[here, k]))
        left.remove(order[-1])
    return order


def _two_opt(dist: np.ndarray, order: list[int]) -> list[int]:
    """Reverse stretches of an open route while that shortens it."""
    order = list(order)
    n = len(order)

    def d(a, b):
        # No neighbour (past either end of the open route) costs nothing.
        return 0.0 if a is None or b is None else dist[a, b]

    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                before = order[i - 1] if i > 0 else None
                after = order[j + 1] if j + 1 < n else None
                change = d(before, order[j]) + d(order[i], after) - d(before, order[i]) - d(order[j], after)
                if change < -1e-12:
                    order[i : j + 1] = order[i : j + 1][::-1]
                    improved = True
    return order


def _hex_key(visit: dict) -> tuple[float, float]:
    """A pointing, rounded so its passes match despite float noise."""
    return round(float(visit["hex_ra"]) % 360.0, 4), round(float(visit["hex_dec"]), 4)


def _routes(visits: list[dict], config: OneRingConfig) -> list[list[dict]]:
    """Per pass, the visits in the order to take them.

    The first pass follows `shortest_route` over its pointings, starting
    from the end nearer OneRing's first pick. Every later pass follows the
    first pass's route (at its own, dithered positions), so the passes
    match and the slews stay short. A pointing missing from the first pass
    joins at the end. Each later pass starts from whichever end of its route
    is nearer where the pass before it ended.
    """
    passes = sorted({int(v.get("pass", 1)) for v in visits})
    routes = []
    rank: dict = {}
    for p in passes:
        these = [v for v in visits if int(v.get("pass", 1)) == p]
        if not rank:
            positions = [_pass_position(v, config) for v in these]
            order = shortest_route([x[0] for x in positions], [x[1] for x in positions])
            route = [these[i] for i in order]
            rank = {_hex_key(v): i for i, v in enumerate(route)}
        else:
            route = sorted(these, key=lambda v: rank.get(_hex_key(v), len(rank)))
        routes.append(route)
    return routes


def _entry(visit: dict, band: str, config: OneRingConfig, mjd) -> dict:
    ra, dec = _pass_position(visit, config)
    end = None if mjd is None else mjd + config.exptime_s / 86400.0
    return {
        "band": band,
        "ra": ra,
        "dec": dec,
        "hex_ra": float(visit["hex_ra"]),
        "hex_dec": float(visit["hex_dec"]),
        "pass": int(visit.get("pass", 1)),
        "mjd": mjd,
        "end_mjd": end,
    }


def plan_schedule(
    visits: list[dict],
    bands: str,
    config: OneRingConfig,
    sunrise_mjd: float | None = None,
) -> tuple[list[dict], int]:
    """Every exposure of a plan, in observing order, with its times.

    Parameters
    ----------
    visits : `list` [`dict`]
        OneRing visits in order (from the runner): ``ra``, ``dec``,
        ``hex_ra``, ``hex_dec``, ``pass`` and ``mjd``.
    bands : `str`
        The plan's bands, priority band first, e.g. ``"griz"``.
    config : `OneRingConfig`
        ``order``, exposure time, overheads, slew rate and dither.
    sunrise_mjd : `float`, optional
        End of the night: with ``order: band``, exposures that would end
        after it are left out (they are the least important ones).

    Returns
    -------
    schedule : `list` [`dict`]
        Per exposure: ``band``, ``ra``, ``dec`` (where the telescope
        points), ``hex_ra``, ``hex_dec`` (the pointing), ``pass``, and
        ``mjd`` and ``end_mjd`` (start and end of the exposure).
    n_dropped : `int`
        Exposures left out because they would end after `sunrise_mjd`.

    Notes
    -----
    ``order: visit`` keeps OneRing's visit times: the bands of a visit follow
    each other, each an exposure, readout and filter change after the one
    before. ``order: band`` re-times the whole plan from OneRing's first
    visit. Between exposures it allows the readout, a filter change when the
    band changes, and the slew (`OneRingConfig.slew_s` per
    `OneRingConfig.slew_deg`), and it holds any second pass until
    `SECOND_PASS_GAP_S` after the same pointing's first pass in that band.
    """
    order = str(config.order).strip().lower()
    if order not in ORDERS:
        raise ValueError(f"onering.order must be one of {', '.join(ORDERS)}, not {config.order!r}")
    if not visits:
        return [], 0
    day = 86400.0
    step = config.exptime_s + config.readout_s + config.filter_change_s

    if order == "visit":
        schedule = []
        for i, visit in enumerate(visits):
            start = visit.get("mjd")
            for k, band in enumerate(bands if i % 2 == 0 else bands[::-1]):
                mjd = None if start is None else float(start) + k * step / day
                schedule.append(_entry(visit, band, config, mjd))
        return schedule, 0

    # order == "band": the sequence first, then the clock.
    sequence = []
    last = None
    for route in _routes(visits, config):
        if last is not None:
            # Start from whichever end is nearer where the last pass ended.
            ends = [_pass_position(route[0], config), _pass_position(route[-1], config)]
            if _separation_deg(*last, *ends[1]) < _separation_deg(*last, *ends[0]):
                route = route[::-1]
        for k, band in enumerate(bands):
            for visit in route if k % 2 == 0 else route[::-1]:
                sequence.append((visit, band))
        final = route if len(bands) % 2 == 1 else route[::-1]
        last = _pass_position(final[-1], config)

    start = visits[0].get("mjd")
    if start is None:
        return [_entry(v, b, config, None) for v, b in sequence], 0
    t = float(start)
    first_pass_end: dict = {}
    schedule = []
    previous = None
    for visit, band in sequence:
        entry = _entry(visit, band, config, t)
        if previous is not None:
            gap = config.readout_s
            gap += config.filter_change_s if band != previous["band"] else 0.0
            gap += _separation_deg(previous["ra"], previous["dec"], entry["ra"], entry["dec"]) * (
                config.slew_s / config.slew_deg
            )
            t = previous["end_mjd"] + gap / day
        key = (*_hex_key(entry), band)
        if entry["pass"] == 2 and key in first_pass_end:
            t = max(t, first_pass_end[key] + SECOND_PASS_GAP_S / day)
        entry["mjd"], entry["end_mjd"] = t, t + config.exptime_s / day
        if sunrise_mjd is not None and entry["end_mjd"] > sunrise_mjd:
            return schedule, len(sequence) - len(schedule)
        if entry["pass"] == 1:
            first_pass_end[key] = entry["end_mjd"]
        schedule.append(entry)
        previous = entry
    return schedule, 0


def expand_exposures(schedule: list[dict], bands: str, config: OneRingConfig, trigger_id: str) -> list[dict]:
    """One CTIO JSON exposure per entry of a plan's schedule.

    Parameters
    ----------
    schedule : `list` [`dict`]
        The plan's exposures in order (`plan_schedule`).
    bands : `str`
        The plan's bands, for the ``comment`` field.
    config : `OneRingConfig`
        Exposure time, proposal and program.
    trigger_id : `str`
        Superevent id, for the ``comment`` field.

    Returns
    -------
    exposures : `list` [`dict`]
    """
    numbers: dict = {}
    exposures = []
    for entry in schedule:
        pointing = numbers.setdefault(
            (round(entry["hex_ra"], 6), round(entry["hex_dec"], 6)), len(numbers) + 1
        )
        exposures.append(
            {
                "expType": "object",
                "object": f"DESGW: {trigger_id}",
                "expTime": int(round(config.exptime_s)),
                "wait": "False",
                "filter": entry["band"],
                "program": config.program,
                "RA": round(entry["ra"] % 360.0, 6),
                "dec": round(entry["dec"], 5),
                "propid": config.propid,
                "comment": (
                    f"DESGW strategy {bands} on {trigger_id}: pointing {pointing}, filter {entry['band']}, "
                    f"pass {entry['pass']}"
                ),
                "HEX": -999,
            }
        )
    return exposures


def plan_duration(exposures: list[dict], config: OneRingConfig) -> dict:
    """Total time to observe a plan: T_tot = t_exp + t_filt + t_slew.

    Parameters
    ----------
    exposures : `list` [`dict`]
        The plan's exposures in observing order (CTIO JSON records).
    config : `OneRingConfig`
        ``filter_change_s`` per change of band between consecutive
        exposures, and ``slew_s`` per ``slew_deg`` of telescope motion
        between consecutive exposures (pro rata: dithers are short slews;
        the bands at one pointing need none).

    Returns
    -------
    duration : `dict`
        ``exposure_s``, ``filter_s``, ``slew_s`` and their sum ``total_s``,
        with ``n_filter_changes``, ``n_slews`` and ``slew_deg``.
    """
    exposure_s = float(sum(e["expTime"] for e in exposures))
    n_filter = sum(a["filter"] != b["filter"] for a, b in zip(exposures, exposures[1:]))
    if len(exposures) > 1:
        ra = np.radians([float(e["RA"]) for e in exposures])
        dec = np.radians([float(e["dec"]) for e in exposures])
        hav = (
            np.sin(np.diff(dec) / 2) ** 2 + np.cos(dec[:-1]) * np.cos(dec[1:]) * np.sin(np.diff(ra) / 2) ** 2
        )
        moves = np.degrees(2 * np.arcsin(np.sqrt(np.clip(hav, 0.0, 1.0))))
        moves = moves[moves > 1e-6]
    else:
        moves = np.zeros(0)
    filter_s = n_filter * float(config.filter_change_s)
    slew_s = float(moves.sum()) * float(config.slew_s) / float(config.slew_deg)
    return {
        "exposure_s": exposure_s,
        "filter_s": filter_s,
        "slew_s": slew_s,
        "total_s": exposure_s + filter_s + slew_s,
        "n_filter_changes": int(n_filter),
        "n_slews": int(moves.size),
        "slew_deg": float(moves.sum()),
    }


def write_flat_skymap(trigger: Trigger, path: Path) -> Path:
    """The localization as a flat RING FITS map, the form OneRing reads.

    OneRing reads skymaps with ``healpy.read_map``, which cannot read the
    multi-order map a notice carries.
    """
    import healpy as hp

    if trigger.localization is None:
        raise ValueError(f"{trigger.superevent_id} has no localization")
    path.parent.mkdir(parents=True, exist_ok=True)
    hp.write_map(str(path), trigger.localization.prob_map, nest=False, overwrite=True, dtype=np.float64)
    return path


def _main_injector_paths(config: OneRingConfig) -> tuple[Path, Path]:
    root = Path(config.main_injector_dir).expanduser()
    python_dir = root / "python"
    data_dir = Path(config.data_dir).expanduser() if config.data_dir else root / "data"
    if not (python_dir / "OneRing.py").is_file():
        raise FileNotFoundError(f"no OneRing.py under {python_dir} (set onering.main_injector_dir)")
    return python_dir, data_dir


def run_onering(
    configuration: PlanConfiguration,
    skymap: Path,
    hexfile: Path,
    trigger: Trigger,
    config: OneRingConfig,
    out_dir: Path,
    start: Time,
) -> OneRingResult:
    """Run OneRing once, in its own process. Never raises.

    Parameters
    ----------
    configuration : `PlanConfiguration`
        Bands and passes.
    skymap : `pathlib.Path`
        Flat skymap (`write_flat_skymap`).
    hexfile : `pathlib.Path`
        Pointings to order (`PointingPlan.write_hex_file`).
    trigger : `Trigger`
        For labels.
    config : `OneRingConfig`
        Settings.
    out_dir : `pathlib.Path`
        Where this plan's files go.
    start : `~astropy.time.Time`
        Earliest time to plan from; OneRing plans the night that follows.

    Returns
    -------
    result : `OneRingResult`
    """
    started = time.monotonic()
    result = OneRingResult(configuration=configuration)
    run_dir = out_dir / "onering" / configuration.name
    run_dir.mkdir(parents=True, exist_ok=True)
    result.log_path = run_dir / "onering.log"
    try:
        python_dir, data_dir = _main_injector_paths(config)
        request = {
            "name": configuration.name,
            "main_injector_python": str(python_dir),
            "data_dir": str(data_dir),
            "skymap": str(skymap),
            "hexfile": str(hexfile),
            "resolution": config.resolution,
            "prob_outer": config.prob_outer,
            "prob_inner": config.prob_inner,
            "passes": configuration.passes,
            "first_band": configuration.bands[0],
            "visit_s": visit_seconds(
                len(configuration.bands) if str(config.order).strip().lower() == "visit" else 1, config
            ),
            "mjd": float(start.mjd),
            "creation_time": trigger.time_created,
            "trigger_id": trigger.superevent_id,
            "propid": config.propid,
            "onering_json": str(run_dir / "onering_raw.json"),
            "result": str(run_dir / "result.json"),
        }
        request_path = run_dir / "request.json"
        request_path.write_text(json.dumps(request, indent=1))
        with open(result.log_path, "w") as log:
            proc = subprocess.run(
                [config.python, str(RUNNER), str(request_path)],
                cwd=run_dir,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=config.timeout_s,
                check=False,
            )
        result_path = Path(request["result"])
        if not result_path.is_file():
            raise RuntimeError(
                f"OneRing exited with status {proc.returncode} and no result; see {result.log_path}"
            )
        data = json.loads(result_path.read_text())
        result.visits = data.get("visits") or []
        result.local_prob = data.get("local_prob")
        result.prob_in_hexes = data.get("prob_in_hexes")
        result.prob_outer = data.get("prob_outer")
        if data.get("error"):
            raise RuntimeError(f"{data['error']} (see {result.log_path})")
        if not result.visits:
            raise RuntimeError("OneRing scheduled no visits (nothing observable tonight?)")
        result.order = str(config.order).strip().lower()
        result.schedule, result.n_dropped = plan_schedule(
            result.visits, configuration.bands, config, data.get("sunrise_mjd")
        )
        if result.n_dropped:
            logger.info(
                "%s: %d exposures would end after sunrise and were left out",
                configuration.name,
                result.n_dropped,
            )
        result.exposures = expand_exposures(
            result.schedule, configuration.bands, config, trigger.superevent_id
        )
        result.duration = plan_duration(result.exposures, config)
        result.json_path = out_dir / f"{trigger.superevent_id}_{configuration.name}.json"
        result.json_path.write_text(json.dumps(result.exposures, indent=1))
    except subprocess.TimeoutExpired:
        result.error = f"timed out after {config.timeout_s:.0f} s"
    except Exception as exc:
        result.error = str(exc)
    if result.error:
        logger.warning(
            "OneRing %s failed for %s: %s", configuration.name, trigger.superevent_id, result.error
        )
    result.elapsed_s = time.monotonic() - started
    return result


def run_onering_plans(
    trigger: Trigger,
    hexfile: Path,
    config: OneRingConfig,
    out_dir: Path,
    start: Time | None = None,
) -> list[OneRingResult]:
    """Run every configured band/pass plan, in parallel processes.

    Returns
    -------
    results : `list` [`OneRingResult`]
        In configuration order, failures included (with `error` set).
    """
    if start is None:
        start = Time.now()
        if trigger.event_time is not None and trigger.event_time > start:
            start = trigger.event_time
    skymap = write_flat_skymap(trigger, out_dir / f"{trigger.superevent_id}_flat.fits")
    configurations = plan_configurations(config)
    # Choose the second-pass offset once, before the plans run in parallel.
    choice = second_pass_offset(config)
    if choice is not None:
        logger.info(
            "Second-pass dither (%.3f, %.3f) deg images %.1f%% of the chip gaps (dither_deg: %.1f%%)",
            choice.x_deg,
            choice.y_deg,
            100 * choice.recovered,
            100 * choice.reference_recovered,
        )
    logger.info(
        "Running OneRing for %d configurations of %s with %s",
        len(configurations),
        trigger.superevent_id,
        config.python,
    )
    with ThreadPoolExecutor(max_workers=max(1, config.max_workers)) as pool:
        futures = [
            pool.submit(run_onering, c, skymap, hexfile, trigger, config, out_dir, start)
            for c in configurations
        ]
        results = [f.result() for f in futures]
    if trigger.localization is not None:
        from ..astro.decam import integrated_coverage

        for r in results:
            if r.ok and r.exposures:
                r.prob_integrated, r.area_deg2 = integrated_coverage(
                    trigger.localization.prob_map,
                    [e["RA"] for e in r.exposures],
                    [e["dec"] for e in r.exposures],
                )
    summary = out_dir / "strategies.json"
    summary.write_text(json.dumps([r.summary() for r in results], indent=1))
    return results
