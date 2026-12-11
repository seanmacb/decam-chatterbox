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

OneRing plans in a single band, or one band per pass. A multi-band plan is
handed to it as a single *visit* per pointing as long as all its bands
together -- ``n * exptime`` plus readout and filter changes between them --
so its timing accounts for every exposure, and each visit is then expanded
into one exposure per band. Consecutive visits alternate the band order
(``griz``, then ``zirg``) so no filter change is spent between pointings.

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
    #: CTIO JSON records, one per exposure.
    exposures: list[dict] = field(default_factory=list)
    #: Localization probability OneRing reports the plan covers.
    local_prob: float | None = None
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
        return len({(v["hex_ra"], v["hex_dec"]) for v in self.visits})

    @property
    def hours(self) -> float:
        """Open-shutter time, hours."""
        return sum(e["expTime"] for e in self.exposures) / 3600.0

    @property
    def total_s(self) -> float | None:
        """T_tot: exposures, filter changes and slews, seconds."""
        return self.duration.get("total_s")

    @property
    def window(self) -> tuple[Time, Time] | None:
        """First and last visit start times."""
        mjds = [v["mjd"] for v in self.visits if v.get("mjd") is not None]
        if not mjds:
            return None
        return Time(min(mjds), format="mjd", scale="utc"), Time(max(mjds), format="mjd", scale="utc")

    def summary(self) -> dict:
        window = self.window
        return {
            "name": self.name,
            "bands": self.configuration.bands,
            "passes": self.configuration.passes,
            "n_pointings": self.n_pointings,
            "n_visits": len(self.visits),
            "n_exposures": len(self.exposures),
            "open_shutter_hours": self.hours,
            "duration": self.duration,
            "local_prob": self.local_prob,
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
    """Length of one visit (all bands at one pointing), as handed to OneRing.

    OneRing adds its own per-visit overhead (readout plus a filter change)
    and the slew on top, so only the overheads *between* bands are counted.
    """
    return n_bands * config.exptime_s + (n_bands - 1) * (config.readout_s + config.filter_change_s)


def expand_exposures(
    visits: list[dict],
    bands: str,
    config: OneRingConfig,
    trigger_id: str,
) -> list[dict]:
    """One CTIO JSON exposure per band per OneRing visit.

    Parameters
    ----------
    visits : `list` [`dict`]
        OneRing visits in order (from the runner).
    bands : `str`
        Bands taken at every visit, e.g. ``"griz"``.
    config : `OneRingConfig`
        Exposure time, dither, proposal and program.
    trigger_id : `str`
        Superevent id, for the ``comment`` field.

    Returns
    -------
    exposures : `list` [`dict`]
    """
    exposures = []
    dither = tuple(float(x) for x in config.dither_deg)
    for i, visit in enumerate(visits):
        ra, dec = float(visit["ra"]), float(visit["dec"])
        if visit.get("pass") == 2 and not np.allclose(dither, ONERING_DITHER):
            ra, dec = float(visit["hex_ra"]) + dither[0], float(visit["hex_dec"]) + dither[1]
        order = bands if i % 2 == 0 else bands[::-1]
        for band in order:
            exposures.append(
                {
                    "expType": "object",
                    "object": f"DESGW: {trigger_id}",
                    "expTime": int(round(config.exptime_s)),
                    "wait": "False",
                    "filter": band,
                    "program": config.program,
                    "RA": round(ra % 360.0, 6),
                    "dec": round(dec, 5),
                    "propid": config.propid,
                    "comment": (
                        f"DESGW strategy {bands} on {trigger_id}: visit {i + 1}, filter {band}, "
                        f"pass {visit.get('pass', 1)}"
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
            "visit_s": visit_seconds(len(configuration.bands), config),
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
        result.exposures = expand_exposures(result.visits, configuration.bands, config, trigger.superevent_id)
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
    summary = out_dir / "strategies.json"
    summary.write_text(json.dumps([r.summary() for r in results], indent=1))
    return results
