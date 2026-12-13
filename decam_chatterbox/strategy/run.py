"""Run the observing strategy for a trigger and post it to the alert's thread.

The stages, each failing on its own without losing what came before it:

1. `decam_chatterbox.strategy.pointings.select_pointings`: DECam fields from
   gwemopt covering the localization.
2. Post the plan, with a plot of the fields over the localization, as a
   reply in the alert's thread.
3. `decam_chatterbox.strategy.onering.run_onering_plans`: order those fields
   with OneRing for every band/pass configuration, write each plan as a CTIO
   JSON, and post a summary with an animated GIF per plan to the thread.
4. The airmass of each plan's fields from CTIO over the next
   ``strategy.airmass_days`` days, one plot per plan, posted to the thread.

Everything is written under ``paths.work_dir/strategy/{id}/{alert_type}/``.
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from astropy.time import Time

from ..config import Config
from ..models import Trigger
from ..priority import PriorityAssessment
from ..slackbot.client import PostedMessage, SlackPoster
from .onering import OneRingResult, run_onering_plans
from .pointings import PointingPlan, select_pointings

__all__ = ["StrategyReport", "should_trigger", "strategy_dir", "run_strategy"]

logger = logging.getLogger(__name__)

_TRIGGER_MODES = ("high_priority", "always", "never")


@dataclass
class StrategyReport:
    """Everything produced by one strategy run, for the CLI and tests."""

    trigger: Trigger
    out_dir: Path
    plan: PointingPlan | None = None
    plans: list[OneRingResult] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)
    plots: list[Path] = field(default_factory=list)
    posted: list[PostedMessage] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0
    #: The time plans are made from; see `run_strategy`.
    start: Time | None = None
    #: Per plan name: its pointings, airmass track and best windows
    #: (`_plan_timing`), shared by the shift and the airmass plots.
    timing: dict = field(default_factory=dict)


def should_trigger(trigger: Trigger, priority: PriorityAssessment | None, config: Config) -> tuple[bool, str]:
    """Whether to run the strategy automatically for this notice.

    Returns
    -------
    run : `bool`
    reason : `str`
        Why not, when `run` is False; why, when True.
    """
    cfg = config.strategy
    if not cfg.enabled:
        return False, "strategy is disabled"
    if cfg.trigger not in _TRIGGER_MODES:
        return False, f"unknown strategy.trigger {cfg.trigger!r} (use one of {', '.join(_TRIGGER_MODES)})"
    if trigger.is_retraction:
        return False, "the notice is a retraction"
    if trigger.localization is None:
        return False, "the notice has no usable localization"
    if not trigger.is_real and not cfg.include_mock:
        return False, "not a real superevent (strategy.include_mock is off)"
    if cfg.trigger == "never":
        return False, "strategy.trigger is 'never' (run it by hand with `decam-chatterbox strategy`)"
    if cfg.trigger == "always":
        return True, "strategy.trigger is 'always'"
    if not trigger.is_real:
        return True, "mock event, strategy.include_mock is on"
    if priority is not None and priority.is_high_priority:
        return True, "the alert is high priority"
    return False, "the alert is not high priority"


def strategy_dir(trigger: Trigger, config: Config) -> Path:
    """Where one notice's strategy products are written."""
    return (
        Path(config.paths.work_dir).expanduser()
        / "strategy"
        / trigger.superevent_id
        / trigger.alert_type.lower()
    )


def _skymap_path(trigger: Trigger, config: Config) -> Path:
    """The notice's skymap, as `decam_chatterbox.ingest.decode` saved it."""
    from ..ingest.decode import skymap_file_name

    name = skymap_file_name(trigger.superevent_id, trigger.alert_type)
    return Path(config.paths.work_dir).expanduser() / "skymaps" / name


def _moon_for(trigger: Trigger, times):
    """The Moon on `times`, its separation measured from the most probable
    position; None if it cannot be computed (never fails a plot)."""
    from ..astro.almanac import moon_track

    geometry = trigger.geometry
    reference = None if geometry is None else (geometry.peak_ra_deg, geometry.peak_dec_deg)
    try:
        return moon_track(times, reference)
    except Exception as exc:
        logger.warning("No Moon on the airmass plot: %s", exc)
        return None


def _post(poster, report, blocks, text, files, label, thread):
    """Post one strategy message to the alert's thread; never raises."""
    if poster is None:
        return
    try:
        kwargs = {"files": files, "label": label}
        if thread is not None and thread.ts:
            kwargs.update(channel=thread.channel, thread_ts=thread.ts)
        else:
            kwargs["is_test"] = not report.trigger.is_real
        report.posted.append(poster.post(blocks, text, **kwargs))
    except Exception as exc:
        logger.error("Posting the strategy failed: %s", exc)
        report.warnings.append(f"Slack post of the strategy failed: {exc}")


def run_strategy(
    trigger: Trigger,
    config: Config,
    poster: SlackPoster | None = None,
    thread: PostedMessage | None = None,
    skymap_path: Path | None = None,
    start: Time | None = None,
) -> StrategyReport:
    """Choose pointings for `trigger` and post them in the alert's thread.

    Parameters
    ----------
    trigger : `Trigger`
        A decoded notice with a localization.
    config : `Config`
        Configuration.
    poster : `SlackPoster`, optional
        Delivery. None builds and saves everything without posting.
    thread : `PostedMessage`, optional
        The alert's own post. Replies go into its thread; without it (a
        dry run, or a strategy run by hand) the plan is posted as a message
        of its own.
    skymap_path : `pathlib.Path`, optional
        The skymap FITS file. Defaults to the copy saved when the notice was
        decoded.
    start : `~astropy.time.Time`, optional
        When to plan from: OneRing plans the night that follows it, and the
        airmass plots begin there. Defaults to the notice's
        `Trigger.reference_time`, the time the alert post's own night is
        worked out from, so the two agree.

    Returns
    -------
    report : `StrategyReport`
    """
    from ..plots.strategy import plot_pointings
    from ..slackbot.blocks import build_pointings_blocks

    started = time.monotonic()
    out_dir = strategy_dir(trigger, config)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = StrategyReport(trigger=trigger, out_dir=out_dir, start=start or trigger.reference_time)
    cfg = config.strategy
    label = f"{trigger.superevent_id}_{trigger.alert_type.lower()}_strategy"

    skymap_path = Path(skymap_path) if skymap_path is not None else _skymap_path(trigger, config)
    try:
        if not skymap_path.is_file():
            raise FileNotFoundError(f"skymap {skymap_path} not found")
        plan = select_pointings(
            skymap_path,
            superevent_id=trigger.superevent_id,
            alert_type=trigger.alert_type,
            credible_level=cfg.credible_level,
            nside=cfg.nside,
            chip_gaps=cfg.chip_gaps,
            max_dec_deg=cfg.max_dec_deg,
            max_pointings=cfg.max_pointings,
            region_fill=cfg.region_fill,
        )
        report.plan = plan
        report.files.append(plan.write_json(out_dir / "pointings.json"))
        report.files.append(plan.write_hex_file(out_dir / "pointings_hexfile.txt"))
    except Exception as exc:
        logger.error("Pointing selection failed for %s: %s", trigger.superevent_id, exc, exc_info=True)
        report.warnings.append(f"pointing selection failed: {exc}")
        report.elapsed_s = time.monotonic() - started
        return report

    if plan.n_pointings and trigger.localization is not None:
        try:
            report.plots.append(
                plot_pointings(
                    trigger.localization,
                    plan.ra_deg,
                    plan.dec_deg,
                    out_dir / f"{trigger.superevent_id}_pointings.png",
                    title=(
                        f"{trigger.superevent_id} ({trigger.alert_type}): {plan.n_pointings} DECam "
                        f"pointings over the {plan.credible_level:.0%} region, "
                        f"{plan.region_area_covered:.0%} of its area"
                    ),
                )
            )
        except Exception as exc:
            logger.error("Could not plot the pointings: %s", exc)
            report.warnings.append(f"pointings plot failed: {exc}")

    blocks = build_pointings_blocks(trigger, plan, out_dir)
    _post(
        poster,
        report,
        blocks,
        f"{trigger.superevent_id}: {plan.n_pointings} DECam pointings",
        report.plots,
        f"{label}_pointings",
        thread,
    )

    if plan.n_pointings:
        _order_with_onering(trigger, config, poster, thread, report, label)
        if config.strategy.airmass_plots:
            _airmass_timing(trigger, config, poster, thread, report, label)

    report.elapsed_s = time.monotonic() - started
    return report


def _order_with_onering(trigger, config, poster, thread, report, label) -> None:
    """Stage 3: OneRing plans, their GIFs, and the summary post."""
    from ..plots.strategy import animate_plan
    from ..slackbot.blocks import build_onering_blocks

    cfg = config.onering
    if not cfg.enabled:
        return
    if not cfg.main_injector_dir:
        report.warnings.append("OneRing not run: onering.main_injector_dir is not set")
        return
    hexfile = report.out_dir / "pointings_hexfile.txt"
    try:
        report.plans = run_onering_plans(trigger, hexfile, cfg, report.out_dir, start=report.start)
    except Exception as exc:
        logger.error("OneRing failed for %s: %s", trigger.superevent_id, exc, exc_info=True)
        report.warnings.append(f"OneRing failed: {exc}")
        return
    for result in report.plans:
        if result.error:
            report.warnings.append(f"OneRing {result.name}: {result.error}")
        elif result.json_path is not None:
            report.files.append(result.json_path)

    if config.strategy.shift_to_best_window:
        _shift_to_best_windows(config, report)

    gifs = []
    if cfg.gifs and trigger.localization is not None:
        for result in report.plans:
            if not result.ok:
                continue
            title = (
                f"{trigger.superevent_id}: {result.configuration.bands}, {result.configuration.passes} pass"
                f"{'es' if result.configuration.passes > 1 else ''}, {cfg.exptime_s:g} s per band"
            )
            try:
                result.gif_path = animate_plan(
                    trigger.localization,
                    result.visits,
                    report.out_dir / f"{trigger.superevent_id}_{result.name}.gif",
                    title=title,
                    schedule=result.schedule,
                    bands=result.configuration.bands,
                )
                gifs.append(result.gif_path)
            except Exception as exc:
                logger.error("Could not animate %s: %s", result.name, exc)
                report.warnings.append(f"GIF for {result.name} failed: {exc}")
    report.plots.extend(gifs)

    blocks = build_onering_blocks(trigger, report.plans, cfg, report.out_dir)
    n_ok = sum(r.ok for r in report.plans)
    _post(
        poster,
        report,
        blocks,
        f"{trigger.superevent_id}: {n_ok} OneRing observing plans",
        gifs,
        f"{label}_onering",
        thread,
    )


def _pointing_weights(report) -> dict:
    """Each gwemopt pointing's added probability, keyed by rounded position."""
    plan = report.plan
    return {
        (round(ra % 360.0, 4), round(dec, 4)): p
        for ra, dec, p in zip(plan.ra_deg, plan.dec_deg, plan.added_prob)
    }


def _plan_timing(config, report, result) -> dict:
    """A plan's pointings, their airmass track, and its best window each night.

    The window is as long as the plan's schedule (`OneRingResult.span_s`:
    T_tot plus readouts and any waits before second passes), so a plan moved
    to it fills it exactly; without a schedule, T_tot.
    """
    from ..astro.airmass import airmass_track, best_windows

    if result.name in report.timing:
        return report.timing[result.name]
    weight_of = _pointing_weights(report)
    fields = sorted({(round(v["hex_ra"] % 360.0, 4), round(v["hex_dec"], 4)) for v in result.visits})
    track = airmass_track(
        [f[0] for f in fields],
        [f[1] for f in fields],
        report.start,
        days=float(config.strategy.airmass_days),
        weights=[weight_of.get(f, 0.0) for f in fields],
    )
    duration = result.span_s or result.total_s
    windows = best_windows(track, duration, config.strategy.window_sun_alt_deg) if duration else None
    report.timing[result.name] = {"fields": fields, "track": track, "windows": windows}
    return report.timing[result.name]


def _shift_to_best_windows(config, report) -> None:
    """Move each plan to start at its best window on the night it is for.

    Plans whose night has no window it fits in keep OneRing's timing.
    """
    shifted = False
    for result in report.plans:
        window = result.window
        if not result.ok or window is None:
            continue
        try:
            windows = _plan_timing(config, report, result)["windows"] or []
        except Exception as exc:
            logger.error("Timing %s failed: %s", result.name, exc, exc_info=True)
            report.warnings.append(f"could not time {result.name}: {exc}")
            continue
        # The window on the plan's own night: the one starting nearest it.
        same_night = [w for w in windows if abs((w["start"] - window[0]).jd) < 0.5]
        if not same_night:
            continue
        best = min(same_night, key=lambda w: abs((w["start"] - window[0]).jd))
        if not best["fits"]:
            continue
        moved = result.shift_schedule(best["start"])
        shifted = shifted or bool(moved)
        logger.info("%s moved %+.0f min to its best window", result.name, moved / 60.0)
    if shifted:
        import json

        summary = report.out_dir / "strategies.json"
        summary.write_text(json.dumps([r.summary() for r in report.plans], indent=1))


def _airmass_timing(trigger, config, poster, thread, report, label) -> None:
    """Stage 4: airmass of each plan's pointings over the next nights."""
    from ..astro.airmass import airmass_track, best_times
    from ..plots.airmass import plot_airmass
    from ..slackbot.blocks import build_airmass_blocks

    days = float(config.strategy.airmass_days)
    sun_limit = config.dark_hours.sun_alt_limit_deg
    window_sun = config.strategy.window_sun_alt_deg

    # One per plan; all of gwemopt's pointings when OneRing produced none,
    # so the timing is never missing altogether (without a plan there is no
    # T_tot to schedule).
    targets = [r for r in report.plans if r.ok] or [None]

    plots, rows = [], []
    for result in targets:
        name = result.name if result is not None else "all pointings"
        window = result.window if result is not None else None
        total_s = result.total_s if result is not None else None
        try:
            if result is not None:
                timing = _plan_timing(config, report, result)
                fields, track, windows = timing["fields"], timing["track"], timing["windows"]
            else:
                weight_of = _pointing_weights(report)
                fields = sorted(weight_of)
                track = airmass_track(
                    [f[0] for f in fields],
                    [f[1] for f in fields],
                    report.start,
                    days=days,
                    weights=[weight_of[f] for f in fields],
                )
                windows = None
            if windows is not None:
                nights = [(w["start"], w["end"], w["mean"]) for w in windows]
            else:
                nights = [(track.times[i], None, value) for i, value in best_times(track, sun_limit)]
            rows.append({"name": name, "total_s": total_s, "nights": nights})
            safe = name.replace(" ", "_")
            moon = _moon_for(trigger, track.times)
            plots.append(
                plot_airmass(
                    track,
                    report.out_dir / f"{trigger.superevent_id}_{safe}_airmass.png",
                    title=(
                        f"{trigger.superevent_id} {name}: airmass of {len(fields)} DECam pointings "
                        f"from CTIO, next {days:g} days"
                        + (f"; T_tot {total_s / 3600.0:.2f} h" if total_s else "")
                    ),
                    airmass_limit=config.dark_hours.airmass_limit,
                    sun_alt_limit_deg=config.dark_hours.sun_alt_limit_deg,
                    plan_window=window,
                    windows=windows,
                    window_sun_alt_deg=window_sun,
                    moon=moon,
                )
            )
        except Exception as exc:
            logger.error("Airmass plot for %s failed: %s", name, exc, exc_info=True)
            report.warnings.append(f"airmass plot for {name} failed: {exc}")
    report.plots.extend(plots)
    if not rows:
        return
    scheduled = any(row["total_s"] for row in rows)
    blocks = build_airmass_blocks(trigger, rows, days, window_sun if scheduled else sun_limit)
    _post(
        poster,
        report,
        blocks,
        f"{trigger.superevent_id}: airmass from CTIO",
        plots,
        f"{label}_airmass",
        thread,
    )
