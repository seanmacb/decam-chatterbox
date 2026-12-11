"""Slack Block Kit message construction.

decam-chatterbox posts exactly one message per notice: everything computable
from the notice itself (and, best-effort, from a quick GraceDB chirp-mass
lookup) plus CTIO observability. There is no second stage and no follow-up
strategy -- the message answers "what is this, and can DECam even see it
tonight", and stops there.
"""

import logging
from typing import Any

import numpy as np

from ..astro.almanac import CTIO_TZ, NightEvents, format_time, moon_separation_deg
from ..astro.darkhours import DarkHoursMap
from ..astro.visibility import MAJORITY, FieldVisibility, Window
from ..config import Config
from ..links import format_link_list, gracedb_link, site_links
from ..models import Trigger
from ..priority import PriorityAssessment

__all__ = [
    "build_trigger_blocks",
    "build_airmass_animation_blocks",
    "build_failure_blocks",
    "build_pointings_blocks",
    "build_onering_blocks",
    "build_airmass_blocks",
    "plain_text_summary",
    "MAX_SECTION_CHARS",
]

logger = logging.getLogger(__name__)

#: Slack rejects section text longer than this.
MAX_SECTION_CHARS = 2900

#: DECam's usable field of view is a 2.2 deg diameter circle, about 3.0 deg^2
#: (Flaugher et al. 2015, AJ 150, 150). Used only to describe how many
#: pointings a localization's size corresponds to -- not to plan any tiling.
DECAM_FOV_DEG2 = 3.0

#: A region entirely north of this declination is poorly placed for a
#: southern site at CTIO's latitude (-30.2 deg); a fast, obvious-case flag,
#: not a substitute for the dark-hours map below it.
POORLY_PLACED_DEC_DEG = 30.0

_ALERT_TYPE_EMOJI = {
    "EARLYWARNING": ":hourglass_flowing_sand:",
    "PRELIMINARY": ":large_yellow_circle:",
    "INITIAL": ":large_blue_circle:",
    "UPDATE": ":arrows_counterclockwise:",
    "RETRACTION": ":x:",
}


def _section(text: str) -> dict[str, Any]:
    """A mrkdwn section block, truncated to Slack's limit."""
    if len(text) > MAX_SECTION_CHARS:
        text = text[: MAX_SECTION_CHARS - 3] + "..."
    return {"type": "section", "text": {"type": "mrkdwn", "text": text}}


def _context(text: str) -> dict[str, Any]:
    return {"type": "context", "elements": [{"type": "mrkdwn", "text": text[:2900]}]}


def _divider() -> dict[str, Any]:
    return {"type": "divider"}


def _fmt(value: float | None, spec: str = ".1f", suffix: str = "") -> str:
    """Format a possibly-missing number."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "unknown"
    return f"{value:{spec}}{suffix}"


def _duration(seconds: float | None) -> str:
    """Format a duration with a unit that suits its magnitude.

    Notice latency spans minutes (Preliminary) to days (Update), and a replay
    of an archived event can be months old, so a fixed unit is unreadable at
    one end or the other.
    """
    if seconds is None or not np.isfinite(seconds):
        return "unknown"
    seconds = float(seconds)
    sign = "-" if seconds < 0 else ""
    seconds = abs(seconds)
    if seconds < 90:
        return f"{sign}{seconds:.0f} s"
    if seconds < 5400:
        return f"{sign}{seconds / 60:.1f} min"
    if seconds < 172800:
        return f"{sign}{seconds / 3600:.1f} h"
    return f"{sign}{seconds / 86400:.1f} d"


# --------------------------------------------------------------------- header


def _plain_header(trigger: Trigger, priority: PriorityAssessment | None) -> str:
    """Plain-text header: Slack requires <= 150 chars and no emoji."""
    prefix = "" if trigger.is_real else "[NOT REAL] "
    if priority is not None and priority.is_high_priority:
        prefix += "[HIGH PRIORITY] "
    kind = "Retraction" if trigger.is_retraction else (trigger.group or "GW event")
    return f"{prefix}{trigger.superevent_id}: {kind} ({trigger.alert_type})"[:150]


def _header_blocks(trigger: Trigger, priority: PriorityAssessment | None) -> list[dict[str, Any]]:
    emoji = _ALERT_TYPE_EMOJI.get(trigger.alert_type, ":ocean:")
    marker = "" if trigger.is_real else " :warning: *NOT A REAL SUPEREVENT* (mock/MDC or test)"
    if priority is not None and priority.is_high_priority:
        marker += " :rotating_light: *HIGH PRIORITY*"
    header = f"{emoji} *Gravitational wave: {trigger.superevent_id}*{marker}"
    subtitle = f"`{trigger.alert_type}`"
    if trigger.group:
        subtitle += f" -- {trigger.group}"
        if trigger.pipeline:
            subtitle += f" / {trigger.pipeline}"
        if trigger.search:
            subtitle += f" / {trigger.search}"

    lines = [subtitle]
    instruments = ", ".join(trigger.instruments)
    if instruments:
        lines.append(f"*Instruments:* {instruments}")

    timing = []
    if trigger.event_time is not None:
        timing.append(f"Event: {format_time(trigger.event_time)}")
    if trigger.notice_latency_s is not None:
        timing.append(f"notice latency {_duration(trigger.notice_latency_s)}")
    if trigger.age_s is not None:
        timing.append(f"age {_duration(trigger.age_s)}")
    if timing:
        lines.append(" | ".join(timing))

    blocks = [
        {"type": "header", "text": {"type": "plain_text", "text": _plain_header(trigger, priority)}},
        _section(header + "\n" + "\n".join(lines)),
    ]
    if priority is not None and priority.reasons:
        blocks.append(_context("*Priority triage:* " + "; ".join(priority.reasons)))
    return blocks


def _retraction_blocks(trigger: Trigger) -> list[dict[str, Any]]:
    lines = [
        f":x: *{trigger.superevent_id} has been retracted.*",
        "Human vetting concluded this candidate is probably not astrophysical. "
        "No further information -- FAR, localization or classification -- is included in a retraction.",
    ]
    link = gracedb_link(trigger.superevent_id, trigger.gracedb_url)
    return [_section("\n".join(lines)), _context(format_link_list([("GraceDB", link)]))]


# ------------------------------------------------------------ alert specifics


def _significance_blocks(trigger: Trigger) -> list[dict[str, Any]]:
    lines = ["*Significance*"]
    far_line = f"FAR {_fmt(trigger.far_hz, '.2e', ' Hz')}"
    if trigger.inverse_far_years is not None:
        far_line += f" (1 per {trigger.inverse_far_years:,.1f} yr)"
    if trigger.significant is not None:
        far_line += "  |  " + ("*significant*" if trigger.significant else "not significant")
    lines.append(far_line)
    blocks = [_section("\n".join(lines))]

    if trigger.is_burst:
        detail = []
        if trigger.duration_s is not None:
            detail.append(f"duration {trigger.duration_s:.3g} s")
        if trigger.central_frequency_hz is not None:
            detail.append(f"central frequency {trigger.central_frequency_hz:,.0f} Hz")
        if detail:
            blocks.append(_section("*Burst parameters*\n" + ", ".join(detail)))
        return blocks

    detail = []
    most_likely = trigger.most_likely_class
    if most_likely is not None:
        detail.append(f"most likely *{most_likely[0]}* ({most_likely[1]:.0%})")
    if trigger.classification:
        detail.append(
            "classification: " + ", ".join(f"{k} {v:.0%}" for k, v in sorted(trigger.classification.items()))
        )
    if trigger.properties:
        detail.append(
            "properties: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(trigger.properties.items()))
        )
    enrichment = trigger.enrichment
    if enrichment is not None and enrichment.chirp_mass_median is not None:
        chirp = f"median chirp mass {enrichment.chirp_mass_median:.2f} Msun"
        if enrichment.chirp_mass_prob_above_44 is not None:
            chirp += f", P(>44 Msun) {enrichment.chirp_mass_prob_above_44:.0%}"
        if enrichment.source:
            chirp += f" _(from the {'alert' if enrichment.source == 'notice' else enrichment.source})_"
        detail.append(chirp)
    elif enrichment is not None and enrichment.error:
        detail.append(f"_chirp mass unavailable ({enrichment.error})_")
    if detail:
        blocks.append(_section("*Classification*\n" + "\n".join(detail)))

    coinc = trigger.external_coinc
    if coinc is not None:
        parts = [f"Candidate coincidence with {coinc.observatory or 'an external facility'}"]
        if coinc.search:
            parts.append(f" ({coinc.search})")
        if coinc.time_difference_s is not None:
            parts.append(f", {coinc.time_difference_s:+.2f} s")
        blocks.append(_context("".join(parts) + ". This message reports the GW-only localization."))
    return blocks


# ---------------------------------------------------------------- localization


def _localization_blocks(trigger: Trigger) -> list[dict[str, Any]]:
    if trigger.localization_error:
        return [_context(f":warning: {trigger.localization_error}")]
    if trigger.localization is None or trigger.geometry is None:
        return [_context(":warning: This notice carries no sky map yet.")]

    geo = trigger.geometry
    loc = trigger.localization
    lines = [f"*Localization* ({loc.credible_level:.0%} credible region)"]
    lines.append(
        f"Area {_fmt(geo.area_deg2, ',.0f', ' deg^2')}  |  "
        f"most probable position RA {_fmt(geo.peak_ra_deg, '.2f')}, Dec {_fmt(geo.peak_dec_deg, '.2f')}"
    )
    lines.append(
        f"Dec range {_fmt(geo.dec_min_deg, '.1f')} to {_fmt(geo.dec_max_deg, '.1f')} deg  |  "
        f"|b| {_fmt(geo.gal_b_abs_min_deg, '.1f')} to {_fmt(geo.gal_b_abs_max_deg, '.1f')} deg"
    )
    if trigger.distance_mean_mpc is not None:
        lines.append(
            f"Distance {trigger.distance_mean_mpc:,.0f} +/- " f"{_fmt(trigger.distance_std_mpc, ',.0f')} Mpc"
        )
    if np.isfinite(geo.area_deg2) and geo.area_deg2 > 0:
        pointings = geo.area_deg2 / DECAM_FOV_DEG2
        lines.append(
            f"_~{pointings:,.0f} DECam pointings ({DECAM_FOV_DEG2:g} deg^2 each) to tile this region._"
        )
    if np.isfinite(geo.dec_min_deg) and geo.dec_min_deg > POORLY_PLACED_DEC_DEG:
        lines.append(
            f":warning: Entire region is north of Dec +{POORLY_PLACED_DEC_DEG:g}; poorly placed for a "
            "southern site like CTIO."
        )
    return [_section("\n".join(lines))]


# ------------------------------------------------------------- observability


def _region_lines(dark_stats: dict[str, float], dark_hours: DarkHoursMap) -> list[str]:
    """How much of the credible region DECam can reach tonight.

    Probability and area are reported separately because neither implies the
    other: the densest part of a region can be up while most of its sky is
    not, or the reverse. Both are fractions of the credible region itself,
    not of the whole map, whose faint tails cover most of the sky.
    """
    level = dark_stats.get("credible_level", 0.9)
    area = dark_stats.get("region_area_deg2", float("nan"))
    lines = [
        f"*Within the {level:.0%} localization* ({_fmt(area, ',.0f', ' deg^2')}): "
        f"max {_fmt(dark_stats.get('max_hours'), '.2f', ' h')}, "
        f"mean {_fmt(dark_stats.get('mean_hours'), '.2f', ' h')}, "
        f"probability-weighted mean {_fmt(dark_stats.get('weighted_mean_hours'), '.2f', ' h')} accessible"
    ]
    probability = dark_stats.get("probability_accessible", 0.0)
    area_fraction = dark_stats.get("area_accessible", 0.0)
    lines.append(
        f"Reaches airmass < {dark_hours.airmass_limit:g} at some point during this night: "
        f"probability *{probability:.1%}*  |  area {area_fraction:.1%} "
        f"({_fmt(dark_stats.get('area_accessible_deg2'), ',.0f', ' deg^2')})"
    )
    lines.append(
        f"_Both are of the region itself, which holds "
        f"{_fmt(dark_stats.get('region_probability'), '.1%')} of the total probability, so a fully "
        "accessible region reads 100%. Both are given because neither implies the other._"
    )
    if probability == 0.0 and area_fraction == 0.0:
        lines.append(":warning: No part of the localization reaches the airmass limit during this night.")
    return lines


def _clock(t) -> str:
    """``HH:MM UTC [HH:MM Chile]``, undated: the night is stated above."""
    return f"{t.utc.strftime('%H:%M')} UTC [{format_time(t, CTIO_TZ)}]"


def _span(window: Window) -> str:
    """A window as ``start -> end (h)``, noting dusk or dawn bounds."""
    start = _clock(window.start) + (" _(dusk)_" if window.starts_at_dusk else "")
    end = _clock(window.end) + (" _(dawn)_" if window.ends_at_dawn else "")
    return f"{start}  ->  {end}  ({window.hours:.1f} h)"


def _visibility_lines(visibility: FieldVisibility) -> list[str]:
    """When the field is up, from the most probable position and from the
    credible region as a whole.

    The two answer different questions. The most probable position gives one
    clean window, which is what an observer reads first; the region says how
    much of an extended localization is reachable at once, which for a large
    GW map is often the number that matters.
    """
    lines = [
        f"*When the field is visible* (airmass < {visibility.airmass_limit:g}, altitude > "
        f"{visibility.altitude_limit_deg:.0f} deg, Sun < {visibility.sun_alt_limit_deg:g} deg; "
        f"UTC, Chile local in brackets)"
    ]

    if visibility.peak is None:
        lines.append(
            ":warning: The most probable position never reaches the airmass limit during this night."
        )
    elif visibility.peak.whole_night:
        lines.append(f"Most probable position: up all night ({visibility.peak.hours:.1f} h)")
    else:
        lines.append(f"Most probable position: {_span(visibility.peak)}")
    if visibility.peak_highest_time is not None and visibility.peak is not None:
        lines.append(
            f"Highest at {_clock(visibility.peak_highest_time)}, altitude "
            f"{visibility.peak_highest_altitude_deg:.0f} deg"
        )

    if visibility.any_part is None:
        lines.append(":warning: No part of the credible region is up at any time during this night.")
        return lines

    lines.append(f"Any part of the credible region: {_span(visibility.any_part)}")
    if visibility.most is not None:
        lines.append(f"Most of it (over {MAJORITY:.0%} of its probability): {_span(visibility.most)}")
    else:
        lines.append(f"There is no time at which over {MAJORITY:.0%} of its probability is up.")
    if visibility.best_time is not None:
        lines.append(
            f"Best at {_clock(visibility.best_time)}, with "
            f"{visibility.best_fraction:.0%} of the region's probability up"
        )
    return lines


def _observability_blocks(
    trigger: Trigger,
    events: NightEvents,
    dark_hours: DarkHoursMap,
    dark_stats: dict[str, float] | None,
    config: Config,
    visibility: FieldVisibility | None = None,
) -> list[dict[str, Any]]:
    def span(start, end, hours: float, label: str) -> str:
        return (
            f"{label}: {format_time(start)} [{format_time(start, CTIO_TZ)}]"
            f"  ->  {format_time(end)} [{format_time(end, CTIO_TZ)}]"
            f"  ({hours:.2f} h)"
        )

    sun_lines = [
        f"*Night of {events.day_obs}* (times UTC, local Chile in brackets)",
        f"Sunset {format_time(events.sunset)} [{format_time(events.sunset, CTIO_TZ)}]  ->  "
        f"sunrise {format_time(events.sunrise)} [{format_time(events.sunrise, CTIO_TZ)}]",
        span(events.sun_n12_setting, events.sun_n12_rising, events.night_length_hours, "Sun < -12 deg"),
        span(events.sun_n18_setting, events.sun_n18_rising, events.dark_length_hours, "Sun < -18 deg"),
    ]

    moon_lines = [
        f"*Moon:* {events.moon_illumination:.0%} illuminated",
        f"Moonrise {format_time(events.moonrise)} [{format_time(events.moonrise, CTIO_TZ)}]  |  "
        f"moonset {format_time(events.moonset)} [{format_time(events.moonset, CTIO_TZ)}]",
    ]
    if events.moonrise is None and events.moonset is None:
        moon_lines.append("_The Moon neither rises nor sets during this night._")
    if trigger.geometry is not None:
        moon_sep = moon_separation_deg(trigger.geometry.peak_ra_deg, trigger.geometry.peak_dec_deg, events)
        moon_lines.append(f"Separation from most probable position: {_fmt(moon_sep, '.1f', ' deg')}")

    dark_lines = [
        f"*Accessible dark hours at CTIO* (airmass < {dark_hours.airmass_limit:g}, i.e. altitude > "
        f"{dark_hours.altitude_limit_deg:.0f} deg, while Sun < {dark_hours.sun_alt_limit_deg:g} deg)",
        f"{dark_hours.window_hours:.2f} h available tonight",
    ]
    if dark_stats is not None:
        dark_lines += _region_lines(dark_stats, dark_hours)

    links = site_links(config.links)
    blocks = [
        _section("\n".join(sun_lines)),
        _section("\n".join(moon_lines)),
        _section("\n".join(dark_lines)),
    ]
    if visibility is not None:
        blocks.append(_section("\n".join(_visibility_lines(visibility))))
    if links:
        blocks.append(_section("*Site conditions*\n" + format_link_list(links)))
    return blocks


# -------------------------------------------------------------------- public


def _template_blocks(templates) -> list[dict[str, Any]]:
    """Per-band share of the 50% and 90% probability on pre-event exposures."""
    lines = [f"*DECam template coverage* (exposures from nights before {templates.cutoff_nite})"]
    for band in templates.bands:
        p50 = band.prob_covered.get(0.5, 0.0)
        p90 = band.prob_covered.get(0.9, 0.0)
        lines.append(
            f"`{band.band}` {p50:.0%} of the 50% / {p90:.0%} of the 90% probability ({band.n_exposures} exp.)"
        )
    return [_section("\n".join(lines)), _context(f"From {templates.catalog}, counting DECam's CCD layout.")]


def build_trigger_blocks(
    trigger: Trigger,
    events: NightEvents | None,
    dark_hours: DarkHoursMap | None,
    dark_stats: dict[str, float] | None,
    config: Config,
    priority: PriorityAssessment | None = None,
    templates=None,
    visibility: FieldVisibility | None = None,
) -> list[dict[str, Any]]:
    """Build the Block Kit payload for a notice.

    Parameters
    ----------
    trigger : `Trigger`
        The decoded (and possibly chirp-mass-enriched) trigger.
    events : `NightEvents`, optional
        Sun and Moon events for the relevant night. None for a retraction.
    dark_hours : `DarkHoursMap`, optional
        Accessible dark hours map. None for a retraction.
    dark_stats : `dict`, optional
        Output of `decam_chatterbox.plots.darkhours.region_hours_summary`,
        when a localization was available.
    config : `Config`
        Configuration, for links.
    priority : `PriorityAssessment`, optional
        Output of `decam_chatterbox.priority.assess_priority`. Adds a
        high-priority badge to the header and a "why" line beneath it when
        given; omitted entirely when None.
    templates : `decam_chatterbox.astro.templates.TemplateCoverage`, optional
        Pre-event DECam template coverage, per band.
    visibility : `FieldVisibility`, optional
        When the field is up during the night, from
        `decam_chatterbox.astro.visibility.field_visibility`. That section is
        omitted when None.

    Returns
    -------
    blocks : `list` [`dict`]
    """
    blocks: list[dict[str, Any]] = []
    blocks += _header_blocks(trigger, priority)
    blocks.append(_divider())

    if trigger.is_retraction:
        blocks += _retraction_blocks(trigger)
        return blocks

    blocks += _significance_blocks(trigger)
    blocks.append(_divider())
    blocks += _localization_blocks(trigger)
    if events is not None and dark_hours is not None:
        blocks.append(_divider())
        blocks += _observability_blocks(trigger, events, dark_hours, dark_stats, config, visibility)
    if templates is not None and templates.bands:
        blocks.append(_divider())
        blocks += _template_blocks(templates)

    footer = []
    if trigger.localization is not None:
        footer.append(f"Localization source: {trigger.localization.provenance}.")
    footer.append(f"Notice created {trigger.time_created}.")
    footer.append(
        "This message reports the alert as received. An observing strategy, when one is run for this "
        "event, follows in this thread."
    )
    link = gracedb_link(trigger.superevent_id, trigger.gracedb_url)
    footer.append(format_link_list([("GraceDB", link)]))
    blocks.append(_context(" ".join(footer)))

    # Slack caps a message at 50 blocks.
    if len(blocks) > 50:
        logger.warning("Trimming %d blocks to Slack's limit of 50", len(blocks))
        blocks = blocks[:49] + [_context("_Message truncated._")]
    return blocks


def build_pointings_blocks(trigger: Trigger, plan, out_dir) -> list[dict[str, Any]]:
    """The thread reply listing the DECam pointings chosen for a trigger.

    Parameters
    ----------
    trigger : `Trigger`
        The notice the plan is for.
    plan : `decam_chatterbox.strategy.pointings.PointingPlan`
        The chosen fields.
    out_dir : `pathlib.Path`
        Where the plan was saved, quoted so it can be found on disk.

    Returns
    -------
    blocks : `list` [`dict`]
    """
    lines = [
        f":telescope: *Observing strategy for {trigger.superevent_id}* (`{trigger.alert_type}`)",
        f"*{plan.n_pointings} DECam pointings* chosen with gwemopt (DECam tessellation"
        f"{', CCD footprint with chip gaps' if plan.chip_gaps else ''}), covering "
        f"*{plan.covered_prob:.1%}* of the localization probability "
        f"(target {plan.credible_level:.0%}).",
    ]
    if not plan.reached_target:
        why = []
        if plan.unreachable_prob > 0.01:
            why.append(
                f"{plan.unreachable_prob:.0%} of the probability is north of Dec {plan.max_dec_deg:+.0f}"
            )
        else:
            why.append("strategy.max_pointings was reached")
        lines.append(f":warning: Target not reached: {'; '.join(why)}.")
    if plan.n_pointings:
        top = ", ".join(f"({ra:.2f}, {dec:+.2f})" for ra, dec in list(zip(plan.ra_deg, plan.dec_deg))[:5])
        more = " ..." if plan.n_pointings > 5 else ""
        lines.append(f"Highest-probability fields (RA, Dec): {top}{more}")
    blocks = [_section("\n".join(lines))]
    blocks.append(
        _context(
            f"Selection order is most new probability first, not an observing order. "
            f"Saved to `{out_dir}`. Proposed automatically; check it before sending anything to the "
            "telescope."
        )
    )
    return blocks


def build_onering_blocks(trigger: Trigger, results, config, out_dir) -> list[dict[str, Any]]:
    """The thread reply summarizing every OneRing plan.

    Parameters
    ----------
    trigger : `Trigger`
        The notice the plans are for.
    results : `list` [`decam_chatterbox.strategy.onering.OneRingResult`]
        One per band/pass configuration, failures included.
    config : `decam_chatterbox.config.OneRingConfig`
        For the exposure time and dither.
    out_dir : `pathlib.Path`
        Where the plans were saved.

    Returns
    -------
    blocks : `list` [`dict`]
    """
    ok = [r for r in results if r.ok]
    lines = [
        f":world_map: *OneRing observing plans for {trigger.superevent_id}*: {len(ok)} of {len(results)} "
        f"configurations, {config.exptime_s:g} s per band, second pass dithered by "
        f"({config.dither_deg[0]:g}, {config.dither_deg[1]:g}) deg."
    ]
    if ok:
        header = f"{'plan':<12} {'fields':>6} {'expos':>5} {'hours':>5} {'P(loc)':>6}  window (UTC)"
        rows = [header]
        for r in ok:
            window = r.window
            span = f"{window[0].strftime('%m-%d %H:%M')}-{window[1].strftime('%H:%M')}" if window else "--"
            prob = f"{r.local_prob:.0%}" if r.local_prob is not None else "--"
            rows.append(
                f"{r.name:<12} {r.n_pointings:>6} {len(r.exposures):>5} {r.hours:>5.1f} {prob:>6}  {span}"
            )
        lines.append("```" + "\n".join(rows) + "```")
        capped = {
            round(r.prob_outer, 3)
            for r in ok
            if r.prob_outer is not None and r.prob_outer < config.prob_outer - 1e-6
        }
        if capped:
            lines.append(
                f"OneRing's outer probability level was capped at {min(capped):.0%}: the gwemopt pointings "
                "cover no more than that by OneRing's own measure."
            )
    failed = [r for r in results if not r.ok]
    if failed:
        lines.append("*Not planned:* " + "; ".join(f"{r.name}: {r.error or 'no visits'}" for r in failed[:6]))
    blocks = [_section("\n".join(lines))]
    blocks.append(
        _context(
            "P(loc) is the localization probability OneRing reports the plan covers. Hours are open-shutter "
            f"time. One CTIO JSON per plan, plus strategies.json, saved to `{out_dir}`. Animated GIFs follow."
        )
    )
    return blocks


def build_airmass_blocks(
    trigger: Trigger, rows, days: float, sun_alt_limit_deg: float
) -> list[dict[str, Any]]:
    """The thread reply with the best time to observe each plan, per night.

    Parameters
    ----------
    trigger : `Trigger`
        The notice the plans are for.
    rows : `list` [`tuple`]
        Per plan: its name, and a list with, per night, the time
        (`~astropy.time.Time`) of lowest median airmass and that airmass.
    days : `float`
        Length of the window plotted.
    sun_alt_limit_deg : `float`
        Sun altitude defining night.

    Returns
    -------
    blocks : `list` [`dict`]
    """
    lines = [
        f":clock3: *Airmass from CTIO for {trigger.superevent_id}*, next {days:g} days: best time each night "
        f"(lowest median airmass of the plan's pointings, Sun below {sun_alt_limit_deg:g} deg)."
    ]
    table = []
    for name, nights in rows:
        cells = [f"{when.utc.strftime('%m-%d %H:%M')} X={value:.2f}" for when, value in nights] or [
            "not observable"
        ]
        table.append(f"{name:<12} " + "  |  ".join(cells))
    lines.append("```" + "\n".join(table) + "```")
    blocks = [_section("\n".join(lines))]
    blocks.append(
        _context("Times in UTC. One plot per plan follows; the shaded orange span is OneRing's plan.")
    )
    return blocks


def build_airmass_animation_blocks(
    trigger: Trigger,
    events: NightEvents,
    mask_above: float,
    sun_alt_limit_deg: float = -12.0,
) -> list[dict[str, Any]]:
    """The caption posted with the animated airmass map of night zero.

    Parameters
    ----------
    trigger : `Trigger`
        The alert, for what the contour is.
    events : `NightEvents`
        The night animated.
    mask_above : `float`
        Airmass above which the map is masked, stated so the grey is not a
        mystery.
    sun_alt_limit_deg : `float`
        Sun altitude bounding the animated window.

    Returns
    -------
    blocks : `list` [`dict`]
    """
    from astropy.time import Time

    start, end = events.observing_window(sun_alt_limit_deg)
    first, last = Time(start, format="mjd", scale="utc"), Time(end, format="mjd", scale="utc")
    # The same contours as the dark-hours plot:
    # `decam_chatterbox.plots.style.localization_levels`.
    return [
        _section(
            f":movie_camera: *Airmass at CTIO through night zero* ({events.day_obs}) for "
            f"{trigger.superevent_id}\n"
            f"Each frame is the airmass of the whole sky at one moment, from {_clock(first)} to "
            f"{_clock(last)} (Sun below {sun_alt_limit_deg:g} deg; UTC, Chile local in brackets). "
            "Red: the localization's 50% and 90% credible regions, and its most probable position."
            f" Grey is below the horizon or above airmass {mask_above:g}."
        )
    ]


def build_failure_blocks(
    what: str,
    error: BaseException | str,
    source: str = "",
    origin: str = "",
    log_tail: str = "",
) -> list[dict[str, Any]]:
    """Blocks announcing that decam-chatterbox itself failed.

    A GW alert is time-critical, so silence is the worst outcome: an alert
    nobody hears about looks exactly like no alert at all. This says what
    broke where, in enough detail to start on it without going to the host
    first.

    Parameters
    ----------
    what : `str`
        What was being attempted, as a phrase: ``"handling an alert notice"``.
    error : `BaseException` or `str`
        The failure. An exception contributes its type as well as its message.
    source : `str`
        Event identifier, when it is known. Decoding is one of the things
        that can fail, so it often is not.
    origin : `str`
        Where the record came from -- a file path, a Kafka topic.
    log_tail : `str`
        Last lines of a relevant log, included verbatim.

    Returns
    -------
    blocks : `list` [`dict`]
    """
    if isinstance(error, BaseException):
        detail = f"{type(error).__name__}: {error}"
    else:
        detail = str(error)

    header = ":rotating_light: *decam-chatterbox failed while " + what + "*"
    lines = [header]
    if source:
        lines.append(f"Event: *{source}*")
    if origin:
        lines.append(f"Received from: `{origin}`")
    lines.append(f"```{detail[:1500]}```")
    blocks = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": (f"decam-chatterbox failure: {source}" if source else "decam-chatterbox failure")[
                    :150
                ],
            },
        },
        _section("\n".join(lines)),
    ]
    if log_tail.strip():
        blocks.append(_section("*Log tail*\n```" + log_tail.strip()[-1500:] + "```"))
    blocks.append(
        _context(
            "Posted by decam-chatterbox's own error handler, so a failed alert is not silent. "
            "The service log has the full traceback."
        )
    )
    return blocks


def plain_text_summary(trigger: Trigger, priority: PriorityAssessment | None = None) -> str:
    """Short fallback text, for notifications and refused blocks."""
    prefix = "" if trigger.is_real else "[NOT REAL] "
    if priority is not None and priority.is_high_priority:
        prefix += "[HIGH PRIORITY] "
    if trigger.is_retraction:
        return f"{prefix}{trigger.superevent_id}: RETRACTED"
    area = f"{trigger.geometry.area_deg2:,.0f} deg^2" if trigger.geometry else "no localization"
    return f"{prefix}{trigger.superevent_id} ({trigger.alert_type}): {area}"
