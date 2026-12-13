"""Configuration for the decam-chatterbox service.

Settings come from a YAML file, with a small number of environment variable
overrides for anything secret. Secrets are *never* stored in the YAML: the
config only names the environment variable to read them from.
"""

import logging
import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "Config",
    "SlackConfig",
    "CrewConfig",
    "IngestConfig",
    "DarkHoursConfig",
    "AirmassAnimationConfig",
    "EnrichConfig",
    "PriorityConfig",
    "HeartbeatConfig",
    "TemplatesConfig",
    "StrategyConfig",
    "OneRingConfig",
    "PathsConfig",
    "LinksConfig",
    "load_config",
    "DEFAULT_CONFIG_PATHS",
]

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATHS = (
    Path("config.yaml"),
    Path("~/.config/decam-chatterbox/config.yaml").expanduser(),
)


@dataclass
class CrewConfig:
    """Who a high-priority alert tells to act, as distinct from who it pings.

    `SlackConfig.mention` pages someone; this says what they are for. The
    post names the people on shift who have a job to do, and roles differ:
    the lead has the authority to make decisions about the event, and the
    other groups are told to be aware, get in contact with the lead, and wait
    for instructions rather than act on their own. The groups are Slack *user
    groups*, which follow the rota, so nobody is named personally and the
    configuration does not go stale when the shift changes.

    Inert until configured: `lead` and `notify` are empty by default, since
    which user groups exist is a property of the workspace, not of this tool.

    Notes
    -----
    A mention only notifies when it is written with the group's **ID**
    (``<!subteam^S0123>``). The handle alone is just text, so the poster looks
    IDs up from the handles with ``usergroups.list`` (scope
    ``usergroups:read``) unless `ids` supplies them, and says so loudly when it
    cannot.
    """

    #: Tag the crew. Alerts that are not a real superevent are never tagged.
    enabled: bool = True
    #: User group handle (without the ``@``) that holds decision authority.
    lead: str = ""
    #: What the lead is called in the message.
    lead_role: str = "ToO lead"
    #: User group handles told to be aware, contact the lead, and wait.
    notify: list[str] = field(default_factory=list)
    #: ``{handle: "S0123ABCD"}``. Skips the lookup, which is also the only way
    #: to tag when the bot token lacks ``usergroups:read``.
    ids: dict[str, str] = field(default_factory=dict)
    #: Do not tag for an event older than this many hours when the bot sees
    #: it. A replay of an archived alert, or a Kafka consumer catching up
    #: after a restart, would otherwise tell the shift that a long-gone event
    #: needs a decision. ``0`` tags regardless of age.
    max_age_hours: float = 24.0
    #: Tag only for an alert `PriorityConfig` flags as high priority -- the
    #: same rule `SlackConfig.mention` follows -- so a routine BBH detection
    #: does not call anybody to action. False tags on every real alert.
    only_high_priority: bool = True

    def handles(self) -> list[str]:
        """Every group the post mentions, lead first, without duplicates."""
        seen: list[str] = []
        for handle in [self.lead, *self.notify]:
            handle = handle.strip().lstrip("@")
            if handle and handle not in seen:
                seen.append(handle)
        return seen


@dataclass
class SlackConfig:
    """Slack destination and credentials.

    A bot token is required rather than an incoming webhook because incoming
    webhooks cannot upload files, and every post carries the dark-hours plot.
    """

    bot_token_env: str = "SLACK_BOT_TOKEN"
    channel: str = "#decam-gw-alerts"
    #: Channel used for alerts that are not real superevents (mock/MDC or
    #: test). Falls back to `channel` when empty, in which case they are
    #: still visibly marked in the message itself.
    test_channel: str = ""
    #: Every real and mock alert still posts to `channel` regardless of
    #: `PriorityConfig`; this is an *additional* post, so a high-priority
    #: alert is never missed for being buried in a busier channel. Empty
    #: disables cross-posting.
    urgent_channel: str = ""
    #: Where `HeartbeatConfig` posts go, and the shutdown notice. Falls back
    #: to `channel` when empty. A separate channel keeps routine "still
    #: running" noise out of the one people actually watch for alerts.
    heartbeat_channel: str = ""
    username: str = "decam-chatterbox"
    icon_emoji: str = ":ocean:"
    #: Slack user/group IDs to mention, e.g. ["!subteam^S123"]. Included only
    #: on the `urgent_channel` cross-post of a high-priority real alert -- see
    #: `PriorityConfig` -- not on every post, so the people it pages are not
    #: paged for a routine BBH detection.
    mention: list[str] = field(default_factory=list)
    #: The shift crew a high-priority alert tells to act; see `CrewConfig`.
    crew: CrewConfig = field(default_factory=CrewConfig)


@dataclass
class IngestConfig:
    """Where LVK alert notices are read from.

    ``kind`` selects the transport:

    - ``scimma``: subscribe to ``igwn.gwalert`` on SCIMMA's Hopskotch broker
      with hop-client. This is the default and the one live monitoring path.
    - ``files``: watch a directory for ``.json``/``.avro`` notice files, so
      an alert saved by hand (or by
      `decam_chatterbox.ingest.decode.load_record_file` via some other
      pipeline) can be picked up without Kafka access.
    - ``replay``: read explicit paths once, then stop (used by the CLI).
    """

    kind: str = "scimma"
    #: hop URL. Authentication is delegated entirely to hop-client's own
    #: ``~/.config/hop/auth.toml``, set up with ``hop auth add`` -- see the
    #: README for the SCIMMA account and topic-subscription steps.
    hop_url: str = "kafka://kafka.scimma.org/igwn.gwalert"
    #: Consumer group. Empty derives one from the credential in
    #: ``~/.config/hop/auth.toml`` (``{username}-decam-chatterbox``): SCIMMA's
    #: Kafka ACLs only authorize a consumer group matching the credential's
    #: own username, so an arbitrary fixed string here fails at connect time
    #: with ``GROUP_AUTHORIZATION_FAILED``. Keeping it stable across restarts
    #: (rather than a new random one each time) is what lets Kafka remember
    #: the offset, so a restart does not re-deliver every alert.
    hop_group_id: str = ""
    #: Directory watched by the ``files`` source.
    watch_dir: str = "~/.decam-chatterbox/incoming"
    #: Seconds between directory scans.
    poll_interval_s: float = 2.0
    #: Process notices whose superevent_id is not a real ("S...") superevent,
    #: i.e. the hourly mock/MDC alert both GCN and SCIMMA send, or an
    #: internal ("T...") test event. When True (the default) they are still
    #: posted, routed to `SlackConfig.test_channel` and visibly marked, which
    #: is the easiest way to confirm the whole pipeline works without waiting
    #: for a real gravitational-wave candidate. Set False to drop them.
    allow_mock: bool = True


@dataclass
class DarkHoursConfig:
    """Parameters for the accessible-dark-hours map at CTIO.

    ``sun_alt_limit_deg`` of -12 and ``airmass_limit`` of 2 give hours per
    pixel with airmass < 2 while the Sun is below -12 degrees, the usual
    definition of "the night's useful dark time".
    """

    nside: int = 64
    step_minutes: float = 5.0
    airmass_limit: float = 2.0
    sun_alt_limit_deg: float = -12.0
    #: Optionally exclude pixels close to the Moon. ``0`` disables the cut.
    moon_avoidance_deg: float = 0.0


@dataclass
class AirmassAnimationConfig:
    """The animated airmass map of night zero posted under each alert.

    It is posted in the alert's thread after the first post, not with it: a
    night is dozens of frames and takes tens of seconds to render, which the
    first post cannot afford.
    """

    enabled: bool = True
    #: Airmass above which the map is masked to NaN (drawn grey) rather than
    #: coloured.
    mask_above: float = 3.8
    #: Minutes between frames. 10 gives about 70 frames for a winter night.
    step_minutes: float = 10.0
    fps: int = 8
    #: Frame resolution; a GIF this size stays under a few MB.
    dpi: int = 80
    #: How long ``serve`` waits, once stopping, for an animation still being
    #: rendered or posted, after the shutdown notice has gone out. Keep it
    #: below a service manager's stop timeout (systemd's ``TimeoutStopSec``),
    #: which otherwise kills the process mid-wait.
    shutdown_wait_s: float = 30.0
    #: Radius of the avoidance zone drawn around the Moon, degrees; 0 for
    #: none.
    moon_avoid_deg: float = 30.0


@dataclass
class HostsConfig:
    """Host-galaxy candidates for each alert, ranked with ``gwhost``.

    ``gwhost`` (LSSTDESC/Cat_NERSC_LSDB) queries a galaxy catalogue inside
    the localization through LSDB and ranks the galaxies by the posterior
    probability per unit volume at each one (its 3D localization),
    multiplied by `weights`. Catalogue queries take minutes, so the ranking
    runs in the background and is posted in the alert's thread when done.
    """

    enabled: bool = True
    #: A catalogue ``gwhost catalogs`` lists: ``regalade`` (stellar masses
    #: for 88%), ``glade+``, ...
    catalog: str = "regalade"
    #: A HATS copy of the catalogue (local or https), much faster than the
    #: default VizieR cone search; with `margin_cache` if it is separate.
    catalog_path: str = ""
    margin_cache: str = ""
    #: VizieR mirror; empty uses gwhost's default (or $GWHOST_VIZIER_SERVER).
    vizier_server: str = ""
    #: Host-prior weights multiplied into the ranking, as ``gwhost rank
    #: --weight`` takes them. ``mass`` is linear stellar mass.
    weights: list[str] = field(default_factory=lambda: ["mass"])
    #: Sky credible region searched.
    credible_level: float = 0.9
    #: Galaxies in the ranked chart and on the sky plot.
    top_plot: int = 50
    #: Of those, how many are named on the sky plot.
    label_top: int = 10
    #: Galaxies listed in the thread (and in the attached CSV).
    top_list: int = 500
    #: Skip localizations whose credible region is larger than this, deg^2:
    #: the catalogue query grows with the area.
    max_area_deg2: float = 2000.0


@dataclass
class EnrichConfig:
    """Optional GraceDB supplement: the binned chirp-mass estimate.

    Everything else this tool reports comes from the notice itself. This is
    best-effort and strictly time-bounded, and runs concurrently with the
    almanac and dark-hours work so it does not add to the critical path.
    """

    gracedb: bool = True
    gracedb_service_url: str = "https://gracedb.ligo.org/api/"
    timeout_s: float = 5.0


@dataclass
class PriorityConfig:
    """Thresholds for flagging a real alert as high priority.

    These never change *what* gets posted -- every real and mock alert still
    reaches `SlackConfig.channel` regardless. They control only the visible
    priority badge on the message, whether `SlackConfig.mention` is included,
    and whether the alert is also cross-posted to `SlackConfig.urgent_channel`.

    An alert is high priority when every applicable threshold below is met.
    "Applicable" matters for classification: a Burst event carries no
    BNS/NSBH/BBH/Terrestrial classification at all, so that one criterion is
    exempted for it rather than automatically failing it. A retraction, and
    anything that is not a real superevent (`Trigger.is_real`), is never
    high priority.
    """

    enabled: bool = True
    #: Maximum false-alarm rate, in Hz. 3.17e-8 Hz is "about 1 per year", the
    #: threshold chatterbox's own Rubin gold/silver GW classes use.
    max_far_hz: float = 3.17e-8
    #: Maximum 90% credible area, in deg^2.
    max_area_deg2: float = 500.0
    #: Minimum p(BNS) + p(NSBH): a merger likely to involve a neutron star,
    #: and so plausibly EM-bright. Exempted for Burst events, which publish
    #: no classification.
    min_ns_classification: float = 0.5


@dataclass
class HeartbeatConfig:
    """A periodic "I'm still running" post, for the ``serve`` command only.

    A failure only posts when something raises; a hung process, or a broker
    that has quietly stopped delivering without erroring, would otherwise say
    nothing at all -- indistinguishable from a quiet night with no alerts.
    This exists to rule that out.
    """

    enabled: bool = True
    #: Seconds between posts. 3600 is hourly.
    interval_s: float = 3600.0


@dataclass
class TemplatesConfig:
    """Existing DECam template coverage of the localization.

    Templates are DECam exposures from before the event, from an exposure
    list CSV (DELVE DR3's by default; see
    `decam_chatterbox.astro.templates` for the columns). The coverage plot,
    one panel per band, is attached to the alert's own post.
    """

    enabled: bool = True
    #: The exposure list. A missing file skips the plot with a warning.
    catalog_path: str = "~/delve_dr3qr_combo_v10.csv"
    bands: list[str] = field(default_factory=lambda: ["g", "r", "i", "z"])
    #: Drop exposures with a lower effective-time ratio; 0 keeps them all.
    min_teff: float = 0.0
    #: Per band, footprints beyond this are drawn as a random subset (the
    #: reported coverage always uses every exposure).
    max_exposures_drawn: int = 3000


@dataclass
class StrategyConfig:
    """Automatic DECam observing strategy for an event we trigger on.

    Unlike everything else decam-chatterbox posts, a strategy is a proposal
    for what to observe, so it runs only for an alert that clears `trigger`.
    The plan is posted as a reply in the alert's own thread, and also saved
    under ``paths.work_dir/strategy/{superevent_id}/{alert_type}/``.
    ``decam-chatterbox strategy NOTICE`` runs it by hand for any notice,
    regardless of `trigger` -- the "we decided to trigger on this" path.
    """

    enabled: bool = True
    #: When to run automatically: ``high_priority`` (the alert met every
    #: `PriorityConfig` threshold), ``always`` (every alert with a
    #: localization) or ``never`` (only ever by hand, with the CLI).
    trigger: str = "high_priority"
    #: Also run for mock/MDC and test superevents (which are never high
    #: priority), to exercise the pipeline end to end on the hourly mock.
    include_mock: bool = False
    #: The credible region the pointings cover. Probability outside it does
    #: not count toward the selection.
    credible_level: float = 0.9
    #: Pointings are added until this share of the region's probability
    #: (the part south of `max_dec_deg`) is covered.
    region_fill: float = 0.99
    #: Resolution gwemopt rasterizes the skymap to for the selection.
    nside: int = 256
    #: Also report what one undithered pass images, with DECam's chip gaps
    #: uncovered. Fields are always chosen with the gaps filled, since the
    #: dithered second pass covers them.
    chip_gaps: bool = True
    #: Never choose a field north of this declination (CTIO is at -30.2 deg;
    #: +30 transits at airmass 2).
    max_dec_deg: float = 30.0
    #: Hard limit on the number of fields.
    max_pointings: int = 500
    #: In `serve`, run the strategy on a background thread so the next alert
    #: is not held up behind it.
    background: bool = True
    #: Post, after the plans, the airmass of each plan's pointings from CTIO
    #: over the next `airmass_days` days, with the best time each night.
    airmass_plots: bool = True
    airmass_days: float = 3.0
    #: The best window each night to take a whole plan must have the Sun
    #: below this throughout (astronomical twilight by default).
    window_sun_alt_deg: float = -18.0
    #: Move each plan to start at its best window on its night, rather than
    #: when OneRing started it (as early as the pointings were usable). The
    #: order and spacing of its exposures are kept; the GIFs, the plans post
    #: and the airmass plots show the moved times.
    shift_to_best_window: bool = True


@dataclass
class OneRingConfig:
    """Ordering the strategy's pointings with Main-Injector's OneRing.

    OneRing (``Main-Injector/python/OneRing.py``) runs in its own Python
    environment -- it needs Main-Injector's modules, ``pyslalib``, ``pandas``
    and the files under Main-Injector's ``data/`` -- so it is started as a
    separate process with `python`, once per band/pass configuration, on the
    pointings gwemopt chose. Its call to the DESGW website API is suppressed.
    """

    enabled: bool = True
    #: Root of a Main-Injector checkout (the directory holding ``python/``
    #: and ``data/``). Empty disables OneRing: the pointings are still posted.
    main_injector_dir: str = ""
    #: Interpreter of the environment Main-Injector runs in.
    python: str = "python3"
    #: ``$DATA_DIR`` for OneRing. Empty means ``{main_injector_dir}/data``.
    data_dir: str = ""
    #: Band sets to plan for. The first band of a set is its priority band.
    bands: list[str] = field(default_factory=lambda: ["griz", "gri", "gi", "gr", "ri", "iz", "riz"])
    #: The order of a plan's exposures:
    #:
    #: ``band``
    #:     Band by band. First pass 1 at every pointing in the first band,
    #:     then pass 1 in each further band, then pass 2 the same way. So
    #:     one band's full pass comes first, then colours, then second
    #:     passes, and a night cut short loses the least important exposures.
    #: ``visit``
    #:     Pointing by pointing: every band at one pointing before moving on,
    #:     for near-simultaneous colours.
    order: str = "band"
    #: Numbers of passes to plan for. A second pass revisits each pointing
    #: at `dither_deg`, at least three minutes after the first.
    passes: list[int] = field(default_factory=lambda: [1, 2])
    #: Exposure time per band, seconds.
    exptime_s: float = 90.0
    #: Second-pass offset (RA, Dec), degrees -- OneRing's own value.
    dither_deg: list[float] = field(default_factory=lambda: [0.06389, 0.287436])
    #: How the second pass is offset:
    #:
    #: ``optimize``
    #:     Keep the size of `dither_deg` but scan every direction (1 deg
    #:     apart, along x, along y and all between, in the focal plane) and
    #:     take the one whose CCDs image the most of the first pass's chip
    #:     gaps (`decam_chatterbox.astro.decam.best_dither`).
    #: ``fixed``
    #:     `dither_deg` as given, in RA and Dec.
    dither_mode: str = "optimize"
    #: OneRing's inner and outer probability levels. The outer one is capped
    #: at what the gwemopt pointings actually cover.
    prob_inner: float = 0.5
    prob_outer: float = 0.9
    #: HEALPix resolution OneRing works at.
    resolution: int = 64
    #: Readout after every exposure, seconds.
    readout_s: float = 20.6
    #: One filter change, seconds; also counted in each plan's total time.
    filter_change_s: float = 10.0
    #: Telescope slews: `slew_s` seconds per `slew_deg` degrees, pro rata.
    #: With the exposures and filter changes, these give each plan's total
    #: observing time, T_tot, used to find the best time to start it.
    slew_s: float = 17.0
    slew_deg: float = 2.0
    #: Written into every exposure of the CTIO JSON.
    propid: str = "propid"
    program: str = "des gw"
    #: OneRing runs at once, and how long one may take.
    max_workers: int = 4
    timeout_s: float = 1800.0
    #: Post an animated GIF of each plan over the localization.
    gifs: bool = True


@dataclass
class PathsConfig:
    """Filesystem locations for runtime state."""

    work_dir: str = "~/.decam-chatterbox/work"


@dataclass
class LinksConfig:
    """Permalinks included in every post.

    Everything here is config-driven so the set can change without touching
    code; the defaults are a starting point, not an authoritative source.
    """

    weather: str = "https://www.windy.com/-30.165/-70.815?waves,-30.165,-70.815,9"
    seeing: str = "https://noirlab.edu/science/observing-noirlab/weather-webcams/cerro-tololo"
    almanac: str = ""
    observatory_status: str = ""
    extra: dict[str, str] = field(default_factory=dict)


@dataclass
class Config:
    """Top-level decam-chatterbox configuration."""

    #: Informational only -- CTIO is this tool's one site -- but named here
    #: rather than left implicit, since every post says where it thinks it is.
    site: str = "ctio"
    slack: SlackConfig = field(default_factory=SlackConfig)
    ingest: IngestConfig = field(default_factory=IngestConfig)
    dark_hours: DarkHoursConfig = field(default_factory=DarkHoursConfig)
    airmass_animation: AirmassAnimationConfig = field(default_factory=AirmassAnimationConfig)
    hosts: HostsConfig = field(default_factory=HostsConfig)
    enrich: EnrichConfig = field(default_factory=EnrichConfig)
    priority: PriorityConfig = field(default_factory=PriorityConfig)
    heartbeat: HeartbeatConfig = field(default_factory=HeartbeatConfig)
    templates: TemplatesConfig = field(default_factory=TemplatesConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    onering: OneRingConfig = field(default_factory=OneRingConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    links: LinksConfig = field(default_factory=LinksConfig)

    @property
    def slack_token(self) -> str | None:
        """Bot token from the environment, or None when unset.

        Returns
        -------
        token : `str` or None
            When None, callers should degrade to writing output locally rather
            than failing -- that is what makes the pipeline testable offline.
        """
        return os.environ.get(self.slack.bot_token_env) or None


def _from_mapping(cls: type, data: Any) -> Any:
    """Recursively build a nested dataclass from plain YAML mappings.

    Unknown keys are reported and ignored rather than silently dropped, since
    a typo in a config key would otherwise look like the setting had no
    effect.
    """
    if not is_dataclass(cls) or not isinstance(data, dict):
        return data
    known = {f.name: f for f in fields(cls)}
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        name = key.replace("-", "_")
        if name not in known:
            logger.warning("Ignoring unknown config key %r for %s", key, cls.__name__)
            continue
        kwargs[name] = _from_mapping(known[name].type, value)
    return cls(**kwargs)


def load_config(path: str | Path | None = None) -> Config:
    """Load configuration from YAML, falling back to defaults.

    Parameters
    ----------
    path : `str`, `pathlib.Path`, or None
        Explicit config file. When None, the first readable entry of
        `DEFAULT_CONFIG_PATHS` is used; if none exist, defaults are returned.

    Returns
    -------
    config : `Config`
    """
    candidates = [Path(path)] if path is not None else list(DEFAULT_CONFIG_PATHS)
    for candidate in candidates:
        candidate = candidate.expanduser()
        if not candidate.is_file():
            continue
        logger.info("Loading configuration from %s", candidate)
        with open(candidate) as f:
            data = yaml.safe_load(f) or {}
        return _from_mapping(Config, data)

    if path is not None:
        raise FileNotFoundError(f"Config file not found: {path}")
    logger.info("No config file found; using defaults")
    return Config()
