# decam-chatterbox

Low-latency Slack reporting of gravitational-wave alerts for DECam.

This is a sibling of [chatterbox](https://github.com/lsst-so/chatterbox), which
does the same job for Rubin. It deliberately covers less ground: chatterbox
decodes a Rubin ToO producer's *derived* record and then launches a scheduler
simulation to say what Rubin will actually observe. decam-chatterbox decodes
the LIGO/Virgo/KAGRA (LVK) alert notice itself -- there is no producer in
front of it -- and stops after answering "what is this, and can DECam even
see it tonight" -- and then, only for an event we decide to trigger on,
proposes DECam pointings for it (see [Observing strategy](#observing-strategy)).

## What it posts

**One message per notice** (typically a few seconds, dominated by rendering
the dark-hours plot), plus an animation in its thread (see below):

- **What the notice says**: alert type (`PRELIMINARY`/`INITIAL`/`UPDATE`/
  `RETRACTION`/`EARLYWARNING`), FAR and significance, CBC classification
  (BNS/NSBH/BBH/Terrestrial) and properties (HasNS/HasRemnant/HasMassGap/
  HasSSM), or duration and central frequency for a Burst event. A retraction
  gets a short message of its own: human vetting concluded the candidate is
  probably not astrophysical, and the notice carries nothing else.
- **The localization**, decoded from the multi-order sky map every notice
  (other than a retraction) carries inline: 90% area, centroid, declination
  and Galactic-latitude range, distance, and how many DECam pointings
  (3 deg^2 each) the area corresponds to -- stated only to describe the
  region's size, not as a tiling plan.
- **Sun and Moon statistics** for the relevant night at CTIO: sunset/sunrise,
  the -12 deg and -18 deg crossings, moonrise/moonset, illumination, and the
  Moon's separation from the localization centroid. In UTC and Chile local
  time.
- **When the field is visible**: the window during the night in which the
  localization is above the airmass limit, in UTC with Chile local beside it.
  Given for the most probable position (with when it is highest), for *any
  part* of the 90% credible region, and for *most of it* (over half its
  probability), plus the moment the largest share is up. A window cut off by
  the Sun crossing -12 deg rather than by the field setting is marked
  `(dusk)` or `(dawn)`, since "until 09:24" means something else when that is
  just the end of the night. It uses the dark-hours map's own limits and the
  same altitude calculation, so the hours there and the times here cannot
  disagree. Only the credible region counts: the faint probability a real
  skymap has across the rest of the sky does not make a field "visible".
- **Weather and site links** for Cerro Tololo.
- **Localization contour over accessible dark hours**: a full-sky map coloured
  by hours per pixel with airmass < 2 while the Sun is below -12 deg, with the
  localization drawn on top.
- **What DECam can reach inside the 90% localization tonight**, separately
  as **probability** and as **area** (% and deg^2): the share of the region
  that reaches airmass < 2 at any point during the night, plus the max, mean
  and probability-weighted mean accessible hours there. Both are reported
  because neither implies the other: a region can be half accessible by area
  while almost none of its probability ever rises, or the reverse (a real, if
  unlucky, example is in `tests/data/samples` -- see below). See
  [Coverage of the credible region](#coverage-of-the-credible-region).
- **The binned source-frame chirp mass**: a line with the median and
  P(>44 Msun), and a bar chart of every bin attached to the post (so it is in
  the channel before any observing strategy). Read from the notice's
  `event.mchirp_source` field (LVK user guide v31 onward); for older notices
  without it, fetched best-effort from GraceDB's `mchirp_source.json`.
- **Existing DECam template coverage**: one panel per band (g, r, i, z) with
  the CCDs of every pre-event DECam exposure from an exposure list
  (`templates.catalog_path`, DELVE DR3's by default) drawn over the 50% and
  90% credible regions, and the share of each region's probability that
  falls on a CCD listed per band. Coverage is computed with DECam's CCD
  layout, so chip gaps and the two dead CCDs count as uncovered. "Before the
  event" is by night: an exposure counts only if its `nite` is earlier than
  the night of the event at CTIO, since the list has no exposure times. A
  missing list skips this with a warning.
- **A high-priority triage badge**, when `PriorityConfig`'s thresholds on FAR,
  90% area and NS-classification probability are all met, with the measured
  value and threshold for each one spelled out underneath rather than left as
  a bare badge. This never changes what gets posted -- every real and mock
  alert still reaches `slack.channel` -- it only adds the badge, gates
  `slack.mention`, and controls an additional cross-post to
  `slack.urgent_channel`. See [Priority triage](#priority-triage).
- **Who on shift has to act**, straight under the header of a high-priority
  alert, once `slack.crew` names the Slack user groups: the lead is told they
  have the authority to make decisions about the event, and everyone else is
  told to be aware of it, contact the lead, and await instructions. See
  [Tagging the shift](#tagging-the-shift).

**In the alert's thread, a little later** (tens of seconds): **an animated
airmass map of night zero**. Each frame is the airmass of the whole sky at
CTIO at one moment of the first night (Sun below -12 deg), with the
localization contours and the most probable position over it; a compact
localization also gets a zoomed panel beside the all-sky one. Anything above
airmass 3.8, or below the horizon, is masked to NaN and drawn grey rather than
coloured, so a field on the horizon cannot be mistaken for one that is merely
a little worse. Each frame's title gives the time and the airmass of the most
probable position, and the Moon is drawn where it is at that moment, with its
illumination, altitude and separation from the most probable position in the
title. A dashed circle marks a 30 deg avoidance zone around the Moon
(`airmass_animation.moon_avoid_deg`, 0 for none), and the title says when the
most probable position is inside it. It uses the same altitude calculation as the dark-hours
map and the visibility windows, so all three agree. Rendering a night takes
tens of seconds, which the first post cannot afford, so it runs on a
background thread and never delays an alert; it is a GIF because Slack plays
those inline and no video encoder has to be installed. It is posted once,
under the main-channel message -- not again under a high-priority
cross-post. Switch it off with `airmass_animation.enabled: false`, or for one
run with `--no-animation`. `replay --dry-run` posts nothing and so renders
nothing.

**Then the host-galaxy candidates** (minutes the first time; see
[Host-galaxy ranking](#host-galaxy-ranking)): for an alert whose skymap has
distances, the galaxies of a catalogue (REGALADE by default) in the 90%
region, ranked with [gwhost](https://github.com/LSSTDESC/Cat_NERSC_LSDB) by 3D
localization x stellar mass. The reply lists the top 500 (rank, name, RA, Dec,
distance, log stellar mass, share of the ranking) and attaches a bar chart of
the top 50, gwhost's sky plot of the top 50 over the 50% and 90% contours, and
the top 500 as CSV with every column gwhost gives.

**And if decam-chatterbox itself fails, it says so in the channel.** An alert
nobody hears about is indistinguishable from no alert at all, so a decode
failure, a broken plot, a dead monitoring stream all get posted, naming what
was being attempted, the event id when known, and the exception. The failure
path is itself guarded, so a broken channel cannot turn one failure into two.

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[gw,scimma,slack,test]"
```

Extras and what they buy:

| Extra    | Needed for                                                        |
| -------- | ------------------------------------------------------------------ |
| `gw`     | `astroplan` (CTIO almanac), `ligo.skymap` (reading the embedded skymap, the sky projections), `ligo-gracedb` (the optional chirp-mass lookup) |
| `scimma` | the SCIMMA ingest source (`hop-client`) and reading `.avro` records (`fastavro`) |
| `strategy` | `gwemopt` (DECam pointings for the observing strategy)      |
| `slack`  | actually posting (`slack-sdk`); without it, output is local         |
| `hosts`  | the host-galaxy ranking (`lsdb`, `pyarrow`); gwhost itself comes from a checkout, see below |
| `test`   | `pytest`, `ruff`, `black`, `isort`                                  |

Without `gw`, decam-chatterbox cannot process any notice at all -- unlike
chatterbox's Rubin almanac (an optional extra there because a Rubin site
already has it installed for other reasons), CTIO observability is this
tool's whole job.

## Configure

```bash
cp config.yaml.example config.yaml
```

Then set the bot token in the environment -- it is never stored in the config:

```bash
export SLACK_BOT_TOKEN=xoxb-...
```

The token needs the `chat:write` and `files:write` scopes, plus
`usergroups:read` to [tag the shift crew](#tagging-the-shift) by handle. A bot token is
required rather than an incoming webhook because webhooks cannot upload
files, and every post carries the dark-hours plot.

## Priority triage

`priority` in `config.yaml` sets three thresholds -- an alert is high priority
when every applicable one is met:

- `max_far_hz`: false-alarm rate. Defaults to `3.17e-8` ("about 1 per year",
  the same convention chatterbox's own Rubin gold/silver GW classes use).
- `max_area_deg2`: 90% credible area. Defaults to `500`.
- `min_ns_classification`: minimum p(BNS) + p(NSBH) -- a merger likely to
  involve a neutron star, and so plausibly EM-bright. Defaults to `0.5`.
  Exempted for a Burst event, which carries no classification at all; a
  retraction and anything that is not a real superevent are never high
  priority regardless of the numbers.

This is triage, not a decision: it never changes what gets posted to
`slack.channel` -- every real and mock alert goes there either way, same as
before. What it does control:

- A `:rotating_light: HIGH PRIORITY` badge on the message, with the measured
  value and threshold for each criterion spelled out underneath (e.g. `FAR
  9.11e-14 Hz <= 3.17e-08 Hz`), so it is never a bare, unexplained flag.
- `slack.mention` is included only on a high-priority alert's cross-post (see
  next point) -- not on every post, so a routine BBH detection does not page
  anyone.
- If `slack.urgent_channel` is set, a high-priority alert is *also* posted
  there (with the mention), in addition to `slack.channel`. This is a
  cross-post, not a redirect: losing it (a rare Slack API failure) loses only
  the extra visibility, never the alert itself.

**Testing the page itself.** `test-ping` posts a clearly-marked "TEST ping --
no action needed" message that @-mentions `slack.mention`, to
`slack.urgent_channel` (or `slack.channel` if that is empty), so the on-call
path can be checked without waiting for a real high-priority alert. It really
notifies whoever is listed, so it prints who and where and asks first (skip
with `--yes`). To rehearse without paging anyone, point it at yourself:

```bash
python -m decam_chatterbox.cli test-ping --mention U0123ABCD --channel "#my-test-channel"
```

Find a user ID under *Profile -> three dots -> Copy member ID*, and a user
group's ID under *People -> User groups*. `slack.mention` and `--mention` accept
the bare ID (`S0123ABCD` or `U0123ABCD`), `!subteam^S0123ABCD`, `!here` or
`!channel`, and the `@name^S0123ABCD` form a copied group link can produce.
A bare `@name` is rejected, since Slack only renders IDs. The mention is also
rendered as a visible first block, not just carried in the notification text.

Set `priority.enabled: false` to turn the whole feature off -- no badge, no
mention, no cross-post, ever, regardless of the thresholds.

## Tagging the shift

`slack.mention` pages someone; `slack.crew` says what they are for. Directly
under the header of a high-priority alert, the post tells the people on duty
what is expected of them: the **lead** (`slack.crew.lead`, called
`slack.crew.lead_role` -- "ToO lead" by default -- in the message) is named as
the one with authority to make decisions about the event, and the groups in
`slack.crew.notify` are told to be aware of it, get in contact with the lead as
soon as possible, and await further instructions. These are Slack *user
groups*, which follow the rota, so nobody is named personally. Both are empty
by default, so nothing is tagged until they are set:

```yaml
slack:
  crew:
    lead: decam-too-lead
    notify: [decam-observers, decam-night-support]
```

The crew is tagged on the same alerts that get `slack.mention`: real, not
retracted, and high priority (see [Priority triage](#priority-triage)).
`slack.crew.only_high_priority: false` tags on every real alert instead. Two
cases are deliberately **not** tagged, and the post says which: an alert that
is not a real superevent (the hourly mock), and an event older than
`slack.crew.max_age_hours` (24 by default, so replaying an archived alert cannot
tell the shift that a long-gone event needs a decision). `slack.crew.enabled:
false` switches the whole thing off.

A Slack mention only notifies when written with the group's **ID**; the handle
typed as text looks identical and pings nobody. The bot looks the IDs up from
the handles once (`usergroups.list`, scope `usergroups:read`), or you can give
them in `slack.crew.ids` to skip the lookup. If a group cannot be resolved the
post names it in plain text and carries a visible warning that it was not
notified, and `decam-chatterbox doctor` reports the same thing before an alert
arrives.

## Observing strategy

For an event we trigger on, decam-chatterbox replies in the alert's own
thread with a proposed set of DECam pointings, and saves it under
`paths.work_dir/strategy/<superevent>/<alert type>/`:

- **Pointings cover the 90% credible region drawn on every map**
  (`strategy.credible_level`), on [gwemopt](https://github.com/skyportal/gwemopt)'s
  DECam tessellation. Fields are chosen greedily -- each step takes the
  field adding the most *not yet covered* probability -- counting **only
  probability inside the region**: a field on the contour's edge earns
  nothing for the sky just outside it, so the faint parts inside the
  contour get imaged too. Selection stops once `strategy.region_fill`
  (default 99%) of the region's probability is covered; that leaves about
  3% of a typical region's area, its faintest edge, while 1.0 fills that too
  at roughly half again as many fields. gwemopt's own schedulers are not
  used; this step decides *which* fields, not when.
- Fields are chosen with DECam's **chip gaps filled in**, since the
  dithered second pass covers them: otherwise the selection adds fields to
  chase thin gaps. The reply reports coverage of the fields' outlines, and
  separately what one undithered pass images (`strategy.chip_gaps`).
- Fields north of `strategy.max_dec_deg` (+30, airmass 2 at transit) are never
  chosen; if much of the region is up there, the reply says how much could
  not be covered, and `region_fill` applies to the rest.
- `pointings.json` holds the plan, `pointings_hexfile.txt` the same field
  centres as a two-column `RA DEC` file (Main-Injector's hex-file format), and
  the reply carries a plot of the DECam CCD footprints over the localization.

**When it runs**: `strategy.trigger` is `high_priority` by default (the alert
met every [priority](#priority-triage) threshold), or `always`, or `never`.
Mock events need `strategy.include_mock: true`. Whatever `trigger` says, it
can be run by hand for a saved notice -- the "we decided to trigger on this"
path -- optionally replying into the alert's existing thread:

```bash
python -m decam_chatterbox.cli strategy saved_notice.json --dry-run
python -m decam_chatterbox.cli strategy saved_notice.json --channel C0123456789 --thread-ts 1765400000.123456
```

**Then OneRing orders them.** Main-Injector's
[OneRing](https://github.com/SSantosLab/Main-Injector/blob/master/python/OneRing.py)
is run on those pointings (handed to it as its `hexFile`) for every band set
in `onering.bands` (default `griz, gri, gi, gr, ri, iz, riz`) times
`onering.passes` (one or two; see below for the second pass's dither), at
90 s per band over the 90% region:

- Each plan is saved as a CTIO observing-script JSON
  (`<superevent>_<bands>_<n>pass.json`, the keys the DESGW observing notebooks
  send), with `strategies.json` summarizing all of them.
- The thread gets a table of the plans (fields, exposures, open-shutter
  hours, T_tot, the probability and area each covers, and the time window)
  and an animated GIF per plan: DECam's CCD layout appearing exposure
  by exposure over the localization, one panel per band, coloured by pass.
- OneRing needs Main-Injector's own environment, so it runs as a separate
  process: set `onering.main_injector_dir` to a Main-Injector checkout and
  `onering.python` to that environment's interpreter. Its post to the DESGW
  website API is suppressed (a bot re-planning one event fourteen times must
  not do that).
- The probability column, `P(int)`, is the skymap's probability integrated
  over the area the plan images: the union of every exposure's CCDs, both
  passes with their dither, each patch of sky counted once and the chip gaps
  left out (at nside 1024, 0.06 deg pixels, fine enough to resolve them).
  `deg2` is that area. It replaces the probability OneRing reports, which is
  its own sum over the hexes and does not see the dither.
- OneRing orders the *pointings*; `onering.order` sets the order of the
  exposures in each band:
  - `band` (default) goes band by band, in the priority order of the band
    set (`griz`: g first). Pass 1 is taken at every pointing in the first
    band, then in each further band. It follows the route through the
    pointings with the least slew, going back and forth along it, and starts
    from the end nearer OneRing's first pick. Then pass 2 follows the same
    route at the dithered positions. So a complete pass in one band comes
    first, then colours, then second passes. The route is exact up to ten
    pointings and a close approximation (nearest neighbour, then 2-opt)
    above that.

    The plan is re-timed from OneRing's first visit, allowing readout,
    filter changes and slews. Each second pass waits until at least three
    minutes after the first pass of that pointing in that band. Exposures
    that would end after sunrise are left out, and those are always the
    least important ones. The reply says when that happens.
  - `visit` takes every band at one pointing before the next, for
    near-simultaneous colours. OneRing is given one visit per pointing as
    long as all its bands together, so its timing counts every exposure. The
    band order alternates between consecutive pointings (`griz`, `zirg`) to
    save filter changes.
- The second pass is offset to fill the first pass's chip gaps. With
  `onering.dither_mode: optimize` (the default) its size is that of
  `onering.dither_deg` (OneRing's `[0.06389, 0.287436]` deg, 0.29 deg). Its
  direction is chosen by scanning every direction 1 deg apart in the focal
  plane (along x, along y, and all between) and taking the one whose CCDs
  image the most of the first pass's chip gaps. The gaps are mapped at
  3 arcsec, between CCDs only: the outer edge and the dead CCDs' notches
  don't count.

  The best direction, (-0.138, -0.260) deg, images 82.6% of the gaps;
  OneRing's own direction gives 82.3%. Shifting along RA alone gives only
  27%, because it slides along the long row gaps. The offset is applied in
  the focal plane, so it is the same on the sky at every declination.
  `dither_mode: fixed` uses `dither_deg` as given, in RA and Dec.
- OneRing finds no pointings at all if its outer probability level is more
  than the pointings hold, so that level is capped at what they cover (by
  OneRing's own measure), and the reply says so.

**Finally, when to take each plan.** A last reply in the thread plots, for
each plan, the airmass of its pointings from CTIO over the next
`strategy.airmass_days` days (default 3): the probability-weighted median and
10-90% spread, nights shaded (Sun below -12 and -18 deg), the airmass limit,
and OneRing's own planned window. The Moon is on a second (right) axis: its
separation from the most probable position, solid while it is up and dotted
while it is down, and its illumination above each night. It also marks the best time each night to
take the whole plan, with its times in UTC and Chile local time. That is the
window of the plan's total observing time with the lowest mean median airmass,
with the Sun below `strategy.window_sun_alt_deg` (-18 deg, astronomical
twilight) and the pointings up throughout. The total time is

    T_tot = t_exp,tot + t_filt,tot + t_slew,tot

It is worked out from the plan's observing script:

- `t_exp,tot` is every exposure's time.
- `t_filt,tot` is `onering.filter_change_s` (10 s) for each change of band.
- `t_slew,tot` is `onering.slew_s` (17 s) for each `onering.slew_deg` (2 deg)
  of telescope motion between exposures.

The plans table gives T_tot beside the open-shutter hours. The best windows
are listed in the message as a table. Without OneRing there is no T_tot, so
one plot covers all of gwemopt's pointings and marks the lowest median airmass
each night instead.

The window is as long as the plan's schedule: T_tot plus the readouts and any
waits before second passes. OneRing is greedy and starts a plan as soon as its
pointings reach airmass 1.8. With `strategy.shift_to_best_window` (on by
default), each plan is moved to start at its best window on its night instead,
keeping the order and spacing of its exposures. The plans table, the GIFs and
the orange span on the airmass plots (labelled "plan as scheduled") all show
the moved times.

Every plan, and the alert post's own night (its airmass GIF and dark hours),
is worked out from when the notice was issued. So they always show the same
night, and a replayed notice is planned for the night it came out. Run
`strategy --now` to plan an old notice from the current time instead.

Under `serve`, the strategy runs on a background thread (`strategy.background`)
so the next alert is never held up behind it. Install the `strategy` extra
(`pip install -e ".[strategy]"`) for gwemopt.

## Host-galaxy ranking

gwhost lives in [LSSTDESC/Cat_NERSC_LSDB](https://github.com/LSSTDESC/Cat_NERSC_LSDB)
and is not on PyPI. Install it into decam-chatterbox's environment from a
checkout:

```bash
.venv/bin/pip install -e ".[hosts]"
.venv/bin/pip install --no-deps -e /path/to/Cat_NERSC_LSDB
```

`decam-chatterbox doctor` reports whether it imports. Without it the ranking
is skipped and nothing else changes.

For each alert (not retractions), on a background thread after the first
post, gwhost:

1. Reads the notice's skymap. A map without distance layers (a burst) is
   skipped, as is one whose 90% region is larger than `hosts.max_area_deg2`
   (2000 deg^2): the catalogue query grows with the area.
2. Queries the catalogue inside the region and the skymap's distance range
   through LSDB. By default that is a VizieR cone search, a few minutes for a
   region of tens of deg^2. Results are cached under `$GWHOST_CACHE`
   (`~/.cache/gwhost`), so a later update of the same event is quick. Set
   `hosts.catalog_path` (and `hosts.margin_cache`) to a HATS copy of the
   catalogue to skip VizieR, or `hosts.vizier_server` (or
   `$GWHOST_VIZIER_SERVER`) for another mirror.
3. Ranks each galaxy by the 3D posterior at it, marginalized over its own
   distance error, times `hosts.weights` (linear stellar mass by default).
   Galaxies without a mass are ranked at the median mass, and the reply says
   how many.

`P_host` is a share of the ranking: it assumes the host is in the catalogue,
so it orders the candidates rather than giving the chance that any one is the
host. The reply also says how much of the ranking the top 50 and top 500
hold.

Switch it off with `hosts.enabled: false`, or for one run with `--no-hosts`.
`serve` and `replay` wait for it, as for the animation, before exiting.

## Heartbeat and shutdown notice

Both apply only to `decam-chatterbox serve` -- a `replay` is a one-shot
inspection, not a long-running service, so neither is relevant to it.

**`heartbeat.enabled` (default true) posts a short "still running" message
every `heartbeat.interval_s` (default 3600, hourly)**, on its own background
thread so it keeps going even between alerts: uptime, the ingest source it is
watching, and how many alerts it has handled and when it last handled one.
The failure posts elsewhere in this tool only fire because something raised;
a hung process, or a SCIMMA connection that has quietly died without an
exception, would otherwise be indistinguishable from a quiet night. The
heartbeat is what rules that out. It posts to `slack.heartbeat_channel`
(falling back to `slack.channel`, including when that channel cannot be
reached).

**`serve` also posts once when it starts, and once when it stops, in the same
style.** The start post is also the immediate check on `slack.heartbeat_channel`:
a misspelled channel, or a private one the bot was never invited to (Slack
reports both as `channel_not_found`), would otherwise only show up when the
first heartbeat came due an hour later. If the heartbeat channel cannot be
posted to, the heartbeat, start and stop posts all fall back to `slack.channel`
with the Slack error attached, rather than becoming a log line nobody reads.
Fix it by inviting the bot (`/invite @<bot name>`) or by setting the channel's
ID (`C0123456789`) instead of its name.

The stop post is sent on Ctrl-C, on `SIGTERM` (`kill`, `systemctl stop`,
`docker stop`, a host shutdown) and on `SIGHUP` (a closed ssh or tmux session,
which kills a process instantly by default; a `nohup`'d process keeps ignoring
it, as the operator asked). All three are installed to behave exactly like
Ctrl-C for the duration of the run, and once the stop post has started, further
`SIGTERM`/`SIGHUP` are ignored so a host that sends both in quick succession
does not interrupt the post part-way. It is also posted when the ingest source
itself fails (which already posts as a failure -- see
[What it posts](#what-it-posts)). Both read the same status line as the
heartbeat, so the channel can tell "stopped on purpose" from "crashed" or
"hung" without cross-referencing a log.

**An airmass animation still rendering at shutdown is given a bounded time to
finish** (`airmass_animation.shutdown_wait_s`, 30 s by default), after the
stop post has gone out, since it runs on a thread that dies with the process.
Anything still running after that is abandoned and logged; a further Ctrl-C
abandons the wait at once. Keep the wait below the service manager's stop
timeout -- the `TimeoutStopSec=60` below leaves room for it.

Nothing can catch `SIGKILL` (`kill -9`), which is also what a service manager
sends when a stop takes longer than its timeout, or what the kernel's
out-of-memory killer sends. A missing stop post together with a stopped
heartbeat means one of those, or a power loss. Running under systemd gives the
most reliable stop, since it sends `SIGTERM` first and waits:

```ini
[Service]
ExecStart=/path/to/.venv/bin/python -m decam_chatterbox.cli serve
WorkingDirectory=/path/to/decam-chatterbox
Restart=on-failure
KillSignal=SIGTERM
TimeoutStopSec=60
```

## Where alerts come from

LVK alerts are distributed over Kafka in two equivalent ways: as JSON from
NASA's GCN, or as Avro from SCIMMA's Hopskotch broker. **decam-chatterbox
uses SCIMMA** (`ingest.kind: scimma`, the default), via `hop-client`:

1. Sign up for a SCIMMA account at <https://hop.scimma.org> (a GitHub or
   Google account works if your institution is not in its identity-provider
   list).
2. Create credentials at <https://my.hop.scimma.org/> and save the generated
   password -- it cannot be retrieved again later.
3. Click "Manage" next to that credential and subscribe to the `igwn.gwalert`
   topic. A fresh subscription can take up to about an hour to become usable.
4. `hop auth add` and enter that username and password. This writes
   `~/.config/hop/auth.toml`, which is the only place the credentials are
   kept -- `ingest.hop_url` in the config just names the broker and topic
   (`kafka://kafka.scimma.org/igwn.gwalert`, filled in by default since,
   unlike chatterbox's Rubin producer topic, this one is public and fixed).

`decam-chatterbox doctor` checks whether `~/.config/hop/auth.toml` exists.

**`KafkaError{code=GROUP_AUTHORIZATION_FAILED, ...}` at startup** means
SCIMMA's Kafka ACLs rejected the consumer group id, not the credential or the
topic subscription -- those fail differently (see below). SCIMMA only
authorizes a consumer group that matches your own credential's username, so
`ingest.hop_group_id` defaults to empty and is derived automatically as
`{your hop username}-decam-chatterbox`, which satisfies that rule and (unlike
leaving it to hop-client's own fallback, a fresh random suffix every time) is
stable across restarts, so Kafka still remembers the offset. This should not
come up with the default; if it does, `hop auth list` will show whether a
credential for `kafka.scimma.org` is present at all, and the log line just
above the traceback names the group id decam-chatterbox actually tried to
use.

**`TOPIC_AUTHORIZATION_FAILED`** instead means step 3 was missed or has not
propagated yet -- the credential exists but isn't subscribed to
`igwn.gwalert`, or the up-to-an-hour delay after subscribing hasn't passed.

**Real events are rare (tens to hundreds a year); mock events are not.** Both
GCN and SCIMMA send a sample alert for the mock superevent `MS181101ab` once
an hour, and GraceDB's own test infrastructure occasionally injects a `T...`
event. `Trigger.is_real` is `False` for both (checked from the
`superevent_id` prefix, which is the documented way to tell them apart: `S`
for a real superevent, `M` for mock/MDC, `T` for test). With
`ingest.allow_mock: true` (the default) they are still posted -- visibly
marked, and routed to `slack.test_channel` when one is configured -- which is
the easiest way to confirm the whole pipeline works without waiting for a
real candidate. Set it `false` to drop them instead.

The other ingest path, `files`, watches a directory for notice files (see
`scripts/fetch_samples.py` below) -- useful for testing without live SCIMMA
access, or for feeding in a notice saved by some other pipeline.

## Use

All commands below are shown as `python -m decam_chatterbox.cli`, which works
from the repository root whether or not the package is installed. Once
installed, the `decam-chatterbox` console script is equivalent.

Check the environment -- which capabilities work, which are degraded, and the
exact command to fix each one. Worth running first on any new host:

```bash
python -m decam_chatterbox.cli doctor
```

Confirm Slack credentials and channel access:

```bash
python -m decam_chatterbox.cli test-post
```

Download the official LVK sample notices (both JSON and Avro encodings, for
the mock superevent `MS181101ab`) for manual testing, since they are too
large to commit to the repository:

```bash
python scripts/fetch_samples.py
```

Check everything works without posting anything -- this is the main
development loop, and it renders the plot and prints the message as text:

```bash
python -m decam_chatterbox.cli replay tests/data/samples/MS181101ab-preliminary.json --dry-run
```

Run the service. It subscribes to SCIMMA by default; see
[Where alerts come from](#where-alerts-come-from):

```bash
python -m decam_chatterbox.cli serve
```

## Layout

```
decam_chatterbox/
  config.py       YAML + env settings
  models.py       Trigger, Localization, Geometry, ExternalCoincidence, GwEnrichment
  ingest/         notice decoding (JSON + Avro), transports (SCIMMA, files, replay),
                  the optional GraceDB chirp-mass lookup
  astro/          skymap credible regions, the CTIO almanac, accessible dark hours,
                  when the field is visible, the DECam CCD layout, template
                  coverage from an exposure list
  plots/          dark-hours map with the localization contour drawn on it, and the
                  animated airmass map of night zero, template coverage per band
  priority.py     high-priority triage: FAR, area and NS-classification thresholds
  strategy/       observing strategy for a triggered event: gwemopt pointings,
                  ordered with OneRing (onering_runner.py runs in Main-Injector's env)
  heartbeat.py    the hourly "still running" post and the shutdown notice (serve only)
  slackbot/       Block Kit construction, delivery
  app.py          decode -> observability -> priority -> post, in one pass
  cli.py          serve | replay | strategy | test-post | test-ping | doctor
scripts/
  fetch_samples.py  download the official LVK sample notices for manual testing
```

## Test

```bash
.venv/bin/python -m pytest
```

No network access required: notices are built programmatically at a small
`nside` from a real (if small) probability skymap written and read with
`ligo.skymap.io`, so the suite exercises the real decode path rather than a
hand-rolled substitute. Notable checks:

- The airmass animation's sky airmass is checked against astropy's `AltAz` at
  CTIO; it is a looping GIF with a frame per time step whose frames actually
  change; it is posted once, threaded under the main-channel message rather
  than the urgent cross-post; and `serve` joins it before exiting rather than
  dropping it.
- The vectorized dark-hours altitude approximation is checked against
  astropy's own full `AltAz` transform at a handful of pixel/time pairs.
- The visibility windows are checked against astropy's `AltAz` at CTIO: the
  rising edge sits on the altitude limit, the highest altitude matches, and
  the window length agrees with the dark-hours map's hours for the same
  pixel. Probability in a skymap's tails does not make a field visible; only
  its credible region counts.
- A notice's `skymap` field arrives as raw bytes over SCIMMA (Avro) and
  base64-encoded text over GCN (JSON) -- both are decoded to the same
  localization.
- A retraction carries no `event` at all and must not be treated as a
  decode failure; a notice whose skymap fails to parse keeps every other
  field and says so, rather than losing the whole alert.
- A Burst event has no CBC classification or properties; a CBC event has no
  duration or central frequency. Neither should appear in the other's
  message.
- `superevent_id` prefixes `S`/`M`/`T` are asserted to map to `is_real`
  correctly, since that is what routes a notice to the test channel.
- Accessible probability and area within the credible region agree exactly
  when the weight inside it is uniform, and probability exceeds area when only
  the peak is accessible. Probability in the tails outside the region never
  counts, even on a map with probability in every pixel.

`tests/data/samples/MS181101ab-preliminary.json` (fetched with
`scripts/fetch_samples.py`, not committed) is worth a look once downloaded:
its localization -- a real, if antiquated, two-detector BAYESTAR
skymap -- has its 90% region (about 31 deg^2) entirely in the part of the sky
that never clears CTIO's airmass limit that night, so `replay --dry-run` on
it reports 0% of the region's probability and 0% of its area as accessible.
Its faint tails, though, cover most of the sky, much of which *is*
accessible: counting every pixel with any probability, as an earlier version
did, turned that into a large accessible "region" and a mean accessible time
four orders of magnitude above the probability-weighted one. That is why
every number in the post is measured over the credible region only.

### Coverage of the credible region

The region is `astro.skymap.localization_region` -- the same 90% region the
plot's contour draws -- measured at the localization's own resolution
(nside 512), with the coarser dark-hours map's pixels replicated into it, so
the area is not quantized by the dark-hours map's ~0.84 deg^2 pixels. Two
separate fractions of it are reported:

- **probability** -- the region's probability on pixels with any accessible
  dark time, divided by the probability the region holds. A fully accessible
  region reads 100%, not 90%; the post also states what the region actually
  holds (just above 90%, since it is built from whole pixels).
- **area** -- the same pixels counted with uniform weight, so exactly the
  fraction of the region's *sky*, quoted in deg^2 as well.

They agree exactly when the probability is uniform across the region, and
disagree otherwise: an accessible peak buys more probability than area, and
an accessible fringe more area than probability.

## Known limitations

**The strategy is a proposal, not a schedule.** It is posted for a human to
check before anything is sent to the telescope.

**A Burst event's localization has no distance.** `distmean`/`diststd` are
only present in a CBC skymap's FITS header; the localization panel omits the
distance line rather than showing a stale or default value.

**The DECam-pointings figure in the alert message is purely descriptive.** It
divides the 90% area by DECam's nominal 3.0 deg^2 field of view (Flaugher et
al. 2015). The actual tiling, when a strategy is run, is in the thread.

**GraceDB enrichment is only a fallback for the chirp mass.** Current notices
carry it as `event.mchirp_source`, which is used directly with no network
call (even with `enrich.gracedb: false`). For an older notice without it,
`enrich.gracedb` fetches only the binned chirp-mass estimate, and failure (no
publication for this event, a GraceDB outage, `ligo-gracedb` not installed)
drops just the chirp-mass line and plot.
