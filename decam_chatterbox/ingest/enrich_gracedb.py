"""The binned chirp mass: from the notice when it carries it, else GraceDB.

Notices from LVK user guide v31 onward carry the binned source-frame chirp
mass as ``event.mchirp_source``; that is used directly, with no network
call. Older notices do not, and for those GraceDB publishes the same object
as ``mchirp_source.json`` (preliminary) or ``mchirp_source_PE.json`` (later
updates) for significant CBC events. Everything else -- distance, FAR,
classification, properties, the skymap -- is already on `Trigger` from the
notice itself, so unlike chatterbox's Rubin-side enrichment (which recovers
the *entire* localization and event record from GraceDB), this is a small,
strictly optional supplement. Failure never blocks the post.
"""

import json
import logging
import re
import time

from ..config import EnrichConfig
from ..models import ChirpMassBins, GwEnrichment, Trigger

__all__ = ["is_superevent_id", "enrich_chirp_mass"]

logger = logging.getLogger(__name__)

#: GraceDB superevent ids: S for real candidates, M/T for mock and test.
_SUPEREVENT_RE = re.compile(r"^(?:S|M|T)\d{6}[a-z]+$")

#: Chirp-mass files to try, most refined first.
_MCHIRP_FILES = ("mchirp_source_PE.json", "mchirp_source.json")

#: The threshold quoted alongside the median: a common early cut for BBH
#: follow-up interest.
_CHIRP_MASS_THRESHOLD_MSUN = 44.0


def is_superevent_id(superevent_id: str) -> bool:
    """True if `superevent_id` looks like a GraceDB superevent id."""
    return bool(_SUPEREVENT_RE.match(superevent_id or ""))


def _client(config: EnrichConfig):
    """Construct an unauthenticated GraceDB client for public data."""
    from ..deps import require

    GraceDb = require("ligo.gracedb.rest").GraceDb
    # Public superevents need no credentials; asking for them would fail on a
    # host with no certificate. fail_if_noauth=False keeps it anonymous.
    return GraceDb(service_url=config.gracedb_service_url, fail_if_noauth=False)


def _summarize(bins: ChirpMassBins, enrichment: GwEnrichment, source: str) -> bool:
    """Put `bins` and their summary numbers on `enrichment`.

    Returns
    -------
    ok : `bool`
        False when the bins hold no probability at all.
    """
    if bins.normalized.sum() <= 0:
        return False
    enrichment.bins = bins
    enrichment.source = source
    enrichment.chirp_mass_median = bins.median
    enrichment.chirp_mass_prob_above_44 = bins.prob_at_least(_CHIRP_MASS_THRESHOLD_MSUN)
    return True


def _read_chirp_mass(payload: bytes, enrichment: GwEnrichment) -> bool:
    """Summarize a GraceDB ``mchirp_source*.json`` payload onto `enrichment`.

    GraceDB serves this as ``{"bin_edges": [...], "probabilities": [...]}``
    with one more edge than probability -- the same object as the notice's
    ``event.mchirp_source``.

    Returns
    -------
    ok : `bool`
        True when a value was found.
    """
    data = json.loads(payload)
    try:
        bins = ChirpMassBins(bin_edges=list(data["bin_edges"]), probabilities=list(data["probabilities"]))
    except ValueError:
        logger.debug("mchirp_source.json has an unexpected shape for %s", enrichment.superevent_id)
        return False
    return _summarize(bins, enrichment, "GraceDB")


def enrich_chirp_mass(trigger: Trigger, config: EnrichConfig) -> GwEnrichment | None:
    """Fetch the binned chirp-mass estimate for a trigger, if available.

    Parameters
    ----------
    trigger : `Trigger`
        Trigger to enrich. Not mutated; the caller attaches the result.
    config : `EnrichConfig`
        Enrichment settings, including the time budget.

    Returns
    -------
    enrichment : `GwEnrichment` or None
        From the notice whenever it carries ``mchirp_source`` (whatever
        `config` says, since that costs nothing). Otherwise None when the
        source is not a superevent id, the event is a retraction or has no
        CBC classification, or GraceDB enrichment is disabled.
    """
    if trigger.is_retraction:
        return None
    if trigger.mchirp_source is not None:
        enrichment = GwEnrichment(superevent_id=trigger.superevent_id)
        if _summarize(trigger.mchirp_source, enrichment, "notice"):
            return enrichment
    if not config.gracedb:
        return None
    if trigger.is_burst:
        return None
    if not is_superevent_id(trigger.superevent_id):
        logger.debug("%s is not a superevent id; skipping GraceDB enrichment", trigger.superevent_id)
        return None

    deadline = time.monotonic() + config.timeout_s
    enrichment = GwEnrichment(superevent_id=trigger.superevent_id)

    try:
        client = _client(config)
    except Exception as exc:
        enrichment.error = f"GraceDB client unavailable: {exc}"
        logger.info("%s", enrichment.error)
        return enrichment

    for name in _MCHIRP_FILES:
        if time.monotonic() > deadline:
            enrichment.error = "ran out of time before fetching the chirp mass"
            break
        try:
            payload = client.files(trigger.superevent_id, name).read()
        except Exception:
            continue
        try:
            if _read_chirp_mass(payload, enrichment):
                return enrichment
        except Exception as exc:
            logger.debug("Could not parse %s for %s: %s", name, trigger.superevent_id, exc)

    if enrichment.error is None:
        enrichment.error = "no chirp-mass estimate published for this event"
    return enrichment
