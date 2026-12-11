"""Tests for the binned chirp mass: decoding, summary, plot, and posting."""

import pytest
from conftest import make_notice

from decam_chatterbox.app import process_notice
from decam_chatterbox.config import EnrichConfig
from decam_chatterbox.ingest.decode import decode_notice
from decam_chatterbox.ingest.enrich_gracedb import enrich_chirp_mass
from decam_chatterbox.models import ChirpMassBins
from decam_chatterbox.plots.mchirp import bin_label, plot_chirp_mass_bins

#: The bin edges the LVK user guide documents.
EDGES = [
    0.1,
    0.87,
    1.0,
    1.1,
    1.2,
    1.3,
    1.4,
    1.5,
    1.7,
    1.9,
    2.1,
    2.3,
    3.0,
    5.5,
    11.0,
    22.0,
    44.0,
    88.0,
    1000.0,
]


def bns_bins() -> dict:
    probs = [0.0] * 18
    probs[3], probs[4] = 0.82, 0.18  # the user guide's MS181101ab example
    return {"bin_edges": EDGES, "probabilities": probs}


def test_decode_reads_mchirp_source():
    trigger = decode_notice(make_notice(mchirp_source=bns_bins()))
    assert trigger.mchirp_source is not None
    assert trigger.mchirp_source.bin_edges == EDGES
    assert sum(trigger.mchirp_source.probabilities) == pytest.approx(1.0)


def test_decode_tolerates_missing_and_malformed_mchirp_source():
    assert decode_notice(make_notice()).mchirp_source is None
    bad = {"bin_edges": [1.0, 2.0], "probabilities": [0.5, 0.5]}
    trigger = decode_notice(make_notice(mchirp_source=bad))
    assert trigger.mchirp_source is None
    assert trigger.superevent_id == "S260814a"  # the rest of the notice survives


def test_chirp_mass_bins_summary():
    bins = ChirpMassBins(**bns_bins())
    assert bins.median == pytest.approx(1.15)
    assert bins.prob_at_least(44.0) == 0.0
    heavy = [0.0] * 16 + [0.3, 0.7]
    assert ChirpMassBins(EDGES, heavy).prob_at_least(44.0) == pytest.approx(1.0)
    assert ChirpMassBins(EDGES, heavy).prob_at_least(88.0) == pytest.approx(0.7)


def test_enrichment_uses_the_notice_without_gracedb():
    trigger = decode_notice(make_notice(mchirp_source=bns_bins()))
    enrichment = enrich_chirp_mass(trigger, EnrichConfig(gracedb=False))
    assert enrichment is not None
    assert enrichment.source == "notice"
    assert enrichment.chirp_mass_median == pytest.approx(1.15)
    assert enrichment.bins is trigger.mchirp_source


def test_plot_chirp_mass_bins(tmp_path):
    path = plot_chirp_mass_bins(
        ChirpMassBins(**bns_bins()), tmp_path / "m.png", "test", source="alert notice"
    )
    assert path.is_file() and path.stat().st_size > 0
    assert bin_label(88.0, 1000.0) == "88-1000"


def test_process_notice_attaches_the_chirp_mass_plot(config, skymap_bytes):
    notice = make_notice(skymap_bytes=skymap_bytes, mchirp_source=bns_bins())
    report = process_notice(notice, config)
    names = [p.name for p in report.plots]
    assert names == ["S260814a_darkhours.png", "S260814a_mchirp.png"]
    assert not report.warnings
    from decam_chatterbox.slackbot.client import render_blocks_as_text

    assert "from the alert" in render_blocks_as_text(report.blocks)


def test_process_notice_without_bins_has_no_chirp_mass_plot(notice, config):
    report = process_notice(notice, config)
    assert [p.name for p in report.plots] == ["S260814a_darkhours.png"]
