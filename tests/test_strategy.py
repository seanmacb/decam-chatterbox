"""Tests for the observing strategy: trigger decision, gwemopt pointings,
and the thread reply. Offline throughout."""

import importlib.util
import json

import pytest
from conftest import make_notice, make_skymap_bytes

from decam_chatterbox.app import process_notice
from decam_chatterbox.ingest.decode import decode_notice
from decam_chatterbox.priority import assess_priority
from decam_chatterbox.slackbot.client import PostedMessage, SlackPoster
from decam_chatterbox.strategy.run import run_strategy, should_trigger


@pytest.fixture
def strategy_config(config):
    config.strategy.enabled = True
    config.onering.enabled = False  # tests/test_onering.py covers it
    return config


@pytest.fixture
def compact_notice():
    """A small localization, so gwemopt has only a few fields to build."""
    return make_notice(skymap_bytes=make_skymap_bytes(ra=60.0, dec=-40.0, radius_deg=2.5, nside=64))


def _trigger(notice, config):
    from pathlib import Path

    return decode_notice(notice, skymap_dir=Path(config.paths.work_dir) / "skymaps")


# ------------------------------------------------------------------ trigger


def test_should_trigger_on_high_priority(notice, strategy_config):
    trigger = _trigger(notice, strategy_config)
    priority = assess_priority(trigger, strategy_config.priority)
    assert priority.is_high_priority
    run, reason = should_trigger(trigger, priority, strategy_config)
    assert run, reason


def test_should_not_trigger_on_low_priority(notice, strategy_config):
    strategy_config.priority.max_far_hz = 0.0
    trigger = _trigger(notice, strategy_config)
    run, reason = should_trigger(trigger, assess_priority(trigger, strategy_config.priority), strategy_config)
    assert not run
    assert "not high priority" in reason


@pytest.mark.parametrize(
    "mode, expected",
    [("always", True), ("never", False), ("bogus", False)],
)
def test_trigger_modes(notice, strategy_config, mode, expected):
    strategy_config.strategy.trigger = mode
    strategy_config.priority.max_far_hz = 0.0  # never high priority
    trigger = _trigger(notice, strategy_config)
    run, _ = should_trigger(trigger, assess_priority(trigger, strategy_config.priority), strategy_config)
    assert run is expected


def test_mock_events_need_include_mock(mock_notice, strategy_config):
    trigger = _trigger(mock_notice, strategy_config)
    priority = assess_priority(trigger, strategy_config.priority)
    assert not should_trigger(trigger, priority, strategy_config)[0]
    strategy_config.strategy.include_mock = True
    assert should_trigger(trigger, priority, strategy_config)[0]


def test_never_triggers_on_retraction_or_when_disabled(retraction_notice, notice, strategy_config):
    trigger = _trigger(retraction_notice, strategy_config)
    assert not should_trigger(trigger, None, strategy_config)[0]
    strategy_config.strategy.enabled = False
    trigger = _trigger(notice, strategy_config)
    assert not should_trigger(trigger, assess_priority(trigger, strategy_config.priority), strategy_config)[0]


def test_process_notice_reports_why_no_strategy(notice, config):
    report = process_notice(notice, config)
    assert report.strategy is None
    assert report.strategy_reason == "strategy is disabled"


# ---------------------------------------------------------------- pointings

needs_gwemopt = pytest.mark.skipif(importlib.util.find_spec("gwemopt") is None, reason="needs gwemopt")


@needs_gwemopt
def test_select_pointings_covers_the_region(compact_notice, strategy_config, tmp_path):
    from decam_chatterbox.strategy.pointings import select_pointings

    trigger = _trigger(compact_notice, strategy_config)
    skymap = tmp_path / "work" / "skymaps" / "S260814a_preliminary.fits"
    plan = select_pointings(skymap, "S260814a", "PRELIMINARY", credible_level=0.9, nside=128)
    assert plan.reached_target
    assert 2 <= plan.n_pointings <= 30
    # Greedy: each field adds no more than the one before it.
    assert all(a >= b - 1e-9 for a, b in zip(plan.added_prob, plan.added_prob[1:]))
    # Only probability inside the 90% region is counted while selecting:
    # the edge fields also cover sky outside it, which earns them nothing.
    assert sum(plan.added_prob) < plan.covered_prob - 0.05
    assert plan.region_prob_covered >= plan.region_fill - 0.01
    assert plan.region_area_covered > 0.9
    assert plan.region_prob_single_pass < plan.region_prob_covered
    assert trigger.localization is not None

    hexfile = plan.write_hex_file(tmp_path / "hex.txt")
    rows = [line.split() for line in hexfile.read_text().splitlines() if not line.startswith("#")]
    assert len(rows) == plan.n_pointings
    assert all(-180.0 < float(ra) <= 180.0 for ra, _ in rows)
    saved = json.loads(plan.write_json(tmp_path / "plan.json").read_text())
    assert saved["covered_prob"] == plan.covered_prob


@needs_gwemopt
def test_select_pointings_fills_the_region_not_a_total(compact_notice, strategy_config, tmp_path):
    """Probability outside the region does not count toward the target, so a
    higher fill images more of the region's area, and its faint edges."""
    from decam_chatterbox.strategy.pointings import select_pointings

    _trigger(compact_notice, strategy_config)
    skymap = tmp_path / "work" / "skymaps" / "S260814a_preliminary.fits"
    loose = select_pointings(skymap, credible_level=0.9, nside=128, region_fill=0.9)
    full = select_pointings(skymap, credible_level=0.9, nside=128, region_fill=1.0)
    assert loose.n_pointings < full.n_pointings
    assert loose.region_area_covered < full.region_area_covered
    assert full.region_area_covered > 0.98


@needs_gwemopt
def test_select_pointings_respects_the_declination_limit(strategy_config, tmp_path):
    from decam_chatterbox.strategy.pointings import select_pointings

    notice = make_notice(skymap_bytes=make_skymap_bytes(ra=200.0, dec=55.0, radius_deg=3.0, nside=64))
    _trigger(notice, strategy_config)
    skymap = tmp_path / "work" / "skymaps" / "S260814a_preliminary.fits"
    plan = select_pointings(skymap, credible_level=0.9, nside=128, max_dec_deg=30.0)
    assert plan.n_pointings == 0
    assert not plan.reached_target
    assert plan.unreachable_prob > 0.9
    assert plan.region_unreachable > 0.9


@needs_gwemopt
def test_run_strategy_writes_and_posts_in_the_thread(compact_notice, strategy_config):
    strategy_config.strategy.nside = 128
    trigger = _trigger(compact_notice, strategy_config)
    poster = SlackPoster(strategy_config)
    thread = PostedMessage(channel="#decam-gw-alerts", ts="1234.5678")
    report = run_strategy(trigger, strategy_config, poster=poster, thread=thread)

    assert not report.warnings
    assert report.plan is not None and report.plan.n_pointings > 0
    assert (report.out_dir / "pointings.json").is_file()
    assert (report.out_dir / "pointings_hexfile.txt").is_file()
    # The pointings plot, and (OneRing being off) one airmass plot for them.
    assert len(report.plots) == 2 and all(p.is_file() for p in report.plots)
    assert len(report.posted) == 2
    payload = json.loads((poster.output_dir / "S260814a_preliminary_strategy_pointings.json").read_text())
    assert payload["channel"] == "#decam-gw-alerts"
    assert "DECam pointings" in json.dumps(payload["blocks"])


def test_run_strategy_without_skymap_reports_rather_than_raises(notice, strategy_config, tmp_path):
    trigger = _trigger(notice, strategy_config)
    report = run_strategy(trigger, strategy_config, skymap_path=tmp_path / "missing.fits")
    assert report.plan is None
    assert any("not found" in w for w in report.warnings)
