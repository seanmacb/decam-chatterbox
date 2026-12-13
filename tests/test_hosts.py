"""Tests for the host-galaxy ranking (decam_chatterbox.hosts), offline.

gwhost itself does the ranking; these tests run it for real on a small 3D
skymap, with its catalogue query replaced by a synthetic galaxy table, so
they check what decam-chatterbox does around it -- the cuts, the figures,
the Slack list -- without the network.
"""

import json

import numpy as np
import pandas as pd
import pytest
from conftest import disc_probability_map, make_notice

pytest.importorskip("gwhost")
pytest.importorskip("lsdb")

from decam_chatterbox.app import process_notice
from decam_chatterbox.config import HostsConfig
from decam_chatterbox.hosts import (
    HostRanking,
    plot_host_sky,
    plot_top_hosts,
    rank_hosts,
    write_hosts_csv,
)
from decam_chatterbox.slackbot.blocks import MAX_BLOCKS, MAX_SECTION_CHARS, build_hosts_blocks
from decam_chatterbox.slackbot.client import PostedMessage, SlackPoster

RA, DEC, DIST, DIST_STD = 60.0, -40.0, 120.0, 20.0


def write_3d_skymap(path, radius_deg=3.0, nside=64):
    """A disc localization with per-pixel distance layers, as gwhost reads."""
    from astropy.table import Table
    from ligo.skymap.distance import moments_to_parameters
    from ligo.skymap.io import write_sky_map

    prob = disc_probability_map(RA, DEC, radius_deg, nside)
    mu, sigma, norm = moments_to_parameters(np.full(prob.size, DIST), np.full(prob.size, DIST_STD))
    table = Table({"PROB": prob, "DISTMU": mu, "DISTSIGMA": sigma, "DISTNORM": norm})
    write_sky_map(str(path), table, nest=False)
    return path


def synthetic_galaxies(n=300, seed=3):
    """REGALADE-shaped rows scattered over the localization."""
    rng = np.random.default_rng(seed)
    ra = RA + rng.uniform(-2.5, 2.5, n) / np.cos(np.radians(DEC))
    dec = DEC + rng.uniform(-2.5, 2.5, n)
    dist = rng.uniform(60.0, 200.0, n)
    logm = rng.uniform(9.0, 11.0, n)
    logm[:10] = np.nan  # some without a mass
    # One heavy galaxy at the centre, at the event's distance.
    ra[10], dec[10], dist[10], logm[10] = RA, DEC, DIST, 11.6
    return pd.DataFrame(
        {
            "Name": [f"GAL{i:04d}" for i in range(n)],
            "RAJ2000": ra,
            "DEJ2000": dec,
            "Dist": dist,
            "e_Dist": np.full(n, 5.0),
            "z": dist / 4300.0,
            "logM": logm,
        }
    )


class FakeCatalog:
    def __init__(self, df):
        self.df = df

    def compute(self):
        return self.df


@pytest.fixture
def fake_catalog(monkeypatch):
    """Replace gwhost's catalogue query; record what it was asked for."""
    import gwhost

    calls = []

    def fake_open(spec, moc, dist_range=None, **kwargs):
        calls.append({"spec": spec.name, "dist_range": dist_range, **kwargs})
        return FakeCatalog(synthetic_galaxies())

    monkeypatch.setattr(gwhost, "open_region_catalog", fake_open)
    return calls


@pytest.fixture
def skymap_3d(tmp_path):
    return write_3d_skymap(tmp_path / "S1_preliminary.fits")


def test_rank_hosts_ranks_by_localization_and_mass(skymap_3d, fake_catalog):
    config = HostsConfig(top_list=100)
    ranking = rank_hosts(skymap_3d, "S1", config)
    assert fake_catalog and fake_catalog[0]["spec"] == "regalade"
    assert ranking.catalog == "REGALADE"
    assert ranking.dist_mean_mpc == pytest.approx(DIST, rel=0.05)
    assert 0 < ranking.n_galaxies <= 300
    table = ranking.table
    assert len(table) == min(100, ranking.n_galaxies)
    assert list(table["rank"]) == list(range(1, len(table) + 1))
    assert np.all(np.diff(table["prob_host"].to_numpy()) <= 0)
    # The heavy galaxy at the centre and the event's distance wins.
    assert table["name"].iloc[0] == "GAL0010"
    assert ranking.n_missing_mass > 0
    assert ranking.share_of_top(len(table)) <= 1.0 + 1e-9


def test_rank_hosts_skips_maps_without_distances_and_large_regions(tmp_path, skymap_3d, fake_catalog):
    from conftest import make_skymap_bytes

    flat = tmp_path / "flat.fits.gz"
    flat.write_bytes(make_skymap_bytes())
    assert rank_hosts(flat, "S1", HostsConfig()) is None
    assert rank_hosts(skymap_3d, "S1", HostsConfig(max_area_deg2=1.0)) is None
    assert not fake_catalog, "no catalogue query for a skipped event"


def test_figures_and_csv(tmp_path, skymap_3d, fake_catalog):
    ranking = rank_hosts(skymap_3d, "S1", HostsConfig(top_list=80))
    bars = plot_top_hosts(ranking, tmp_path / "top.png", top=50)
    sky = plot_host_sky(ranking, tmp_path / "sky.png", top=50, label_top=5)
    csv = write_hosts_csv(ranking, tmp_path / "hosts.csv")
    assert bars.stat().st_size > 0 and sky.stat().st_size > 0
    saved = pd.read_csv(csv)
    assert len(saved) == 80 and {"rank", "name", "ra", "dec", "logmass", "prob_host"} <= set(saved.columns)


def _big_ranking(n=500):
    rng = np.random.default_rng(0)
    prob = np.sort(rng.uniform(0.0001, 0.01, n))[::-1]
    prob /= prob.sum()
    table = pd.DataFrame(
        {
            "rank": np.arange(1, n + 1),
            "name": [f"WISEA J0940{i:05d}.05+111347.9" for i in range(n)],
            "ra": rng.uniform(140, 150, n),
            "dec": rng.uniform(5, 15, n),
            "dist": rng.uniform(300, 700, n),
            "logmass": np.where(np.arange(n) % 50 == 0, np.nan, rng.uniform(10, 12, n)),
            "prob_host": prob,
            "cum_prob_host": np.cumsum(prob),
        }
    )
    return HostRanking(
        superevent_id="S1",
        catalog="REGALADE",
        weights=("mass",),
        credible_level=0.9,
        area_deg2=14.0,
        dist_mean_mpc=509.0,
        dist_std_mpc=88.0,
        n_galaxies=9263,
        table=table,
        n_missing_mass=166,
    )


def test_the_slack_list_holds_all_500_within_slacks_limits():
    from decam_chatterbox.models import Trigger

    trigger = Trigger.__new__(Trigger)
    trigger.superevent_id = "S1"
    blocks = build_hosts_blocks(trigger, _big_ranking(), top_plot=50)
    assert len(blocks) <= MAX_BLOCKS
    sections = [b["text"]["text"] for b in blocks if b["type"] == "section"]
    assert all(len(text) <= MAX_SECTION_CHARS for text in sections)
    listed = "\n".join(sections[1:])
    for rank in (1, 250, 500):
        assert f"\n{rank:>3} WISEA" in listed
    assert sum(len(t) for t in sections) < 38000, "well inside Slack's 40k-character message"
    assert "top 50: " in sections[0] and "top 500: " in sections[0]
    assert "166 of the 9,263" in sections[0]


def test_the_ranking_is_posted_in_the_alerts_thread(notice, config, tmp_path, monkeypatch, fake_catalog):
    """With hosts on, the alert gets a reply with both plots and the CSV."""
    import decam_chatterbox.hosts as hosts_module

    config.hosts.enabled = True
    real_rank = hosts_module.rank_hosts

    def rank_on_3d_map(path, superevent_id, settings):
        # The fixture notice's skymap has no distance layers; rank a 3D one.
        return real_rank(write_3d_skymap(tmp_path / "3d.fits"), superevent_id, settings)

    monkeypatch.setattr(hosts_module, "rank_hosts", rank_on_3d_map)
    replies = []

    def fake_post(self, blocks, text, channel=None, **kwargs):
        return PostedMessage(channel=channel or "C0", ts="1.0")

    def fake_reply(self, parent, blocks, text, files=None, label="reply"):
        replies.append((parent, blocks, list(files or []), label))
        return PostedMessage(channel=parent.channel, ts="2.0")

    monkeypatch.setattr(SlackPoster, "post", fake_post)
    monkeypatch.setattr(SlackPoster, "reply", fake_reply)
    poster = SlackPoster(config, dry_run=True, output_dir=tmp_path / "posts")
    report = process_notice(notice, config, poster=poster, out_dir=tmp_path / "plots")
    assert report.hosts_thread is not None
    assert report.wait_for_background(timeout=300)
    assert not [w for w in report.warnings if "host" in w], report.warnings

    parent, blocks, files, label = [r for r in replies if r[3].endswith("_hosts")][0]
    assert parent is report.posted
    assert [f.suffix for f in files] == [".png", ".png", ".csv"]
    assert all(f.is_file() for f in files)
    assert "Host-galaxy candidates" in blocks[0]["text"]["text"]
    json.dumps(blocks)  # a valid payload


def test_hosts_do_not_run_when_switched_off_or_without_a_skymap(notice, config, tmp_path):
    poster = SlackPoster(config, dry_run=True, output_dir=tmp_path / "posts")
    out = tmp_path / "plots"
    assert process_notice(notice, config, poster=poster, out_dir=out).hosts_thread is None
    config.hosts.enabled = True
    assert process_notice(notice, config, poster=poster, out_dir=out, run_hosts=False).hosts_thread is None
    assert process_notice(make_notice(), config, poster=poster, out_dir=out).hosts_thread is None
