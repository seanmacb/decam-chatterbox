"""Tests for the OneRing stage of the strategy.

The real OneRing needs Main-Injector, pyslalib and its data files, so these
tests run `onering_runner.py` against a small fake Main-Injector with the
same module names and call signatures. That exercises everything
decam-chatterbox does around ``run_or`` -- the subprocess, the API stub, the
one-pass patch, the probability cap, capturing times -- without any of it.
"""

import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from astropy.time import Time
from conftest import make_notice, make_skymap_bytes

from decam_chatterbox.config import OneRingConfig
from decam_chatterbox.ingest.decode import decode_notice
from decam_chatterbox.strategy.onering import (
    expand_exposures,
    plan_configurations,
    plan_duration,
    plan_schedule,
    run_onering_plans,
    shortest_route,
    visit_seconds,
)

MAGS_SOURCE = """
    import numpy as np

    class observed:
        def __init__(self, ra, dec, values, mjd, doMaps=False, verbose=False):
            self.verbose = verbose
            self.degToRad = 0.0174532925199
            self.ra = ra * self.degToRad
            self.dec = dec * self.degToRad
            self.lat = -30.17 * self.degToRad
            self.lst = 1.5
            self.ha, self.zd = self.equatorialToObservational(self.ra, self.dec, self.lst, self.lat)

        def equatorialToObservational(self, ra, dec, lst, latitude):
            if self.verbose:
                print("\\t LST to HA,zenith distance")
        #Elise's addition to help handling single hexes
            try:
                if len(self.ra) > 1:
                    ha = lst - ra
                    zd = self.zenithDistance(ha, dec, latitude)
                    ix = np.nonzero(ha > 180.*2*np.pi/360.)
                    ha[ix] = ha[ix] - 360*2*np.pi/360.
                    return ha, zd

            except:
                ha = lst - self.ra
                zd = self.zenithDistance(ha, dec, latitude)
                return ha, zd

        def zenithDistance(self, ha, dec, latitude):
            degToRad = 2.*np.pi/360.
            sinAltRad = np.sin(latitude)*np.sin(dec) + np.cos(latitude)*np.cos(dec)*np.cos(ha)
            altRad = np.arcsin(sinAltRad)
            return 90*degToRad - altRad
"""

FAKE_MODULES = {
    "hp2np.py": """
        import numpy as np
        def hp2np(path, degrade=False, field=0):
            return np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([0.5, 0.5])
    """,
    "hexalate.py": """
        import numpy as np
        def getHexCenters(path):
            ra, dec = np.genfromtxt(path, unpack=True, usecols=(0, 1), comments="#")
            return np.atleast_1d(ra), np.atleast_1d(dec), None
    """,
    "decam2hp.py": """
        import numpy as np
        def buildtree(ra, dec, nsides=64, recompute=True):
            return None, None, None
        def hexalateMapWithoutOverlap(ra, dec, vals, tree, ra_c, dec_c, camera, verbose=False):
            # The hexes hold 60% of the probability in total.
            return np.full(len(ra_c), 0.6 / len(ra_c))
    """,
    "jsonMaker.py": """
        import json
        def writeJson(ra, dec, exp, filt, trigger_id, trigger_type, propid, skymap, jsonFilename):
            with open(jsonFilename, "w") as f:
                json.dump({"ra": list(map(float, ra)), "filt": list(filt)}, f)
    """,
    "awesomeness_functions.py": """
        import hex_object

        def mjd_to_date_time(mjd, with_date=False):
            return str(mjd)

        def get_hexinfo(ra, dec, prob, expTime, filt, mjd, detP, get_sunrise_sunset=False, camera="decam"):
            # As Main-Injector's: an empty list comes back bare, without
            # the sunrise and sunset run_or unpacks.
            if len(ra) == 0:
                return []
            hexes = [hex_object.HexObject(r, d) for r, d in zip(ra, dec)]
            if get_sunrise_sunset:
                return hexes, mjd + 0.4, mjd
            return hexes
    """,
    "hex_object.py": """
        class HexObject:
            def __init__(self, ra, dec):
                self.ra, self.dec = ra, dec
                self.dither = [0.0, 0.0]
                self.observed_time = None
            def observe_hex(self, mjd):
                self.observed_time = mjd
                if self.dither == [0.0, 0.0]:
                    self.dither = [0.06389, 0.287436]
    """,
    # Main-Injector's mags.observed, cut down to the hour-angle step, whose
    # equatorialToObservational is copied verbatim: it returns None for an
    # array of exactly one hex.
    "mags.py": MAGS_SOURCE,
    # Just enough of run_or's behaviour, bugs included: hexes cut at the
    # inner and outer levels with Main-Injector's off-by-one (the hex that
    # crosses the outer level is left out), get_hexinfo called for inner
    # then outer, each hex observed once, a dithered second pass of each hex
    # whose dither observe_hex moved -- flushed after every two first passes
    # and dropped if still pending when the first passes run out -- times
    # printed in order, the JSON written, and a post to the DESGW API.
    "OneRing.py": """
        import json
        import numpy as np
        import awesomeness_functions as af
        import hex_object
        import hexalate
        import jsonMaker
        import mags
        import desgw_db_writer.api as DESGWApi

        def run_or(skymap, outer, inner, flt, exp_inner, exp_outer, mjd, detP, creationTime, alertNum,
                   resolution=64, hexFile=None, trigger_id="", trigger_type="bright", propid="",
                   jsonFilename="des-gw.json", plot_numbers=False, manual=False, stop_mjd=None, verbose=True):
            with open("called.json", "w") as f:
                json.dump({"outer": outer, "inner": inner, "flt": flt, "exp": exp_inner}, f)
            ra_c, dec_c, _ = hexalate.getHexCenters(hexFile)
            # As get_hexinfo does for the inner region, here a single hex --
            # what a well-localized event gives.
            mags.observed(ra_c[:1], dec_c[:1], None, mjd)
            prob = np.full(len(ra_c), 0.6 / len(ra_c))
            order = np.argsort(prob)[::-1]
            cumsum = np.cumsum(prob[order])
            outer_index = np.argmax(cumsum >= outer)
            inner_index = np.argmax(cumsum >= inner)
            inner_i, outer_i = order[:inner_index], order[inner_index:outer_index]
            hexes, sunrise, sunset = af.get_hexinfo(
                ra_c[inner_i], dec_c[inner_i], prob[inner_i], exp_inner, flt, mjd, detP, True)
            hexes = hexes + list(af.get_hexinfo(
                ra_c[outer_i], dec_c[outer_i], prob[outer_i], exp_outer, flt, mjd, detP))
            ra, dec, filt, pending = [], [], [], []
            for n, h in enumerate(hexes, 1):
                ra.append(h.ra); dec.append(h.dec); filt.append(flt[0])
                h.observe_hex(mjd)
                if h.dither == [0.06389, 0.287436]:
                    pending.append(h)
                if n % 2 == 0:
                    for p in pending:
                        ra.append(p.ra + p.dither[0]); dec.append(p.dec + p.dither[1]); filt.append(flt[1])
                    pending = []
            t = mjd + 0.05
            for i in range(len(ra)):
                print(af.mjd_to_date_time(t + i * 0.002))
            jsonMaker.writeJson(np.array(ra), np.array(dec), [exp_inner[0]] * len(ra), filt,
                                "LIGO/Virgo", trigger_type, propid, skymap, jsonFilename)
            DESGWApi.DESGWApi().update_trigger_by_day({"trigger_label": trigger_id})
            return 0.42, 0.42
    """,
}


@pytest.fixture
def fake_main_injector(tmp_path) -> Path:
    root = tmp_path / "Main-Injector"
    (root / "python").mkdir(parents=True)
    (root / "data").mkdir()
    for name, source in FAKE_MODULES.items():
        (root / "python" / name).write_text(textwrap.dedent(source))
    return root


@pytest.fixture
def onering_config(fake_main_injector) -> OneRingConfig:
    cfg = OneRingConfig()
    cfg.main_injector_dir = str(fake_main_injector)
    cfg.python = sys.executable
    cfg.bands = ["gi", "riz"]
    cfg.passes = [1, 2]
    cfg.gifs = False
    return cfg


@pytest.fixture
def trigger(config):
    notice = make_notice(skymap_bytes=make_skymap_bytes(radius_deg=3.0, nside=32))
    return decode_notice(notice, skymap_dir=Path(config.paths.work_dir) / "skymaps")


@pytest.fixture
def hexfile(tmp_path) -> Path:
    path = tmp_path / "hex.txt"
    path.write_text("# RA DEC\n60.0 -40.0\n-170.0 -41.5\n61.5 -40.0\n")
    return path


# ----------------------------------------------------------- pure functions


def test_plan_configurations_cross_bands_and_passes():
    cfg = OneRingConfig()
    names = [c.name for c in plan_configurations(cfg)]
    assert len(names) == 14
    assert names[0] == "griz_1pass" and names[-1] == "riz_2pass"


def test_visit_seconds_counts_overheads_between_bands_only():
    cfg = OneRingConfig()
    assert visit_seconds(1, cfg) == 90.0
    assert visit_seconds(4, cfg) == pytest.approx(4 * 90 + 3 * 30.6)


def visit_order_config() -> OneRingConfig:
    cfg = OneRingConfig()
    cfg.order = "visit"
    return cfg


def visit(ra, dec, pass_=1, mjd=61000.1, hex_ra=None, hex_dec=None):
    return {
        "ra": ra,
        "dec": dec,
        "hex_ra": ra if hex_ra is None else hex_ra,
        "hex_dec": dec if hex_dec is None else hex_dec,
        "pass": pass_,
        "mjd": mjd,
    }


def test_plan_duration_adds_filter_changes_and_slews():
    cfg = visit_order_config()  # 10 s per filter change, 17 s per 2 deg
    visits = [visit(60.0, 0.0, mjd=1.0), visit(62.0, 0.0, mjd=1.1), visit(359.0, 0.0, mjd=1.2)]
    visits.append(visit(1.0, 0.0, mjd=1.3))
    schedule, _ = plan_schedule(visits, "gr", cfg)
    exposures = expand_exposures(schedule, "gr", cfg, "S1")  # g r | r g | g r | r g
    d = plan_duration(exposures, cfg)
    assert d["exposure_s"] == 8 * 90
    # Band changes within each visit only: the order alternates, so the
    # first band of a visit is the last of the one before.
    assert d["n_filter_changes"] == 4 and d["filter_s"] == 40.0
    # 2 deg, then 63 deg, then 2 deg across RA 0 -- not 358.
    assert d["n_slews"] == 3
    assert d["slew_deg"] == pytest.approx(67.0)
    assert d["slew_s"] == pytest.approx(67.0 * 17.0 / 2.0)
    assert d["total_s"] == pytest.approx(720 + 40 + 67.0 * 8.5)
    assert plan_duration([], cfg)["total_s"] == 0.0


def test_visit_order_alternates_bands_and_keeps_onering_times():
    cfg = visit_order_config()
    visits = [visit(-170.0, -40.0, mjd=61000.1), visit(60.0, -41.0, mjd=61000.2)]
    schedule, dropped = plan_schedule(visits, "griz", cfg)
    assert dropped == 0
    assert [e["band"] for e in schedule] == list("griz") + list("zirg")
    step = (90 + 20.6 + 10) / 86400.0
    assert [e["mjd"] for e in schedule[:4]] == pytest.approx([61000.1 + k * step for k in range(4)])
    assert schedule[4]["mjd"] == pytest.approx(61000.2)
    exposures = expand_exposures(schedule, "griz", cfg, "S260814a")
    assert exposures[0]["RA"] == pytest.approx(190.0)
    assert all(e["expTime"] == 90 for e in exposures)
    assert {"expType", "object", "filter", "RA", "dec", "propid", "comment"} <= set(exposures[0])
    assert "pointing 2, filter z, pass 1" in exposures[4]["comment"]


def test_band_order_completes_a_band_then_colours_then_second_passes():
    cfg = OneRingConfig()
    assert cfg.order == "band"
    a, b, c = (10.0, 0.0), (12.0, 0.0), (14.0, 0.0)  # 2 deg apart
    visits = [visit(*a), visit(*b), visit(*c)]
    visits += [visit(h[0] + 0.06389, h[1] + 0.287436, 2, 61000.2, *h) for h in (a, b, c)]
    schedule, dropped = plan_schedule(visits, "gri", cfg)
    assert dropped == 0 and len(schedule) == 18
    got = [(e["pass"], e["band"], e["hex_ra"]) for e in schedule]
    # Pass 1: every pointing in g, then r (snaking back), then i.
    assert got[:9] == [(1, "g", 10.0), (1, "g", 12.0), (1, "g", 14.0)] + [
        (1, "r", 14.0),
        (1, "r", 12.0),
        (1, "r", 10.0),
    ] + [(1, "i", 10.0), (1, "i", 12.0), (1, "i", 14.0)]
    # Pass 2 starts at the end nearer where pass 1 finished, in g again.
    assert got[9:12] == [(2, "g", 14.0), (2, "g", 12.0), (2, "g", 10.0)]
    assert [b for _, b, _ in got[9:]] == list("ggg" "rrr" "iii")
    # Second passes sit one default dither length from their pointing.
    from decam_chatterbox.strategy.onering import _separation_deg

    size = float(np.hypot(*cfg.dither_deg))
    assert _separation_deg(14.0, 0.0, schedule[9]["ra"], schedule[9]["dec"]) == pytest.approx(size, rel=1e-3)
    # Times only move forward, and the plan starts at OneRing's first visit.
    starts = [e["mjd"] for e in schedule]
    assert starts[0] == pytest.approx(61000.1)
    assert all(t1 > t0 for t0, t1 in zip(starts, starts[1:]))
    # Next pointing in the same band: exposure, readout and a 2 deg slew.
    assert (starts[1] - starts[0]) * 86400 == pytest.approx(90 + 20.6 + 17.0, abs=0.05)
    # Same pointing, new band: exposure, readout and a filter change.
    assert (starts[3] - starts[2]) * 86400 == pytest.approx(90 + 20.6 + 10.0, abs=0.05)


def test_band_order_holds_second_passes_three_minutes():
    cfg = OneRingConfig()
    visits = [visit(10.0, -40.0), visit(10.06389, -39.712564, 2, 61000.2, 10.0, -40.0)]
    schedule, _ = plan_schedule(visits, "g", cfg)
    assert (schedule[1]["mjd"] - schedule[0]["end_mjd"]) * 86400 == pytest.approx(180.0, abs=0.05)


def test_band_order_drops_the_least_important_exposures_at_sunrise():
    cfg = OneRingConfig()
    pts = [(10.0, -40.0), (12.0, -40.0)]
    visits = [visit(*h) for h in pts] + [visit(h[0], h[1] + 0.3, 2, 61000.2, *h) for h in pts]
    full, _ = plan_schedule(visits, "gr", cfg)
    # Sunrise just after pass 1 ends: both bands kept, every second pass lost.
    schedule, dropped = plan_schedule(visits, "gr", cfg, sunrise_mjd=full[3]["end_mjd"] + 1e-6)
    assert dropped == 4
    assert [(e["pass"], e["band"]) for e in schedule] == [(1, "g"), (1, "g"), (1, "r"), (1, "r")]


def test_n_pointings_ignores_float_noise_between_passes():
    from decam_chatterbox.strategy.onering import OneRingResult, PlanConfiguration

    result = OneRingResult(configuration=PlanConfiguration("g", 2))
    result.visits = [visit(143.417, 7.88), visit(143.41700000000003, 7.879999999999999, 2)]
    assert result.n_pointings == 1


def _route_length(ra, dec, order):
    from decam_chatterbox.strategy.onering import _separation_deg

    return sum(_separation_deg(ra[a], dec[a], ra[b], dec[b]) for a, b in zip(order, order[1:]))


def test_shortest_route_is_exact_for_few_pointings():
    import itertools

    rng = np.random.default_rng(1)
    ra, dec = rng.uniform(0, 8, 7), rng.uniform(-44, -36, 7)
    order = shortest_route(ra, dec)
    best = min(_route_length(ra, dec, list(o)) for o in itertools.permutations(range(7)))
    assert sorted(order) == list(range(7))
    assert _route_length(ra, dec, order) == pytest.approx(best)


def test_shortest_route_starts_at_the_end_nearer_the_first_pick():
    ra, dec = [10.0, 12.0, 14.0, 16.0], [0.0] * 4
    assert shortest_route(ra, dec, first=0) == [0, 1, 2, 3]
    assert shortest_route(ra, dec, first=3) == [3, 2, 1, 0]


def test_shortest_route_untangles_a_long_route():
    # Thirty pointings on a line, shuffled: the best route walks the line.
    rng = np.random.default_rng(2)
    ra = rng.permutation(np.arange(30) * 2.0)
    dec = np.zeros(30)
    order = shortest_route(ra, dec, first=int(np.argmin(ra)))
    assert _route_length(ra, dec, order) == pytest.approx(58.0, rel=1e-6)


def test_second_pass_follows_the_first_pass_route():
    cfg = OneRingConfig()
    pts = [(10.0, 0.0), (12.0, 0.0), (14.0, 0.0), (16.0, 0.0)]
    visits = [visit(*h) for h in pts]
    # OneRing takes second passes in its own order (here, scrambled).
    visits += [visit(pts[i][0] + 0.06, pts[i][1] + 0.29, 2, 61000.2, *pts[i]) for i in (0, 2, 1, 3)]
    schedule, _ = plan_schedule(visits, "g", cfg)
    first = [e["hex_ra"] for e in schedule if e["pass"] == 1]
    second = [e["hex_ra"] for e in schedule if e["pass"] == 2]
    assert first == [10.0, 12.0, 14.0, 16.0]
    # Same route, from the end where pass 1 finished.
    assert second == first[::-1]


def test_shift_schedule_keeps_order_and_spacing():
    from decam_chatterbox.strategy.onering import OneRingResult, PlanConfiguration

    cfg = OneRingConfig()
    result = OneRingResult(configuration=PlanConfiguration("gr", 1))
    result.visits = [visit(10.0, 0.0), visit(12.0, 0.0)]
    result.schedule, _ = plan_schedule(result.visits, "gr", cfg)
    before = [e["mjd"] for e in result.schedule]
    span = result.span_s
    moved = result.shift_schedule(Time(61000.2, format="mjd"))
    assert moved == pytest.approx(0.1 * 86400)
    assert [e["mjd"] for e in result.schedule] == pytest.approx([t + 0.1 for t in before])
    assert result.span_s == pytest.approx(span)
    assert result.window[0].mjd == pytest.approx(61000.2)


def test_optimized_dither_moves_every_second_pass_the_same_way_on_the_sky():
    from decam_chatterbox.astro.decam import offsets_from_boresight
    from decam_chatterbox.strategy.onering import second_pass_offset

    cfg = OneRingConfig()
    assert cfg.dither_mode == "optimize"
    choice = second_pass_offset(cfg)
    # Same size as the default dither, in a direction at least as good.
    assert np.hypot(choice.x_deg, choice.y_deg) == pytest.approx(np.hypot(*cfg.dither_deg))
    assert choice.recovered >= choice.reference_recovered
    for dec in (0.0, -40.0, -75.0):
        visits = [visit(100.0, dec), visit(100.06, dec + 0.29, 2, 61000.2, 100.0, dec)]
        schedule, _ = plan_schedule(visits, "g", cfg)
        x, y = offsets_from_boresight(100.0, dec, [schedule[1]["ra"]], [schedule[1]["dec"]])
        # The same focal-plane offset at every declination.
        assert (x[0], y[0]) == pytest.approx((choice.x_deg, choice.y_deg), abs=1e-6)


def test_fixed_dither_keeps_onering_positions():
    cfg = OneRingConfig()
    cfg.dither_mode = "fixed"
    visits = [visit(10.0, -40.0), visit(10.06389, -39.712564, 2, 61000.2, 10.0, -40.0)]
    schedule, _ = plan_schedule(visits, "g", cfg)
    assert (schedule[1]["ra"], schedule[1]["dec"]) == pytest.approx((10.06389, -39.712564))


def test_unknown_dither_mode_is_refused():
    cfg = OneRingConfig()
    cfg.dither_mode = "spiral"
    with pytest.raises(ValueError, match="onering.dither_mode"):
        plan_schedule([visit(10.0, -40.0), visit(10.0, -39.7, 2, 61000.2, 10.0, -40.0)], "g", cfg)


def test_unknown_order_is_refused():
    cfg = OneRingConfig()
    cfg.order = "random"
    with pytest.raises(ValueError, match="onering.order"):
        plan_schedule([visit(10.0, -40.0)], "g", cfg)


def test_expand_exposures_applies_a_custom_dither_to_second_passes():
    cfg = OneRingConfig()
    cfg.dither_mode = "fixed"
    cfg.dither_deg = [0.5, -0.5]
    visits = [visit(10.06389, -39.712564, 2, 1.0, 10.0, -40.0)]
    schedule, _ = plan_schedule(visits, "i", cfg)
    (exposure,) = expand_exposures(schedule, "i", cfg, "S260814a")
    assert exposure["RA"] == pytest.approx(10.5)
    assert exposure["dec"] == pytest.approx(-40.5)


# --------------------------------------------------- the runner, faked out


def test_run_onering_plans_with_fake_main_injector(trigger, onering_config, hexfile, tmp_path):
    out_dir = tmp_path / "strategy"
    results = run_onering_plans(trigger, hexfile, onering_config, out_dir, start=Time(61000.0, format="mjd"))
    assert [r.name for r in results] == ["gi_1pass", "riz_1pass", "gi_2pass", "riz_2pass"]
    assert all(r.ok for r in results), [r.error for r in results]

    by_name = {r.name: r for r in results}
    one, two = by_name["gi_1pass"], by_name["gi_2pass"]
    # Every hex is scheduled, though run_or's cut leaves out the third (the
    # one whose probability crosses the capped outer level).
    raw = json.loads((out_dir / "onering" / "gi_2pass" / "result.json").read_text())
    assert raw["hexes_added"] == 1
    # One pass: the patched observe_hex keeps every hex out of the second
    # pass queue.
    assert [v["pass"] for v in one.visits] == [1, 1, 1]
    # Two passes: run_or flushes second passes in pairs and drops the third
    # hex's when the first passes run out; it is appended, after the rest.
    assert [v["pass"] for v in two.visits] == [1, 1, 2, 2, 1, 2]
    assert raw["second_passes_added"] == 1
    assert two.visits[-1].get("added") and not any(v.get("added") for v in two.visits[:-1])
    assert two.visits[-1]["mjd"] > two.visits[-2]["mjd"]
    assert two.n_pointings == 3
    hexes = {(round(v["hex_ra"] % 360, 3), round(v["hex_dec"], 3)) for v in two.visits}
    assert len(hexes) == 3
    for h in hexes:
        passes = sorted(
            v["pass"] for v in two.visits if (round(v["hex_ra"] % 360, 3), round(v["hex_dec"], 3)) == h
        )
        assert passes == [1, 2]
    assert len(two.exposures) == 12  # 6 visits x 2 bands
    # The default order: pass 1 in g at every pointing, then in i, then
    # pass 2 the same way; all before the fake's sunrise.
    assert two.order == "band" and two.n_dropped == 0
    assert [(e["pass"], e["band"]) for e in two.schedule] == [(1, "g")] * 3 + [(1, "i")] * 3 + [
        (2, "g")
    ] * 3 + [(2, "i")] * 3
    assert raw["sunrise_mjd"] == pytest.approx(61000.4)
    assert all(v["mjd"] is not None for v in two.visits)
    assert two.local_prob == pytest.approx(0.42)

    # The outer level is capped at what the hexes hold (0.6 in the fake).
    called = json.loads((out_dir / "onering" / "gi_2pass" / "called.json").read_text())
    assert called["outer"] == pytest.approx(0.6 * 0.999)
    assert called["inner"] == pytest.approx(0.5)
    assert called["flt"] == "gg"
    # Band by band, OneRing plans one band's exposure per visit.
    assert called["exp"][0] == pytest.approx(visit_seconds(1, onering_config))

    # The DESGW API post was intercepted, not made.
    assert raw["api_calls_suppressed"] == 1

    saved = json.loads(two.json_path.read_text())
    assert len(saved) == 12
    summary = json.loads((out_dir / "strategies.json").read_text())
    assert [s["name"] for s in summary] == [r.name for r in results]


def test_run_onering_reports_a_missing_main_injector(trigger, onering_config, hexfile, tmp_path):
    onering_config.main_injector_dir = str(tmp_path / "nowhere")
    results = run_onering_plans(trigger, hexfile, onering_config, tmp_path / "out")
    assert results and all(not r.ok for r in results)
    assert "OneRing.py" in results[0].error


def test_run_onering_reports_a_crash_in_onering(
    trigger, onering_config, hexfile, tmp_path, fake_main_injector
):
    (fake_main_injector / "python" / "OneRing.py").write_text(
        "def run_or(*a, **k):\n    raise RuntimeError('bang')\n"
    )
    results = run_onering_plans(trigger, hexfile, onering_config, tmp_path / "out")
    assert all("bang" in r.error for r in results)


def test_run_strategy_posts_onering_plans_in_the_thread(compact_strategy_config, onering_config):
    pytest.importorskip("gwemopt")
    from decam_chatterbox.slackbot.client import PostedMessage, SlackPoster
    from decam_chatterbox.strategy.run import run_strategy

    config, trigger = compact_strategy_config
    config.onering = onering_config
    config.onering.bands = ["gi"]
    config.onering.passes = [2]
    config.onering.gifs = True
    poster = SlackPoster(config)
    report = run_strategy(trigger, config, poster=poster, thread=PostedMessage(channel="#c", ts="1.2"))

    assert not report.warnings, report.warnings
    assert len(report.plans) == 1 and report.plans[0].ok
    assert report.plans[0].gif_path is not None and report.plans[0].gif_path.is_file()
    assert len(report.posted) == 3  # the pointings, the plans, then the airmass
    airmass = json.loads((poster.output_dir / "S260814a_preliminary_strategy_airmass.json").read_text())
    assert "gi_2pass" in json.dumps(airmass["blocks"])
    assert len(airmass["files"]) == 1
    payload = json.loads((poster.output_dir / "S260814a_preliminary_strategy_onering.json").read_text())
    assert payload["channel"] == "#c"
    assert "gi_2pass" in json.dumps(payload["blocks"])
    assert payload["files"] == [str(report.plans[0].gif_path)]
    plan = report.plans[0]
    assert 0 < plan.prob_integrated <= 1 and plan.area_deg2 > 0
    assert "P(int)" in json.dumps(payload["blocks"]) and f"{plan.prob_integrated:.1%}" in json.dumps(
        payload["blocks"]
    )


@pytest.fixture
def compact_strategy_config(config):
    config.strategy.enabled = True
    config.strategy.nside = 128
    notice = make_notice(skymap_bytes=make_skymap_bytes(ra=60.0, dec=-40.0, radius_deg=2.5, nside=64))
    trigger = decode_notice(notice, skymap_dir=Path(config.paths.work_dir) / "skymaps")
    return config, trigger


def test_single_hex_patch_matches_main_injector_and_fixes_one_hex(tmp_path):
    """The replacement equatorialToObservational gives Main-Injector's
    answers where Main-Injector gives one, and an answer for one hex."""
    import importlib.util

    from decam_chatterbox.strategy.onering import RUNNER

    (tmp_path / "mags.py").write_text(textwrap.dedent(MAGS_SOURCE))
    sys.path.insert(0, str(tmp_path))
    try:
        sys.modules.pop("mags", None)
        import mags

        original = mags.observed.equatorialToObservational
        scalar = mags.observed(120.0, -20.0, None, 0.0)
        many = mags.observed(np.array([10.0, 200.0, 330.0]), np.array([-20.0, -40.0, 5.0]), None, 0.0)
        with pytest.raises(TypeError, match="cannot unpack non-iterable NoneType"):
            mags.observed(np.array([120.0]), np.array([-20.0]), None, 0.0)

        spec = importlib.util.spec_from_file_location("onering_runner", RUNNER)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        runner._patch_single_hex(mags)
        assert mags.observed.equatorialToObservational is not original

        for before in (scalar, many):
            after = mags.observed(np.degrees(before.ra), np.degrees(before.dec), None, 0.0)
            np.testing.assert_allclose(after.ha, before.ha)
            np.testing.assert_allclose(after.zd, before.zd)
        one = mags.observed(np.array([120.0]), np.array([-20.0]), None, 0.0)
        np.testing.assert_allclose(one.zd, scalar.zd)
        assert np.shape(one.ha) == (1,)
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("mags", None)
