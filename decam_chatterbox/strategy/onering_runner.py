"""Run Main-Injector's OneRing on a given set of pointings. Standalone script.

This file is executed *inside the Main-Injector environment*, as

    <main-injector python> onering_runner.py request.json

not imported by decam-chatterbox: OneRing needs Main-Injector's own modules
(``hex_object``, ``mags``, ``awesomeness_functions``...), ``pyslalib``,
``pandas`` and the data files under ``$DATA_DIR``, none of which belong in
decam-chatterbox's environment. So this script imports nothing from
decam-chatterbox and only the standard library and numpy at the top level.

``request.json`` names the skymap (a flat HEALPix map), the hex file of
pointings to order (two columns, RA and Dec -- gwemopt's choice, in place of
OneRing's all-sky hex list), the first-pass band and the visit length, and
where to write the result. ``run_or`` is then called unchanged, with five
adjustments made around it rather than inside it:

1. ``desgw_db_writer.api.DESGWApi`` is replaced with a stub. ``run_or`` ends
   by posting a summary to the DESGW website; a strategy run many times over
   for one event, by a bot, must not do that. The stub records what would
   have been posted instead.
2. For a one-pass strategy, a hex is never queued for a second pass. OneRing
   always takes a second, dithered pass of every hex it observes; one pass
   is the same plan without it.
3. The probability thresholds are capped at what the supplied hexes can
   actually reach: ``run_or`` selects hexes until the cumulative probability
   reaches ``probArea_outer``, and finds none at all when it never does.
4. The observation times ``run_or`` computes (and only prints) are captured,
   along with the positions it writes to its JSON.
5. ``mags.observed.equatorialToObservational`` is replaced with a version
   that handles exactly one hex. Main-Injector's returns hour angle and
   zenith distance for a scalar (via an exception) or for two or more hexes
   (``len(ra) > 1``), but falls through and returns None for an array of
   one -- so ``run_or`` crashes with "cannot unpack non-iterable NoneType"
   whenever a credible region (typically the 50% one, of a well-localized
   event) fits in a single hex.

The result is written as JSON: one record per OneRing visit, in order.
"""

import json
import os
import sys
import time
import types

#: OneRing's hard-coded second-pass dither (degrees, added to RA and Dec).
ONERING_DITHER = (0.06389, 0.287436)


def _install_api_stub(posted: list) -> None:
    """Stand in for ``desgw_db_writer.api`` so run_or posts nothing."""

    class DESGWApi:
        def update_trigger_by_day(self, data):
            posted.append(data)

        def __getattr__(self, name):
            def record(*args, **kwargs):
                posted.append({"call": name})

            return record

    package = types.ModuleType("desgw_db_writer")
    api = types.ModuleType("desgw_db_writer.api")
    api.DESGWApi = DESGWApi
    package.api = api
    sys.modules["desgw_db_writer"] = package
    sys.modules["desgw_db_writer.api"] = api


def _prob_in_hexes(skymap, hexfile, resolution):
    """Total skymap probability inside the hexes, computed as run_or does."""
    import decam2hp
    import hexalate
    import hp2np
    import numpy as np

    ra, dec, ligo = hp2np.hp2np(skymap, degrade=resolution, field=0)
    ra_c, dec_c, _ = hexalate.getHexCenters(hexfile)
    ra_c, dec_c = np.atleast_1d(ra_c), np.atleast_1d(dec_c)
    ix = np.where(ligo > 10e-6)
    ra, dec, ligo = ra[ix], dec[ix], ligo[ix]
    tree = decam2hp.buildtree(ra, dec, nsides=resolution, recompute=True)[2]
    per_hex = decam2hp.hexalateMapWithoutOverlap(ra, dec, ligo, tree, ra_c, dec_c, "decam", verbose=False)
    return float(np.sum(per_hex)), int(ra_c.size)


def _patch_single_hex(mags) -> None:
    """(5) Make ``equatorialToObservational`` handle an array of one hex.

    Same arithmetic as Main-Injector's: a scalar keeps its unwrapped hour
    angle, as its exception path does; any array -- one element included --
    has hour angles above pi wrapped by 2 pi, as its ``len > 1`` path does.
    """
    import numpy as np

    def equatorial_to_observational(self, ra, dec, lst, latitude):
        if getattr(self, "verbose", False):
            print("\t LST to HA,zenith distance")
        if np.ndim(ra) == 0:
            ha = lst - ra
            return ha, self.zenithDistance(ha, dec, latitude)
        ha = lst - np.asarray(ra, dtype=float)
        zd = self.zenithDistance(ha, dec, latitude)
        ha = np.where(ha > np.pi, ha - 2 * np.pi, ha)
        return ha, zd

    mags.observed.equatorialToObservational = equatorial_to_observational


def main(request_path: str) -> int:
    with open(request_path) as f:
        req = json.load(f)

    started = time.perf_counter()
    result = {"name": req["name"], "error": None, "visits": []}
    try:
        os.environ["DATA_DIR"] = req["data_dir"]
        sys.path.insert(0, req["main_injector_python"])
        os.environ.setdefault("MPLBACKEND", "Agg")
        posted: list = []
        _install_api_stub(posted)

        import awesomeness_functions as af
        import hex_object
        import jsonMaker
        import mags
        import OneRing

        _patch_single_hex(mags)

        # (3) Cap the thresholds at what the hexes can reach.
        prob_total, n_hexes = _prob_in_hexes(req["skymap"], req["hexfile"], req["resolution"])
        outer = min(req["prob_outer"], prob_total * 0.999)
        inner = min(req["prob_inner"], outer)
        result.update(prob_in_hexes=prob_total, n_hexes_supplied=n_hexes, prob_outer=outer, prob_inner=inner)

        # (2) One pass: never queue a hex for its second pass. OneRing queues
        # a hex when observe_hex moves its dither to ONERING_DITHER; keeping
        # the dither unchanged keeps it out of that queue.
        if int(req["passes"]) == 1:

            def observe_once(self, mjd):
                self.observed_time = mjd

            hex_object.HexObject.observe_hex = observe_once

        # (4) Capture times and positions.
        mjds: list = []
        original_mjd_to_date_time = af.mjd_to_date_time

        def record_mjd(mjd, *args, **kwargs):
            mjds.append(float(mjd))
            return original_mjd_to_date_time(mjd, *args, **kwargs)

        af.mjd_to_date_time = record_mjd

        written = {}
        original_write = jsonMaker.writeJson

        def capture(ra, dec, exposures, filters, *args, **kwargs):
            written.update(ra=[float(x) for x in ra], dec=[float(x) for x in dec])
            written.update(exp=[float(x) for x in exposures], filt=[str(x) for x in filters])
            return original_write(ra, dec, exposures, filters, *args, **kwargs)

        jsonMaker.writeJson = capture

        band = req["first_band"]
        visit_s = float(req["visit_s"])
        local_prob, disc_prob = OneRing.run_or(
            req["skymap"],
            outer,
            inner,
            band + band,
            [visit_s, visit_s],
            [visit_s, visit_s],
            float(req["mjd"]),
            [1, 1],
            req.get("creation_time", ""),
            0,
            resolution=int(req["resolution"]),
            hexFile=req["hexfile"],
            trigger_id=req.get("trigger_id", "LIGO/Virgo"),
            propid=req.get("propid", "propid"),
            jsonFilename=req["onering_json"],
            verbose=True,
        )

        ra = written.get("ra", [])
        dec = written.get("dec", [])
        # run_or prints (and so formats) each visit's time in order, last.
        times = mjds[-len(ra) :] if ra else []
        first = {(round(r, 5), round(d, 5)) for r, d in zip(ra, dec)}
        for i, (r, d) in enumerate(zip(ra, dec)):
            hex_ra, hex_dec = r - ONERING_DITHER[0], d - ONERING_DITHER[1]
            second = (round(hex_ra, 5), round(hex_dec, 5)) in first
            result["visits"].append(
                {
                    "ra": r,
                    "dec": d,
                    "hex_ra": hex_ra if second else r,
                    "hex_dec": hex_dec if second else d,
                    "pass": 2 if second else 1,
                    "mjd": times[i] if i < len(times) else None,
                }
            )
        result.update(
            local_prob=float(local_prob), disc_prob=float(disc_prob), api_calls_suppressed=len(posted)
        )
    except Exception as exc:  # reported to decam-chatterbox, which posts it
        import traceback

        traceback.print_exc()
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["elapsed_s"] = time.perf_counter() - started
    with open(req["result"], "w") as f:
        json.dump(result, f, indent=1)
    return 0 if result["error"] is None else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
