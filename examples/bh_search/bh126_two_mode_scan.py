#!/usr/bin/env python3
"""Two-mode scan credibility test on the official BH table (v106).

Sample: all 126 gaiadr4.bh_two_body_orbit rows (confidence 1/2/3).
Inputs are derived by the SAME route as the 13-object DR4 judging
(build_dr4_inputs.py): independent-marginal MC (200k, seed 20261206),
M_G / M_G_corr / dcolour / M1_range from gaia_source + ap_xp GSP,
frozen judge v4 via the adapter (match "A" by DR4 source_id
identity, A_G_tge = None, no f95_frozen).

Mode B (discrimination): the frozen judge label per object.
Mode A (sensitivity): for every object, the achieved f95 interval
and M2 upper end are reported as the measured sensitivity (what
would have been visible), never as absence.

SB1-only primaries use the spectroscopic mass function
(formula_sources.md row 2026-12-06) with MC over (K1, P, e).
Frozen rules v4 and the 13 labels are untouched.
"""
import json, math, importlib.util
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "r4", str(BASE / "dr4_apply_rules_v4.py"))
r4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r4)
spec2 = importlib.util.spec_from_file_location(
    "ad", str(BASE / "dr4_input_adapter.py"))
ad = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(ad)

LOCUS_G = np.array([0.2, 2.0, 3.0, 4.0, 4.8, 5.35, 6.0, 7.0, 8.4])
LOCUS_C = np.array([0.02, 0.28, 0.45, 0.62, 0.74, 0.85, 0.97, 1.18, 1.50])
G_MSUN = 1.32712440018e11  # km^3/s^2, solar gravitational parameter


def load(name):
    p = BASE / "dr4_data" / name
    if not p.exists():
        p = BASE / name
    d = json.load(open(p))
    cols = [c["name"] for c in d["metadata"]]
    raw = d["data"]
    return raw if (raw and isinstance(raw[0], dict)) else \
        [dict(zip(cols, r)) for r in raw]


def m1_from_mg(mg):
    return float(10 ** np.interp(mg, r4.ANCH_G[::-1],
                                 np.log10(np.array(r4.ANCH_M)[::-1])))


import hashlib
INPUT_FILES = ["bh_two_body_orbit_all.json", "nss_two_body_orbit_126.json",
               "gaia_source_126.json", "ap_xp_126.json",
               "bh126_official_fm.json"]
PROVENANCE = {fn: hashlib.sha256(
    open(BASE / "dr4_data" / fn if (BASE / "dr4_data" / fn).exists()
         else BASE / fn, "rb").read()).hexdigest()
    for fn in INPUT_FILES}
OFFICIAL = {r["source_id"]: r for r in load("bh126_official_fm.json")}

bh = load("bh_two_body_orbit_all.json")
nss = load("nss_two_body_orbit_126.json")
gs = {r["source_id"]: r for r in load("gaia_source_126.json")}
ap = {}
for r in load("ap_xp_126.json"):
    ap.setdefault(r["source_id"], r)

rng = np.random.default_rng(20261206)
out = []
for b in sorted(bh, key=lambda r: r["source_id"]):
    sid = b["source_id"]
    sols = [r for r in nss if r["source_id"] == sid]
    g, a = gs[sid], ap.get(sid, {})
    rec = {"source_id": str(sid), "name": b["gaia_black_hole_name"],
           "official_level": b["confidence_level"],
           "refute_reason": b["refute_reason"],
           "n_solutions": len(sols)}
    MG = g["phot_g_mean_mag"] + 5 * math.log10(g["parallax"]) - 10
    ag = a.get("ag_gspphot")
    MG0 = MG - ag if ag is not None else MG
    if a.get("abp_gspphot") is None or a.get("arp_gspphot") is None:
        rec.update({"label": "判定保留（入力不足）",
                    "note": "abp/arp_gspphot missing; E(BP-RP) treated "
                            "as missing, never as 0.0 (v106-A C)"})
        out.append(rec)
        continue
    ebprp = a["abp_gspphot"] - a["arp_gspphot"]
    dcol = (g["bp_rp"] - ebprp) - float(np.interp(MG0, LOCUS_G, LOCUS_C))
    m1r = [0.8 * m1_from_mg(MG), 1.3 * m1_from_mg(MG0)]
    # explicit priority (v106-A D): no order-dependent fallback;
    # unhandled solution types hold instead of falling through.
    prim = None
    for want in ("Orbital", "AstroSpectroSB1", "SB1"):
        prim = next((s for s in sols if s["solution_type"] == want), None)
        if prim is not None:
            break
    if prim is None:
        rec.update({"label": "判定保留（入力不足）",
                    "note": "no NSS solution row, or only unhandled "
                            "solution types: "
                            + str([s["solution_type"] for s in sols])})
        out.append(rec)
        continue
    st = prim["solution_type"]
    if st in ("Orbital", "AstroSpectroSB1"):
        a0 = rng.normal(prim["semi_major_axis"],
                        prim["semi_major_axis_error"], 200000)
        plx = rng.normal(prim["parallax"], prim["parallax_error"], 200000)
        per = rng.normal(prim["period"], prim["period_error"], 200000)
        keep = a0 > 0
        f = (a0[keep] / plx[keep]) ** 3 / (per[keep] / 365.25) ** 2
        solution = "astrometric"
        fplug = (prim["semi_major_axis"] / prim["parallax"]) ** 3 \
            / (prim["period"] / 365.25) ** 2
    else:  # SB1 primary: spectroscopic mass function
        K1 = rng.normal(prim["semi_amplitude_primary"],
                        prim["semi_amplitude_primary_error"], 200000)
        per = rng.normal(prim["period"], prim["period_error"], 200000)
        ecc = rng.normal(prim["eccentricity"],
                         prim["eccentricity_error"], 200000)
        ecc = np.clip(ecc, 0.0, 0.999)
        f = K1 ** 3 * (per * 86400.0) * (1 - ecc ** 2) ** 1.5 \
            / (2 * math.pi * G_MSUN)
        solution = "spectroscopic_SB1"
        fplug = prim["semi_amplitude_primary"] ** 3 \
            * (prim["period"] * 86400.0) \
            * (1 - prim["eccentricity"] ** 2) ** 1.5 \
            / (2 * math.pi * G_MSUN)
    f95 = [float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))]
    o = ad.build_input(0, True, solution=solution, f95=f95,
                       M1_range=m1r, M_G=MG, M_G_corr=MG0,
                       dcolour=dcol, A_G_gsp=ag, A_G_tge=None,
                       match="A", f95_frozen=None)
    res = r4.label(o)
    off = OFFICIAL.get(sid, {})
    rec.update({"official_f_astro": off.get("mass_function_astro"),
                "official_m2": off.get("m2"),
                "primary_solution": st, "solution_kind": solution,
                "f_plugin": round(float(fplug), 5),
                "f95": [round(x, 5) for x in f95],
                "M2_lo": res["margins"].get("M2_lo"),
                "M2_hi": res["margins"].get("M2_hi"),
                "label": res["label"], "reasons": res["reasons"],
                "margins": res["margins"]})
    out.append(rec)

json.dump({"sample": "gaiadr4.bh_two_body_orbit all 126 rows",
           "mc": "independent-marginal, 200k, seed 20261206",
           "generator": "bh126_two_mode_scan.py v108",
           "three_stage_note": "stage1 sensitivity: v106; stage2 "
           "physical meaning: f_phot_proxy vs official separated "
           "(v107/v108); stage3 independent evidence (RV/bootstrap): "
           "outside this input set, recorded as classification "
           "limits, not false positives",
           "input_sha256": PROVENANCE,
           "rows": out},
          open(BASE / "bh126_two_mode_scan_2026-12-06.json", "w"),
          ensure_ascii=False, indent=1)

import collections
for lvl in (1, 2, 3):
    sub = [r for r in out if r["official_level"] == lvl]
    c = collections.Counter(r["label"] for r in sub)
    print(f"level {lvl} (n={len(sub)}): {dict(c)}")
