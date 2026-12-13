"""v140: kappa local-offset control + 2D cell pool audit.

No significance evaluation. Frozen rules/labels untouched. No sharing.
(1) Local offset control: per void, offset centre 8-15 deg away in a
    random azimuth, theta = that void's comoving theta, mult 1.0,
    NSIDE256. 150 realizations. Centre, real-minus-centre, SE.
(2) 2D |b|x|beta| cells: NSA pool size, unique drawn, duplicate rate
    (replicating v139 seed 20261215 draws).
"""
from __future__ import annotations
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u

BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
H = 0.674
BANDS = [(20, 30), (30, 45), (45, 60), (60, 90)]
EBANDS = [(0, 20), (20, 40), (40, 60), (60, 90)]

vraw = np.loadtxt(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_xyz, v_z = vraw[:, 0:3], vraw[:, 3]
v_ra, v_dec, v_rad = vraw[:, 4], vraw[:, 5], vraw[:, 6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_gal = SkyCoord(ra=v_ra * u.deg, dec=v_dec * u.deg).galactic
sel = (v_z > 0.02) & (v_z < 0.114) & (v_rad >= 12.0) & (np.abs(v_gal.b.deg) > 20.0)
lon, lat = v_gal.l.deg[sel], v_gal.b.deg[sel]
Rv = v_rad[sel] / H
Dc = v_dc[sel] / H
TH_COM = np.degrees(np.arctan2(Rv, Dc))
N = int(sel.sum())
void_ecl = np.abs(SkyCoord(l=lon * u.deg, b=lat * u.deg, frame="galactic")
                  .barycentrictrueecliptic.lat.deg)
print(f"voids {N}", flush=True)

k512 = hp.smoothing(hp.read_map(DATA / "planck_kappa_mv_512.fits"),
                    fwhm=np.deg2rad(0.5))
K256 = hp.ud_grade(k512, 256)
VEC256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T


def measure_one(args):
    lo, la, th = args
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = hp.query_disc(256, c, np.deg2rad(1.8 * th), inclusive=True)
    cosang = VEC256[pix] @ c
    vals = K256[pix]
    c1 = np.cos(np.deg2rad(th))
    c14 = np.cos(np.deg2rad(1.4 * th)); c18 = np.cos(np.deg2rad(1.8 * th))
    return vals[cosang > c1].mean() - vals[(cosang <= c14) & (cosang > c18)].mean()


def measure_many(lons, lats, ths, pool):
    args = [(float(a), float(b), float(t)) for a, b, t in zip(lons, lats, ths)]
    return np.array(pool.map(measure_one, args, chunksize=64))


def stats(x):
    x = np.asarray(x, float)
    return {"centre": float(x.mean()), "stack_std": float(x.std()),
            "se_of_centre": float(x.std() / np.sqrt(len(x))),
            "n_stacks": int(len(x))}


gal = np.loadtxt(DATA / "V2_nsa_v1_0_1_gal.txt", skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
g_ecl = np.abs(SkyCoord(l=gl * u.deg, b=gb * u.deg, frame="galactic")
               .barycentrictrueecliptic.lat.deg)

out = {"date": "2026-12-14", "n_voids": N,
       "note": "checks only; no significance evaluation"}

# unit vectors of void centres (galactic)
th_v = np.deg2rad(90.0 - lat); ph_v = np.deg2rad(lon)
C = np.stack([np.sin(th_v) * np.cos(ph_v), np.sin(th_v) * np.sin(ph_v),
              np.cos(th_v)], axis=1)
# tangent basis
E1 = np.stack([-np.sin(ph_v), np.cos(ph_v), np.zeros(N)], axis=1)
E2 = np.cross(C, E1)

with Pool(4) as pool:
    real_vals = measure_many(lon, lat, TH_COM, pool)
    real_mean = float(real_vals.mean())
    print("real x1e4", real_mean * 1e4, flush=True)

    # ---- (1) local offset control, 150 realizations ----
    rng = np.random.default_rng(20261216)
    stack_means, paired_diffs = [], []
    frac_lowb = []
    for s in range(150):
        az = rng.uniform(0, 2 * np.pi, N)
        # area-uniform radius in annulus 8-15 deg
        r_deg = np.sqrt(rng.uniform(8.0**2, 15.0**2, N))
        r = np.deg2rad(r_deg)
        tang = np.cos(az)[:, None] * E1 + np.sin(az)[:, None] * E2
        P = np.cos(r)[:, None] * C + np.sin(r)[:, None] * tang
        la_o = 90.0 - np.degrees(np.arccos(np.clip(P[:, 2], -1, 1)))
        lo_o = np.degrees(np.arctan2(P[:, 1], P[:, 0])) % 360.0
        frac_lowb.append(float(np.mean(np.abs(la_o) <= 20.0)))
        v = measure_many(lo_o, la_o, TH_COM, pool)
        stack_means.append(v.mean())
        paired_diffs.append((real_vals - v).mean())
    lc = stats(stack_means)
    pd = stats(paired_diffs)
    out["local_offset_control_mult1"] = {
        "design": "150 realizations seed 20261216; per void random azimuth, area-uniform radius 8-15 deg; theta = void comoving theta; mult1 NSIDE256; no footprint/|b| restriction on offset centres",
        "centre": lc,
        "real_kappa_nside256_mult1": real_mean,
        "real_minus_centre": real_mean - lc["centre"],
        "paired_diff_per_realization": pd,
        "mean_fraction_offset_centres_abs_b_le_20": float(np.mean(frac_lowb)),
        "reference_centres": {"unstratified": 2.72e-4,
                              "stratified_b": 2.26e-4,
                              "stratified_2d": 1.34e-4}}
    print("(1) local centre x1e4", lc["centre"] * 1e4, "+/-",
          lc["se_of_centre"] * 1e4, "diff", (real_mean - lc["centre"]) * 1e4,
          "paired", pd["centre"] * 1e4, "+/-", pd["se_of_centre"] * 1e4,
          "frac|b|<=20", np.mean(frac_lowb), flush=True)

    # ---- (2) 2D cell pool audit, replicating v139 draws ----
    void_2d = [[int(np.sum((np.abs(lat) >= a) & (np.abs(lat) < b)
                            & (void_ecl >= c_) & (void_ecl < d_)))
                for c_, d_ in EBANDS] for a, b in BANDS]
    pools = [[np.where((np.abs(gb) >= a) & (np.abs(gb) < b)
                       & (g_ecl >= c_) & (g_ecl < d_))[0]
              for c_, d_ in EBANDS] for a, b in BANDS]
    # replicate rng sequence of v139 (2b): per stack, per cell in order,
    # choice(pool_ix) then choice(theta_pool)
    rng3 = np.random.default_rng(20261215)
    uniq_per_stack = [[[] for _ in EBANDS] for _ in BANDS]
    all_drawn = [[set() for _ in EBANDS] for _ in BANDS]
    for s in range(150):
        for i, (a, b) in enumerate(BANDS):
            for j, (c_, d_) in enumerate(EBANDS):
                nv = void_2d[i][j]
                if nv == 0:
                    continue
                ix = rng3.choice(pools[i][j], nv, replace=True)
                th_pool = TH_COM[(np.abs(lat) >= a) & (np.abs(lat) < b)
                                 & (void_ecl >= c_) & (void_ecl < d_)]
                rng3.choice(th_pool, nv, replace=True)
                uniq_per_stack[i][j].append(len(np.unique(ix)))
                all_drawn[i][j].update(ix.tolist())
    cells = []
    for i, (a, b) in enumerate(BANDS):
        row = []
        for j, (c_, d_) in enumerate(EBANDS):
            nv = void_2d[i][j]
            u = uniq_per_stack[i][j]
            row.append({
                "abs_b": [a, b], "abs_beta": [c_, d_],
                "void_count": nv,
                "nsa_pool_size": int(len(pools[i][j])),
                "mean_unique_drawn_per_stack": float(np.mean(u)) if u else None,
                "duplicate_rate_per_stack": (float(1 - np.mean(u) / nv)
                                             if nv else None),
                "unique_over_150_stacks": len(all_drawn[i][j])})
        cells.append(row)
    out["cell_pool_audit_2d"] = {
        "design": "replicates v139 stratified-2D draws seed 20261215, 150 stacks; duplicate_rate = 1 - mean_unique/void_count per stack",
        "abs_b_bands": BANDS, "abs_beta_bands": EBANDS,
        "cells": cells}
    for row in cells:
        for cell in row:
            print("(2)", cell["abs_b"], cell["abs_beta"],
                  "voids", cell["void_count"], "pool", cell["nsa_pool_size"],
                  "uniq/stack", cell["mean_unique_drawn_per_stack"],
                  "dup", cell["duplicate_rate_per_stack"], flush=True)

(BH / "v140_kappa_local.json").write_text(json.dumps(out, indent=2))
print("saved")
