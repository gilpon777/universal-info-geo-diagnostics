"""v141: non-overlapping local-offset kappa control.

No significance evaluation. Frozen rules/labels untouched. No sharing.
Per void, offset centre at distance d with d_min = 2.8*theta + Delta
(Delta = 2/5/10 deg), radius area-uniform in [d_min, d_min+7] deg,
random azimuth, |b|>20 deg enforced by resampling. theta = void
comoving theta, mult 1.0, NSIDE256, 150 realizations per Delta.
Reference: v140 8-15 deg centre +4.82e-4.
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
print(f"voids {N} theta median {np.median(TH_COM):.3f}", flush=True)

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


th_v = np.deg2rad(90.0 - lat); ph_v = np.deg2rad(lon)
C = np.stack([np.sin(th_v) * np.cos(ph_v), np.sin(th_v) * np.sin(ph_v),
              np.cos(th_v)], axis=1)
E1 = np.stack([-np.sin(ph_v), np.cos(ph_v), np.zeros(N)], axis=1)
E2 = np.cross(C, E1)

out = {"date": "2026-12-14", "n_voids": N,
       "note": "checks only; no significance evaluation",
       "reference_v140_8_15deg_centre": 4.82e-4,
       "theta_median_deg": float(np.median(TH_COM))}

with Pool(4) as pool:
    real_vals = measure_many(lon, lat, TH_COM, pool)
    real_mean = float(real_vals.mean())
    out["real_kappa_nside256_mult1"] = real_mean
    print("real x1e4", real_mean * 1e4, flush=True)

    for delta in (2.0, 5.0, 10.0):
        dmin = 2.8 * TH_COM + delta
        rng = np.random.default_rng(20261217)
        stack_means, paired_diffs = [], []
        attempts_total = 0
        first_pass = 0
        for s in range(150):
            lo_o = np.zeros(N); la_o = np.zeros(N)
            remaining = np.arange(N)
            first = True
            while len(remaining) > 0:
                m = len(remaining)
                az = rng.uniform(0, 2 * np.pi, m)
                r_deg = np.sqrt(rng.uniform(dmin[remaining]**2,
                                            (dmin[remaining] + 7.0)**2))
                r = np.deg2rad(r_deg)
                tang = (np.cos(az)[:, None] * E1[remaining]
                        + np.sin(az)[:, None] * E2[remaining])
                P = np.cos(r)[:, None] * C[remaining] + np.sin(r)[:, None] * tang
                la_c = 90.0 - np.degrees(np.arccos(np.clip(P[:, 2], -1, 1)))
                lo_c = np.degrees(np.arctan2(P[:, 1], P[:, 0])) % 360.0
                ok = np.abs(la_c) > 20.0
                attempts_total += m
                if first:
                    first_pass += int(ok.sum())
                    first = False
                lo_o[remaining[ok]] = lo_c[ok]
                la_o[remaining[ok]] = la_c[ok]
                remaining = remaining[~ok]
            v = measure_many(lo_o, la_o, TH_COM, pool)
            stack_means.append(v.mean())
            paired_diffs.append((real_vals - v).mean())
        lc = stats(stack_means); pd = stats(paired_diffs)
        pass_rate = first_pass / (150 * N)
        out[f"delta_{int(delta)}deg"] = {
            "design": f"d_min=2.8theta+{delta}deg; radius area-uniform [d_min,d_min+7]deg; |b|>20 enforced by resampling; 150 realizations seed 20261217; mult1 NSIDE256",
            "dmin_median_deg": float(np.median(dmin)),
            "centre": lc,
            "real_minus_centre": real_mean - lc["centre"],
            "paired_diff_per_realization": pd,
            "valid_controls_per_stack": N,
            "abs_b_first_attempt_pass_rate": float(pass_rate),
            "mean_attempts_per_control": attempts_total / (150 * N)}
        print(f"Delta {delta}: centre {lc['centre']*1e4:.3f} +/- "
              f"{lc['se_of_centre']*1e4:.3f} diff {(real_mean-lc['centre'])*1e4:.3f} "
              f"paired {pd['centre']*1e4:.3f} +/- {pd['se_of_centre']*1e4:.3f} "
              f"pass {pass_rate:.4f} dmin_med {np.median(dmin):.2f}", flush=True)

(BH / "v141_kappa_offset.json").write_text(json.dumps(out, indent=2))
print("saved")
