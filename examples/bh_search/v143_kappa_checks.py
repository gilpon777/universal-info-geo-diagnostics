"""v143: checks from Claude v142 / ChatGPT v142-A reviews.
No significance evaluation. Frozen rules/labels untouched. No sharing.
(1) Local-offset centres (v142 design, seed 20261218) split by NSA
    footprint approximation inside/outside; mult 1.0 centre each.
(2) Real kappa excluding largest-theta void; leave-one-out range.
(3) Fraction of sampled offset distances violating d > 3.6*m*theta+Delta
    for m >= 1.25 (record only, no resampling).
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
MULTS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]

vraw = np.loadtxt(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_xyz, v_z = vraw[:, 0:3], vraw[:, 3]
v_ra, v_dec, v_rad = vraw[:, 4], vraw[:, 5], vraw[:, 6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_gal = SkyCoord(ra=v_ra * u.deg, dec=v_dec * u.deg).galactic
sel = (v_z > 0.02) & (v_z < 0.114) & (v_rad >= 12.0) & (np.abs(v_gal.b.deg) > 20.0)
lon, lat = v_gal.l.deg[sel], v_gal.b.deg[sel]
Rv = v_rad[sel] / H
Dc = v_dc[sel] / H
TH = np.degrees(np.arctan2(Rv, Dc))
N = int(sel.sum())
print(f"voids {N} theta max {TH.max():.3f} argmax {TH.argmax()}", flush=True)

k512 = hp.smoothing(hp.read_map(DATA / "planck_kappa_mv_512.fits"),
                    fwhm=np.deg2rad(0.5))
K256 = hp.ud_grade(k512, 256)
VEC256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T


def measure1(args):
    lo, la, th = args
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = hp.query_disc(256, c, np.deg2rad(1.8 * th), inclusive=True)
    cosang = VEC256[pix] @ c
    vals = K256[pix]
    return vals[cosang > np.cos(np.deg2rad(th))].mean() - vals[
        (cosang <= np.cos(np.deg2rad(1.4 * th)))
        & (cosang > np.cos(np.deg2rad(1.8 * th)))].mean()


def measure_many(lons, lats, ths, pool):
    return np.array(pool.map(measure1,
                             [(float(a), float(b), float(t))
                              for a, b, t in zip(lons, lats, ths)],
                             chunksize=64))


gal = np.loadtxt(DATA / "V2_nsa_v1_0_1_gal.txt", skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
occ64 = np.zeros(hp.nside2npix(64), bool)
occ64[hp.ang2pix(64, np.deg2rad(90.0 - gb), np.deg2rad(gl))] = True


def in_fp(lons, lats):
    return occ64[hp.ang2pix(64, np.deg2rad(90.0 - np.asarray(lats)),
                            np.deg2rad(np.asarray(lons) % 360.0))]


th_v = np.deg2rad(90.0 - lat); ph_v = np.deg2rad(lon)
C = np.stack([np.sin(th_v) * np.cos(ph_v), np.sin(th_v) * np.sin(ph_v),
              np.cos(th_v)], axis=1)
E1 = np.stack([-np.sin(ph_v), np.cos(ph_v), np.zeros(N)], axis=1)
E2 = np.cross(C, E1)

out = {"date": "2026-12-14", "n_voids": N,
       "note": "checks only; no significance evaluation",
       "footprint_approx": "NSIDE64 pixels containing NSA galaxies with |b|>20"}

with Pool(4) as pool:
    real = measure_many(lon, lat, TH, pool)
    imax = int(TH.argmax())
    loo = np.array([np.delete(real, i).mean() for i in range(N)])
    pseudo = N * real.mean() - (N - 1) * loo
    out["real_mult1"] = {
        "mean_all": float(real.mean()),
        "jackknife_se": float(pseudo.std(ddof=1) / np.sqrt(N)),
        "largest_void": {"index": imax, "theta_deg": float(TH[imax]),
                         "b_deg": float(lat[imax]),
                         "real_value": float(real[imax])},
        "mean_excluding_largest": float(np.delete(real, imax).mean()),
        "leave_one_out_mean_min": float(loo.min()),
        "leave_one_out_mean_max": float(loo.max()),
        "leave_one_out_argmin_index": int(loo.argmin()),
        "leave_one_out_argmax_index": int(loo.argmax())}
    print("real x1e4", real.mean() * 1e4,
          "excl max", np.delete(real, imax).mean() * 1e4,
          "loo range", loo.min() * 1e4, loo.max() * 1e4, flush=True)

    out["local_offset"] = {}
    for delta in (2.0, 5.0, 10.0):
        dmin = 3.6 * TH + delta
        dmax = dmin + 7.0
        rng = np.random.default_rng(20261218)
        stack_all, stack_in, stack_out, frac_in = [], [], [], []
        paired_all, paired_excl_max = [], []
        viol = {m: [0, 0] for m in MULTS if m >= 1.25}  # [viol, total]
        for s in range(150):
            lo_o = np.zeros(N); la_o = np.zeros(N); d_o = np.zeros(N)
            valid = np.zeros(N, bool)
            remaining = np.arange(N); tries = 0
            while len(remaining) > 0 and tries < 500:
                tries += 1
                m_ = len(remaining)
                az = rng.uniform(0, 2 * np.pi, m_)
                cosr = rng.uniform(np.cos(np.deg2rad(dmax[remaining])),
                                   np.cos(np.deg2rad(dmin[remaining])))
                r = np.arccos(np.clip(cosr, -1, 1))
                tang = (np.cos(az)[:, None] * E1[remaining]
                        + np.sin(az)[:, None] * E2[remaining])
                P = np.cos(r)[:, None] * C[remaining] + np.sin(r)[:, None] * tang
                la_c = 90.0 - np.degrees(np.arccos(np.clip(P[:, 2], -1, 1)))
                lo_c = np.degrees(np.arctan2(P[:, 1], P[:, 0])) % 360.0
                ok = np.abs(la_c) > 20.0
                lo_o[remaining[ok]] = lo_c[ok]; la_o[remaining[ok]] = la_c[ok]
                d_o[remaining[ok]] = np.degrees(r[ok])
                valid[remaining[ok]] = True
                remaining = remaining[~ok]
            v = measure_many(lo_o[valid], la_o[valid], TH[valid], pool)
            fp = in_fp(lo_o[valid], la_o[valid])
            stack_all.append(v.mean())
            stack_in.append(v[fp].mean()); stack_out.append(v[~fp].mean())
            frac_in.append(fp.mean())
            paired_all.append((real[valid] - v).mean())
            keep = valid.copy(); keep[imax] = False
            # v aligns with valid indices; map keep subset positions
            pos = {idx: k for k, idx in enumerate(np.where(valid)[0])}
            kk = [pos[i] for i in np.where(keep)[0] if i in pos]
            paired_excl_max.append((real[keep] - v[kk]).mean())
            for m_ in viol:
                viol[m_][0] += int(np.sum(d_o[valid] <= 3.6 * m_ * TH[valid] + delta))
                viol[m_][1] += int(valid.sum())

        def st(x):
            x = np.asarray(x)
            return {"centre": float(x.mean()),
                    "se_of_centre": float(x.std() / np.sqrt(len(x))),
                    "stack_std": float(x.std()), "n_stacks": int(len(x))}
        rec = {"design": f"v142 design d_min=3.6theta+{delta}deg seed 20261218",
               "centre_all": st(stack_all),
               "centre_inside_footprint": st(stack_in),
               "centre_outside_footprint": st(stack_out),
               "footprint_inside_fraction_mean": float(np.mean(frac_in)),
               "real_minus_centre_all": float(real.mean() - np.mean(stack_all)),
               "real_minus_centre_inside_only": float(real.mean() - np.mean(stack_in)),
               "paired_diff": st(paired_all),
               "paired_diff_excluding_largest_void": st(paired_excl_max),
               "nonoverlap_violation_fraction_by_mult":
                   {str(m_): viol[m_][0] / viol[m_][1] for m_ in viol}}
        out["local_offset"][f"delta_{int(delta)}deg"] = rec
        print(f"Delta {delta}: all {np.mean(stack_all)*1e4:.3f} "
              f"in {np.mean(stack_in)*1e4:.3f} out {np.mean(stack_out)*1e4:.3f} "
              f"frac_in {np.mean(frac_in):.3f} paired {np.mean(paired_all)*1e4:.3f} "
              f"paired_exclmax {np.mean(paired_excl_max)*1e4:.3f} "
              f"viol {rec['nonoverlap_violation_fraction_by_mult']}", flush=True)

(BH / "v143_kappa_checks.json").write_text(json.dumps(out, indent=2))
print("saved")
