"""v135: kappa control-centre aperture dependence (2026-12-13).

Claude v132-v134 point: kappa random-position centre is +2..3e-4
(theory template -1.5e-4) and moves when theta changes 9%; scan
aperture multiplier around comoving theta to see if the bias is
aperture-dependent (map systematics) or flat.
Design identical to v133 footprint randoms: 150 stacks x 441 NSA
galaxy centres |b|>20, theta resampled with replacement, NSIDE256,
seed 20261210; same centres/theta draws, theta scaled by multiplier.
Real kappa stack at 441 void centres, NSIDE512, same multipliers.
Gate: multiplier 1.0 reproduces v133 centre +2.715e-4 and
v131 real comoving -3.70e-4.  No significance evaluation.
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
TH_COM = np.degrees(np.arctan2(Rv, Dc))
N = int(sel.sum())
print(f"voids {N} theta_comoving median {np.median(TH_COM):.4f}", flush=True)

k512 = hp.smoothing(hp.read_map(DATA / "planck_kappa_mv_512.fits"),
                    fwhm=np.deg2rad(0.5))
MAPS = {512: k512, 256: hp.ud_grade(k512, 256)}
VEC = {ns: np.array(hp.pix2vec(ns, np.arange(hp.nside2npix(ns)))).T
       for ns in (512, 256)}
print("maps ready", flush=True)


def measure_one(args):
    lo, la, th, ns = args
    k = MAPS[ns]
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = hp.query_disc(ns, c, np.deg2rad(1.8 * th), inclusive=True)
    cosang = VEC[ns][pix] @ c
    vals = k[pix]
    c1 = np.cos(np.deg2rad(th))
    c14 = np.cos(np.deg2rad(1.4 * th)); c18 = np.cos(np.deg2rad(1.8 * th))
    return vals[cosang > c1].mean() - vals[(cosang <= c14) & (cosang > c18)].mean()


def measure_many(lons, lats, ths, ns, pool):
    args = [(float(a), float(b), float(t), ns) for a, b, t in zip(lons, lats, ths)]
    return np.array(pool.map(measure_one, args, chunksize=128))


def stats(x):
    x = np.asarray(x, float)
    return {"centre": float(x.mean()), "stack_std": float(x.std()),
            "se_of_centre": float(x.std() / np.sqrt(len(x))), "n_stacks": int(len(x))}


# regenerate identical centres/theta draws as v133 (seed 20261210)
gal = np.loadtxt(DATA / "V2_nsa_v1_0_1_gal.txt", skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
rng = np.random.default_rng(20261210)
draws = []
for s in range(150):
    ix = rng.integers(0, len(gl), N)
    th_r = rng.choice(TH_COM, N, replace=True)
    draws.append((gl[ix], gb[ix], th_r))

out = {"date": "2026-12-13", "n_voids": N,
       "theta_comoving_deg_median": float(np.median(TH_COM)),
       "design": "150 stacks x 441 NSA centres |b|>20, theta resampled, NSIDE256, seed 20261210 (v133 footprint randoms); theta x multiplier",
       "real_design": "441 void centres, NSIDE512, theta_comoving x multiplier",
       "note": "aperture scan only; no significance evaluation",
       "rows": []}

with Pool(4) as pool:
    base_means = None
    for m in MULTS:
        means = []
        for lo_s, la_s, th_s in draws:
            vals = measure_many(lo_s, la_s, th_s * m, 256, pool)
            means.append(vals.mean())
        means = np.array(means)
        if m == 1.0:
            base_means = means
        real_vals = measure_many(lon, lat, TH_COM * m, 512, pool)
        # void jackknife for real stack
        jk = (real_vals.sum() - real_vals) / (N - 1)
        jk_sig = float(np.sqrt((N - 1) * np.sum((jk - jk.mean()) ** 2)) / np.sqrt(N))
        row = {"multiplier": m,
               "theta_median_deg": float(np.median(TH_COM) * m),
               "control": stats(means),
               "real_kappa": {"mean": float(real_vals.mean()),
                              "jackknife_sigma": jk_sig},
               "real_minus_control_centre": float(real_vals.mean() - means.mean())}
        if base_means is not None and m != 1.0:
            row["control_paired_delta_vs_mult1"] = stats(means - base_means)
        out["rows"].append(row)
        print(m, row["control"]["centre"], row["real_kappa"]["mean"], flush=True)

out["gates"] = {"recorded_control_centre_mult1": 0.0002715,
                "recorded_real_comoving": -0.0003704991640402801}
(BH / "v135_kappa_aperture.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
