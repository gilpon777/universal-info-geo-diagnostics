"""v136: kappa checks following Claude/ChatGPT v135 reviews (2026-12-13).

(1) Aperture-scan control centre SEs (from v135 json) + weighted fit
    centre = A * mult^2, residuals.
(2) Latitude-stratified control centres: same 150x441 draws as v133/v135
    (seed 20261210, NSIDE256), per-centre compensated kappa at mult
    0.5/1.0/2.0, stratified by |b| band of the drawn centre.
(3) Resolution mismatch: real/control x NSIDE256/512, same smoothing
    (0.5deg FWHM at 512, ud_grade to 256), same aperture, comoving
    theta mult 1.0.  Real 441 void centres; control 150 stacks.
No significance evaluation.  Frozen rules/labels untouched.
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
print(f"voids {N}", flush=True)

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


out = {"date": "2026-12-13", "n_voids": N,
       "note": "checks only; no significance evaluation"}

# ---- (1) m^2 fit from v135 aperture scan ----
v135 = json.loads((BH / "v135_kappa_aperture.json").read_text())
mult = np.array([r["multiplier"] for r in v135["rows"]])
cen = np.array([r["control"]["centre"] for r in v135["rows"]])
se = np.array([r["control"]["se_of_centre"] for r in v135["rows"]])
x = mult ** 2
w = 1.0 / se ** 2
A = float(np.sum(w * x * cen) / np.sum(w * x * x))
A_se = float(1.0 / np.sqrt(np.sum(w * x * x)))
# also fit with intercept for comparison
X = np.column_stack([np.ones_like(x), x])
Wm = np.diag(w)
beta = np.linalg.solve(X.T @ Wm @ X, X.T @ Wm @ cen)
rows1 = []
for m, c, s in zip(mult, cen, se):
    pred = A * m * m
    rows1.append({"multiplier": float(m), "centre": float(c), "se": float(s),
                  "pred_A_mult2": float(pred), "residual": float(c - pred),
                  "residual_over_se": float((c - pred) / s)})
chi2 = float(np.sum(((cen - A * x) / se) ** 2))
chi2_int = float(np.sum(((cen - X @ beta) / se) ** 2))
out["aperture_m2_fit"] = {
    "model": "centre = A * mult^2, weighted by 1/SE^2 (SE = 150-stack standard error)",
    "A": A, "A_se": A_se, "chi2": chi2, "dof": int(len(mult) - 1),
    "with_intercept": {"intercept": float(beta[0]), "A": float(beta[1]),
                       "chi2": chi2_int, "dof": int(len(mult) - 2)},
    "rows": rows1}
print("(1) A", A, "chi2/dof", chi2, len(mult) - 1, flush=True)

# ---- regenerate draws (identical to v133/v135) ----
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

BANDS = [(20, 30), (30, 45), (45, 60), (60, 90)]

with Pool(4) as pool:
    # ---- (2) latitude stratification, NSIDE256 ----
    strat = {}
    for m in (0.5, 1.0, 2.0):
        band_stack_means = {b: [] for b in BANDS}
        band_counts = {b: [] for b in BANDS}
        all_means = []
        for lo_s, la_s, th_s in draws:
            vals = measure_many(lo_s, la_s, th_s * m, 256, pool)
            all_means.append(vals.mean())
            ab = np.abs(la_s)
            for b in BANDS:
                msk = (ab >= b[0]) & (ab < b[1])
                band_counts[b].append(int(msk.sum()))
                band_stack_means[b].append(float(vals[msk].mean()))
        strat[str(m)] = {
            "all": stats(all_means),
            "bands": [{"abs_b_range_deg": list(b),
                       "mean_centres_per_stack": float(np.mean(band_counts[b])),
                       **stats(band_stack_means[b])} for b in BANDS]}
        print("(2) mult", m, "all centre", strat[str(m)]["all"]["centre"], flush=True)
    out["latitude_stratified_control"] = {
        "design": "same 150x441 draws seed 20261210, NSIDE256; per-stack band mean, centre/SE over 150 stacks",
        "by_multiplier": strat}

    # ---- (3) resolution 4 series, mult 1.0 ----
    series = {}
    for ns in (256, 512):
        real_vals = measure_many(lon, lat, TH_COM, ns, pool)
        jk = (real_vals.sum() - real_vals) / (N - 1)
        jk_sig = float(np.sqrt((N - 1) * np.sum((jk - jk.mean()) ** 2)) / np.sqrt(N))
        means = []
        for lo_s, la_s, th_s in draws:
            vals = measure_many(lo_s, la_s, th_s, ns, pool)
            means.append(vals.mean())
        series[str(ns)] = {
            "real": {"mean": float(real_vals.mean()), "jackknife_sigma": jk_sig},
            "control": stats(means),
            "real_minus_centre": float(real_vals.mean() - np.mean(means))}
        print("(3) NSIDE", ns, series[str(ns)], flush=True)
    out["resolution_4series"] = {
        "design": "comoving theta mult 1.0; map smoothed 0.5deg FWHM at NSIDE512, ud_grade to 256; real=441 voids, control=150 stacks seed 20261210",
        "by_nside": series,
        "gates_recorded": {"real_512": -0.0003704991640402801,
                           "control_256_centre": 0.00027152921702507695}}

(BH / "v136_kappa_checks.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
