"""v147: Claude v146 / ChatGPT v146-A review checks. No significance.
No sharing. Frozen rules/labels untouched.

(1) kappa robust estimators (mean / median / 5% trimmed mean) at all
    aperture multipliers 0.5-2.0, for two stratified controls:
    - |b|-stratified (v137 design, seed 20261213): per-band centre
      count = void count, centres from NSA pool in band, theta
      resampled from voids in band.
    - |b| x |beta| 2D-stratified (v139 design, seed 20261215):
      per-cell centre count = void count, centres from NSA pool in
      cell, theta from voids in cell.
    150 stacks each, NSIDE256, comoving theta. Estimator applied
    identically to real per-void values and to each control stack's
    per-centre values; control centre = mean over 150 stacks of the
    per-stack estimator; SE = stack std / sqrt(150) (Monte Carlo
    error of the control mean, not total uncertainty).
    Gates (mult 1.0, mean): |b| centre +2.26e-4 diff -6.29e-4 (v137);
    2D centre +1.34e-4 diff -5.37e-4 (v139); real mean -4.02e-4,
    median +0.88e-4, trim5 -1.10e-4 (v145/v146).

(2) Roman toy FIM (as v146): photometry + ln theta_E summary
    observable with sigma_ln_thetaE fixed at 0.05, varying
    sigma_ln_piE; report sigma(ln M) etc. Includes sigma_ln_piE = inf
    row (= +theta_E only, null dim 1, sigma(ln M) infinite).
    Analytic expectation: var(ln M) ~ sigma_thetaE^2 + sigma_piE^2.
"""
from __future__ import annotations
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy import stats

BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
H = 0.674
MULTS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
BANDS = [(20, 30), (30, 45), (45, 60), (60, 90)]
EBANDS = [(0, 20), (20, 40), (40, 60), (60, 90)]

# ---------------- (1) kappa stratified robust estimators ----------------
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
void_ecl = np.abs(SkyCoord(l=lon * u.deg, b=lat * u.deg, frame="galactic")
                  .barycentrictrueecliptic.lat.deg)

k512 = hp.smoothing(hp.read_map(DATA / "planck_kappa_mv_512.fits"),
                    fwhm=np.deg2rad(0.5))
K256 = hp.ud_grade(k512, 256)
VEC256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T


def measure_mults(args):
    lo, la, th = args
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = hp.query_disc(256, c, np.deg2rad(1.8 * 2.0 * th), inclusive=True)
    cosang = VEC256[pix] @ c
    vals = K256[pix]
    out = []
    for m in MULTS:
        t = m * th
        c1 = np.cos(np.deg2rad(t))
        c14 = np.cos(np.deg2rad(1.4 * t)); c18 = np.cos(np.deg2rad(1.8 * t))
        out.append(vals[cosang > c1].mean()
                   - vals[(cosang <= c14) & (cosang > c18)].mean())
    return out


def measure_many(lons, lats, ths, pool):
    args = [(float(a), float(b), float(t)) for a, b, t in zip(lons, lats, ths)]
    return np.array(pool.map(measure_mults, args, chunksize=64))


ESTIMATORS = {
    "mean": lambda x: np.mean(x, axis=0),
    "median": lambda x: np.median(x, axis=0),
    "trimmed_mean_5pct": lambda x: stats.trim_mean(x, 0.05, axis=0),
}

gal = np.loadtxt(DATA / "V2_nsa_v1_0_1_gal.txt", skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
g_ecl = np.abs(SkyCoord(l=gl * u.deg, b=gb * u.deg, frame="galactic")
               .barycentrictrueecliptic.lat.deg)

out = {"date": "2026-12-14", "n_voids": N, "multipliers": MULTS,
       "note": "checks only; no significance evaluation"}


def run_control(draw_fn, pool):
    """draw_fn(rng) -> (lons, lats, ths) for one stack; rng fixed by caller
    order: caller passes a closure capturing its rng."""
    stack_est = {name: [] for name in ESTIMATORS}
    for s in range(150):
        lo_s, la_s, th_s = draw_fn()
        v = measure_many(lo_s, la_s, th_s, pool)
        for name, fn in ESTIMATORS.items():
            stack_est[name].append(fn(v))
    return {name: np.array(rows) for name, rows in stack_est.items()}


with Pool(4) as pool:
    real_vals = measure_many(lon, lat, TH, pool)
    real_est = {name: fn(real_vals) for name, fn in ESTIMATORS.items()}
    print("real mult1 x1e4",
          {k: round(float(v[2] * 1e4), 3) for k, v in real_est.items()},
          flush=True)

    # ---- |b|-stratified, v137 design/seed ----
    void_counts = [int(np.sum((np.abs(lat) >= a) & (np.abs(lat) < b)))
                   for a, b in BANDS]
    rng2 = np.random.default_rng(20261213)

    def draw_bstrat():
        lo_all, la_all, th_all = [], [], []
        for (a, b), nv in zip(BANDS, void_counts):
            pool_ix = np.where((np.abs(gb) >= a) & (np.abs(gb) < b))[0]
            ix = rng2.choice(pool_ix, nv, replace=True)
            th_pool = TH[(np.abs(lat) >= a) & (np.abs(lat) < b)]
            lo_all.append(gl[ix]); la_all.append(gb[ix])
            th_all.append(rng2.choice(th_pool, nv, replace=True))
        return (np.concatenate(lo_all), np.concatenate(la_all),
                np.concatenate(th_all))

    bstrat = run_control(draw_bstrat, pool)
    print("|b| strat done", flush=True)

    # ---- |b| x |beta| 2D-stratified, v139 design/seed ----
    void_2d = [[int(np.sum((np.abs(lat) >= a) & (np.abs(lat) < b)
                            & (void_ecl >= c) & (void_ecl < d)))
                for c, d in EBANDS] for a, b in BANDS]
    rng3 = np.random.default_rng(20261215)

    def draw_2d():
        lo_all, la_all, th_all = [], [], []
        for i, (a, b) in enumerate(BANDS):
            for j, (c, d) in enumerate(EBANDS):
                nv = void_2d[i][j]
                if nv == 0:
                    continue
                pool_ix = np.where((np.abs(gb) >= a) & (np.abs(gb) < b)
                                   & (g_ecl >= c) & (g_ecl < d))[0]
                ix = rng3.choice(pool_ix, nv, replace=True)
                th_pool = TH[(np.abs(lat) >= a) & (np.abs(lat) < b)
                             & (void_ecl >= c) & (void_ecl < d)]
                lo_all.append(gl[ix]); la_all.append(gb[ix])
                th_all.append(rng3.choice(th_pool, nv, replace=True))
        return (np.concatenate(lo_all), np.concatenate(la_all),
                np.concatenate(th_all))

    strat2d = run_control(draw_2d, pool)
    print("2D strat done", flush=True)

kappa = {"design": ("real 441 voids; controls 150 stacks each, NSIDE256, "
                    "comoving theta; estimator per stack then averaged; "
                    "|b| strat seed 20261213 (v137), 2D strat seed "
                    "20261215 (v139)"),
         "void_band_counts": void_counts,
         "void_cell_counts": void_2d,
         "controls": {}}
for cname, stack_est in [("abs_b_stratified", bstrat),
                         ("abs_b_x_abs_beta_2d_stratified", strat2d)]:
    entry = {"estimators": {}}
    for name in ESTIMATORS:
        sm = stack_est[name]
        centre = sm.mean(axis=0)
        se = sm.std(axis=0) / np.sqrt(len(sm))
        entry["estimators"][name] = {
            "real": real_est[name].tolist(),
            "control_centre": centre.tolist(),
            "control_centre_se": se.tolist(),
            "control_stack_std": sm.std(axis=0).tolist(),
            "real_minus_centre": (real_est[name] - centre).tolist(),
            "n_stacks": int(len(sm))}
        print(cname, name, "centre x1e4", np.round(centre * 1e4, 3),
              "diff x1e4", np.round((real_est[name] - centre) * 1e4, 3),
              flush=True)
    kappa["controls"][cname] = entry
out["kappa_stratified_robust_all_apertures"] = kappa

# ---------------- (2) Roman: sigma(ln M) vs parallax precision ----------------
CADENCE_D = 12.0 / 60.0 / 24.0
SEASON_D = 72.0
SIGMA_REL = 0.01
D_S_KPC = 8.0
KAPPA_MAS = 8.144
SIG_LN_THETAE = 0.05


def magnification(u):
    return (u**2 + 2.0) / (u * np.sqrt(u**2 + 4.0))


def light_curve(t, t0, u0, tE, q=None, s=None):
    u = np.sqrt(u0**2 + ((t - t0) / tE) ** 2)
    A = magnification(u)
    if q is not None:
        a_p = np.sqrt(q) * np.exp(-(np.log(s)) ** 2)
        w = np.sqrt(q) * tE
        t_p = t0 + (s - 1.0 / s) * tE * 0.5
        A = A * (1.0 + a_p * np.exp(-0.5 * ((t - t_p) / w) ** 2))
    return A


t = np.arange(0.0, SEASON_D, CADENCE_D)
M, D_L, mu = 0.5, 4.0, 5.0
pi_rel = 1.0 / D_L - 1.0 / D_S_KPC
theta_E = np.sqrt(KAPPA_MAS * M * pi_rel)
tE = theta_E / mu * 365.25
u0, q, s = 0.3, 1e-3, 1.2
t0 = SEASON_D / 2.0
PARAMS = ["ln M", "ln pi_rel", "ln mu", "u0", "t0/tE", "ln q"]
thB = np.array([np.log(M), np.log(pi_rel), np.log(mu), u0, t0 / tE, np.log(q)])


def model_B(th):
    tE_b = np.sqrt(KAPPA_MAS * np.exp(th[0]) * np.exp(th[1])) \
        / np.exp(th[2]) * 365.25
    return light_curve(t, th[4] * tE_b, th[3], tE_b, q=np.exp(th[5]), s=s)


def jac(model, theta, steps):
    cols = []
    for i, h in enumerate(steps):
        tp = theta.copy(); tp[i] += h
        tm = theta.copy(); tm[i] -= h
        cols.append((np.log(model(tp)) - np.log(model(tm))) / (2 * h))
    return np.array(cols).T


J = jac(model_B, thB, [1e-5] * 6)
F_phot = J.T @ J / SIGMA_REL**2
g_thetaE = np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0])
g_piE = np.array([-0.5, 0.5, 0.0, 0.0, 0.0, 0.0])
F_base = F_phot + np.outer(g_thetaE, g_thetaE) / SIG_LN_THETAE**2

rows = []
for sig_pi in [0.03, 0.05, 0.10, 0.20, 0.35, 0.50, 1.0, 2.0, 3.4]:
    F = F_base + np.outer(g_piE, g_piE) / sig_pi**2
    lam = np.linalg.eigvalsh(F)[::-1]
    null_dim = int(np.sum(lam <= 1e-10 * lam[0]))
    cov = np.linalg.inv(F)
    sig = {p: float(np.sqrt(cov[i, i])) for i, p in enumerate(PARAMS)}
    rows.append({"sigma_ln_piE": sig_pi, "null_dim": null_dim,
                 "sigma_marginal": sig,
                 "analytic_sqrt_sig_thetaE2_plus_sig_piE2":
                     float(np.hypot(SIG_LN_THETAE, sig_pi))})
    print("sig_piE", sig_pi, "sig lnM", round(sig["ln M"], 4),
          "lnpi", round(sig["ln pi_rel"], 4), "lnmu", round(sig["ln mu"], 4),
          "null", null_dim, flush=True)

# sigma_piE = inf row: +theta_E only, singular
lam = np.linalg.eigvalsh(F_base)[::-1]
rows.append({"sigma_ln_piE": "inf (theta_E only)",
             "null_dim": int(np.sum(lam <= 1e-10 * lam[0])),
             "sigma_marginal": {p: "inf (null direction present)"
                                for p in PARAMS},
             "analytic_sqrt_sig_thetaE2_plus_sig_piE2": "inf"})
print("sig_piE inf null", rows[-1]["null_dim"], flush=True)

out["roman_sigma_lnM_vs_parallax_precision"] = {
    "toy_model": True,
    "design": ("photometry + ln theta_E summary (sigma_ln_thetaE=0.05 "
               "fixed) + ln pi_E summary with varying sigma_ln_piE; "
               "fiducial as v146"),
    "assumed_sigma_ln_thetaE": SIG_LN_THETAE,
    "params": PARAMS,
    "rows": rows}

(BH / "v147_checks.json").write_text(json.dumps(out, indent=2))
print("saved")
