"""v146: Claude v144-v145 / ChatGPT v145-A checks. No significance. No sharing.
Frozen rules/labels untouched.

(1) kappa robust estimators at all aperture multipliers 0.5-2.0:
    real 441 voids and unstratified control (150 stacks x 441 NSA centres
    |b|>20, theta resampled, seed 20261210 as v136/v139/v142), NSIDE256,
    comoving theta. Estimators applied identically to real per-void values
    and to each control stack's per-centre values: mean, median,
    5% trimmed mean. Control centre = mean over 150 stacks of the
    per-stack estimator; SE = stack std / sqrt(150).
    Difference vector = real estimator - control centre, per multiplier.
    Gate: real mean mult1 = -4.02e-4, median +0.88e-4, trim5 -1.10e-4.

(2) Roman microlensing FIM (toy model, as roman_microlens_scan.py):
    physical params [ln M, ln pi_rel, ln mu, u0, t0/tE, ln q].
    Time-origin fix: t0 = th[4] * tE_b (varied tE), not fiducial tE.
    Stages: photometry only; + astrometric ln theta_E observable
    (assumed sigma_ln_thetaE = 0.05, single summary observable);
    + parallax ln pi_E observable (assumed sigma_ln_piE = 0.10),
    pi_E = pi_rel / theta_E. Report eigenvalues, null dimension
    (eig <= 1e-10 * eig_max), r_eff, marginal sigmas (pinv if singular).
    Assumed sigmas are illustrative; null-dimension count is
    sigma-independent as long as sigma is finite.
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

# ---------------- (1) kappa robust estimators ----------------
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

out = {"date": "2026-12-14", "n_voids": N, "multipliers": MULTS,
       "note": "checks only; no significance evaluation"}

with Pool(4) as pool:
    real_vals = measure_many(lon, lat, TH, pool)          # (441, 6)
    rng = np.random.default_rng(20261210)
    # per-stack estimator values: {est: (150, 6)}
    stack_est = {name: [] for name in ESTIMATORS}
    for s in range(150):
        ix = rng.integers(0, len(gl), N)
        th_r = rng.choice(TH, N, replace=True)
        v = measure_many(gl[ix], gb[ix], th_r, pool)      # (441, 6)
        for name, fn in ESTIMATORS.items():
            stack_est[name].append(fn(v))
    kappa = {"design": ("real 441 voids; control unstratified 150 stacks x "
                        "441 NSA centres |b|>20, theta resampled, seed "
                        "20261210; NSIDE256; comoving theta; estimator "
                        "applied per stack then averaged over stacks"),
             "estimators": {}}
    for name, fn in ESTIMATORS.items():
        real_est = fn(real_vals)
        sm = np.array(stack_est[name])
        centre = sm.mean(axis=0)
        se = sm.std(axis=0) / np.sqrt(len(sm))
        kappa["estimators"][name] = {
            "real": real_est.tolist(),
            "control_centre": centre.tolist(),
            "control_centre_se": se.tolist(),
            "control_stack_std": sm.std(axis=0).tolist(),
            "real_minus_centre": (real_est - centre).tolist(),
            "n_stacks": int(len(sm))}
        print(name, "real x1e4", np.round(real_est * 1e4, 3),
              "centre x1e4", np.round(centre * 1e4, 3),
              "diff x1e4", np.round((real_est - centre) * 1e4, 3), flush=True)
    out["kappa_robust_all_apertures"] = kappa

# ---------------- (2) Roman FIM with extra observables ----------------
CADENCE_D = 12.0 / 60.0 / 24.0
SEASON_D = 72.0
SIGMA_REL = 0.01
D_S_KPC = 8.0
KAPPA_MAS = 8.144
SIG_LN_THETAE = 0.05     # assumed astrometric summary precision (illustrative)
SIG_LN_PIE = 0.10        # assumed parallax summary precision (illustrative)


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
    # FIXED time origin: th[4] * tE_b (varied tE), was th[4] * tE (fiducial)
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

# extra summary observables (analytic gradients wrt thB)
# ln theta_E = 0.5*(ln kappa + ln M + ln pi_rel)
g_thetaE = np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0])
# ln pi_E = ln pi_rel - ln theta_E = 0.5*(ln pi_rel - ln M - ln kappa)
g_piE = np.array([-0.5, 0.5, 0.0, 0.0, 0.0, 0.0])

stages = {
    "photometry_only": F_phot,
    "phot_plus_thetaE": F_phot + np.outer(g_thetaE, g_thetaE) / SIG_LN_THETAE**2,
    "phot_plus_thetaE_plus_piE": (
        F_phot + np.outer(g_thetaE, g_thetaE) / SIG_LN_THETAE**2
        + np.outer(g_piE, g_piE) / SIG_LN_PIE**2),
    "phot_plus_piE_only": F_phot + np.outer(g_piE, g_piE) / SIG_LN_PIE**2,
}


def fim_report(F):
    lam = np.linalg.eigvalsh(F)[::-1]
    null_dim = int(np.sum(lam <= 1e-10 * lam[0]))
    lam_pos = lam[lam > 1e-14 * lam[0]]
    p = lam_pos / lam_pos.sum()
    r_eff = float(np.exp(-np.sum(p * np.log(p))))
    cov = np.linalg.pinv(F, rcond=1e-12)
    return {
        "eigenvalues": [float(x) for x in lam],
        "null_dim_eig_le_1e-10_max": null_dim,
        "n_nonzero_eig_1e-14": int(len(lam_pos)),
        "r_eff": r_eff,
        "cond": float(lam[0] / lam[-1]) if lam[-1] > 1e-14 * lam[0]
                else float("inf"),
        "sigma_marginal_pinv": {p_: float(np.sqrt(max(cov[i, i], 0.0)))
                                for i, p_ in enumerate(PARAMS)},
        "sigma_note": ("pinv-based; for singular stages these are not "
                       "finite marginal errors along null directions"),
    }


roman = {"toy_model": True,
         "fiducial": {"M_Msun": M, "D_L_kpc": D_L, "mu_mas_yr": mu,
                      "theta_E_mas": float(theta_E), "tE_d": float(tE),
                      "pi_E": float(pi_rel / theta_E), "u0": u0, "q": q, "s": s},
         "assumed_sigma_ln_thetaE": SIG_LN_THETAE,
         "assumed_sigma_ln_piE": SIG_LN_PIE,
         "sigma_note": ("illustrative summary-observable precisions; "
                        "null-dimension count independent of sigma (finite)"),
         "time_origin_fix": "t0 = th[4] * tE_b (varied tE)",
         "params": PARAMS, "stages": {}}
for name, F in stages.items():
    rep = fim_report(F)
    roman["stages"][name] = rep
    print(name, "null_dim", rep["null_dim_eig_le_1e-10_max"],
          "r_eff", round(rep["r_eff"], 3),
          "sig lnM/lnpi/lnmu",
          [round(rep["sigma_marginal_pinv"][k], 4)
           for k in ("ln M", "ln pi_rel", "ln mu")], flush=True)
out["roman_fim_extra_observables"] = roman

(BH / "v146_checks.json").write_text(json.dumps(out, indent=2))
print("saved")
