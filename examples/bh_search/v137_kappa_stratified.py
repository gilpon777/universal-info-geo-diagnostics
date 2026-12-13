"""v137: kappa stratified controls + ecliptic bands + aperture covariance GLS.

ChatGPT v136-A / Claude v136 review checks. No significance evaluation.
Frozen rules/labels untouched. No sharing.
(1) |b|-stratified control preserving the 441-void |b| distribution
    (band counts matched; theta resampled within band), mult 1.0,
    NSIDE256, 150 stacks. Reweighted centre from v136 band centres as
    analytic cross-check.
(2) Ecliptic-latitude stratification of the same v136 draws (mult 1.0)
    vs galactic-latitude stratification.
(3) 6x6 covariance of aperture multipliers over the 150 stacks;
    GLS fit centre = A*mult^2 (and with intercept) vs diagonal-only.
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
BANDS = [(20, 30), (30, 45), (45, 60), (60, 90)]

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
    return np.array(pool.map(measure_mults, args, chunksize=64))  # (n,6)


def stats(x):
    x = np.asarray(x, float)
    return {"centre": float(x.mean()), "stack_std": float(x.std()),
            "se_of_centre": float(x.std() / np.sqrt(len(x))),
            "n_stacks": int(len(x))}


# NSA pool
gal = np.loadtxt(DATA / "V2_nsa_v1_0_1_gal.txt", skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]

# v136 draws (identical)
rng = np.random.default_rng(20261210)
draws = []
for s in range(150):
    ix = rng.integers(0, len(gl), N)
    th_r = rng.choice(TH_COM, N, replace=True)
    draws.append((gl[ix], gb[ix], th_r))

out = {"date": "2026-12-14", "n_voids": N,
       "note": "checks only; no significance evaluation"}

with Pool(4) as pool:
    # real values (NSIDE256, all mults; mult1 gate vs v136 -4.02e-4)
    real_vals = measure_many(lon, lat, TH_COM, pool)
    real_mean = real_vals.mean(axis=0)
    print("real means x1e4", real_mean * 1e4, flush=True)

    # ---- (3)+(2): per-centre values for v136 draws, all mults ----
    stack_means = []          # (150,6)
    per_centre_m1 = []        # list of arrays mult=1.0
    for lo_s, la_s, th_s in draws:
        v = measure_many(lo_s, la_s, th_s, pool)
        stack_means.append(v.mean(axis=0))
        per_centre_m1.append(v[:, 2])
    stack_means = np.array(stack_means)
    centres = stack_means.mean(axis=0)
    cov_stack = np.cov(stack_means.T, ddof=1)
    cov_centre = cov_stack / 150.0
    se_diag = np.sqrt(np.diag(cov_centre))
    print("centres x1e4", centres * 1e4, "se", se_diag * 1e4, flush=True)

    def gls(X, y, C):
        Ci = np.linalg.inv(C)
        beta = np.linalg.solve(X.T @ Ci @ X, X.T @ Ci @ y)
        covb = np.linalg.inv(X.T @ Ci @ X)
        r = y - X @ beta
        return beta, np.sqrt(np.diag(covb)), float(r @ Ci @ r)

    m = np.array(MULTS); x = m ** 2
    fits = {}
    for name, X in [("A_mult2", x.reshape(-1, 1)),
                    ("intercept_A_mult2", np.column_stack([np.ones_like(x), x]))]:
        b_g, se_g, chi_g = gls(X, centres, cov_centre)
        b_d, se_d, chi_d = gls(X, centres, np.diag(np.diag(cov_centre)))
        fits[name] = {
            "gls_full_cov": {"beta": b_g.tolist(), "beta_se": se_g.tolist(),
                             "chi2": chi_g, "dof": int(len(m) - X.shape[1])},
            "diagonal_only": {"beta": b_d.tolist(), "beta_se": se_d.tolist(),
                              "chi2": chi_d, "dof": int(len(m) - X.shape[1])}}
        print(name, fits[name], flush=True)
    corr = cov_stack / np.outer(np.sqrt(np.diag(cov_stack)),
                                 np.sqrt(np.diag(cov_stack)))
    out["aperture_covariance_gls"] = {
        "design": "same 150 stacks seed 20261210 NSIDE256; per-stack means at 6 multipliers from same centres",
        "multipliers": MULTS,
        "centres": centres.tolist(), "se_diagonal": se_diag.tolist(),
        "covariance_of_centre": cov_centre.tolist(),
        "correlation_of_stack_means": corr.tolist(),
        "fits": fits}

    # ---- (2) galactic vs ecliptic latitude bands, mult 1.0 ----
    def band_table(coord_abs_per_stack, bands):
        rows = []
        for lo_b, hi_b in bands:
            means, counts = [], []
            for vals, ab in zip(per_centre_m1, coord_abs_per_stack):
                msk = (ab >= lo_b) & (ab < hi_b)
                counts.append(int(msk.sum()))
                means.append(float(vals[msk].mean()) if msk.sum() else np.nan)
            rows.append({"abs_lat_range_deg": [lo_b, hi_b],
                         "mean_centres_per_stack": float(np.mean(counts)),
                         **stats([v for v in means if np.isfinite(v)])})
        # weighted spread of band centres (weights = mean counts)
        w = np.array([r["mean_centres_per_stack"] for r in rows])
        c = np.array([r["centre"] for r in rows])
        wmean = float(np.sum(w * c) / np.sum(w))
        wvar = float(np.sum(w * (c - wmean) ** 2) / np.sum(w))
        return {"bands": rows, "count_weighted_mean": wmean,
                "count_weighted_band_centre_std": float(np.sqrt(wvar))}

    gal_abs = [np.abs(la_s) for _, la_s, _ in draws]
    ecl_abs = []
    for lo_s, la_s, _ in draws:
        sc = SkyCoord(l=lo_s * u.deg, b=la_s * u.deg, frame="galactic")
        ecl_abs.append(np.abs(sc.barycentrictrueecliptic.lat.deg))
    out["latitude_bands_mult1"] = {
        "design": "same draws/values as (3), mult 1.0; per-stack band mean over 150 stacks",
        "galactic_abs_b": band_table(gal_abs, BANDS),
        "ecliptic_abs_beta": band_table(ecl_abs, [(0, 20), (20, 40), (40, 60), (60, 90)])}
    print("(2) gal std", out["latitude_bands_mult1"]["galactic_abs_b"]["count_weighted_band_centre_std"] * 1e4,
          "ecl std", out["latitude_bands_mult1"]["ecliptic_abs_beta"]["count_weighted_band_centre_std"] * 1e4, flush=True)

    # ---- (1) |b|-stratified control preserving void distribution ----
    void_counts = []
    for lo_b, hi_b in BANDS:
        void_counts.append(int(np.sum((np.abs(lat) >= lo_b) & (np.abs(lat) < hi_b))))
    print("void band counts", void_counts, flush=True)
    rng2 = np.random.default_rng(20261213)
    strat_means = []
    for s in range(150):
        lo_all, la_all, th_all = [], [], []
        for (lo_b, hi_b), nv in zip(BANDS, void_counts):
            pool_ix = np.where((np.abs(gb) >= lo_b) & (np.abs(gb) < hi_b))[0]
            ix = rng2.choice(pool_ix, nv, replace=True)
            th_pool = TH_COM[(np.abs(lat) >= lo_b) & (np.abs(lat) < hi_b)]
            lo_all.append(gl[ix]); la_all.append(gb[ix])
            th_all.append(rng2.choice(th_pool, nv, replace=True))
        v = measure_many(np.concatenate(lo_all), np.concatenate(la_all),
                         np.concatenate(th_all), pool)
        strat_means.append(v[:, 2].mean())
    strat = stats(strat_means)
    # analytic reweighting of v136 band centres by void fractions
    v136 = json.loads((BH / "v136_kappa_checks.json").read_text())
    band_c = np.array([r["centre"] for r in
                       v136["latitude_stratified_control"]["by_multiplier"]["1.0"]["bands"]])
    frac = np.array(void_counts) / N
    reweighted = float(np.sum(frac * band_c))
    out["stratified_control_mult1"] = {
        "design": "150 stacks; per |b| band centre count = void count in band; centres from NSA pool in band; theta resampled from voids in band; NSIDE256; seed 20261213",
        "void_band_counts": void_counts, "void_band_fractions": frac.tolist(),
        "stratified_centre": strat,
        "reweighted_from_v136_band_centres": reweighted,
        "unstratified_centre_v136": float(centres[2]),
        "real_kappa_nside256": float(real_mean[2]),
        "real_minus_stratified_centre": float(real_mean[2] - strat["centre"]),
        "real_minus_unstratified_centre": float(real_mean[2] - centres[2])}
    print("(1)", out["stratified_control_mult1"], flush=True)

(BH / "v137_kappa_stratified.json").write_text(json.dumps(out, indent=2))
print("saved")
