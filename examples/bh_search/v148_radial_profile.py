"""v148: radial kappa profile per design v2 (pre-fixed criteria).
No sharing. No kappa significance. Frozen rules/labels untouched.

Bands r/theta: 0-0.5/0.5-1.0/1.0-1.4/1.4-1.8/1.8-2.5/2.5-3.6/
3.6-5.0/5.0-7.0. Real 441 voids, comoving theta, NSIDE256.
Estimators mean/median/trim5 applied identically to real and to each
control stack; control centre = mean over 150 stacks.
Controls: (1) |b|x|beta| 2D stratified, seed 20261215 (v139/v147,
main); (2) footprint-matched: centres uniform on sphere |b|>20
accepted only inside NSA footprint approx (NSIDE64 occupied pixels),
theta resampled, seed 20261219; (3) unstratified NSA centres,
seed 20261210 (v146).
Per band: footprint-inside area fraction and kappa-valid area
fraction (pixel fractions). Bands with valid fraction <50% are
excluded from interpretation (fixed in design).
Gate: mean profile reconstructs mult-1.0 compensated aperture
(real -4.02, 2D centre +1.34, diff -5.37 x1e-4, v147); median/trim
checked via direct per-void aperture values (real +0.88/-1.10,
diff -3.70/-4.45 x1e-4).

Roman error-definition correction table: sigma(ln piE)=3.4 is NOT
340% relative error. Lognormal relative std = sqrt(exp(sigma^2)-1);
relative std 340% corresponds to sigma_ln = sqrt(ln(1+3.4^2)) ~ 1.59.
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
EDGES = [0.0, 0.5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0]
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
TH = np.degrees(np.arctan2(Rv, Dc))
N = int(sel.sum())
void_ecl = np.abs(SkyCoord(l=lon * u.deg, b=lat * u.deg, frame="galactic")
                  .barycentrictrueecliptic.lat.deg)

k512 = hp.smoothing(hp.read_map(DATA / "planck_kappa_mv_512.fits"),
                    fwhm=np.deg2rad(0.5))
K256 = hp.ud_grade(k512, 256)
VALID256 = np.isfinite(K256) & (K256 > -1e20)
VEC256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T

gal = np.loadtxt(DATA / "V2_nsa_v1_0_1_gal.txt", skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
g_ecl = np.abs(SkyCoord(l=gl * u.deg, b=gb * u.deg, frame="galactic")
               .barycentrictrueecliptic.lat.deg)
occ64 = np.zeros(hp.nside2npix(64), bool)
occ64[hp.ang2pix(64, np.deg2rad(90.0 - gb), np.deg2rad(gl))] = True
_th256, _ph256 = hp.pix2ang(256, np.arange(hp.nside2npix(256)))
FP256 = occ64[hp.ang2pix(64, _th256, _ph256)]
K64 = hp.ud_grade(K256, 64)
VALID64 = np.isfinite(K64) & (K64 > -1e20)
VEC64 = np.array(hp.pix2vec(64, np.arange(hp.nside2npix(64)))).T


def measure_bands(args):
    """Returns (band_mean[8], band_count[8], fp_frac[8], valid_frac[8],
    aperture_mult1) for one centre."""
    lo, la, th = args
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    # Inner disc (r<1.8theta): exact, bands 0-3 and aperture.
    # Outer annulus (1.8-7theta): stride subsample to <=12000 pixels
    # (map is 0.5deg-smoothed; recorded in report).
    pix_in = hp.query_disc(256, c, np.deg2rad(1.8 * th), inclusive=True)
    # Outer annulus at NSIDE64 when theta>2.5deg (pixel 0.92deg <<
    # band widths >=0.7theta), else NSIDE256 with stride subsample.
    if th > 2.5:
        pix_o = hp.query_disc(64, c, np.deg2rad(7.0 * th), inclusive=True)
        cos_o = VEC64[pix_o] @ c
        outer = cos_o <= np.cos(np.deg2rad(1.8 * th))
        pix_out, cos_out = pix_o[outer], cos_o[outer]
        vals_out, valid_out, fp_out = K64[pix_out], VALID64[pix_out], occ64[pix_out]
    else:
        pix_all = hp.query_disc(256, c, np.deg2rad(7.0 * th), inclusive=True)
        cos_all = VEC256[pix_all] @ c
        outer = cos_all <= np.cos(np.deg2rad(1.8 * th))
        pix_out, cos_out = pix_all[outer], cos_all[outer]
        if len(pix_out) > 12000:
            st = int(np.ceil(len(pix_out) / 12000))
            pix_out, cos_out = pix_out[::st], cos_out[::st]
        vals_out = K256[pix_out]
        valid_out, fp_out = VALID256[pix_out], FP256[pix_out]
    pix = np.concatenate([pix_in, pix_out])
    cosang = np.concatenate([VEC256[pix_in] @ c, cos_out])
    vals_all = np.concatenate([K256[pix_in], vals_out])
    valid_all = np.concatenate([VALID256[pix_in], valid_out])
    fp_all = np.concatenate([FP256[pix_in], fp_out])
    # band index: edges in r/theta -> cos thresholds descending
    cos_edges = np.cos(np.deg2rad(np.array(EDGES) * th))  # cos(0)..cos(7th)
    # band i: cos_edges[i+1] < cosang <= cos_edges[i]; band0 includes centre
    idx = np.searchsorted(-cos_edges[1:], -cosang, side="left")
    keep = idx < 8
    idx = idx[keep]
    vals, valid_k, fp_k = vals_all[keep], valid_all[keep], fp_all[keep]
    cnt = np.bincount(idx, minlength=8).astype(float)
    vsum = np.bincount(idx, weights=np.where(valid_k, vals, 0.0),
                       minlength=8)
    vcnt = np.bincount(idx, weights=valid_k.astype(float), minlength=8)
    fpsum = np.bincount(idx, weights=fp_k.astype(float), minlength=8)
    with np.errstate(invalid="ignore", divide="ignore"):
        band_mean = np.where(vcnt > 0, vsum / np.maximum(vcnt, 1), np.nan)
        fp_frac = np.where(cnt > 0, fpsum / np.maximum(cnt, 1), np.nan)
        valid_frac = np.where(cnt > 0, vcnt / np.maximum(cnt, 1), np.nan)
    # direct mult-1.0 compensated aperture (v147 definition), exact
    pix_in = hp.query_disc(256, c, np.deg2rad(1.8 * th), inclusive=True)
    cos_in = VEC256[pix_in] @ c
    vals_in = K256[pix_in]
    c1 = np.cos(np.deg2rad(th))
    c14 = np.cos(np.deg2rad(1.4 * th)); c18 = np.cos(np.deg2rad(1.8 * th))
    ap = vals_in[cos_in > c1].mean() - vals_in[
        (cos_in <= c14) & (cos_in > c18)].mean()
    return band_mean, cnt, fp_frac, valid_frac, ap


def measure_many(lons, lats, ths, pool):
    args = [(float(a), float(b), float(t)) for a, b, t in zip(lons, lats, ths)]
    res = pool.map(measure_bands, args, chunksize=32)
    bm = np.array([r[0] for r in res])
    cnt = np.array([r[1] for r in res])
    fpf = np.array([r[2] for r in res])
    vf = np.array([r[3] for r in res])
    ap = np.array([r[4] for r in res])
    return bm, cnt, fpf, vf, ap


ESTIMATORS = {
    "mean": lambda x: np.nanmean(x, axis=0),
    "median": lambda x: np.nanmedian(x, axis=0),
    "trimmed_mean_5pct": lambda x: stats.trim_mean(
        x, 0.05, axis=0, nan_policy="omit"),
}

out = {"date": "2026-12-14", "n_voids": N, "band_edges_r_over_theta": EDGES,
       "note": "radial profile per design v2; no significance evaluation"}


def run_control(draw_fn, pool):
    stack_est = {name: [] for name in ESTIMATORS}
    stack_ap = {name: [] for name in ESTIMATORS}
    fp_acc, vf_acc = [], []
    for s in range(150):
        lo_s, la_s, th_s = draw_fn()
        bm, cnt, fpf, vf, ap = measure_many(lo_s, la_s, th_s, pool)
        for name, fn in ESTIMATORS.items():
            stack_est[name].append(fn(bm))
            stack_ap[name].append(fn(ap[:, None])[0])
        fp_acc.append(np.nanmean(fpf, axis=0))
        vf_acc.append(np.nanmean(vf, axis=0))
    return ({name: np.array(r) for name, r in stack_est.items()},
            {name: np.array(r) for name, r in stack_ap.items()},
            np.mean(fp_acc, axis=0), np.mean(vf_acc, axis=0))


with Pool(4) as pool:
    bm_r, cnt_r, fpf_r, vf_r, ap_r = measure_many(lon, lat, TH, pool)
    real_est = {name: fn(bm_r) for name, fn in ESTIMATORS.items()}
    real_ap = {name: float(fn(ap_r[:, None])[0]) for name, fn in ESTIMATORS.items()}
    # reconstruction gate (mean): disc = area-weighted bands 0,1
    disc = (bm_r[:, 0] * cnt_r[:, 0] + bm_r[:, 1] * cnt_r[:, 1]) / (
        cnt_r[:, 0] + cnt_r[:, 1])
    recon = float(np.mean(disc - bm_r[:, 3]))
    print("real aperture x1e4", {k: round(v * 1e4, 3) for k, v in real_ap.items()},
          "recon mean x1e4", round(recon * 1e4, 3), flush=True)

    # jackknife SE of real estimators per band
    jk_se = {}
    for name, fn in ESTIMATORS.items():
        loo = np.array([fn(np.delete(bm_r, i, axis=0)) for i in range(N)])
        jk_se[name] = np.sqrt((N - 1) / N * np.sum(
            (loo - loo.mean(axis=0)) ** 2, axis=0))

    # (1) 2D stratified, seed 20261215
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

    ctrl_2d = run_control(draw_2d, pool)
    print("2D strat done", flush=True)

    # (2) footprint-matched: uniform |b|>20, centre inside footprint
    rng_fp = np.random.default_rng(20261219)
    sin20 = np.sin(np.deg2rad(20.0))

    def draw_fp():
        lo_l, la_l = [], []
        while sum(len(x) for x in lo_l) < N:
            m = 4 * N
            u = rng_fp.uniform(-1, 1, m)
            keep = np.abs(u) > sin20
            la_c = np.degrees(np.arcsin(u[keep]))
            lo_c = rng_fp.uniform(0, 360, keep.sum())
            inside = occ64[hp.ang2pix(64, np.deg2rad(90.0 - la_c),
                                      np.deg2rad(lo_c))]
            lo_l.append(lo_c[inside]); la_l.append(la_c[inside])
        lo_s = np.concatenate(lo_l)[:N]
        la_s = np.concatenate(la_l)[:N]
        return lo_s, la_s, rng_fp.choice(TH, N, replace=True)

    ctrl_fp = run_control(draw_fp, pool)
    print("footprint-matched done", flush=True)

    # (3) unstratified, seed 20261210
    rng_u = np.random.default_rng(20261210)

    def draw_unstrat():
        ix = rng_u.integers(0, len(gl), N)
        return gl[ix], gb[ix], rng_u.choice(TH, N, replace=True)

    ctrl_un = run_control(draw_unstrat, pool)
    print("unstratified done", flush=True)

prof = {"design": ("8 bands r/theta; estimators per stack averaged over "
                   "150 stacks; controls: 2D strat seed 20261215, "
                   "footprint-matched seed 20261219, unstratified "
                   "seed 20261210; NSIDE256 comoving theta"),
        "real": {}, "controls": {},
        "gate": {"real_aperture_mult1": real_ap,
                 "real_aperture_reconstructed_from_bands_mean": recon,
                 "v147_record_x1e4": {"real_mean": -4.02,
                                      "real_median": 0.88,
                                      "real_trim5": -1.10,
                                      "diff_2d_mean": -5.37,
                                      "diff_2d_median": -3.70,
                                      "diff_2d_trim5": -4.45}}}
for name in ESTIMATORS:
    prof["real"][name] = {"band_values": real_est[name].tolist(),
                          "jackknife_se": jk_se[name].tolist()}
prof["real"]["footprint_area_fraction_per_band"] = np.nanmean(fpf_r, axis=0).tolist()
prof["real"]["valid_area_fraction_per_band"] = np.nanmean(vf_r, axis=0).tolist()
# extreme contributors per band (real)
ext = []
for b in range(8):
    col = bm_r[:, b]
    i = int(np.nanargmax(np.abs(col)))
    ext.append({"band": [EDGES[b], EDGES[b + 1]],
                "max_abs_index": i, "max_abs_value": float(col[i]),
                "index215_value": float(bm_r[215, b]),
                "index382_value": float(bm_r[382, b])})
prof["real"]["extreme_contributors_per_band"] = ext

for cname, (stack_est, stack_ap, fp_m, vf_m) in [
        ("abs_b_x_abs_beta_2d_stratified", ctrl_2d),
        ("footprint_matched", ctrl_fp),
        ("unstratified", ctrl_un)]:
    entry = {"estimators": {},
             "footprint_area_fraction_per_band": fp_m.tolist(),
             "valid_area_fraction_per_band": vf_m.tolist(),
             "aperture_mult1_centre": {
                 name: float(stack_ap[name].mean()) for name in ESTIMATORS}}
    for name in ESTIMATORS:
        sm = stack_est[name]
        centre = sm.mean(axis=0)
        entry["estimators"][name] = {
            "control_centre": centre.tolist(),
            "control_centre_mc_se": (sm.std(axis=0) / np.sqrt(len(sm))).tolist(),
            "control_stack_std": sm.std(axis=0).tolist(),
            "real_minus_centre": (real_est[name] - centre).tolist(),
            "band_covariance_of_stack_estimator":
                np.cov(sm.T).tolist(),
            "n_stacks": int(len(sm))}
        print(cname, name, "diff x1e4",
              np.round((real_est[name] - centre) * 1e4, 3), flush=True)
    prof["controls"][cname] = entry
out["kappa_radial_profile"] = prof

# ---- Roman error-definition correction table ----
def rel_std_from_sigma_ln(s):
    return float(np.sqrt(np.exp(s**2) - 1.0))

def sigma_ln_from_rel_std(r):
    return float(np.sqrt(np.log(1.0 + r**2)))

rows = []
for s_pi in [0.03, 0.05, 0.10, 0.20, 0.35, 0.50, 1.0, 1.59, 2.0, 3.4]:
    s_m = float(np.hypot(0.05, s_pi))
    rows.append({
        "sigma_ln_piE": s_pi,
        "sigma_ln_M": s_m,
        "piE_relative_std_percent": 100.0 * rel_std_from_sigma_ln(s_pi),
        "M_relative_std_percent": 100.0 * rel_std_from_sigma_ln(s_m),
        "M_median_interval_factor_1sigma": [float(np.exp(-s_m)),
                                            float(np.exp(s_m))]})
out["roman_error_definition_correction"] = {
    "note": ("sigma(ln piE)=3.4 is a log-space standard deviation, NOT "
             "340% relative error. Lognormal relative std = "
             "sqrt(exp(sigma^2)-1): sigma_ln=3.4 -> ~32376% relative "
             "std. Relative std 340% corresponds to sigma_ln = "
             "sqrt(ln(1+3.4^2)) ~ 1.59. Literature values quoted as "
             "'~340%' must be converted to the same definition before "
             "comparison. Toy model, sigma_ln_thetaE=0.05 fixed."),
    "sigma_ln_for_relative_std_340pct": sigma_ln_from_rel_std(3.4),
    "relative_std_percent_for_sigma_ln_3p4":
        100.0 * rel_std_from_sigma_ln(3.4),
    "rows": rows}
print("sigma_ln for 340%:", round(sigma_ln_from_rel_std(3.4), 4),
      "rel% for 3.4:", round(100.0 * rel_std_from_sigma_ln(3.4), 1),
      flush=True)

(BH / "v148_radial_profile.json").write_text(json.dumps(out, indent=2))
print("saved")
