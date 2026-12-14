"""v151: exact-pixel radial kappa profile + footprint area fractions
+ band covariance / GLS theory+background fit.
No sharing. No kappa significance. Frozen rules/labels untouched.

Responds to: user-approved exact outer bands + footprint area
fractions; Claude v148-v150 (save per-band SD and correlation
matrix; theory-shape + background GLS, amplitude reference only);
ChatGPT v150-A (footprint area matching record, 8-band covariance,
VALID256 unified in exact calculation).

Method: ALL 8 bands exact NSIDE256 pixel means (pixel-centre band
assignment, query_disc inclusive to 7theta), VALID256 applied
uniformly. Per centre and band also record area fractions:
NSA-footprint (NSIDE64 occupied-pixel approx, as before),
kappa-valid, and both. Real 441 voids; controls identical draws
to v148/v149 (2D stratified seed 20261215 = main, footprint-
matched 20261219, unstratified 20261210), 150 stacks each.
Estimators mean/median/trim5% same definition real and control.

Covariance: 8x8 covariance/correlation of control stack estimator
vectors (main control, each estimator). Diff covariance taken as
cov_stack * (1 + 1/150) (real as one stack-like realization plus
centre MC error); descriptive only. Real per-void SD and
jackknife SE also saved (spatial correlation not included there).

GLS (reference amplitude only, no significance): diff vector
(real - main control centre) fit with (a) A * theory band template,
(b) A * template + constant background. Theory template: v127/v128
empirical profile, bias=1, prefactor per void as v150, band means
of LOS integral; template = mean over voids. Template is zero
beyond 2theta by construction (profile delta=0 for x>2).
"""
from __future__ import annotations
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.cosmology import Planck18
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
zz = v_z[sel]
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


import ctypes
import subprocess
import tempfile

_C_SRC = r"""
#include <stdint.h>
void measure(const int64_t* pix, int64_t n, double cx, double cy, double cz,
             const double* ce, const double* vec, const double* kval,
             const uint8_t* valid, const uint8_t* fp,
             double* bm, double* frac, double* cnt) {
  double vsum[8]={0}, vcnt[8]={0}, fcnt[8]={0}, bcnt[8]={0};
  for (int i=0;i<8;i++) cnt[i]=0;
  for (int64_t k=0;k<n;k++) {
    int64_t p = pix[k];
    double ca = vec[3*p]*cx + vec[3*p+1]*cy + vec[3*p+2]*cz;
    int b = -1;
    for (int i=0;i<8;i++) if (ca >= ce[i]) { b=i; break; }
    if (b<0) continue;
    cnt[b] += 1.0;
    if (valid[p]) { vsum[b] += kval[p]; vcnt[b] += 1.0; }
    if (fp[p]) fcnt[b] += 1.0;
    if (valid[p] && fp[p]) bcnt[b] += 1.0;
  }
  for (int i=0;i<8;i++) {
    bm[i] = vcnt[i]>0 ? vsum[i]/vcnt[i] : 0.0/0.0;
    double d = cnt[i]>0 ? cnt[i] : 1.0;
    frac[3*i] = fcnt[i]/d; frac[3*i+1] = vcnt[i]/d; frac[3*i+2] = bcnt[i]/d;
  }
}
"""
_so = Path(tempfile.gettempdir()) / "v151_exact.so"
_c = Path(tempfile.gettempdir()) / "v151_exact.c"
_c.write_text(_C_SRC)
subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(_c), "-o", str(_so)],
               check=True)
_lib = ctypes.CDLL(str(_so))
_lib.measure.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
                         ctypes.c_double, ctypes.c_double] + [ctypes.c_void_p] * 8
_lib.measure.restype = None
_VEC_C = np.ascontiguousarray(VEC256, dtype=np.float64)
_K_C = np.ascontiguousarray(K256, dtype=np.float64)
_VALID_C = np.ascontiguousarray(VALID256.astype(np.uint8))
_FP_C = np.ascontiguousarray(FP256.astype(np.uint8))


def measure_centre(lo, la, th):
    """Exact 8-band means + area fractions for one centre (C loop)."""
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = hp.query_disc(256, c, np.deg2rad(7.0 * th), inclusive=True)
    pix = np.ascontiguousarray(pix, dtype=np.int64)
    ce = np.ascontiguousarray(
        np.cos(np.deg2rad(np.array(EDGES[1:]) * th)), dtype=np.float64)
    bm = np.empty(8); frac = np.empty(24); cnt = np.empty(8)
    _lib.measure(pix.ctypes.data, len(pix), float(c[0]), float(c[1]),
                 float(c[2]), ce.ctypes.data, _VEC_C.ctypes.data,
                 _K_C.ctypes.data, _VALID_C.ctypes.data, _FP_C.ctypes.data,
                 bm.ctypes.data, frac.ctypes.data, cnt.ctypes.data)
    return bm, frac.reshape(8, 3), cnt


def measure_centre_py(lo, la, th):
    """Exact 8-band means + area fractions for one centre."""
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = hp.query_disc(256, c, np.deg2rad(7.0 * th), inclusive=True)
    cosang = VEC256[pix] @ c
    idx = np.searchsorted(-np.cos(np.deg2rad(np.array(EDGES[1:]) * th)),
                          -cosang, side="left")
    keep = idx < 8
    idx = idx[keep]
    p = pix[keep]
    vals, valid, fp = K256[p], VALID256[p], FP256[p]
    cnt = np.bincount(idx, minlength=8).astype(float)
    vsum = np.bincount(idx, weights=np.where(valid, vals, 0.0), minlength=8)
    vcnt = np.bincount(idx, weights=valid.astype(float), minlength=8)
    fcnt = np.bincount(idx, weights=fp.astype(float), minlength=8)
    bcnt = np.bincount(idx, weights=(valid & fp).astype(float), minlength=8)
    with np.errstate(invalid="ignore", divide="ignore"):
        bm = np.where(vcnt > 0, vsum / np.maximum(vcnt, 1), np.nan)
        frac = np.stack([fcnt / np.maximum(cnt, 1),
                         vcnt / np.maximum(cnt, 1),
                         bcnt / np.maximum(cnt, 1)], axis=1)  # (8,3)
    return bm, frac, cnt


def measure_stack(args):
    lons, lats, ths = args
    m = len(lons)
    bm = np.empty((m, 8)); frac = np.empty((m, 8, 3)); cnt = np.empty((m, 8))
    for i in range(m):
        bm[i], frac[i], cnt[i] = measure_centre(
            float(lons[i]), float(lats[i]), float(ths[i]))
    return bm, frac, cnt


ESTIMATORS = {
    "mean": lambda x: np.nanmean(x, axis=0),
    "median": lambda x: np.nanmedian(x, axis=0),
    "trimmed_mean_5pct": lambda x: stats.trim_mean(
        x, 0.05, axis=0, nan_policy="omit"),
}

# ---- theory band template (v127/v128 profile, bias=1, as v150) ----
PROF_R = np.array([0.0, 0.5, 0.8, 0.95, 1.07, 1.25, 1.6, 2.0])
PROF_G = np.array([0.007, 0.05, 0.25, 0.70, 1.55, 1.15, 1.02, 1.00])


def delta_of(x):
    return np.interp(x, PROF_R, PROF_G, left=PROF_G[0], right=1.0) - 1.0


def los_int(b, n=800):
    lmax = np.sqrt(max(4.0 - b * b, 0.0))
    if lmax == 0:
        return 0.0
    ls = np.linspace(-lmax, lmax, n)
    return np.trapezoid(delta_of(np.sqrt(b * b + ls * ls)), ls)


def band_mean_int(r1, r2, nb=81):
    if r1 == 0.0:
        bs = np.linspace(0.0, r2, nb)
        ints = np.array([los_int(b) for b in bs])
        return np.trapezoid(ints * 2 * bs, bs) / (r2 * r2)
    bs = np.linspace(r1, r2, nb)
    ints = np.array([los_int(b) for b in bs])
    return np.trapezoid(ints * 2 * bs, bs) / (r2 * r2 - r1 * r1)


band_shape = np.array([band_mean_int(EDGES[i], EDGES[i + 1])
                       for i in range(8)])
H0 = Planck18.H0.value; Om = Planck18.Om0; c_light = 299792.458
chi_s = Planck18.comoving_distance(1100).value
pref = 1.5 * Om * (H0 / c_light) ** 2 * (1 + zz) * Dc * (1 - Dc / chi_s) * Rv
template = pref.mean() * band_shape
print("band_shape", np.round(band_shape, 4), flush=True)
print("template x1e4", np.round(template * 1e4, 3), flush=True)

# verify C loop against python implementation on first 5 voids
for _i in range(5):
    _a = measure_centre(float(lon[_i]), float(lat[_i]), float(TH[_i]))
    _b = measure_centre_py(float(lon[_i]), float(lat[_i]), float(TH[_i]))
    assert np.allclose(_a[0], _b[0], equal_nan=True), _i
    assert np.allclose(_a[1], _b[1]), _i
    assert np.allclose(_a[2], _b[2]), _i
print("C exact loop verified vs python (5 voids)", flush=True)

# ---- real ----
with Pool(4) as pool:
    bm_r, frac_r, cnt_r = pool.map(
        measure_stack, [(lon, lat, TH)], chunksize=1)[0]
real_est = {name: fn(bm_r) for name, fn in ESTIMATORS.items()}
print("real band mean x1e4", np.round(real_est["mean"] * 1e4, 3), flush=True)
print("real fp frac", np.round(np.nanmean(frac_r[:, :, 0], axis=0), 4),
      flush=True)
# aperture mult1 reconstruction gate from bands (valid-pixel-count weights)
vcnt_r = cnt_r * frac_r[:, :, 1]
disc = (bm_r[:, 0] * vcnt_r[:, 0] + bm_r[:, 1] * vcnt_r[:, 1]) \
    / (vcnt_r[:, 0] + vcnt_r[:, 1])
ann = bm_r[:, 3]  # 1.4-1.8theta band
ap_r = disc - ann
print("real aperture recon x1e4 mean/median/trim",
      [round(float(fn(ap_r[:, None])[0]) * 1e4, 3)
       for fn in ESTIMATORS.values()], flush=True)

# ---- controls (draws identical to v148/v149) ----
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
    return (np.concatenate(lo_l)[:N], np.concatenate(la_l)[:N],
            rng_fp.choice(TH, N, replace=True))


rng_u = np.random.default_rng(20261210)


def draw_unstrat():
    ix = rng_u.integers(0, len(gl), N)
    return gl[ix], gb[ix], rng_u.choice(TH, N, replace=True)


def run_control(draw_fn, pool):
    tasks = [draw_fn() for _ in range(150)]
    res = pool.map(measure_stack, tasks, chunksize=1)
    stack_est = {name: np.array([fn(r[0]) for r in res])
                 for name, fn in ESTIMATORS.items()}
    # per-stack mean area fractions (8,3)
    stack_frac = np.array([np.nanmean(r[1], axis=0) for r in res])
    return stack_est, stack_frac


with Pool(4) as pool:
    ctrl_2d = run_control(draw_2d, pool)
    print("2D strat done", flush=True)
    ctrl_fp = run_control(draw_fp, pool)
    print("footprint-matched done", flush=True)
    ctrl_un = run_control(draw_unstrat, pool)
    print("unstratified done", flush=True)

v149_diff = {  # x1e-4, from v149 report
    "abs_b_x_abs_beta_2d_stratified": {
        "mean": [-14.20, 2.09, 3.25, 3.38, -1.39, 2.63, 1.79, 3.03],
        "median": [-11.58, 0.08, 0.20, 5.55, -3.67, 1.46, -0.62, 2.43],
        "trimmed_mean_5pct":
            [-11.94, 2.76, 2.29, 3.37, -2.24, 1.38, 1.92, 2.75]},
    "footprint_matched": {
        "mean": [-14.82, 0.84, 2.56, 3.64, -0.62, 3.72, 1.46, 0.93],
        "median": [-10.03, 0.36, 0.54, 6.04, -3.48, 1.79, -0.22, 1.73],
        "trimmed_mean_5pct":
            [-11.41, 2.37, 1.90, 3.45, -1.98, 2.07, 1.74, 0.87]},
    "unstratified": {
        "mean": [-17.93, -1.29, 0.04, 1.30, -3.85, -0.30, -3.52, -4.74],
        "median": [-14.25, -2.52, -2.67, 3.46, -6.57, -0.81, -3.08, -1.32],
        "trimmed_mean_5pct":
            [-15.45, -0.37, -0.72, 1.10, -4.87, -1.64, -3.49, -5.08]},
}

# real uncertainties (descriptive)
loo = np.array([np.nanmean(np.delete(bm_r, i, axis=0), axis=0)
                for i in range(N)])
jack_se = np.sqrt((N - 1) / N
                  * np.sum((loo - real_est["mean"]) ** 2, axis=0))

out = {"date": "2026-12-15", "n_voids": N,
       "band_edges_r_over_theta": EDGES,
       "method": ("exact NSIDE256 pixel means all 8 bands, VALID256 "
                  "uniform; controls/seeds as v148/v149, 150 stacks"),
       "note": "no significance evaluation; GLS amplitude reference only",
       "theory_band_template": template.tolist(),
       "theory_band_shape": band_shape.tolist(),
       "real": {name: {"band_values": real_est[name].tolist()}
                for name in ESTIMATORS},
       "real_per_void_sd_per_band": np.nanstd(bm_r, axis=0).tolist(),
       "real_jackknife_se_mean_per_band": jack_se.tolist(),
       "real_area_fractions": {
           "nsa_footprint": np.nanmean(frac_r[:, :, 0], axis=0).tolist(),
           "kappa_valid": np.nanmean(frac_r[:, :, 1], axis=0).tolist(),
           "both": np.nanmean(frac_r[:, :, 2], axis=0).tolist(),
           "nsa_footprint_per_void_sd":
               np.nanstd(frac_r[:, :, 0], axis=0).tolist()},
       "real_aperture_mult1_reconstructed": {
           name: float(fn(ap_r[:, None])[0])
           for name, fn in ESTIMATORS.items()},
       "controls": {}}

for cname, (stack_est, stack_frac) in [
        ("abs_b_x_abs_beta_2d_stratified", ctrl_2d),
        ("footprint_matched", ctrl_fp),
        ("unstratified", ctrl_un)]:
    entry = {"estimators": {},
             "area_fractions": {
                 "nsa_footprint": stack_frac[:, :, 0].mean(axis=0).tolist(),
                 "kappa_valid": stack_frac[:, :, 1].mean(axis=0).tolist(),
                 "both": stack_frac[:, :, 2].mean(axis=0).tolist(),
                 "nsa_footprint_stack_sd":
                     stack_frac[:, :, 0].std(axis=0).tolist()}}
    for name in ESTIMATORS:
        sm = stack_est[name]
        centre = sm.mean(axis=0)
        diff = real_est[name] - centre
        cov = np.cov(sm.T)
        entry["estimators"][name] = {
            "control_centre": centre.tolist(),
            "control_stack_sd_per_band": sm.std(axis=0).tolist(),
            "control_centre_mc_se": (sm.std(axis=0) / np.sqrt(len(sm))).tolist(),
            "real_minus_centre": diff.tolist(),
            "v149_real_minus_centre_x1e4": v149_diff[cname][name],
            "change_from_v149_x1e4":
                (diff * 1e4 - np.array(v149_diff[cname][name])).tolist(),
            "stack_covariance_8x8": cov.tolist(),
            "stack_correlation_8x8": np.corrcoef(sm.T).tolist(),
            "n_stacks": int(len(sm))}
        print(cname, name, "diff x1e4", np.round(diff * 1e4, 3),
              "change", np.round(diff * 1e4
                                 - np.array(v149_diff[cname][name]), 3),
              flush=True)
    print(cname, "fp frac",
          np.round(stack_frac[:, :, 0].mean(axis=0), 4), flush=True)
    out["controls"][cname] = entry

# ---- GLS theory + background (main control, reference only) ----
gls = {}
for name in ESTIMATORS:
    e = out["controls"]["abs_b_x_abs_beta_2d_stratified"]["estimators"][name]
    d = np.array(e["real_minus_centre"])
    cov = np.array(e["stack_covariance_8x8"]) * (1.0 + 1.0 / 150.0)
    cinv = np.linalg.pinv(cov)
    res = {"cov_condition_number": float(np.linalg.cond(cov))}
    for model, X in [("A_template_only", template[:, None]),
                     ("A_template_plus_const",
                      np.stack([template, np.ones(8)], axis=1))]:
        XtCi = X.T @ cinv
        beta = np.linalg.solve(XtCi @ X, XtCi @ d)
        bcov = np.linalg.inv(XtCi @ X)
        resid = d - X @ beta
        res[model] = {
            "A": float(beta[0]),
            "A_formal_se_reference": float(np.sqrt(bcov[0, 0])),
            "background_const_x1e4":
                float(beta[1] * 1e4) if len(beta) > 1 else None,
            "chi2_descriptive": float(resid @ cinv @ resid),
            "dof": int(8 - len(beta)),
            "residual_x1e4": (resid * 1e4).tolist()}
    gls[name] = res
    print("GLS", name,
          {k: (round(v["A"], 3), round(v["chi2_descriptive"], 2))
           for k, v in res.items() if isinstance(v, dict)}, flush=True)
out["gls_main_control"] = gls

(BH / "v151_checks.json").write_text(json.dumps(out, indent=2))

# ---- markdown report ----
def fmt(v, nd=2):
    return " / ".join(f"{x:+.{nd}f}" if x != 0 else "0.00" for x in v)


lines = []
lines.append("# v151 外側帯厳密化・フットプリント面積割合・帯共分散GLS")
lines.append("")
lines.append("共有なし。κ有意度は出さない。凍結規則v4・13件ラベル不変。")
lines.append("Claude v148-v150・ChatGPT v150-A の提案を取り込んだ。")
lines.append("")
lines.append("## 方法")
lines.append("")
lines.append("- 全8帯を NSIDE256 厳密画素平均で測り直し（画素中心の帯判定、")
lines.append("  VALID256 統一適用）。乱数抽出は使わない。")
lines.append("- 帯ごとに面積割合（NSAフットプリント近似内／κ有効／両方）を")
lines.append("  実測・対照で記録。対照は v148/v149 と同一抽選・各150実現。")
lines.append("- 帯ごとの標準偏差と8×8共分散・相関行列を JSON に保存。")
lines.append("- 理論形状＋背景の GLS 当てはめ（振幅は参考値、有意度なし）。")
lines.append("  理論テンプレートは v127/v128 プロファイル・bias=1、帯平均化。")
lines.append(f"  テンプレート（×10⁻⁴）: {fmt(template * 1e4)}")
lines.append("")
lines.append("## 差ベクトル 実測−対照中心（×10⁻⁴、帯順 0–0.5/…/5–7θ）")
lines.append("")
for cname, label in [("abs_b_x_abs_beta_2d_stratified", "2次元層別（主対照）"),
                     ("footprint_matched", "フットプリント整合"),
                     ("unstratified", "無層別")]:
    lines.append(f"{label}:")
    for name, elabel in [("mean", "平均"), ("median", "中央値"),
                         ("trimmed_mean_5pct", "トリム5%")]:
        d = np.array(out["controls"][cname]["estimators"][name]
                     ["real_minus_centre"]) * 1e4
        ch = out["controls"][cname]["estimators"][name]["change_from_v149_x1e4"]
        lines.append(f"- {elabel}: {fmt(d)}"
                     f"（v149比変化 最大{max(abs(np.array(ch))):.2f}）")
    lines.append("")
lines.append("## フットプリント面積割合（NSA内、帯順）")
lines.append("")
lines.append(f"- 実測: {fmt(np.array(out['real_area_fractions']['nsa_footprint']), 3)}")
for cname, label in [("abs_b_x_abs_beta_2d_stratified", "2次元層別"),
                     ("footprint_matched", "フットプリント整合"),
                     ("unstratified", "無層別")]:
    v = out["controls"][cname]["area_fractions"]["nsa_footprint"]
    lines.append(f"- {label}: {fmt(np.array(v), 3)}")
lines.append(f"- 実測 κ有効: {fmt(np.array(out['real_area_fractions']['kappa_valid']), 3)}")
lines.append(f"- 実測 両方: {fmt(np.array(out['real_area_fractions']['both']), 3)}")
lines.append("")
lines.append("## 帯ごとのばらつき（×10⁻⁴）")
lines.append("")
lines.append(f"- 実測 per-void SD: {fmt(np.array(out['real_per_void_sd_per_band']) * 1e4, 1)}")
lines.append(f"- 実測 ジャックナイフSE（平均）: {fmt(jack_se * 1e4)}")
sd = out["controls"]["abs_b_x_abs_beta_2d_stratified"]["estimators"]["mean"]["control_stack_sd_per_band"]
lines.append(f"- 主対照 スタックSD（平均）: {fmt(np.array(sd) * 1e4)}")
lines.append("")
lines.append("## GLS 理論形状＋背景（主対照、参考値）")
lines.append("")
for name, elabel in [("mean", "平均"), ("median", "中央値"),
                     ("trimmed_mean_5pct", "トリム5%")]:
    g = gls[name]
    a1 = g["A_template_only"]; a2 = g["A_template_plus_const"]
    lines.append(
        f"- {elabel}: Aのみ A={a1['A']:.2f}（χ²={a1['chi2_descriptive']:.1f}/"
        f"dof{a1['dof']}）、A+定数背景 A={a2['A']:.2f}、"
        f"背景{a2['background_const_x1e4']:+.2f}×10⁻⁴"
        f"（χ²={a2['chi2_descriptive']:.1f}/dof{a2['dof']}）")
lines.append("")
lines.append("χ²は記述的指標であり、有意度には換算しない。共分散は")
lines.append("対照スタック共分散×(1+1/150)。")
lines.append("")
lines.append("## 判定")
lines.append("")
lines.append("- 厳密化後も中心帯の負と壁帯の正の形が残るかは上表のとおり。")
lines.append("- フットプリント面積割合は帯が外側ほど下がり、実測と対照の")
lines.append("  差も記録した。面積割合の一致までは行っていない。")
lines.append("- κ有意度・共通振幅Aの確定は引き続き出さない。")
(BH / "v151_checks.md").write_text("\n".join(lines) + "\n")
print("saved")
