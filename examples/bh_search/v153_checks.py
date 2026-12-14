"""v153: NSIDE128/256/512 centre-band resolution convergence +
simultaneous-injection map measured at control positions
(injected real-minus-control expectation).
No sharing. No kappa significance. Frozen rules/labels untouched.

Responds to: ChatGPT v152-A (remeasure centre 4 bands at
NSIDE128/256/512; innermost band has few pixels at 256),
Claude v152 (simultaneous-injection recovery was measured only at
real centres; the expectation comparable to observed real-minus-
control must subtract the same injected map measured at control
positions).

Method (1): smoothed (0.5deg FWHM) Planck kappa map at NSIDE512,
ud_grade to 256 and 128; centre 4 sub-bands (0-0.125/0.125-0.25/
0.25-0.375/0.375-0.5 theta) exact pixel-centre means, VALID uniform
per NSIDE. Real 441 voids; controls 2D stratified (seed 20261215)
and pair-preserving (seed 20261221), same draws as v152, 150 stacks
each. NSIDE256 diffs must reproduce v152 centre diffs (gate).

Method (2): simultaneous injection map as v152 (zero background,
A=1, A*pref_i*LOS(r/theta_i) at real centres, overlap summed;
0.5deg smoothing + ud_grade to 256 = actual pipeline). Measure
11 bands at real centres AND at the same control draws as above;
expected diff = real estimator - control centre (mean over 150
stack estimators) on the injected map. A=3 omitted: positive
scaling is exact for mean/median/trim (v152 verified linearity).
"""
from __future__ import annotations
import ctypes
import json
import subprocess
import tempfile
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
EDGES11 = [0.0, 0.125, 0.25, 0.375, 0.5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0]
EDGES_C = EDGES11[:5]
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
print("N", N, flush=True)

gal = np.loadtxt(DATA / "V2_nsa_v1_0_1_gal.txt", skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
g_ecl = np.abs(SkyCoord(l=gl * u.deg, b=gb * u.deg, frame="galactic")
               .barycentrictrueecliptic.lat.deg)

# ---- C exact band-mean loop, compiled for NB=4 and NB=11 ----
_LIBS = {}
for _nb in (4, 11):
    _src = r"""
#include <stdint.h>
#define NB %d
void measure(const int64_t* pix, int64_t n, double cx, double cy, double cz,
             const double* ce, const double* vec, const double* kval,
             const uint8_t* valid, double* bm, double* cnt) {
  double vsum[NB]={0}, vcnt[NB]={0};
  for (int i=0;i<NB;i++) cnt[i]=0;
  for (int64_t k=0;k<n;k++) {
    int64_t p = pix[k];
    double ca = vec[3*p]*cx + vec[3*p+1]*cy + vec[3*p+2]*cz;
    int b = -1;
    for (int i=0;i<NB;i++) if (ca >= ce[i]) { b=i; break; }
    if (b<0) continue;
    cnt[b] += 1.0;
    if (valid[p]) { vsum[b] += kval[p]; vcnt[b] += 1.0; }
  }
  for (int i=0;i<NB;i++)
    bm[i] = vcnt[i]>0 ? vsum[i]/vcnt[i] : 0.0/0.0;
}
""" % _nb
    _so = Path(tempfile.gettempdir()) / f"v153_exact{_nb}.so"
    _c = Path(tempfile.gettempdir()) / f"v153_exact{_nb}.c"
    _c.write_text(_src)
    subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(_c), "-o", str(_so)],
                   check=True)
    _lib = ctypes.CDLL(str(_so))
    _lib.measure.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
                             ctypes.c_double, ctypes.c_double] + [ctypes.c_void_p] * 6
    _lib.measure.restype = None
    _LIBS[_nb] = _lib

# maps per NSIDE (smoothed 512 -> ud_grade), vectors, valid masks
k512_raw = hp.read_map(DATA / "planck_kappa_mv_512.fits")
k512_smooth = hp.smoothing(k512_raw, fwhm=np.deg2rad(0.5))
MAPS = {}
for ns in (128, 256, 512):
    kmap = k512_smooth if ns == 512 else hp.ud_grade(k512_smooth, ns)
    valid = np.isfinite(kmap) & (kmap > -1e20)
    vec = np.array(hp.pix2vec(ns, np.arange(hp.nside2npix(ns)))).T
    MAPS[ns] = (np.ascontiguousarray(vec, dtype=np.float64),
                np.ascontiguousarray(kmap, dtype=np.float64),
                np.ascontiguousarray(valid.astype(np.uint8)))


def measure_centre(lo, la, th, ns, edges, kval_c=None):
    nb = len(edges) - 1
    vec_c, k_c, valid_c = MAPS[ns]
    if kval_c is not None:
        k_c = kval_c
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = hp.query_disc(ns, c, np.deg2rad(edges[-1] * th), inclusive=True)
    pix = np.ascontiguousarray(pix, dtype=np.int64)
    ce = np.ascontiguousarray(
        np.cos(np.deg2rad(np.array(edges[1:]) * th)), dtype=np.float64)
    bm = np.empty(nb); cnt = np.empty(nb)
    _LIBS[nb].measure(pix.ctypes.data, len(pix), float(c[0]), float(c[1]),
                      float(c[2]), ce.ctypes.data, vec_c.ctypes.data,
                      k_c.ctypes.data, valid_c.ctypes.data,
                      bm.ctypes.data, cnt.ctypes.data)
    return bm, cnt


# globals for pool workers (injection map set before fork)
INJ256_C = None


def measure_stack(args):
    lons, lats, ths, ns, edges, use_inj = args
    m = len(lons); nb = len(edges) - 1
    bm = np.empty((m, nb)); cnt = np.empty((m, nb))
    kval_c = INJ256_C if use_inj else None
    for i in range(m):
        bm[i], cnt[i] = measure_centre(float(lons[i]), float(lats[i]),
                                       float(ths[i]), ns, edges, kval_c)
    return bm, cnt


ESTIMATORS = {
    "mean": lambda x: np.nanmean(x, axis=0),
    "median": lambda x: np.nanmedian(x, axis=0),
    "trimmed_mean_5pct": lambda x: stats.trim_mean(
        x, 0.05, axis=0, nan_policy="omit"),
}

# ---- control draws, identical to v152 ----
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


def cell_of(absb, absecl):
    i = next(i for i, (a, b) in enumerate(BANDS) if a <= absb < b)
    j = next(j for j, (c, d) in enumerate(EBANDS) if c <= absecl < d)
    return i, j


void_cell = [cell_of(abs(lat[k]), void_ecl[k]) for k in range(N)]
cell_pool = {}
for i, (a, b) in enumerate(BANDS):
    for j, (c, d) in enumerate(EBANDS):
        cell_pool[(i, j)] = np.where((np.abs(gb) >= a) & (np.abs(gb) < b)
                                     & (g_ecl >= c) & (g_ecl < d))[0]
rng_pair = np.random.default_rng(20261221)


def draw_pair():
    lo_all = np.empty(N); la_all = np.empty(N)
    for k in range(N):
        pool_ix = cell_pool[void_cell[k]]
        ix = pool_ix[rng_pair.integers(0, len(pool_ix))]
        lo_all[k] = gl[ix]; la_all[k] = gb[ix]
    return lo_all, la_all, TH.copy()


tasks_2d = [draw_2d() for _ in range(150)]
tasks_pair = [draw_pair() for _ in range(150)]
CONTROLS = [("abs_b_x_abs_beta_2d_stratified", tasks_2d),
            ("position_theta_pair_preserving", tasks_pair)]

# ---- theory template (v127/v128 profile, bias=1, as v150-v152) ----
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


_BTAB = np.linspace(0.0, 2.0, 801)
_LTAB = np.array([los_int(b) for b in _BTAB])


def los_int_fast(b):
    return np.interp(b, _BTAB, _LTAB, left=_LTAB[0], right=0.0)


def band_mean_int(r1, r2, nb=161):
    bs = np.linspace(r1, r2, nb)
    ints = los_int_fast(bs)
    if r1 == 0.0:
        return np.trapezoid(ints * 2 * bs, bs) / (r2 * r2)
    return np.trapezoid(ints * 2 * bs, bs) / (r2 * r2 - r1 * r1)


band_shape = np.array([band_mean_int(EDGES11[i], EDGES11[i + 1])
                       for i in range(11)])
H0 = Planck18.H0.value; Om = Planck18.Om0; c_light = 299792.458
chi_s = Planck18.comoving_distance(1100).value
pref = 1.5 * Om * (H0 / c_light) ** 2 * (1 + zz) * Dc * (1 - Dc / chi_s) * Rv
template = pref.mean() * band_shape
print("template x1e4", np.round(template * 1e4, 3), flush=True)

out = {"date": "2026-12-15", "n_voids": N,
       "note": "no significance evaluation",
       "theory_band_template_x1e4": (template * 1e4).tolist(),
       "resolution_convergence": {},
       "injection_with_controls": {}}

# ---- (1) NSIDE128/256/512 centre 4 bands ----
v152_centre_diff = {  # x1e-4, NSIDE256, v152 report
    "abs_b_x_abs_beta_2d_stratified": {
        "mean": [-31.55, -12.86, -14.81, -12.19],
        "median": [-19.80, -11.13, -6.96, -7.62],
        "trimmed_mean_5pct": [-35.07, -12.11, -12.92, -12.44]},
    "position_theta_pair_preserving": {
        "mean": [-29.95, -14.07, -16.02, -11.99],
        "median": [-17.32, -11.84, -8.43, -7.63],
        "trimmed_mean_5pct": [-33.00, -13.61, -14.17, -12.25]},
}
for ns in (128, 256, 512):
    with Pool(4) as pool:
        bm_r, cnt_r = pool.map(
            measure_stack, [(lon, lat, TH, ns, EDGES_C, False)],
            chunksize=1)[0]
        entry = {"real_pixel_count_median":
                     np.median(cnt_r, axis=0).tolist(),
                 "real_pixel_count_min": cnt_r.min(axis=0).tolist(),
                 "real": {name: (fn(bm_r) * 1e4).tolist()
                          for name, fn in ESTIMATORS.items()},
                 "controls": {}}
        for cname, tasks in CONTROLS:
            res = pool.map(measure_stack,
                           [(t[0], t[1], t[2], ns, EDGES_C, False)
                            for t in tasks], chunksize=1)
            centry = {"estimators": {}}
            for name, fn in ESTIMATORS.items():
                sm = np.array([fn(r[0]) for r in res])
                centre = sm.mean(axis=0)
                diff = fn(bm_r) - centre
                centry["estimators"][name] = {
                    "control_centre_x1e4": (centre * 1e4).tolist(),
                    "control_stack_sd_x1e4": (sm.std(axis=0) * 1e4).tolist(),
                    "real_minus_centre_x1e4": (diff * 1e4).tolist(),
                    "n_stacks": int(len(sm))}
                print(f"NSIDE{ns}", cname, name, "diff x1e4",
                      np.round(diff * 1e4, 3), flush=True)
            entry["controls"][cname] = centry
    out["resolution_convergence"][f"NSIDE{ns}"] = entry
    print(f"NSIDE{ns} real pixel count median",
          np.median(cnt_r, axis=0), "min", cnt_r.min(axis=0), flush=True)
out["gate_v152_centre_diff_x1e4_NSIDE256"] = v152_centre_diff
# convergence deltas
conv = {}
for cname, _ in CONTROLS:
    conv[cname] = {}
    for name in ESTIMATORS:
        d = {ns: np.array(out["resolution_convergence"][f"NSIDE{ns}"]
                          ["controls"][cname]["estimators"][name]
                          ["real_minus_centre_x1e4"])
             for ns in (128, 256, 512)}
        conv[cname][name] = {
            "diff_256_minus_128_x1e4": (d[256] - d[128]).tolist(),
            "diff_512_minus_256_x1e4": (d[512] - d[256]).tolist(),
            "max_abs_512_minus_256_x1e4":
                float(np.max(np.abs(d[512] - d[256])))}
out["resolution_convergence_deltas"] = conv

# ---- (2) simultaneous injection measured at control positions ----
VEC512 = MAPS[512][0]
inj512 = np.zeros(hp.nside2npix(512))
for k in range(N):
    c = hp.ang2vec(np.deg2rad(90.0 - lat[k]), np.deg2rad(lon[k]))
    pix = hp.query_disc(512, c, np.deg2rad(2.0 * TH[k]), inclusive=True)
    cosang = np.clip(VEC512[pix] @ c, -1.0, 1.0)
    x = np.degrees(np.arccos(cosang)) / TH[k]
    inj512[pix] += pref[k] * los_int_fast(x)  # A=1
inj256 = hp.ud_grade(hp.smoothing(inj512, fwhm=np.deg2rad(0.5)), 256)
INJ256_C = np.ascontiguousarray(inj256, dtype=np.float64)

input_per_void = pref[:, None] * band_shape[None, :]
input_est = {name: fn(input_per_void) for name, fn in ESTIMATORS.items()}
inj_out = {"design": ("A=1 simultaneous injection at real centres, "
                      "0.5deg smoothing + ud_grade 256 (actual pipeline); "
                      "11 bands measured at real centres and at the same "
                      "control draws as v152 (150 stacks each); expected "
                      "diff = real estimator - control centre on the "
                      "injected map"),
           "band_edges_r_over_theta": EDGES11,
           "input_estimator_x1e4": {name: (input_est[name] * 1e4).tolist()
                                    for name in ESTIMATORS},
           "controls": {}}
with Pool(4) as pool:
    bm_inj_r, _ = pool.map(
        measure_stack, [(lon, lat, TH, 256, EDGES11, True)],
        chunksize=1)[0]
    real_inj = {name: fn(bm_inj_r) for name, fn in ESTIMATORS.items()}
    inj_out["real_centres_only_x1e4"] = {
        name: (real_inj[name] * 1e4).tolist() for name in ESTIMATORS}
    print("injected real-only mean x1e4",
          np.round(real_inj["mean"] * 1e4, 3), flush=True)
    for cname, tasks in CONTROLS:
        res = pool.map(measure_stack,
                       [(t[0], t[1], t[2], 256, EDGES11, True)
                        for t in tasks], chunksize=1)
        centry = {"estimators": {}}
        for name, fn in ESTIMATORS.items():
            sm = np.array([fn(r[0]) for r in res])
            centre = sm.mean(axis=0)
            exp_diff = real_inj[name] - centre
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio = exp_diff / input_est[name]
            centry["estimators"][name] = {
                "control_centre_on_injected_map_x1e4":
                    (centre * 1e4).tolist(),
                "control_stack_sd_x1e4": (sm.std(axis=0) * 1e4).tolist(),
                "expected_real_minus_control_x1e4":
                    (exp_diff * 1e4).tolist(),
                "expected_over_input_estimator":
                    [float(v) if np.isfinite(v) else None for v in ratio],
                "n_stacks": int(len(sm))}
            print("injected", cname, name, "control centre x1e4",
                  np.round(centre * 1e4, 3), flush=True)
            print("injected", cname, name, "expected diff x1e4",
                  np.round(exp_diff * 1e4, 3), flush=True)
        inj_out["controls"][cname] = centry
out["injection_with_controls"] = inj_out
# observed 11-band diffs (v152, NSIDE256) for comparison
out["observed_diff11_x1e4_v152"] = {
    "abs_b_x_abs_beta_2d_stratified": {
        "mean": [-31.55, -12.86, -14.81, -12.19, 2.09, 3.25, 3.38,
                 -1.01, 2.24, 2.41, 2.32],
        "median": [-19.80, -11.13, -6.96, -7.62, 0.08, 0.20, 5.55,
                   -2.71, -0.92, 0.55, 3.36],
        "trimmed_mean_5pct": [-35.07, -12.11, -12.92, -12.44, 2.76,
                              2.29, 3.36, -1.82, 1.05, 2.61, 2.10]},
    "position_theta_pair_preserving": {
        "mean": [-29.95, -14.07, -16.02, -11.99, 2.14, 3.17, 3.60,
                 -0.85, 2.37, 2.38, 2.05],
        "median": [-17.32, -11.84, -8.43, -7.63, -0.14, 0.58, 5.50,
                   -2.54, -1.11, 0.54, 2.98],
        "trimmed_mean_5pct": [-33.00, -13.61, -14.17, -12.25, 2.79,
                              2.35, 3.50, -1.66, 1.01, 2.58, 1.87]},
}

(BH / "v153_checks.json").write_text(json.dumps(out, indent=2))


def fmt(v, nd=2):
    return " / ".join(f"{x:+.{nd}f}" if x != 0 else "0.00" for x in v)


lines = []
lines.append("# v153 解像度収束（中心4帯）・対照付き同時注入")
lines.append("")
lines.append("共有なし。κ有意度は出さない。凍結規則v4・13件ラベル不変。")
lines.append("Claude v152・ChatGPT v152-A への対応。")
lines.append("")
lines.append("## (1) NSIDE128/256/512 中心4帯の差ベクトル（×10⁻⁴）")
lines.append("")
lines.append("平滑化済み（0.5° FWHM）マップを各NSIDEで画素中心平均。"
             "対照は v152 と同一抽選・各150実現。"
             "NSIDE256 が v152 記録値と一致するかゲート。")
lines.append("")
for ns in (128, 256, 512):
    e = out["resolution_convergence"][f"NSIDE{ns}"]
    lines.append(f"NSIDE{ns}（実測画素数 中央値 "
                 + "/".join(str(int(v)) for v in e["real_pixel_count_median"])
                 + "、最小 "
                 + "/".join(str(int(v)) for v in e["real_pixel_count_min"])
                 + "）:")
    for cname, label in [("abs_b_x_abs_beta_2d_stratified", "2次元層別"),
                         ("position_theta_pair_preserving", "ペア保持")]:
        for name, elabel in [("mean", "平均"), ("median", "中央値"),
                             ("trimmed_mean_5pct", "トリム5%")]:
            d = e["controls"][cname]["estimators"][name][
                "real_minus_centre_x1e4"]
            lines.append(f"- {label}・{elabel}: {fmt(np.array(d))}")
    lines.append("")
lines.append("収束差分（512−256、×10⁻⁴）:")
for cname, label in [("abs_b_x_abs_beta_2d_stratified", "2次元層別"),
                     ("position_theta_pair_preserving", "ペア保持")]:
    for name, elabel in [("mean", "平均"), ("median", "中央値"),
                         ("trimmed_mean_5pct", "トリム5%")]:
        d = conv[cname][name]["diff_512_minus_256_x1e4"]
        lines.append(f"- {label}・{elabel}: {fmt(np.array(d))}")
lines.append("")
lines.append("## (2) 同時注入マップの対照付き期待値（A=1、11帯、×10⁻⁴）")
lines.append("")
lines.append(f"入力テンプレート平均: {fmt(template * 1e4)}")
lines.append("実中心のみ（v152の同時注入回収値）・平均: "
             + fmt(np.array(inj_out["real_centres_only_x1e4"]["mean"])))
lines.append("")
for cname, label in [("abs_b_x_abs_beta_2d_stratified", "2次元層別"),
                     ("position_theta_pair_preserving", "ペア保持")]:
    lines.append(f"{label}:")
    for name, elabel in [("mean", "平均"), ("median", "中央値"),
                         ("trimmed_mean_5pct", "トリム5%")]:
        e = inj_out["controls"][cname]["estimators"][name]
        lines.append(f"- {elabel} 対照中心（注入マップ上）: "
                     + fmt(np.array(
                         e["control_centre_on_injected_map_x1e4"])))
        lines.append(f"  期待 実−対照: "
                     + fmt(np.array(e["expected_real_minus_control_x1e4"])))
        obs = out["observed_diff11_x1e4_v152"][cname][name]
        lines.append(f"  観測 実−対照（v152）: {fmt(np.array(obs))}")
    lines.append("")
lines.append("## 判定")
lines.append("")
lines.append("- 解像度収束と対照付き注入期待値は上表のとおり。")
lines.append("- κ有意度・共通振幅Aの確定は引き続き出さない。")
(BH / "v153_checks.md").write_text("\n".join(lines) + "\n")
print("saved")
