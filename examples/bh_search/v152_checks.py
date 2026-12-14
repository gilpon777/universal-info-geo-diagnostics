"""v152: centre-band subdivision + radial-profile map-level injection
(smoothing/filter response) + pair-preserving control in exact-pixel
calculation. No sharing. No kappa significance. Frozen rules/labels
untouched.

Responds to: Claude v151 (subdivide centre band 0-0.5theta;
radial-profile injection test measuring smoothing/filter response),
ChatGPT v151-A (reintroduce v150 position-theta pair-preserving
control into NSIDE256 exact-pixel calculation; map-level injection
through full processing).

Method: 11 bands, centre 0-0.5theta split into 4 sub-bands
(0-0.125/0.125-0.25/0.25-0.375/0.375-0.5), rest as v148-v151.
Exact NSIDE256 pixel means, VALID256 uniform. Real 441 voids;
controls: 2D stratified (seed 20261215, main, same draws as
v148-v151) and pair-preserving (seed 20261221, same draws as v150:
each void used once, theta kept, position redrawn in same
|b|x|beta| cell from NSA pool), 150 stacks each. Collapsing the 4
centre sub-bands (valid-pixel-count weights) must reproduce v151
8-band diffs (gate).

Injection: synthetic kappa map at NSIDE512, zero background; at each
real void centre add A * pref_i * LOS_int(r/theta_i) (v127/v128
empirical profile, bias=1, pref as v150/v151; profile zero beyond
2theta). Pipeline variants: (a) ud_grade to 256 only, (b) 0.5deg
FWHM smoothing at 512 then ud_grade (the actual measurement
pipeline). Measure 11-band profile at real centres exactly as data;
compare recovered estimator values with input template
(pref.mean() * band_shape, and per-void input estimator values).
A=1 and A=3 (linearity check). Response = recovered / input.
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
EDGES = [0.0, 0.125, 0.25, 0.375, 0.5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0]
NB = len(EDGES) - 1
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
print("N", N, "theta deg min/med/max",
      np.round([TH.min(), np.median(TH), TH.max()], 3), flush=True)

k512_raw = hp.read_map(DATA / "planck_kappa_mv_512.fits")
K256 = hp.ud_grade(hp.smoothing(k512_raw, fwhm=np.deg2rad(0.5)), 256)
VALID256 = np.isfinite(K256) & (K256 > -1e20)
VEC256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T

gal = np.loadtxt(DATA / "V2_nsa_v1_0_1_gal.txt", skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
g_ecl = np.abs(SkyCoord(l=gl * u.deg, b=gb * u.deg, frame="galactic")
               .barycentrictrueecliptic.lat.deg)

_C_SRC = r"""
#include <stdint.h>
#define NB 11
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
"""
_so = Path(tempfile.gettempdir()) / "v152_exact.so"
_c = Path(tempfile.gettempdir()) / "v152_exact.c"
_c.write_text(_C_SRC)
subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(_c), "-o", str(_so)],
               check=True)
_lib = ctypes.CDLL(str(_so))
_lib.measure.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
                         ctypes.c_double, ctypes.c_double] + [ctypes.c_void_p] * 6
_lib.measure.restype = None
_VEC_C = np.ascontiguousarray(VEC256, dtype=np.float64)
_K_C = np.ascontiguousarray(K256, dtype=np.float64)
_VALID_C = np.ascontiguousarray(VALID256.astype(np.uint8))


def measure_centre(lo, la, th, kval_c=_K_C):
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = hp.query_disc(256, c, np.deg2rad(7.0 * th), inclusive=True)
    pix = np.ascontiguousarray(pix, dtype=np.int64)
    ce = np.ascontiguousarray(
        np.cos(np.deg2rad(np.array(EDGES[1:]) * th)), dtype=np.float64)
    bm = np.empty(NB); cnt = np.empty(NB)
    _lib.measure(pix.ctypes.data, len(pix), float(c[0]), float(c[1]),
                 float(c[2]), ce.ctypes.data, _VEC_C.ctypes.data,
                 kval_c.ctypes.data, _VALID_C.ctypes.data,
                 bm.ctypes.data, cnt.ctypes.data)
    return bm, cnt


def measure_stack(args):
    lons, lats, ths = args
    m = len(lons)
    bm = np.empty((m, NB)); cnt = np.empty((m, NB))
    for i in range(m):
        bm[i], cnt[i] = measure_centre(
            float(lons[i]), float(lats[i]), float(ths[i]))
    return bm, cnt


ESTIMATORS = {
    "mean": lambda x: np.nanmean(x, axis=0),
    "median": lambda x: np.nanmedian(x, axis=0),
    "trimmed_mean_5pct": lambda x: stats.trim_mean(
        x, 0.05, axis=0, nan_policy="omit"),
}

# ---- theory template (v127/v128 profile, bias=1, as v150/v151) ----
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


band_shape = np.array([band_mean_int(EDGES[i], EDGES[i + 1])
                       for i in range(NB)])
H0 = Planck18.H0.value; Om = Planck18.Om0; c_light = 299792.458
chi_s = Planck18.comoving_distance(1100).value
pref = 1.5 * Om * (H0 / c_light) ** 2 * (1 + zz) * Dc * (1 - Dc / chi_s) * Rv
template = pref.mean() * band_shape
print("band_shape", np.round(band_shape, 4), flush=True)
print("template x1e4", np.round(template * 1e4, 3), flush=True)

# ---- real ----
with Pool(4) as pool:
    bm_r, cnt_r = pool.map(measure_stack, [(lon, lat, TH)], chunksize=1)[0]
real_est = {name: fn(bm_r) for name, fn in ESTIMATORS.items()}
print("real band mean x1e4", np.round(real_est["mean"] * 1e4, 3), flush=True)
print("real centre subband pixel counts median",
      np.median(cnt_r[:, :4], axis=0), "min", cnt_r[:, :4].min(axis=0),
      flush=True)


def collapse8(bm, cnt):
    """11 bands -> v151 8 bands (valid-count weights; VALID frac=1)."""
    w = cnt.copy()
    centre = np.nansum(bm[:, :4] * w[:, :4], axis=1) / w[:, :4].sum(axis=1)
    return np.column_stack([centre, bm[:, 4:]])


# ---- controls ----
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


def run_control(draw_fn, pool):
    tasks = [draw_fn() for _ in range(150)]
    res = pool.map(measure_stack, tasks, chunksize=1)
    stack_est = {name: np.array([fn(r[0]) for r in res])
                 for name, fn in ESTIMATORS.items()}
    stack8_est = {name: np.array([fn(collapse8(r[0], r[1])) for r in res])
                  for name, fn in ESTIMATORS.items()}
    return stack_est, stack8_est


with Pool(4) as pool:
    ctrl_2d, ctrl_2d8 = run_control(draw_2d, pool)
    print("2D strat done", flush=True)
    ctrl_pair, ctrl_pair8 = run_control(draw_pair, pool)
    print("pair-preserving done", flush=True)

real8_est = {name: fn(collapse8(bm_r, cnt_r)) for name, fn in ESTIMATORS.items()}
v151_diff_2d = {  # x1e-4, v151 report (2D stratified)
    "mean": [-14.20, 2.09, 3.25, 3.38, -1.01, 2.24, 2.41, 2.32],
    "median": [-11.58, 0.08, 0.20, 5.55, -2.71, -0.92, 0.55, 3.36],
    "trimmed_mean_5pct": None,
}
v150_pair_diff_mean = [-14.62, 2.14, 3.17, 3.60, -1.24, 2.73, 1.74, 2.79]

out = {"date": "2026-12-15", "n_voids": N,
       "band_edges_r_over_theta": EDGES,
       "method": ("11 bands (centre split x4), exact NSIDE256 pixel "
                  "means, VALID256 uniform; controls 2D stratified "
                  "seed 20261215 and pair-preserving seed 20261221 "
                  "(v150 draws), 150 stacks each"),
       "note": "no significance evaluation",
       "theory_band_template": template.tolist(),
       "theory_band_shape": band_shape.tolist(),
       "theta_deg_min_median_max": [float(TH.min()), float(np.median(TH)),
                                    float(TH.max())],
       "real_centre_subband_pixel_count_median":
           np.median(cnt_r[:, :4], axis=0).tolist(),
       "real_centre_subband_pixel_count_min":
           cnt_r[:, :4].min(axis=0).tolist(),
       "real": {name: {"band_values": real_est[name].tolist()}
                for name in ESTIMATORS},
       "controls": {}}

for cname, stack_est, stack8_est in [
        ("abs_b_x_abs_beta_2d_stratified", ctrl_2d, ctrl_2d8),
        ("position_theta_pair_preserving", ctrl_pair, ctrl_pair8)]:
    entry = {"estimators": {}}
    for name in ESTIMATORS:
        sm = stack_est[name]
        centre = sm.mean(axis=0)
        diff = real_est[name] - centre
        diff8 = real8_est[name] - stack8_est[name].mean(axis=0)
        entry["estimators"][name] = {
            "control_centre": centre.tolist(),
            "control_stack_sd_per_band": sm.std(axis=0).tolist(),
            "real_minus_centre": diff.tolist(),
            "real_minus_centre_collapsed8_x1e4": (diff8 * 1e4).tolist(),
            "n_stacks": int(len(sm))}
        print(cname, name, "diff11 x1e4", np.round(diff * 1e4, 3),
              flush=True)
        print(cname, name, "diff8 x1e4", np.round(diff8 * 1e4, 3),
              flush=True)
    out["controls"][cname] = entry
out["gate_v151_2d_diff8_x1e4"] = v151_diff_2d
out["gate_v150_pair_diff8_mean_x1e4_sampled_outer"] = v150_pair_diff_mean

# ---- (2) map-level injection, smoothing/filter response ----
VEC512 = np.array(hp.pix2vec(512, np.arange(hp.nside2npix(512)))).T


def build_injection_map(A):
    inj = np.zeros(hp.nside2npix(512))
    for k in range(N):
        c = hp.ang2vec(np.deg2rad(90.0 - lat[k]), np.deg2rad(lon[k]))
        pix = hp.query_disc(512, c, np.deg2rad(2.0 * TH[k]), inclusive=True)
        cosang = np.clip(VEC512[pix] @ c, -1.0, 1.0)
        x = np.degrees(np.arccos(cosang)) / TH[k]
        inj[pix] += A * pref[k] * los_int_fast(x)
    return inj


input_per_void = pref[:, None] * band_shape[None, :]  # A=1
input_est = {name: fn(input_per_void) for name, fn in ESTIMATORS.items()}
inj_out = {"design": ("zero-background NSIDE512 map, A*pref_i*LOS(r/theta_i) "
                      "at real centres (overlap summed); variants: "
                      "ud_grade only vs 0.5deg smoothing + ud_grade "
                      "(actual pipeline); exact 11-band measurement at "
                      "real centres"),
           "input_template_mean_x1e4": (template * 1e4).tolist(),
           "input_estimator_x1e4": {name: (input_est[name] * 1e4).tolist()
                                    for name in ESTIMATORS},
           "variants": {}}
for A in (1.0, 3.0):
    inj512 = build_injection_map(A)
    variants = {
        "udgrade_only": hp.ud_grade(inj512, 256),
        "smooth05_plus_udgrade": hp.ud_grade(
            hp.smoothing(inj512, fwhm=np.deg2rad(0.5)), 256),
    }
    for vname, kmap in variants.items():
        kval_c = np.ascontiguousarray(kmap, dtype=np.float64)
        bm_inj = np.empty((N, NB))
        for k in range(N):
            bm_inj[k], _ = measure_centre(float(lon[k]), float(lat[k]),
                                          float(TH[k]), kval_c=kval_c)
        rec = {name: fn(bm_inj) for name, fn in ESTIMATORS.items()}
        with np.errstate(invalid="ignore", divide="ignore"):
            resp_vs_template = {name: [float(x) if np.isfinite(x) else None
                                       for x in rec[name] / (A * template)]
                                for name in ESTIMATORS}
            resp_vs_input_est = {
                name: [float(x) if np.isfinite(x) else None
                       for x in rec[name] / (A * input_est[name])]
                for name in ESTIMATORS}
        key = f"A{A:g}_{vname}"
        inj_out["variants"][key] = {
            "recovered_estimator_x1e4":
                {name: (rec[name] * 1e4).tolist() for name in ESTIMATORS},
            "response_vs_mean_template": resp_vs_template,
            "response_vs_input_estimator": resp_vs_input_est}
        print(key, "recovered mean x1e4", np.round(rec["mean"] * 1e4, 3),
              flush=True)
        print(key, "response mean", np.round(
            rec["mean"] / (A * template), 3), flush=True)
        print(key, "response median vs input est", np.round(
            rec["median"] / (A * input_est["median"]), 3), flush=True)
# isolated injection (no void-void overlap): one profile at the pole
# per theta quantile bin (16 bins), unit prefactor; per-void recovered
# value = pref_i * bin profile. Isolates smoothing/filter response
# from overlap contamination in the simultaneous injection above.
inj_out["isolated_theta_binned"] = {}
_qedges = np.quantile(TH, np.linspace(0, 1, 17))
_bin = np.clip(np.searchsorted(_qedges, TH, side="right") - 1, 0, 15)
for vname in ("udgrade_only", "smooth05_plus_udgrade"):
    prof_bin = np.empty((16, NB))
    for b in range(16):
        th_b = float(np.median(TH[_bin == b]))
        inj = np.zeros(hp.nside2npix(512))
        c = hp.ang2vec(0.0, 0.0)
        pix = hp.query_disc(512, c, np.deg2rad(2.0 * th_b), inclusive=True)
        cosang = np.clip(VEC512[pix] @ c, -1.0, 1.0)
        x = np.degrees(np.arccos(cosang)) / th_b
        inj[pix] += los_int_fast(x)
        kmap = hp.ud_grade(inj, 256) if vname == "udgrade_only" else \
            hp.ud_grade(hp.smoothing(inj, fwhm=np.deg2rad(0.5)), 256)
        kval_c = np.ascontiguousarray(kmap, dtype=np.float64)
        prof_bin[b], _ = measure_centre(0.0, 90.0, th_b, kval_c=kval_c)
    bm_iso = pref[:, None] * prof_bin[_bin]
    rec = {name: fn(bm_iso) for name, fn in ESTIMATORS.items()}
    with np.errstate(invalid="ignore", divide="ignore"):
        resp = {name: [float(v) if np.isfinite(v) else None
                       for v in rec[name] / input_est[name]]
                for name in ESTIMATORS}
    inj_out["isolated_theta_binned"][vname] = {
        "theta_bin_medians_deg": [float(np.median(TH[_bin == b]))
                                  for b in range(16)],
        "recovered_estimator_x1e4":
            {name: (rec[name] * 1e4).tolist() for name in ESTIMATORS},
        "response_vs_input_estimator": resp}
    print("isolated", vname, "recovered mean x1e4",
          np.round(rec["mean"] * 1e4, 3), flush=True)
    print("isolated", vname, "response mean",
          np.round(rec["mean"] / template, 3), flush=True)
out["injection"] = inj_out

(BH / "v152_checks.json").write_text(json.dumps(out, indent=2))


def fmt(v, nd=2):
    return " / ".join(f"{x:+.{nd}f}" if x != 0 else "0.00" for x in v)


lines = []
lines.append("# v152 中心帯細分・半径プロファイル注入・ペア保持対照厳密化")
lines.append("")
lines.append("共有なし。κ有意度は出さない。凍結規則v4・13件ラベル不変。")
lines.append("Claude v151・ChatGPT v151-A への対応。")
lines.append("")
lines.append("## 方法")
lines.append("")
lines.append("- 中心帯 0–0.5θ を4分割した11帯（0–0.125/0.125–0.25/")
lines.append("  0.25–0.375/0.375–0.5/0.5–1.0/1.0–1.4/1.4–1.8/1.8–2.5/")
lines.append("  2.5–3.6/3.6–5.0/5.0–7.0 θ）、NSIDE256厳密画素平均。")
lines.append(f"- θ は最小{TH.min():.2f}°・中央値{np.median(TH):.2f}°・最大{TH.max():.2f}°。"
             "中心細分帯の画素数（実測、中央値/最小）: "
             + ", ".join(f"{int(np.median(cnt_r[:, i]))}/{int(cnt_r[:, i].min())}"
                         for i in range(4)) + "。")
lines.append("- 対照: 2次元層別（seed 20261215、v148–v151と同一抽選）と")
lines.append("  位置・θペア保持（seed 20261221、v150と同一抽選）、各150実現。")
lines.append("- 注入: 背景ゼロのNSIDE512マップに実中心へ理論プロファイルを")
lines.append("  注入（重なりは加算）。ud_gradeのみ／0.5°平滑化+ud_grade")
lines.append("  （実パイプライン）の2変種、A=1と3。実中心で11帯を厳密測定。")
lines.append(f"- 理論テンプレート（×10⁻⁴）: {fmt(template * 1e4)}")
lines.append("")
lines.append("## (1)(3) 差ベクトル 実測−対照中心（×10⁻⁴、11帯順）")
lines.append("")
for cname, label in [("abs_b_x_abs_beta_2d_stratified", "2次元層別（主対照）"),
                     ("position_theta_pair_preserving", "位置・θペア保持")]:
    lines.append(f"{label}:")
    for name, elabel in [("mean", "平均"), ("median", "中央値"),
                         ("trimmed_mean_5pct", "トリム5%")]:
        d = np.array(out["controls"][cname]["estimators"][name]
                     ["real_minus_centre"]) * 1e4
        d8 = out["controls"][cname]["estimators"][name][
            "real_minus_centre_collapsed8_x1e4"]
        lines.append(f"- {elabel}: {fmt(d)}")
        lines.append(f"  （8帯に畳んだ値: {fmt(np.array(d8))}）")
    lines.append("")
lines.append("ゲート: 2次元層別の8帯畳み込みは v151 記録値"
             "（平均 −14.20 / +2.09 / +3.25 / +3.38 / −1.01 / +2.24 /"
             " +2.41 / +2.32）と一致するか上表で確認。ペア保持の8帯値は"
             " v150（外側帯抽出測定）平均 −14.62 / +2.14 / +3.17 /"
             " +3.60 / −1.24 / +2.73 / +1.74 / +2.79 と比較。")
lines.append("")
lines.append("## (2) 半径プロファイル注入テスト（平滑化・フィルタ応答）")
lines.append("")
lines.append(f"入力テンプレート平均（×10⁻⁴）: {fmt(template * 1e4)}")
lines.append("")
for key, v in inj_out["variants"].items():
    lines.append(f"{key}:")
    for name, elabel in [("mean", "平均"), ("median", "中央値"),
                         ("trimmed_mean_5pct", "トリム5%")]:
        rec = np.array(v["recovered_estimator_x1e4"][name])
        resp = np.array(v["response_vs_input_estimator"][name], dtype=float)
        lines.append(f"- {elabel} 回収値: {fmt(rec)}")
        lines.append(f"  応答（回収/入力推定量、テンプレート≈0の帯は不安定）: "
                     + " / ".join(f"{x:.3f}" if np.isfinite(x) else "—"
                                  for x in resp))
    lines.append("")
lines.append("同時注入では近傍ボイドのプロファイル重なりが応答を支配する"
             "（中心帯応答約1.54、壁帯は負に転じる）。重なりを除いた"
             "孤立注入（θ分位16ビン、極に1個ずつ、A=1）:")
lines.append("")
for vname, v in inj_out["isolated_theta_binned"].items():
    lines.append(f"isolated_{vname}:")
    for name, elabel in [("mean", "平均"), ("median", "中央値"),
                         ("trimmed_mean_5pct", "トリム5%")]:
        rec = np.array(v["recovered_estimator_x1e4"][name])
        resp = v["response_vs_input_estimator"][name]
        lines.append(f"- {elabel} 回収値: {fmt(rec)}")
        lines.append("  応答（回収/入力推定量）: "
                     + " / ".join(f"{x:.3f}" if x is not None else "—"
                                  for x in resp))
    lines.append("")
lines.append("## 判定")
lines.append("")
lines.append("- 中心細分の形、ペア保持での再現、注入応答は上表のとおり。")
lines.append("- κ有意度・共通振幅Aの確定は引き続き出さない。")
(BH / "v152_checks.md").write_text("\n".join(lines) + "\n")
print("saved")
