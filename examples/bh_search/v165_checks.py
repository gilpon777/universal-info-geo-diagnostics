#!/usr/bin/env python3
"""v165: ACT subset (96 voids) -- absolute-kappa correlations and the
origin of the shared ACT/Planck diff-vector structure (Claude v162
review proposal 3 / next-step 3).

No sharing, no kappa significance (no p-value / sigma conversion;
distributions are reported descriptively), frozen rules v4 / 13 labels
unchanged.

Question: in the v162 exploratory ACT subset, the diff vectors
(real - control, 11 bands) correlate between ACT and Planck
(r=0.88 ACT-PR3, 0.77 ACT-PR4; Claude independent calc). ACT noise is
independent of Planck, so what is shared? Candidates:
  (a) the actual sky kappa field at the specific real/control
      positions (sample fluctuation of a shared field, amplified by
      the real-vs-control position-distribution difference);
  (b) common geometry: identical ACT-valid pixel selection per band
      (coverage falls with radius) sampling each map's large-scale
      offset/gradient -- a coverage-shaped component common to all
      maps with map-specific amplitude;
  (c) a common radial (void-associated) profile present in both maps.

Tests, all on the v162 subset design reproduced exactly (same subset,
same control draws/seeds, equatorial, ACT-valid pixels only, same map
construction); gate = diff vectors reproduce v162 JSON:
  1. Absolute mean profiles (real / control centre) per map and their
     band-space correlations (raw, detrended, centre4, outer7).
  2. Per-centre absolute correlations between maps: real 96 voids and
     pooled control positions, per band and pooled band-demeaned;
     pixel-level correlation over ACT-valid pixels as reference.
  3. Band-space covariance decomposition of Cov(diff_ACT, diff_PR3)
     into real/control cross terms.
  4. Control-stack profile oscillations: detrended RMS of real mean
     profile vs the 150 control-stack mean profiles (same positions
     in both maps -> per-stack cross-map profile correlation), and
     cross-map stack-deviation covariance (matrix correlation).
  5. Split-half voids (200 random splits): half-vs-half correlation
     within a map vs same-half / opposite-half cross-map correlation.
     A common radial/coverage structure is shared by halves; a
     position-specific field fluctuation is shared cross-map only for
     the same positions.
  6. Geometry regression: diff profile on coverage difference,
     mean-Dec difference and valid-pixel centroid-z difference
     (identical geometry for all maps); residual cross-map
     correlation. Descriptive only (11 bands).
  7. Leave-one-out influence on the diff correlation; template
     projection residual correlation; effective dof (participation
     ratio) of the subset stack covariance -- descriptive.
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

BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
ACT_DIR = DATA / "act_dr6_lensing_v1"
PR4_DIR = DATA / "planck_pr4_lensing"
H = 0.674
EDGES11 = [0.0, 0.125, 0.25, 0.375, 0.5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0]
BANDS = [(20, 30), (30, 45), (45, 60), (60, 90)]
EBANDS = [(0, 20), (20, 40), (40, 60), (60, 90)]
MAP_NAMES = ["act_dr6_baseline", "planck_pr3_mv_equatorial",
             "planck_pr4_2018like_mv_equatorial"]
CTRL_NAMES = ["abs_b_x_abs_beta_2d_stratified",
              "position_theta_pair_preserving"]

# ---- voids / galaxy pool (identical to v162) ----
vraw = np.loadtxt(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_xyz, v_z = vraw[:, 0:3], vraw[:, 3]
v_ra, v_dec, v_rad = vraw[:, 4], vraw[:, 5], vraw[:, 6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_gal = SkyCoord(ra=v_ra * u.deg, dec=v_dec * u.deg).galactic
sel = (v_z > 0.02) & (v_z < 0.114) & (v_rad >= 12.0) & (np.abs(v_gal.b.deg) > 20.0)
lon, lat = v_gal.l.deg[sel], v_gal.b.deg[sel]
ra_v, dec_v = v_ra[sel], v_dec[sel]
Rv = v_rad[sel] / H
Dc = v_dc[sel] / H
TH = np.degrees(np.arctan2(Rv, Dc))
N = int(sel.sum())
void_ecl = np.abs(SkyCoord(l=lon * u.deg, b=lat * u.deg, frame="galactic")
                  .barycentrictrueecliptic.lat.deg)
gal = np.loadtxt(DATA / "V2_nsa_v1_0_1_gal.txt", skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
gra, gdec = gal[gok, 1], gal[gok, 2]
g_ecl = np.abs(SkyCoord(l=gl * u.deg, b=gb * u.deg, frame="galactic")
               .barycentrictrueecliptic.lat.deg)
print("N voids", N, "pool", len(gl), flush=True)


def clean_alm(alm):
    alm = alm.astype(np.complex128)
    bad = ~np.isfinite(alm)
    if bad.any():
        alm = alm.copy()
        alm[bad] = 0.0
    return alm


def trunc_alm(alm, lmax=1024):
    alm = alm.astype(np.complex128)
    lmax0 = hp.Alm.getlmax(len(alm))
    ls, ms = hp.Alm.getlm(lmax)
    return alm[hp.Alm.getidx(lmax0, ls, ms)]


def kappa256_from_alm(alm):
    m512 = hp.alm2map(trunc_alm(alm, 1024), 512)
    sm = hp.smoothing(m512, fwhm=np.deg2rad(0.5), lmax=1535)
    return np.ascontiguousarray(hp.ud_grade(sm, 256), dtype=np.float64)


pr3_dat = hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits")
pr3_mf = hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits")
pr3_alm = pr3_dat.astype(np.complex128) - pr3_mf.astype(np.complex128)
pr4_dat = hp.read_alm(PR4_DIR / "PR4_variations/PR42018like_klm_dat_MV.fits")
pr4_mf = hp.read_alm(PR4_DIR / "PR4_variations/PR42018like_klm_mf_MV.fits")
pr4_alm = pr4_dat.astype(np.complex128) - pr4_mf.astype(np.complex128)
act_alm = clean_alm(hp.read_alm(
    ACT_DIR / "kappa_alm_data_act_dr6_lensing_v1_baseline.fits"))

_z = np.load(ACT_DIR / "mask_act_dr6_baseline_nside256_equatorial.npz")
act_valid256 = _z["frac_ge_0p99"] >= 0.99     # equatorial, as v162

rot = hp.Rotator(coord=["G", "C"])
kmaps = {
    "act_dr6_baseline": kappa256_from_alm(act_alm),
    "planck_pr3_mv_equatorial":
        kappa256_from_alm(rot.rotate_alm(trunc_alm(pr3_alm, 1024))),
    "planck_pr4_2018like_mv_equatorial":
        kappa256_from_alm(rot.rotate_alm(trunc_alm(pr4_alm, 1024))),
}
print("maps built", flush=True)

# ---- control draws (identical to v162 make_draws) ----
def make_draws(void_mask, pool_mask):
    idx_v = np.where(void_mask)[0]
    lon_s, lat_s, th_s, ecl_s = lon[idx_v], lat[idx_v], TH[idx_v], void_ecl[idx_v]
    void_2d = [[int(np.sum((np.abs(lat_s) >= a) & (np.abs(lat_s) < b)
                            & (ecl_s >= c) & (ecl_s < d)))
                for c, d in EBANDS] for a, b in BANDS]
    rng3 = np.random.default_rng(20261215)

    def draw_2d():
        lo_all, la_all, th_all, ix_all = [], [], [], []
        for i, (a, b) in enumerate(BANDS):
            for j, (c, d) in enumerate(EBANDS):
                nv = void_2d[i][j]
                if nv == 0:
                    continue
                pool_ix = np.where(pool_mask & (np.abs(gb) >= a) & (np.abs(gb) < b)
                                   & (g_ecl >= c) & (g_ecl < d))[0]
                ix = rng3.choice(pool_ix, nv, replace=True)
                th_pool = th_s[(np.abs(lat_s) >= a) & (np.abs(lat_s) < b)
                               & (ecl_s >= c) & (ecl_s < d)]
                lo_all.append(gl[ix]); la_all.append(gb[ix])
                th_all.append(rng3.choice(th_pool, nv, replace=True))
                ix_all.append(ix)
        return (np.concatenate(lo_all), np.concatenate(la_all),
                np.concatenate(th_all), np.concatenate(ix_all))

    def cell_of(absb, absecl):
        i = next(i for i, (a, b) in enumerate(BANDS) if a <= absb < b)
        j = next(j for j, (c, d) in enumerate(EBANDS) if c <= absecl < d)
        return i, j

    void_cell = [cell_of(abs(lat_s[k]), ecl_s[k]) for k in range(len(idx_v))]
    cell_pool = {}
    for i, (a, b) in enumerate(BANDS):
        for j, (c, d) in enumerate(EBANDS):
            cell_pool[(i, j)] = np.where(pool_mask & (np.abs(gb) >= a)
                                         & (np.abs(gb) < b) & (g_ecl >= c)
                                         & (g_ecl < d))[0]
    rng_pair = np.random.default_rng(20261221)

    def draw_pair():
        lo_all = np.empty(len(idx_v)); la_all = np.empty(len(idx_v))
        ix_all = np.empty(len(idx_v), dtype=int)
        for k in range(len(idx_v)):
            pool_ix = cell_pool[void_cell[k]]
            ix = pool_ix[rng_pair.integers(0, len(pool_ix))]
            lo_all[k] = gl[ix]; la_all[k] = gb[ix]; ix_all[k] = ix
        return lo_all, la_all, th_s.copy(), ix_all

    tasks_2d = [draw_2d() for _ in range(150)]
    tasks_pair = [draw_pair() for _ in range(150)]
    return [("abs_b_x_abs_beta_2d_stratified", tasks_2d),
            ("position_theta_pair_preserving", tasks_pair)]


pix_act_centre = hp.ang2pix(256, np.deg2rad(90 - dec_v), np.deg2rad(ra_v))
subset = act_valid256[pix_act_centre]
pix_pool_act = hp.ang2pix(256, np.deg2rad(90 - gdec), np.deg2rad(gra))
pool_act_valid = act_valid256[pix_pool_act]
controls_subset_gal = make_draws(subset, pool_act_valid)


def gal_to_eq(lo, la):
    c = SkyCoord(l=lo * u.deg, b=la * u.deg, frame="galactic").icrs
    return c.ra.deg, c.dec.deg


sub_ra, sub_dec, sub_th = ra_v[subset], dec_v[subset], TH[subset]
nsub = int(subset.sum())
controls_subset = []
for cname, tasks in controls_subset_gal:
    eq_tasks = []
    for lo_t, la_t, th_t, ix_t in tasks:
        r_t, d_t = gal_to_eq(lo_t, la_t)
        eq_tasks.append((r_t, d_t, th_t))
    controls_subset.append((cname, eq_tasks))
print("subset", nsub, "theta median", float(np.median(sub_th)), flush=True)

# ---- multi-map measurement kernel (one disc pass per centre) ----
VEC256 = np.ascontiguousarray(
    np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T, dtype=np.float64)
theta_pix, _phi = hp.pix2ang(256, np.arange(hp.nside2npix(256)))
DEC256 = np.ascontiguousarray(90.0 - np.degrees(theta_pix), dtype=np.float64)
Z256 = np.ascontiguousarray(VEC256[:, 2].copy(), dtype=np.float64)
_src = r"""
#include <stdint.h>
#define NB 11
void measure3(const int64_t* pix, int64_t n, double cx, double cy, double cz,
              const double* ce, const double* vec,
              const double* k0, const double* k1, const double* k2,
              const double* decm, const double* zm,
              const uint8_t* valid, double* out) {
  /* out: bm[3][11], cov[11], decmean[11], zmean[11] */
  double s0[NB]={0}, s1[NB]={0}, s2[NB]={0}, sd[NB]={0}, sz[NB]={0};
  double vc[NB]={0}, tc[NB]={0};
  for (int64_t k=0;k<n;k++) { int64_t p = pix[k];
    double ca = vec[3*p]*cx + vec[3*p+1]*cy + vec[3*p+2]*cz;
    int b = -1; for (int i=0;i<NB;i++) if (ca >= ce[i]) { b=i; break; }
    if (b<0) continue; tc[b] += 1.0;
    if (!valid[p]) continue; vc[b] += 1.0;
    s0[b]+=k0[p]; s1[b]+=k1[p]; s2[b]+=k2[p]; sd[b]+=decm[p]; sz[b]+=zm[p]; }
  for (int i=0;i<NB;i++) {
    out[i]      = vc[i]>0 ? s0[i]/vc[i] : 0.0/0.0;
    out[NB+i]   = vc[i]>0 ? s1[i]/vc[i] : 0.0/0.0;
    out[2*NB+i] = vc[i]>0 ? s2[i]/vc[i] : 0.0/0.0;
    out[3*NB+i] = tc[i]>0 ? vc[i]/tc[i] : 0.0;
    out[4*NB+i] = vc[i]>0 ? sd[i]/vc[i] : 0.0/0.0;
    out[5*NB+i] = vc[i]>0 ? sz[i]/vc[i] : 0.0/0.0; }
}
"""
_so = Path(tempfile.gettempdir()) / "v165_exact.so"
_c = Path(tempfile.gettempdir()) / "v165_exact.c"
_c.write_text(_src)
subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(_c), "-o", str(_so)], check=True)
_lib = ctypes.CDLL(str(_so))
_lib.measure3.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
                          ctypes.c_double, ctypes.c_double] + [ctypes.c_void_p] * 8
_lib.measure3.restype = None

K0 = np.ascontiguousarray(kmaps[MAP_NAMES[0]], dtype=np.float64)
K1 = np.ascontiguousarray(kmaps[MAP_NAMES[1]], dtype=np.float64)
K2 = np.ascontiguousarray(kmaps[MAP_NAMES[2]], dtype=np.float64)
VALID = np.ascontiguousarray(act_valid256.astype(np.uint8))


def measure_task(args):
    ras, decs, ths = args
    n = len(ras)
    bm = np.empty((3, n, 11)); cov = np.empty((n, 11))
    decm = np.empty((n, 11)); zm = np.empty((n, 11))
    for i in range(n):
        c = hp.ang2vec(np.deg2rad(90.0 - decs[i]), np.deg2rad(ras[i]))
        pix = np.ascontiguousarray(
            hp.query_disc(256, c, np.deg2rad(EDGES11[-1] * ths[i]),
                          inclusive=True), dtype=np.int64)
        ce = np.ascontiguousarray(
            np.cos(np.deg2rad(np.array(EDGES11[1:]) * ths[i])), dtype=np.float64)
        out = np.empty(66)
        _lib.measure3(pix.ctypes.data, len(pix), float(c[0]), float(c[1]),
                      float(c[2]), ce.ctypes.data, VEC256.ctypes.data,
                      K0.ctypes.data, K1.ctypes.data, K2.ctypes.data,
                      DEC256.ctypes.data, Z256.ctypes.data, VALID.ctypes.data,
                      out.ctypes.data)
        bm[:, i, :] = out[:33].reshape(3, 11)
        cov[i] = out[33:44]; decm[i] = out[44:55]; zm[i] = out[55:66]
    return bm * 1e4, cov, decm, zm


def run_tasks(tasks):
    with Pool(4) as pool:
        return pool.map(measure_task, tasks, chunksize=1)


real_bm, real_cov, real_decmean, real_zmean = run_tasks(
    [(sub_ra, sub_dec, sub_th)])[0]
ctrl = {}   # cname -> dict bm (3,150,n,11), cov/dec/z (150,n,11)
for cname, tasks in controls_subset:
    res = run_tasks(tasks)
    ctrl[cname] = {
        "bm": np.stack([r[0] for r in res], axis=1),       # 3,150,n,11
        "cov": np.stack([r[1] for r in res]),
        "decmean": np.stack([r[2] for r in res]),
        "zmean": np.stack([r[3] for r in res])}
    print("measured", cname, ctrl[cname]["bm"].shape, flush=True)

# ---- helpers ----
def corr(a, b):
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or a[ok].std() == 0 or b[ok].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def slope(a, b):
    """regression slope of a on b"""
    a = np.asarray(a, dtype=float).ravel(); b = np.asarray(b, dtype=float).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.cov(a[ok], b[ok], ddof=0)[0, 1] / np.var(b[ok]))


BAND_C = np.sqrt(np.array(EDGES11[:-1]) * np.array(EDGES11[1:]))
BAND_C[0] = 0.0625
LOG_R = np.log(BAND_C)


def detrend(v):
    v = np.asarray(v, dtype=float)
    X = np.stack([np.ones(11), LOG_R], axis=1)
    beta, *_ = np.linalg.lstsq(X, v, rcond=None)
    return v - X @ beta


def summ(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return {"n": int(len(x)), "mean": float(x.mean()),
            "median": float(np.median(x)),
            "q25": float(np.quantile(x, 0.25)),
            "q75": float(np.quantile(x, 0.75)),
            "min": float(x.min()), "max": float(x.max()),
            "sd": float(x.std())}


PAIRS = [(0, 1), (0, 2), (1, 2)]
PAIR_NAMES = ["act_vs_pr3", "act_vs_pr4", "pr3_vs_pr4"]

v162 = json.loads((BH / "v162_checks.json").read_text())
expl162 = v162["exploratory_act_subset_changed_design"]["maps"]

real_mean = np.nanmean(real_bm, axis=1)                    # 3,11
out = {"date": "2026-12-16", "version": "v165",
       "note": "ACT subset absolute-kappa correlations; origin of shared "
               "diff-vector structure; descriptive only, no kappa "
               "significance; frozen rules/labels unchanged",
       "n_subset_voids": nsub, "band_edges_r_over_theta": EDGES11,
       "maps": MAP_NAMES, "controls": CTRL_NAMES,
       "real_mean_x1e4": {MAP_NAMES[i]: real_mean[i].tolist() for i in range(3)},
       "gates": {}, "absolute_profiles": {}, "per_centre": {},
       "decomposition": {}, "control_stacks": {}, "split_half": {},
       "geometry": {}, "influence_template_dof": {}}

# gates vs v162 + Claude diff correlations
for cname in CTRL_NAMES:
    stacks = np.nanmean(ctrl[cname]["bm"], axis=2)         # 3,150,11
    centre = stacks.mean(axis=1)                           # 3,11
    diff = real_mean - centre
    gate = {}
    for i, mname in enumerate(MAP_NAMES):
        ref = np.array(expl162[mname]["controls"][cname]["diff_x1e4"])
        gate[mname] = {"max_abs_diff_vs_v162_x1e4":
                       float(np.max(np.abs(diff[i] - ref)))}
    gate["diff_corr"] = {PAIR_NAMES[k]: corr(diff[a], diff[b])
                         for k, (a, b) in enumerate(PAIRS)}
    gate["diff_slope_act_on_planck"] = {
        "act_on_pr3": slope(diff[0], diff[1]),
        "act_on_pr4": slope(diff[0], diff[2])}
    out["gates"][cname] = gate
    print("gate", cname, gate, flush=True)

# 1. absolute mean profiles
for cname in CTRL_NAMES:
    stacks = np.nanmean(ctrl[cname]["bm"], axis=2)
    centre = stacks.mean(axis=1)
    diff = real_mean - centre
    blk = {"control_centre_x1e4": {MAP_NAMES[i]: centre[i].tolist()
                                   for i in range(3)},
           "diff_x1e4": {MAP_NAMES[i]: diff[i].tolist() for i in range(3)},
           "profile_corr": {}}
    for label, prof in (("real", real_mean), ("control_centre", centre),
                        ("diff", diff)):
        blk["profile_corr"][label] = {}
        for k, (a, b) in enumerate(PAIRS):
            blk["profile_corr"][label][PAIR_NAMES[k]] = {
                "all11": corr(prof[a], prof[b]),
                "detrended_logr": corr(detrend(prof[a]), detrend(prof[b])),
                "centre4": corr(prof[a][:4], prof[b][:4]),
                "outer7": corr(prof[a][4:], prof[b][4:])}
    blk["detrended_rms_x1e4"] = {
        label: {MAP_NAMES[i]: float(np.sqrt(np.mean(detrend(prof[i]) ** 2)))
                for i in range(3)}
        for label, prof in (("real", real_mean), ("control_centre", centre),
                            ("diff", diff))}
    blk["profile_sd_x1e4"] = {
        label: {MAP_NAMES[i]: float(prof[i].std()) for i in range(3)}
        for label, prof in (("real", real_mean), ("control_centre", centre),
                            ("diff", diff))}
    out["absolute_profiles"][cname] = blk

# 2. per-centre absolute correlations
pix_blk = {}
for k, (a, b) in enumerate(PAIRS):
    va = kmaps[MAP_NAMES[a]][act_valid256]
    vb = kmaps[MAP_NAMES[b]][act_valid256]
    pix_blk[PAIR_NAMES[k]] = {"corr_act_valid_pixels": corr(va, vb),
                              "n_pixels": int(act_valid256.sum())}
out["per_centre"]["pixel_level"] = pix_blk

def per_centre_block(bm):
    """bm: (3,n,11) per-centre band values."""
    blk = {}
    for k, (a, b) in enumerate(PAIRS):
        per_band = [corr(bm[a][:, j], bm[b][:, j]) for j in range(11)]
        da = bm[a] - np.nanmean(bm[a], axis=0, keepdims=True)
        db = bm[b] - np.nanmean(bm[b], axis=0, keepdims=True)
        # void-to-void fluctuations around each centre's own band mean
        ea = bm[a] - np.nanmean(bm[a], axis=1, keepdims=True)
        eb = bm[b] - np.nanmean(bm[b], axis=1, keepdims=True)
        blk[PAIR_NAMES[k]] = {
            "per_band_corr": per_band,
            "per_band_corr_median": float(np.nanmedian(per_band)),
            "pooled_band_demeaned_corr": corr(da, db),
            "pooled_centre_demeaned_corr": corr(ea, eb),
            "pooled_raw_corr": corr(bm[a], bm[b])}
    return blk

out["per_centre"]["real_96"] = per_centre_block(real_bm)
for cname in CTRL_NAMES:
    bm_pool = ctrl[cname]["bm"].reshape(3, -1, 11)         # 3,150*96,11
    out["per_centre"][f"control_positions_{cname}"] = per_centre_block(bm_pool)

# 3. band-space covariance decomposition of diff cross-covariance
for cname in CTRL_NAMES:
    stacks = np.nanmean(ctrl[cname]["bm"], axis=2)
    centre = stacks.mean(axis=1)
    blk = {}
    for k, (a, b) in enumerate(PAIRS):
        Ra = real_mean[a] - real_mean[a].mean()
        Rb = real_mean[b] - real_mean[b].mean()
        Ca = centre[a] - centre[a].mean()
        Cb = centre[b] - centre[b].mean()
        terms = {"real_real": float(np.mean(Ra * Rb)),
                 "minus_real_ctrl": float(-np.mean(Ra * Cb)),
                 "minus_ctrl_real": float(-np.mean(Ca * Rb)),
                 "ctrl_ctrl": float(np.mean(Ca * Cb))}
        total = sum(terms.values())
        blk[PAIR_NAMES[k]] = {
            "cov_diff_x1e4_sq": total, "terms_x1e4_sq": terms,
            "term_fraction_of_total": {t: v / total for t, v in terms.items()},
            "var_diff_a": float(np.mean((Ra - Ca) ** 2)),
            "var_diff_b": float(np.mean((Rb - Cb) ** 2))}
    out["decomposition"][cname] = blk

# 4. control-stack oscillations + cross-map stack deviations
for cname in CTRL_NAMES:
    stacks = np.nanmean(ctrl[cname]["bm"], axis=2)         # 3,150,11
    centre = stacks.mean(axis=1)
    blk = {"detrended_rms_stack_profiles_x1e4": {},
           "per_stack_profile_corr": {}, "stack_deviation": {}}
    for i, mname in enumerate(MAP_NAMES):
        rms = np.array([np.sqrt(np.mean(detrend(stacks[i, s]) ** 2))
                        for s in range(150)])
        rms_dev = np.array([np.sqrt(np.mean(detrend(stacks[i, s] - centre[i]) ** 2))
                            for s in range(150)])
        blk["detrended_rms_stack_profiles_x1e4"][mname] = {
            "stack_mean_profile": summ(rms),
            "stack_minus_centre": summ(rms_dev),
            "real_mean_profile": float(np.sqrt(np.mean(detrend(real_mean[i]) ** 2))),
            "diff_profile": float(np.sqrt(np.mean(
                detrend(real_mean[i] - centre[i]) ** 2)))}
    for k, (a, b) in enumerate(PAIRS):
        r_raw = np.array([corr(stacks[a, s], stacks[b, s]) for s in range(150)])
        r_det = np.array([corr(detrend(stacks[a, s]), detrend(stacks[b, s]))
                          for s in range(150)])
        r_dev = np.array([corr(stacks[a, s] - centre[a],
                               stacks[b, s] - centre[b]) for s in range(150)])
        # cross-covariance of stack deviations (same positions both maps)
        Da = stacks[a] - centre[a]; Db = stacks[b] - centre[b]
        Caa = np.cov(Da.T); Cbb = np.cov(Db.T)
        Cab = (Da.T @ Db) / (len(Da) - 1)
        blk["per_stack_profile_corr"][PAIR_NAMES[k]] = {
            "raw": summ(r_raw), "detrended": summ(r_det),
            "deviation_from_centre": summ(r_dev)}
        blk["stack_deviation"][PAIR_NAMES[k]] = {
            "matrix_corr_frobenius": float(
                np.sum(Cab) / np.sqrt(np.sum(Caa) * np.sum(Cbb))),
            "trace_cross_over_sqrt_trace_prod": float(
                np.trace(Cab) / np.sqrt(np.trace(Caa) * np.trace(Cbb))),
            "mean_band_var_ratio_a_over_b": float(
                np.mean(np.diag(Caa) / np.diag(Cbb)))}
    out["control_stacks"][cname] = blk

# 5. split-half voids
rng = np.random.default_rng(20261216)
for cname in CTRL_NAMES:
    stacks = np.nanmean(ctrl[cname]["bm"], axis=2)
    centre = stacks.mean(axis=1)
    nsplit = 200
    res = {m: {"half_half": [], "same_half_cross": [],
               "opp_half_cross": [], "half_half_detrended": [],
               "same_half_cross_detrended": [],
               "opp_half_cross_detrended": []} for m in
           ("act_pr3", "act_pr4", "pr3_pr4", "act", "pr3", "pr4")}
    for _ in range(nsplit):
        perm = rng.permutation(nsub)
        h1, h2 = perm[:nsub // 2], perm[nsub // 2:]
        d = {}
        for i in range(3):
            d[(i, 1)] = np.nanmean(real_bm[i, h1], axis=0) - centre[i]
            d[(i, 2)] = np.nanmean(real_bm[i, h2], axis=0) - centre[i]
        dd = {kk: detrend(vv) for kk, vv in d.items()}
        for i, m in enumerate(("act", "pr3", "pr4")):
            res[m]["half_half"].append(corr(d[(i, 1)], d[(i, 2)]))
            res[m]["half_half_detrended"].append(corr(dd[(i, 1)], dd[(i, 2)]))
        for (a, b), m in zip(PAIRS, ("act_pr3", "act_pr4", "pr3_pr4")):
            res[m]["same_half_cross"].append(
                0.5 * (corr(d[(a, 1)], d[(b, 1)]) + corr(d[(a, 2)], d[(b, 2)])))
            res[m]["opp_half_cross"].append(
                0.5 * (corr(d[(a, 1)], d[(b, 2)]) + corr(d[(a, 2)], d[(b, 1)])))
            res[m]["same_half_cross_detrended"].append(
                0.5 * (corr(dd[(a, 1)], dd[(b, 1)]) + corr(dd[(a, 2)], dd[(b, 2)])))
            res[m]["opp_half_cross_detrended"].append(
                0.5 * (corr(dd[(a, 1)], dd[(b, 2)]) + corr(dd[(a, 2)], dd[(b, 1)])))
    blk = {"n_splits": nsplit}
    for m, dd in res.items():
        blk[m] = {kk: summ(vv) for kk, vv in dd.items() if vv}
    # deterministic splits
    det = {}
    for label, key in (("dec", sub_dec), ("theta", sub_th),
                       ("coverage_outer", real_cov[:, 7])):
        med = np.median(key)
        h1 = np.where(key <= med)[0]; h2 = np.where(key > med)[0]
        entry = {"n1": int(len(h1)), "n2": int(len(h2))}
        d = {}
        for i in range(3):
            d[(i, 1)] = np.nanmean(real_bm[i, h1], axis=0) - centre[i]
            d[(i, 2)] = np.nanmean(real_bm[i, h2], axis=0) - centre[i]
        for i, m in enumerate(("act", "pr3", "pr4")):
            entry[f"{m}_half_half"] = corr(d[(i, 1)], d[(i, 2)])
        for (a, b), m in zip(PAIRS, ("act_pr3", "act_pr4", "pr3_pr4")):
            entry[f"{m}_same"] = 0.5 * (corr(d[(a, 1)], d[(b, 1)])
                                        + corr(d[(a, 2)], d[(b, 2)]))
            entry[f"{m}_opp"] = 0.5 * (corr(d[(a, 1)], d[(b, 2)])
                                       + corr(d[(a, 2)], d[(b, 1)]))
        det[label] = entry
    blk["deterministic_median_splits"] = det
    out["split_half"][cname] = blk

# 6. geometry regression (identical geometry all maps)
real_geo = {"coverage": real_cov.mean(axis=0),
            "mean_dec_deg": np.nanmean(real_decmean, axis=0),
            "centroid_z": np.nanmean(real_zmean, axis=0)}
for cname in CTRL_NAMES:
    stacks = np.nanmean(ctrl[cname]["bm"], axis=2)
    centre = stacks.mean(axis=1)
    diff = real_mean - centre
    ctrl_geo = {"coverage": ctrl[cname]["cov"].mean(axis=(0, 1)),
                "mean_dec_deg": np.nanmean(ctrl[cname]["decmean"], axis=(0, 1)),
                "centroid_z": np.nanmean(ctrl[cname]["zmean"], axis=(0, 1))}
    geo_diff = {g: real_geo[g] - ctrl_geo[g] for g in real_geo}
    blk = {"real_geometry": {g: v.tolist() for g, v in real_geo.items()},
           "control_geometry": {g: v.tolist() for g, v in ctrl_geo.items()},
           "geometry_diff": {g: v.tolist() for g, v in geo_diff.items()},
           "corr_diff_with_geometry": {}, "regressions": {}}
    for i, mname in enumerate(MAP_NAMES):
        blk["corr_diff_with_geometry"][mname] = {
            g: corr(diff[i], geo_diff[g]) for g in geo_diff}
    # regressors: const + coverage_diff (+ mean_dec_diff); descriptive
    for label, cols in (("const_plus_coverage_diff", ["coverage"]),
                        ("const_plus_coverage_and_dec_diff",
                         ["coverage", "mean_dec_deg"])):
        X = np.stack([np.ones(11)] + [geo_diff[g] for g in cols], axis=1)
        resid = np.empty((3, 11)); entry = {}
        for i, mname in enumerate(MAP_NAMES):
            beta, *_ = np.linalg.lstsq(X, diff[i], rcond=None)
            resid[i] = diff[i] - X @ beta
            ss = 1.0 - np.sum(resid[i] ** 2) / np.sum((diff[i] - diff[i].mean()) ** 2)
            entry[mname] = {"beta": beta.tolist(), "r2_vs_mean": float(ss),
                            "resid_rms_x1e4": float(np.sqrt(np.mean(resid[i] ** 2)))}
        entry["residual_corr"] = {PAIR_NAMES[k]: corr(resid[a], resid[b])
                                  for k, (a, b) in enumerate(PAIRS)}
        blk["regressions"][label] = entry
    out["geometry"][cname] = blk

# 7. influence / template residual / effective dof
v158 = json.loads((BH / "v158_checks.json").read_text())
for cname in CTRL_NAMES:
    stacks = np.nanmean(ctrl[cname]["bm"], axis=2)
    centre = stacks.mean(axis=1)
    diff = real_mean - centre
    shape = np.array(v158["controls"][cname]["schemes"]["unweighted"]
                     ["expected_diff_x1e4"])
    blk = {}
    # leave-one-out diff correlation
    loo = {PAIR_NAMES[k]: [] for k in range(3)}
    for v in range(nsub):
        keep = np.ones(nsub, dtype=bool); keep[v] = False
        d_loo = np.nanmean(real_bm[:, keep], axis=1) - centre
        for k, (a, b) in enumerate(PAIRS):
            loo[PAIR_NAMES[k]].append(corr(d_loo[a], d_loo[b]))
    blk["leave_one_out_diff_corr"] = {k: summ(v) for k, v in loo.items()}
    # template+const OLS residual
    X = np.stack([shape, np.ones(11)], axis=1)
    resid = np.empty((3, 11)); tentry = {}
    for i, mname in enumerate(MAP_NAMES):
        beta, *_ = np.linalg.lstsq(X, diff[i], rcond=None)
        resid[i] = diff[i] - X @ beta
        tentry[mname] = {"ols_A": float(beta[0]), "ols_const_x1e4": float(beta[1]),
                         "corr_diff_with_shape": corr(diff[i], shape),
                         "resid_rms_x1e4": float(np.sqrt(np.mean(resid[i] ** 2)))}
    tentry["residual_corr"] = {PAIR_NAMES[k]: corr(resid[a], resid[b])
                               for k, (a, b) in enumerate(PAIRS)}
    blk["template_ols"] = tentry
    # effective dof of stack covariance (participation ratio)
    dof = {}
    for i, mname in enumerate(MAP_NAMES):
        C = np.cov(stacks[i].T)
        ev = np.linalg.eigvalsh(C)
        dof[mname] = {"participation_ratio": float(ev.sum() ** 2 / np.sum(ev ** 2)),
                      "eigenvalue_fraction": (ev[::-1] / ev.sum()).tolist()}
    blk["stack_covariance_effective_dof"] = dof
    out["influence_template_dof"][cname] = blk

# 8. position clustering: real subset vs control positions
def unit_vec(ra_deg, dec_deg):
    ra = np.deg2rad(ra_deg); dec = np.deg2rad(dec_deg)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra),
                     np.sin(dec)], axis=1)


def clustering(ra_deg, dec_deg, th_deg):
    v = unit_vec(np.asarray(ra_deg), np.asarray(dec_deg))
    cossep = np.clip(v @ v.T, -1, 1)
    iu = np.triu_indices(len(v), k=1)
    sep = np.degrees(np.arccos(cossep[iu]))
    return {"n": int(len(v)),
            "ra_deg_min_max": [float(np.min(ra_deg)), float(np.max(ra_deg))],
            "dec_deg_min_max": [float(np.min(dec_deg)), float(np.max(dec_deg))],
            "dec_deg_sd": float(np.std(dec_deg)),
            "theta_deg_median": float(np.median(th_deg)),
            "pairwise_sep_deg_median": float(np.median(sep)),
            "pairwise_sep_deg_q25": float(np.quantile(sep, 0.25)),
            "frac_pairs_sep_lt_theta_median": float(
                np.mean(sep < np.median(th_deg))),
            "mean_resultant_length": float(np.linalg.norm(v.mean(axis=0)))}


pos_blk = {"real_subset": clustering(sub_ra, sub_dec, sub_th)}
for cname, tasks in controls_subset:
    per_stack = [clustering(t[0], t[1], t[2]) for t in tasks[:30]]
    pos_blk[cname] = {
        "first30_stacks_median": {
            kk: float(np.median([s[kk] for s in per_stack]))
            for kk in ("dec_deg_sd", "theta_deg_median",
                       "pairwise_sep_deg_median", "pairwise_sep_deg_q25",
                       "frac_pairs_sep_lt_theta_median",
                       "mean_resultant_length")},
        "dec_deg_range_pooled": [float(min(t[1].min() for t in tasks)),
                                 float(max(t[1].max() for t in tasks))],
        "ra_deg_range_pooled": [float(min(t[0].min() for t in tasks)),
                                float(max(t[0].max() for t in tasks))]}
out["position_clustering"] = pos_blk
print("clustering", pos_blk, flush=True)

(BH / "v165_checks.json").write_text(json.dumps(out, indent=1))
print("wrote v165_checks.json", flush=True)

# ---- markdown ----
def f2(x):
    return f"{x:.2f}"

lines = []
lines.append("# v165: ACTサブセット96ボイド — κ絶対値相関と差ベクトル共有構造の起源\n")
lines.append("共有なし。κ有意度は出さない（p値・σ換算なし、分布は記述のみ）。"
             "凍結規則v4・13件ラベル不変。v162探索的サブセット設計をそのまま再現"
             "（中心ACT有効96ボイド、対照は同じ方式・seedで引き直し、赤道座標、"
             "ACT有効画素のみ、3マップ同一条件）。\n")
for cname in CTRL_NAMES:
    g = out["gates"][cname]
    lines.append(f"## ゲート（{cname}）\n")
    lines.append("- diffベクトル v162との最大差 ×10⁻⁴: " + " / ".join(
        f"{m} {g[m]['max_abs_diff_vs_v162_x1e4']:.2e}" for m in MAP_NAMES))
    lines.append("- diff相関: " + ", ".join(
        f"{k} r={f2(v)}" for k, v in g["diff_corr"].items())
        + f"（傾き ACT/PR3 {f2(g['diff_slope_act_on_planck']['act_on_pr3'])}、"
          f"ACT/PR4 {f2(g['diff_slope_act_on_planck']['act_on_pr4'])}）\n")

lines.append("## 1. 絶対値の平均プロファイル（11帯、×10⁻⁴）\n")
for cname in CTRL_NAMES:
    blk = out["absolute_profiles"][cname]
    lines.append(f"### {cname}")
    for i, mname in enumerate(MAP_NAMES):
        lines.append(f"- {mname} 実測 " + "/".join(f2(x) for x in real_mean[i])
                     + "、対照中心 " + "/".join(
                         f2(x) for x in blk["control_centre_x1e4"][mname]))
    for label in ("real", "control_centre", "diff"):
        pc = blk["profile_corr"][label]
        lines.append(f"- {label} プロファイル相関: " + ", ".join(
            f"{k} r={f2(pc[k]['all11'])}（detrend {f2(pc[k]['detrended_logr'])}、"
            f"中心4 {f2(pc[k]['centre4'])}、外側7 {f2(pc[k]['outer7'])}）"
            for k in PAIR_NAMES))
    lines.append("- detrend後RMS ×10⁻⁴: " + "; ".join(
        f"{label} " + "/".join(f2(blk["detrended_rms_x1e4"][label][m])
                                for m in MAP_NAMES)
        for label in ("real", "control_centre", "diff")) + "\n")

lines.append("## 2. 中心ごとのκ絶対値相関（マップ間）\n")
lines.append("- 画素レベル（ACT有効画素）: " + ", ".join(
    f"{k} r={f2(out['per_centre']['pixel_level'][k]['corr_act_valid_pixels'])}"
    for k in PAIR_NAMES))
for label in ["real_96"] + [f"control_positions_{c}" for c in CTRL_NAMES]:
    blk = out["per_centre"][label]
    lines.append(f"- {label}: " + ", ".join(
        f"{k} 帯別中央値 r={f2(blk[k]['per_band_corr_median'])}、"
        f"帯平均除去pooled r={f2(blk[k]['pooled_band_demeaned_corr'])}、"
        f"中心平均除去pooled r={f2(blk[k]['pooled_centre_demeaned_corr'])}"
        for k in PAIR_NAMES))
lines.append("")

lines.append("## 3. diff共分散の分解（帯空間、×10⁻⁸）\n")
for cname in CTRL_NAMES:
    lines.append(f"### {cname}")
    for k in PAIR_NAMES:
        d = out["decomposition"][cname][k]
        fr = d["term_fraction_of_total"]
        lines.append(
            f"- {k}: Cov(diff)={d['cov_diff_x1e4_sq']:.1f} = 実測×実測 "
            f"{fr['real_real']:.2f} − 実測×対照 {-fr['minus_real_ctrl']:.2f} "
            f"− 対照×実測 {-fr['minus_ctrl_real']:.2f} + 対照×対照 "
            f"{fr['ctrl_ctrl']:.2f}（割合）")
    lines.append("")

lines.append("## 4. 対照スタックのプロファイル振動\n")
for cname in CTRL_NAMES:
    blk = out["control_stacks"][cname]
    lines.append(f"### {cname}")
    for mname in MAP_NAMES:
        e = blk["detrended_rms_stack_profiles_x1e4"][mname]
        lines.append(
            f"- {mname} detrend RMS ×10⁻⁴: 実測平均 {f2(e['real_mean_profile'])}、"
            f"diff {f2(e['diff_profile'])}、対照スタック平均プロファイル "
            f"中央値 {f2(e['stack_mean_profile']['median'])}"
            f"（IQR {f2(e['stack_mean_profile']['q25'])}–"
            f"{f2(e['stack_mean_profile']['q75'])}、最大 "
            f"{f2(e['stack_mean_profile']['max'])}）、スタック−中心 "
            f"中央値 {f2(e['stack_minus_centre']['median'])}")
    for k in PAIR_NAMES:
        e = blk["per_stack_profile_corr"][k]
        sd = blk["stack_deviation"][k]
        lines.append(
            f"- {k} スタックごとプロファイル相関 中央値: 生 {f2(e['raw']['median'])}、"
            f"detrend {f2(e['detrended']['median'])}、中心からの偏差 "
            f"{f2(e['deviation_from_centre']['median'])}"
            f"（IQR {f2(e['deviation_from_centre']['q25'])}–"
            f"{f2(e['deviation_from_centre']['q75'])}）；"
            f"偏差共分散の行列相関 {f2(sd['matrix_corr_frobenius'])}")
    lines.append("")

lines.append("## 5. 分割半分（96ボイド、200回ランダム分割、diff相関中央値）\n")
for cname in CTRL_NAMES:
    blk = out["split_half"][cname]
    lines.append(f"### {cname}")
    for m in ("act", "pr3", "pr4"):
        lines.append(f"- {m} 半分vs半分 r={f2(blk[m]['half_half']['median'])}"
                     f"（IQR {f2(blk[m]['half_half']['q25'])}–"
                     f"{f2(blk[m]['half_half']['q75'])}）、detrend "
                     f"r={f2(blk[m]['half_half_detrended']['median'])}")
    for m in ("act_pr3", "act_pr4", "pr3_pr4"):
        lines.append(f"- {m} 同じ半分 r={f2(blk[m]['same_half_cross']['median'])}、"
                     f"反対の半分 r={f2(blk[m]['opp_half_cross']['median'])}；"
                     f"detrend 同じ {f2(blk[m]['same_half_cross_detrended']['median'])}、"
                     f"反対 {f2(blk[m]['opp_half_cross_detrended']['median'])}")
    lines.append("")

lines.append("## 6. 幾何（カバー率・平均Dec・重心z）の回帰\n")
for cname in CTRL_NAMES:
    blk = out["geometry"][cname]
    lines.append(f"### {cname}")
    lines.append("- カバー率差（実測−対照）: " + "/".join(
        f2(x) for x in blk["geometry_diff"]["coverage"]))
    lines.append("- 平均Dec差（度）: " + "/".join(
        f2(x) for x in blk["geometry_diff"]["mean_dec_deg"]))
    for mname in MAP_NAMES:
        cg = blk["corr_diff_with_geometry"][mname]
        lines.append(f"- {mname} diffと幾何差の相関: カバー {f2(cg['coverage'])}、"
                     f"平均Dec {f2(cg['mean_dec_deg'])}、重心z {f2(cg['centroid_z'])}")
    for label, entry in blk["regressions"].items():
        lines.append(f"- {label}: " + ", ".join(
            f"{m} R²={f2(entry[m]['r2_vs_mean'])}" for m in MAP_NAMES)
            + "、残差相関 " + ", ".join(
                f"{k} r={f2(entry['residual_corr'][k])}" for k in PAIR_NAMES))
    lines.append("")

lines.append("## 7. 影響・テンプレート残差・有効自由度\n")
for cname in CTRL_NAMES:
    blk = out["influence_template_dof"][cname]
    lines.append(f"### {cname}")
    lines.append("- leave-one-out diff相関の範囲: " + ", ".join(
        f"{k} {f2(blk['leave_one_out_diff_corr'][k]['min'])}–"
        f"{f2(blk['leave_one_out_diff_corr'][k]['max'])}" for k in PAIR_NAMES))
    t = blk["template_ols"]
    lines.append("- テンプレート+定数OLS残差相関: " + ", ".join(
        f"{k} r={f2(t['residual_corr'][k])}" for k in PAIR_NAMES)
        + "；diffと形状の相関 " + ", ".join(
            f"{m} {f2(t[m]['corr_diff_with_shape'])}" for m in MAP_NAMES))
    lines.append("- スタック共分散の有効自由度（participation ratio）: "
                 + ", ".join(
                     f"{m} {f2(blk['stack_covariance_effective_dof'][m]['participation_ratio'])}"
                     for m in MAP_NAMES))
    lines.append("")

lines.append("## 8. 位置の集中度\n")
_pb = out["position_clustering"]
_r = _pb["real_subset"]
lines.append(f"- 実測96: RA {_r['ra_deg_min_max'][0]:.1f}–{_r['ra_deg_min_max'][1]:.1f}°、"
             f"Dec {_r['dec_deg_min_max'][0]:.1f}–{_r['dec_deg_min_max'][1]:.1f}°"
             f"（sd {f2(_r['dec_deg_sd'])}°）、θ中央値 {f2(_r['theta_deg_median'])}°、"
             f"ペア角距離中央値 {f2(_r['pairwise_sep_deg_median'])}°、"
             f"平均合成長 {_r['mean_resultant_length']:.3f}")
for cname in CTRL_NAMES:
    _m = _pb[cname]["first30_stacks_median"]
    lines.append(f"- {cname}（先頭30スタック中央値）: Dec sd {f2(_m['dec_deg_sd'])}°、"
                 f"θ中央値 {f2(_m['theta_deg_median'])}°、ペア角距離中央値 "
                 f"{f2(_m['pairwise_sep_deg_median'])}°、平均合成長 "
                 f"{_m['mean_resultant_length']:.3f}；pooled Dec "
                 f"{_pb[cname]['dec_deg_range_pooled'][0]:.1f}–"
                 f"{_pb[cname]['dec_deg_range_pooled'][1]:.1f}°")
lines.append("")

lines.append("## 読み方（数値の要約はJSON参照）\n")
lines.append("- 解釈は本文報告に置き、ここでは数値のみを記録する。"
             "κ有意度・共通振幅の確定は出さない。")
(BH / "v165_checks.md").write_text("\n".join(lines) + "\n")
print("wrote v165_checks.md", flush=True)
