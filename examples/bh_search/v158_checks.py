"""v158: discrete-covariate out-of-range fix + centre/outer A
separation. No sharing. No kappa significance (formal SEs and
rotation-null summaries descriptive only; no p-value / sigma
conversion). Frozen rules / 13 labels untouched.

Responds to ChatGPT v157-A:
(1) E_tophat_r_lt_1 discrete weighting: v157 decile_weights
    clipped control values outside the real range (real 1..12,
    control 0..16) into edge bins. Fixed version: control values
    not in the real value set get weight 0 (common-support
    exclusion), control bin fractions recomputed among valid
    positions, weights renormalised in weighted_stacks as before.
    Old (clip) and fixed computed side by side; gate: old
    reproduces v157 E_tophat diff/A. Only E_tophat uses the
    discrete branch (leakage / E_gauss / E_inv are continuous);
    enumerated in JSON.
(2) Centre (bands 0-3, 0-0.5 theta) vs outer (bands 4-10)
    amplitude separation, unweighted both controls, expected-diff
    shape, common covariance (unweighted 2D stack cov x (1+1/150))
    primary + scheme covariance: A centre-only / outer-only /
    all11 / excl-innermost, A_only and A+const; linear-estimator
    decomposition of all11 A into centre vs outer band
    contributions; Fisher information (effective, const-marginalised
    for A+const) for subsets and increments; covariance of
    (A_centre - A_outer) from estimator vectors; rotation-null
    A centre/outer from v157 saved per-delta diffs (descriptive).
Definitions fixed here before computing; all other v157
definitions (controls, seeds, maps, GLS) unchanged.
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

BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
H = 0.674
EDGES11 = [0.0, 0.125, 0.25, 0.375, 0.5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0]
BANDS = [(20, 30), (30, 45), (45, 60), (60, 90)]
EBANDS = [(0, 20), (20, 40), (40, 60), (60, 90)]
CENTRE_AREA_W = np.array([0.0625, 0.1875, 0.3125, 0.4375])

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

PROF_R = np.array([0.0, 0.5, 0.8, 0.95, 1.07, 1.25, 1.6, 2.0])
PROF_G = np.array([0.007, 0.05, 0.25, 0.70, 1.55, 1.15, 1.02, 1.00])


def delta_of(x):
    return np.interp(x, PROF_R, PROF_G, left=PROF_G[0], right=1.0) - 1.0


def los_int(b, n=800):
    lmax_ = np.sqrt(max(4.0 - b * b, 0.0))
    if lmax_ == 0:
        return 0.0
    ls = np.linspace(-lmax_, lmax_, n)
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

k512_raw = hp.read_map(DATA / "planck_kappa_mv_512.fits")
VEC512 = np.array(hp.pix2vec(512, np.arange(hp.nside2npix(512)))).T


def single_inj512(k):
    m = np.zeros(hp.nside2npix(512))
    c = hp.ang2vec(np.deg2rad(90.0 - lat[k]), np.deg2rad(lon[k]))
    pix = hp.query_disc(512, c, np.deg2rad(2.0 * TH[k]), inclusive=True)
    cosang = np.clip(VEC512[pix] @ c, -1.0, 1.0)
    x = np.degrees(np.arccos(cosang)) / TH[k]
    m[pix] += pref[k] * los_int_fast(x)
    return m


inj512 = np.zeros(hp.nside2npix(512))
for k in range(N):
    inj512 += single_inj512(k)
print("injection map built", flush=True)

MAP_LIST = []
for src in (k512_raw, inj512):
    sm = hp.smoothing(src, fwhm=np.deg2rad(0.5), lmax=1535)
    MAP_LIST.append(np.ascontiguousarray(hp.ud_grade(sm, 256),
                                         dtype=np.float64))
MAPS_C = [m.ctypes.data for m in MAP_LIST]
valid256 = np.isfinite(MAP_LIST[0]) & (MAP_LIST[0] > -1e20)
VALID_C = np.ascontiguousarray(valid256.astype(np.uint8))
VEC256 = np.ascontiguousarray(
    np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T,
    dtype=np.float64)

_src = r"""
#include <stdint.h>
#define NB 11
#define NM 2
void measure(const int64_t* pix, int64_t n, double cx, double cy, double cz,
             const double* ce, const double* vec,
             const double* k0, const double* k1,
             const uint8_t* valid, double* bm) {
  const double* ks[NM] = {k0, k1};
  double vsum[NM][NB] = {{0}};
  double vcnt[NB] = {0};
  for (int64_t k=0;k<n;k++) {
    int64_t p = pix[k];
    double ca = vec[3*p]*cx + vec[3*p+1]*cy + vec[3*p+2]*cz;
    int b = -1;
    for (int i=0;i<NB;i++) if (ca >= ce[i]) { b=i; break; }
    if (b<0 || !valid[p]) continue;
    vcnt[b] += 1.0;
    for (int m=0;m<NM;m++) vsum[m][b] += ks[m][p];
  }
  for (int m=0;m<NM;m++)
    for (int i=0;i<NB;i++)
      bm[m*NB+i] = vcnt[i]>0 ? vsum[m][i]/vcnt[i] : 0.0/0.0;
}
"""
_so = Path(tempfile.gettempdir()) / "v156_exact.so"
_c = Path(tempfile.gettempdir()) / "v156_exact.c"
_c.write_text(_src)
subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(_c), "-o", str(_so)],
               check=True)
_lib = ctypes.CDLL(str(_so))
_lib.measure.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
                         ctypes.c_double, ctypes.c_double] + \
                        [ctypes.c_void_p] * 6
_lib.measure.restype = None


def measure_centre(lo, la, th):
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = hp.query_disc(256, c, np.deg2rad(EDGES11[-1] * th), inclusive=True)
    pix = np.ascontiguousarray(pix, dtype=np.int64)
    ce = np.ascontiguousarray(
        np.cos(np.deg2rad(np.array(EDGES11[1:]) * th)), dtype=np.float64)
    bm = np.empty(2 * 11)
    _lib.measure(pix.ctypes.data, len(pix), float(c[0]), float(c[1]),
                 float(c[2]), ce.ctypes.data, VEC256.ctypes.data,
                 MAPS_C[0], MAPS_C[1], VALID_C.ctypes.data, bm.ctypes.data)
    return bm.reshape(2, 11)


def measure_stack(args):
    lons, lats, ths = args
    out = np.empty((len(lons), 2, 11))
    for i in range(len(lons)):
        out[i] = measure_centre(float(lons[i]), float(lats[i]),
                                float(ths[i]))
    return out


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

with Pool(4) as pool:
    real_bm = pool.map(measure_stack, [(lon, lat, TH)], chunksize=1)[0]
    ctrl_bm = {}
    for cname, tasks in CONTROLS:
        ctrl_bm[cname] = np.array(pool.map(measure_stack, tasks,
                                           chunksize=1))
        print(cname, "measured", ctrl_bm[cname].shape, flush=True)

# ---- self contribution (radial Legendre, lmax1535, as v155) ----
_SIGMA = np.deg2rad(0.5) / np.sqrt(8.0 * np.log(2.0))
_EDGES11_ARR = np.array(EDGES11)
VEC256_ARR = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T


def radial_F(k, r_deg, lmax_=1535):
    ell = np.arange(lmax_ + 1)
    beam = np.exp(-ell * (ell + 1) * _SIGMA ** 2 / 2.0)
    th = np.deg2rad(TH[k])
    x = np.linspace(0.0, 2.0, 1001)
    rp = x * th
    f = pref[k] * los_int_fast(x)
    tw = np.full_like(rp, rp[1] - rp[0]); tw[0] /= 2; tw[-1] /= 2
    iw = f * np.sin(rp) * tw
    cosrp = np.cos(rp); cosr = np.cos(np.deg2rad(r_deg))
    F = (1.0 / (4 * np.pi)) * beam[0] * (2 * np.pi * np.sum(iw)) \
        * np.ones_like(r_deg)
    P_prev = np.ones_like(rp); Q_prev = np.ones_like(r_deg)
    P_cur = cosrp.copy(); Q_cur = cosr.copy()
    F = F + (3.0 / (4 * np.pi)) * beam[1] * (2 * np.pi * np.sum(iw * P_cur)) * Q_cur
    for l in range(2, lmax_ + 1):
        P_new = ((2 * l - 1) * cosrp * P_cur - (l - 1) * P_prev) / l
        Q_new = ((2 * l - 1) * cosr * Q_cur - (l - 1) * Q_prev) / l
        F = F + ((2 * l + 1) / (4 * np.pi)) * beam[l] * \
            (2 * np.pi * np.sum(iw * P_new)) * Q_new
        P_prev, P_cur = P_cur, P_new
        Q_prev, Q_cur = Q_cur, Q_new
    return F


def self_radial(k):
    c = hp.ang2vec(np.deg2rad(90.0 - lat[k]), np.deg2rad(lon[k]))
    pix7 = hp.query_disc(256, c, np.deg2rad(7.0 * TH[k]), inclusive=True)
    d7 = np.degrees(np.arccos(np.clip(VEC256_ARR[pix7] @ c, -1.0, 1.0)))
    band = np.searchsorted(_EDGES11_ARR, d7 / TH[k], side="right") - 1
    denom = np.bincount(band[(band >= 0) & (band < 11)],
                        minlength=11).astype(float)
    rcut = min(7.0 * TH[k], 2.0 * TH[k] + 1.5)
    pix = hp.query_disc(256, c, np.deg2rad(rcut), inclusive=True)
    d = np.degrees(np.arccos(np.clip(VEC256_ARR[pix] @ c, -1.0, 1.0)))
    b = np.searchsorted(_EDGES11_ARR, d / TH[k], side="right") - 1
    ok = (b >= 0) & (b < 11)
    pix, b = pix[ok], b[ok]
    nest = hp.ring2nest(256, pix)
    sub = hp.nest2ring(512, (nest[:, None] * 4 + np.arange(4)[None, :]).ravel())
    dsub = np.degrees(np.arccos(np.clip(VEC512[sub] @ c, -1.0, 1.0)))
    rgrid = np.linspace(0.0, rcut, 2001)
    vals = np.interp(dsub, rgrid,
                     radial_F(k, rgrid)).reshape(-1, 4).mean(axis=1)
    numer = np.bincount(b, weights=vals, minlength=11)
    return numer / np.maximum(denom, 1.0)


self_bm = np.array([self_radial(k) for k in range(N)])
S_mean = self_bm.mean(axis=0)
T_mean = real_bm[:, 1, :].mean(axis=0)
O_bm = real_bm[:, 1, :] - self_bm          # per-void other leakage
O_mean = O_bm.mean(axis=0)
print("S x1e4", np.round(S_mean * 1e4, 3), flush=True)
print("O x1e4", np.round(O_mean * 1e4, 3), flush=True)

# ---- geometry covariates: r_env, E(x) ----
void_vec = np.array([hp.ang2vec(np.deg2rad(90.0 - lat[k]),
                                np.deg2rad(lon[k])) for k in range(N)])
sep_r = np.degrees(np.arccos(np.clip(void_vec @ void_vec.T, -1, 1)))
np.fill_diagonal(sep_r, np.inf)
ratio_r = sep_r / TH[None, :]
r_env_real = ratio_r.min(axis=1)


def E_of_ratio(r):
    return {"E_gauss_exp_mr2_2": np.exp(-0.5 * r ** 2).sum(axis=1),
            "E_tophat_r_lt_1": (r < 1.0).sum(axis=1).astype(float),
            "E_inv_1pr2_r_lt_5": np.where(r < 5.0,
                                          1.0 / (1.0 + r ** 2), 0.0).sum(axis=1)}


E_real = E_of_ratio(ratio_r)


def control_geometry(tasks):
    pos_lon = np.concatenate([t[0] for t in tasks])
    pos_lat = np.concatenate([t[1] for t in tasks])
    pos_vec = np.array([hp.ang2vec(np.deg2rad(90.0 - pos_lat[i]),
                                   np.deg2rad(pos_lon[i]))
                        for i in range(len(pos_lon))])
    r_env = np.empty(len(pos_lon))
    E = {k: np.empty(len(pos_lon)) for k in E_real}
    for s0 in range(0, len(pos_lon), 5000):
        sep = np.degrees(np.arccos(np.clip(
            pos_vec[s0:s0 + 5000] @ void_vec.T, -1, 1)))
        r = sep / TH[None, :]
        r_env[s0:s0 + 5000] = r.min(axis=1)
        for k, v in E_of_ratio(r).items():
            E[k][s0:s0 + 5000] = v
    return (r_env.reshape(150, N),
            {k: v.reshape(150, N) for k, v in E.items()})


geom = {cname: control_geometry(tasks) for cname, tasks in CONTROLS}

# ---- weighting helpers ----
def decile_weights(cov_ctrl, cov_real, target_mode="real_frac"):
    uniq = np.unique(cov_real)
    if len(uniq) <= 20:  # discrete covariate (E_tophat): match by value
        idx = np.searchsorted(uniq, cov_ctrl)
        idx = np.clip(idx, 0, len(uniq) - 1)
        # positions between/above values go to nearest lower value bin;
        # control values are from same discrete set in practice
        target = np.array([np.mean(cov_real == u) for u in uniq])
        ctrl_frac = np.bincount(idx.ravel(), minlength=len(uniq)) / idx.size
        w_bin = np.where(ctrl_frac > 0,
                         target / np.maximum(ctrl_frac, 1e-12), 0.0)
        w = w_bin[idx]
        info = {"discrete_value_bins": uniq.tolist(),
                "target_frac": target.tolist(),
                "control_frac_per_bin": ctrl_frac.tolist(),
                "weight_per_bin": w_bin.tolist(),
                "frac_control_outside_real_range": float(np.mean(
                    (cov_ctrl < cov_real.min())
                    | (cov_ctrl > cov_real.max()))),
                "kish_ess_weight_concentration_only":
                    float(w.sum() ** 2 / np.sum(w ** 2)),
                "n_pooled": int(idx.size)}
        return w, info
    edges = np.quantile(cov_real, np.linspace(0.1, 0.9, 9))
    idx = np.digitize(cov_ctrl, edges, right=False)
    ridx = np.digitize(cov_real, edges, right=False)
    real_frac = np.bincount(ridx, minlength=10) / len(cov_real)
    target = real_frac if target_mode == "real_frac" else np.full(10, 0.1)
    ctrl_frac = np.bincount(idx.ravel(), minlength=10) / idx.size
    w_bin = np.where(ctrl_frac > 0,
                     target / np.maximum(ctrl_frac, 1e-12), 0.0)
    w = w_bin[idx]
    info = {"decile_edges_real": edges.tolist(),
            "target_mode": target_mode,
            "real_frac_per_bin": real_frac.tolist(),
            "target_frac_per_bin": target.tolist(),
            "control_frac_per_bin": ctrl_frac.tolist(),
            "weight_per_bin": w_bin.tolist(),
            "frac_control_outside_real_range": float(np.mean(
                (cov_ctrl < cov_real.min()) | (cov_ctrl > cov_real.max()))),
            "kish_ess_weight_concentration_only":
                float(w.sum() ** 2 / np.sum(w ** 2)),
            "n_pooled": int(idx.size)}
    return w, info


def fixed_bin_weights(cov_ctrl, cov_real, edges):
    idx = np.digitize(cov_ctrl, edges[1:-1], right=False)
    tidx = np.digitize(cov_real, edges[1:-1], right=False)
    nb = len(edges) - 1
    target = np.bincount(tidx, minlength=nb) / len(cov_real)
    ctrl_frac = np.bincount(idx.ravel(), minlength=nb) / idx.size
    w_bin = np.where(ctrl_frac > 0, target / np.maximum(ctrl_frac, 1e-12), 0.0)
    w = w_bin[idx]
    info = {"bin_edges": [None if np.isinf(e) else float(e) for e in edges],
            "target_frac": target.tolist(),
            "control_frac": ctrl_frac.tolist(),
            "weight_per_bin": w_bin.tolist(),
            "kish_ess_weight_concentration_only":
                float(w.sum() ** 2 / np.sum(w ** 2)),
            "n_pooled": int(idx.size)}
    return w, info


def joint_weights(r_env_c, E_c, r_env_r, E_r):
    e_edges = np.quantile(E_r, [0.25, 0.5, 0.75])
    def cell(r, e):
        return (np.digitize(r, [0.5, 1.0], right=False) * 4
                + np.digitize(e, e_edges, right=False))
    idx = cell(r_env_c, E_c)
    tidx = cell(r_env_r, E_r)
    target = np.bincount(tidx, minlength=12) / len(tidx)
    ctrl_frac = np.bincount(idx.ravel(), minlength=12) / idx.size
    w_bin = np.where(ctrl_frac > 0, target / np.maximum(ctrl_frac, 1e-12), 0.0)
    w = w_bin[idx]
    info = {"r_env_edges": [0.5, 1.0], "E_quartile_edges_real":
            e_edges.tolist(), "target_frac_12cells": target.tolist(),
            "control_frac_12cells": ctrl_frac.tolist(),
            "weight_per_cell": w_bin.tolist(),
            "kish_ess_weight_concentration_only":
                float(w.sum() ** 2 / np.sum(w ** 2)),
            "n_pooled": int(idx.size)}
    return w, info


def dist_summary(x, w=None):
    if w is None:
        q = np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9])
        return {"mean": float(x.mean()), "sd": float(x.std()),
                "q10_q25_median_q75_q90": q.tolist(),
                "min": float(x.min()), "max": float(x.max())}
    xf, wf = x.ravel(), w.ravel()
    order = np.argsort(xf)
    cw = np.cumsum(wf[order]); cw /= cw[-1]
    q = np.interp([0.1, 0.25, 0.5, 0.75, 0.9], cw, xf[order])
    mu = np.sum(wf * xf) / np.sum(wf)
    return {"mean": float(mu),
            "sd": float(np.sqrt(np.sum(wf * (xf - mu) ** 2) / np.sum(wf))),
            "q10_q25_median_q75_q90": q.tolist()}


def weighted_stacks(bm_ctrl_map, w):
    wn = w / w.sum(axis=1, keepdims=True)
    return np.einsum("si,sib->sb", wn, bm_ctrl_map)


# ---- GLS amplitude (reference only) ----
COLLAPSE = np.zeros((8, 11))
COLLAPSE[0, 0:4] = CENTRE_AREA_W
for i in range(7):
    COLLAPSE[i + 1, i + 4] = 1.0


def gls_A(diff, shape, cov, subset):
    d = diff[subset]; s = shape[subset]
    C = cov[np.ix_(subset, subset)] * (1.0 + 1.0 / 150.0)
    Ci = np.linalg.pinv(C)
    res = {}
    for model, X in [("A_only", s[:, None]),
                     ("A_plus_const", np.stack([s, np.ones(len(s))], axis=1))]:
        XtCi = X.T @ Ci
        beta = np.linalg.solve(XtCi @ X, XtCi @ d)
        bcov = np.linalg.inv(XtCi @ X)
        resid = d - X @ beta
        res[model] = {"A": float(beta[0]),
                      "A_formal_se_reference": float(np.sqrt(bcov[0, 0])),
                      "background_const_x1e4":
                          float(beta[1] * 1e4) if len(beta) > 1 else None,
                      "chi2_descriptive": float(resid @ Ci @ resid),
                      "dof": int(len(s) - len(beta))}
    return res


def amplitude_block(diff, expected_shape, stack_centres_kappa):
    cov = np.cov(stack_centres_kappa.T)
    subsets = {"all11": list(range(11)),
               "excl_innermost_0_0p125": list(range(1, 11)),
               "excl_centre_0_0p5_bands_ge_0p5": list(range(4, 11))}
    blk = {"shape_expected_diff": {}, "shape_isolated_template": {}}
    for sname, sub in subsets.items():
        blk["shape_expected_diff"][sname] = gls_A(
            diff, expected_shape, cov, sub)
        blk["shape_isolated_template"][sname] = gls_A(
            diff, template, cov, sub)
    d8 = COLLAPSE @ diff
    cov8 = COLLAPSE @ cov @ COLLAPSE.T
    blk["collapsed8"] = {
        "all8": gls_A(d8, COLLAPSE @ expected_shape, cov8, list(range(8))),
        "excl_centre_band": gls_A(d8, COLLAPSE @ expected_shape, cov8,
                                  list(range(1, 8)))}
    blk["stack_covariance_11x11"] = cov.tolist()
    blk["stack_correlation_11x11"] = np.corrcoef(
        stack_centres_kappa.T).tolist()
    return blk




# ---- v158: discrete covariate common-support fix ----
def discrete_weights_fixed(cov_ctrl, cov_real):
    """ChatGPT v157-A fix: values not in real set -> weight 0."""
    uniq = np.unique(cov_real)
    idx = np.searchsorted(uniq, cov_ctrl)
    idx_clip = np.clip(idx, 0, len(uniq) - 1)
    valid = np.isin(cov_ctrl, uniq)
    target = np.array([np.mean(cov_real == u) for u in uniq])
    n_valid = int(np.count_nonzero(valid))
    ctrl_frac_valid = (np.bincount(idx_clip[valid].ravel(),
                                   minlength=len(uniq)) / n_valid)
    ctrl_frac_all = (np.bincount(idx_clip.ravel(),
                                 minlength=len(uniq)) / idx_clip.size)
    w_bin = np.divide(target, ctrl_frac_valid,
                      out=np.zeros_like(target),
                      where=ctrl_frac_valid > 0)
    w = np.zeros_like(cov_ctrl, dtype=float)
    w[valid] = w_bin[idx_clip[valid]]
    # per-stack excluded counts (150 stacks x N)
    excl_per_stack = (~valid).sum(axis=1)
    vals, counts = np.unique(cov_ctrl[~valid], return_counts=True)
    info = {"discrete_value_bins_real": uniq.tolist(),
            "real_range": [float(cov_real.min()), float(cov_real.max())],
            "control_range": [float(cov_ctrl.min()),
                              float(cov_ctrl.max())],
            "target_frac": target.tolist(),
            "control_frac_per_bin_among_valid": ctrl_frac_valid.tolist(),
            "control_frac_per_bin_clipped_all": ctrl_frac_all.tolist(),
            "weight_per_bin": w_bin.tolist(),
            "weighted_frac_per_bin": (
                np.bincount(idx_clip[valid].ravel(),
                            weights=w[valid].ravel(),
                            minlength=len(uniq)) / w.sum()).tolist(),
            "n_pooled": int(cov_ctrl.size),
            "n_common_support": n_valid,
            "n_excluded": int(cov_ctrl.size - n_valid),
            "frac_excluded": float(1.0 - n_valid / cov_ctrl.size),
            "excluded_value_counts": {str(float(v)): int(c)
                                      for v, c in zip(vals, counts)},
            "excluded_per_stack_min_median_max": [
                int(excl_per_stack.min()),
                float(np.median(excl_per_stack)),
                int(excl_per_stack.max())],
            "kish_ess_weight_concentration_only":
                float(w.sum() ** 2 / np.sum(w ** 2)),
            "weight_sum": float(w.sum()),
            "weighted_covariate_mean": float(
                np.sum(w * cov_ctrl) / np.sum(w)),
            "weighted_covariate_median": float(dist_summary(
                cov_ctrl, w)["q10_q25_median_q75_q90"][2])}
    return w, info


# ---- assemble (unweighted + E_tophat old/fixed only) ----
v152 = json.loads((BH / "v152_checks.json").read_text())
v154 = json.loads((BH / "v154_checks.json").read_text())
v157 = json.loads((BH / "v157_checks.json").read_text())

out = {"date": "2026-12-15", "n_voids": N, "version": "v158",
       "note": "no significance evaluation; A reference only",
       "band_edges_r_over_theta": EDGES11,
       "theory_band_template_x1e4": (template * 1e4).tolist(),
       "self_mean_x1e4": (S_mean * 1e4).tolist(),
       "other_mean_x1e4": (O_mean * 1e4).tolist(),
       "discrete_branch_enumeration": {
           "E_tophat_r_lt_1": "discrete (<=20 unique real values); "
                              "only covariate using discrete branch",
           "leakage_centre_collapsed/innermost": "continuous",
           "E_gauss_exp_mr2_2": "continuous",
           "E_inv_1pr2_r_lt_5": "continuous",
           "r_env": "fixed bins (v155), not decile_weights"},
       "controls": {}}
real_kappa_mean = real_bm[:, 0, :].mean(axis=0)

for cname, _ in CONTROLS:
    r_env_c, E_c = geom[cname]
    cov_ctrl = E_c["E_tophat_r_lt_1"]
    cov_real = E_real["E_tophat_r_lt_1"]
    w_old, info_old = decile_weights(cov_ctrl, cov_real)
    w_fix, info_fix = discrete_weights_fixed(cov_ctrl, cov_real)
    schemes = {"unweighted": (np.ones_like(r_env_c), None),
               "E_tophat_r_lt_1_matched_old_clip": (w_old, info_old),
               "E_tophat_r_lt_1_matched_fixed_common_support":
                   (w_fix, info_fix)}
    entry = {"E_tophat_real_distribution": dist_summary(cov_real),
             "E_tophat_control_unweighted_distribution":
                 dist_summary(cov_ctrl.ravel()),
             "schemes": {}}
    for sname, (w, info) in schemes.items():
        stacks_k = weighted_stacks(ctrl_bm[cname][:, :, 0, :], w)
        stacks_i = weighted_stacks(ctrl_bm[cname][:, :, 1, :], w)
        centre_k = stacks_k.mean(axis=0)
        leakage = stacks_i.mean(axis=0)
        diff = real_kappa_mean - centre_k
        expected = T_mean - leakage
        sentry = {"weight_info": info,
                  "observed_diff_x1e4": (diff * 1e4).tolist(),
                  "control_centre_kappa_x1e4": (centre_k * 1e4).tolist(),
                  "control_stack_sd_kappa_x1e4":
                      (stacks_k.std(axis=0) * 1e4).tolist(),
                  "leakage_x1e4": (leakage * 1e4).tolist(),
                  "expected_diff_x1e4": (expected * 1e4).tolist(),
                  "residual_overlap_O_minus_L_x1e4":
                      ((O_mean - leakage) * 1e4).tolist(),
                  "amplitude": amplitude_block(diff, expected, stacks_k)}
        entry["schemes"][sname] = sentry
        a = sentry["amplitude"]["shape_expected_diff"]
        print(cname, sname, "diff", np.round(diff * 1e4, 2),
              "O-L", np.round((O_mean - leakage) * 1e4, 3),
              "A+const all", round(a["all11"]["A_plus_const"]["A"], 3),
              flush=True)
    out["controls"][cname] = entry

# common covariance (unweighted 2D) A for every scheme
common_cov = np.array(out["controls"]["abs_b_x_abs_beta_2d_stratified"]
                      ["schemes"]["unweighted"]["amplitude"]
                      ["stack_covariance_11x11"])
for cname, _ in CONTROLS:
    for sname, s in out["controls"][cname]["schemes"].items():
        diff = np.array(s["observed_diff_x1e4"]) * 1e-4
        expd = np.array(s["expected_diff_x1e4"]) * 1e-4
        s["amplitude_common_cov_unweighted_2d"] = {
            "all11": gls_A(diff, expd, common_cov, list(range(11))),
            "excl_innermost_0_0p125": gls_A(diff, expd, common_cov,
                                            list(range(1, 11))),
            "excl_centre_0_0p5_bands_ge_0p5": gls_A(
                diff, expd, common_cov, list(range(4, 11)))}

# old-vs-fixed comparison + gates
cmp_fix = {}
gates = {}
for cname, _ in CONTROLS:
    old = out["controls"][cname]["schemes"][
        "E_tophat_r_lt_1_matched_old_clip"]
    fix = out["controls"][cname]["schemes"][
        "E_tophat_r_lt_1_matched_fixed_common_support"]
    v157_top = v157["controls"][cname]["schemes"]["E_tophat_r_lt_1_matched"]
    cmp_fix[cname] = {
        "diff_change_fixed_minus_old_x1e4": (
            np.array(fix["observed_diff_x1e4"])
            - np.array(old["observed_diff_x1e4"])).tolist(),
        "max_abs_diff_change_x1e4": float(np.max(np.abs(
            np.array(fix["observed_diff_x1e4"])
            - np.array(old["observed_diff_x1e4"])))),
        "expected_change_fixed_minus_old_x1e4": (
            np.array(fix["expected_diff_x1e4"])
            - np.array(old["expected_diff_x1e4"])).tolist(),
        "O_minus_L_old_x1e4": old["residual_overlap_O_minus_L_x1e4"],
        "O_minus_L_fixed_x1e4": fix["residual_overlap_O_minus_L_x1e4"],
        "A_common_cov_all11_plus_const_old":
            old["amplitude_common_cov_unweighted_2d"]["all11"]
            ["A_plus_const"]["A"],
        "A_common_cov_all11_plus_const_fixed":
            fix["amplitude_common_cov_unweighted_2d"]["all11"]
            ["A_plus_const"]["A"],
        "A_scheme_cov_all11_plus_const_old":
            old["amplitude"]["shape_expected_diff"]["all11"]
            ["A_plus_const"]["A"],
        "A_scheme_cov_all11_plus_const_fixed":
            fix["amplitude"]["shape_expected_diff"]["all11"]
            ["A_plus_const"]["A"],
        "kish_ess_old": old["weight_info"]
        ["kish_ess_weight_concentration_only"],
        "kish_ess_fixed": fix["weight_info"]
        ["kish_ess_weight_concentration_only"]}
    u = out["controls"][cname]["schemes"]["unweighted"]
    gates[cname] = {
        "max_abs_old_tophat_diff_vs_v157_x1e4": float(np.max(np.abs(
            np.array(old["observed_diff_x1e4"])
            - np.array(v157_top["observed_diff_x1e4"])))),
        "max_abs_unweighted_diff_vs_v152_x1e4": float(np.max(np.abs(
            np.array(u["observed_diff_x1e4"]) - np.array(
                v152["controls"][cname]["estimators"]["mean"]
                ["real_minus_centre"]) * 1e4))),
        "max_abs_unweighted_expected_vs_v154_x1e4": float(np.max(np.abs(
            np.array(u["expected_diff_x1e4"]) - np.array(
                v154["overlap_decomposition"]["controls"][cname]
                ["expected_diff_mean_x1e4"]))))}
out["discrete_fix_comparison"] = cmp_fix
out["gates"] = gates
print("gates", gates, flush=True)
for cname in cmp_fix:
    r = cmp_fix[cname]
    print("fix-cmp", cname, "max|ddiff|",
          round(r["max_abs_diff_change_x1e4"], 4),
          "A common old/fixed",
          round(r["A_common_cov_all11_plus_const_old"], 4),
          round(r["A_common_cov_all11_plus_const_fixed"], 4),
          flush=True)


# ---- (2) centre vs outer A separation ----
SUBSETS = {"centre_0_0p5_bands0_3": list(range(0, 4)),
           "outer_ge_0p5_bands4_10": list(range(4, 11)),
           "all11": list(range(11)),
           "excl_innermost_0_0p125": list(range(1, 11)),
           "centre_excl_innermost_bands1_3": list(range(1, 4))}


def estimator_vector(shape, cov, subset, model):
    """a (11,) with A = a.d ; Var(A) = a^T C a, C=cov*(1+1/150)."""
    s = shape[subset]
    C = cov[np.ix_(subset, subset)] * (1.0 + 1.0 / 150.0)
    Ci = np.linalg.pinv(C)
    if model == "A_only":
        X = s[:, None]
    else:
        X = np.stack([s, np.ones(len(s))], axis=1)
    XtCi = X.T @ Ci
    coef = np.linalg.solve(XtCi @ X, XtCi)  # (npar, nsub)
    a = np.zeros(11)
    a[subset] = coef[0]
    return a


def null_summary(vals):
    v = np.array(vals, dtype=float)
    return {"n": int(len(v)), "mean": float(v.mean()),
            "sd_ddof1": float(v.std(ddof=1)),
            "median": float(np.median(v)),
            "q05_q16_q84_q95": np.quantile(
                v, [0.05, 0.16, 0.84, 0.95]).tolist(),
            "min": float(v.min()), "max": float(v.max())}


C_common = common_cov * (1.0 + 1.0 / 150.0)
sep = {"note": "expected-diff shape; common covariance primary; "
               "formal SE reference only, no significance",
       "controls": {}}
for cname, _ in CONTROLS:
    centry = {}
    for sname in ("unweighted",
                  "E_tophat_r_lt_1_matched_fixed_common_support"):
        s = out["controls"][cname]["schemes"][sname]
        diff = np.array(s["observed_diff_x1e4"]) * 1e-4
        shape = np.array(s["expected_diff_x1e4"]) * 1e-4
        scheme_cov = np.array(s["amplitude"]["stack_covariance_11x11"])
        blk = {"diff_x1e4": s["observed_diff_x1e4"],
               "shape_expected_diff_x1e4": s["expected_diff_x1e4"],
               "models": {}}
        for model in ("A_plus_const", "A_only"):
            mblk = {"subsets": {}}
            avec = {}
            for sub_name, sub in SUBSETS.items():
                a = estimator_vector(shape, common_cov, sub, model)
                avec[sub_name] = a
                var = float(a @ C_common @ a)
                g = gls_A(diff, shape, common_cov, sub)[model]
                gs = gls_A(diff, shape, scheme_cov, sub)[model]
                mblk["subsets"][sub_name] = {
                    "A_common_cov": float(a @ diff),
                    "A_formal_se_common_cov": float(np.sqrt(var)),
                    "A_gls_check": g["A"],
                    "A_scheme_cov": gs["A"],
                    "A_formal_se_scheme_cov":
                        gs["A_formal_se_reference"],
                    "background_const_x1e4": g["background_const_x1e4"],
                    "chi2_descriptive": g["chi2_descriptive"],
                    "dof": g["dof"],
                    "fisher_info_effective_1_over_var": float(1.0 / var),
                    "estimator_vector_a": a.tolist()}
            # decomposition of all11 A into centre / outer contributions
            a_all = avec["all11"]
            contrib = a_all * diff
            contrib_shape = a_all * shape
            mblk["all11_contribution_decomposition"] = {
                "per_band_contribution_to_A": contrib.tolist(),
                "centre_bands0_3_contribution": float(contrib[:4].sum()),
                "outer_bands4_10_contribution": float(contrib[4:].sum()),
                "A_all11": float(contrib.sum()),
                "per_band_contribution_if_diff_equals_shape_A1":
                    contrib_shape.tolist(),
                "centre_fraction_if_diff_equals_shape_A1":
                    float(contrib_shape[:4].sum()),
                "outer_fraction_if_diff_equals_shape_A1":
                    float(contrib_shape[4:].sum())}
            # information increments
            info = {k: mblk["subsets"][k]["fisher_info_effective_1_over_var"]
                    for k in SUBSETS}
            mblk["information"] = {
                "I_centre_only": info["centre_0_0p5_bands0_3"],
                "I_outer_only": info["outer_ge_0p5_bands4_10"],
                "I_all11": info["all11"],
                "I_centre_given_outer_increment":
                    info["all11"] - info["outer_ge_0p5_bands4_10"],
                "I_outer_given_centre_increment":
                    info["all11"] - info["centre_0_0p5_bands0_3"],
                "centre_increment_fraction_of_I_all":
                    (info["all11"] - info["outer_ge_0p5_bands4_10"])
                    / info["all11"],
                "outer_increment_fraction_of_I_all":
                    (info["all11"] - info["centre_0_0p5_bands0_3"])
                    / info["all11"],
                "note": "subset infos refit background (A+const) "
                        "within subset; increments need not sum to I_all"}
            # centre - outer difference with estimator covariance
            a_c = avec["centre_0_0p5_bands0_3"]
            a_o = avec["outer_ge_0p5_bands4_10"]
            var_c = float(a_c @ C_common @ a_c)
            var_o = float(a_o @ C_common @ a_o)
            cov_co = float(a_c @ C_common @ a_o)
            mblk["centre_minus_outer"] = {
                "A_centre": float(a_c @ diff),
                "A_outer": float(a_o @ diff),
                "difference": float((a_c - a_o) @ diff),
                "formal_se_of_difference_reference": float(np.sqrt(
                    var_c + var_o - 2.0 * cov_co)),
                "cov_A_centre_A_outer": cov_co,
                "corr_A_centre_A_outer": float(
                    cov_co / np.sqrt(var_c * var_o))}
            # leave-block-out shifts
            mblk["leave_block_out"] = {
                "A_all11": mblk["subsets"]["all11"]["A_common_cov"],
                "A_without_centre_outer_only":
                    mblk["subsets"]["outer_ge_0p5_bands4_10"]
                    ["A_common_cov"],
                "A_without_outer_centre_only":
                    mblk["subsets"]["centre_0_0p5_bands0_3"]
                    ["A_common_cov"],
                "shift_removing_centre": float(
                    mblk["subsets"]["outer_ge_0p5_bands4_10"]
                    ["A_common_cov"]
                    - mblk["subsets"]["all11"]["A_common_cov"]),
                "shift_removing_outer": float(
                    mblk["subsets"]["centre_0_0p5_bands0_3"]
                    ["A_common_cov"]
                    - mblk["subsets"]["all11"]["A_common_cov"])}
            blk["models"][model] = mblk
        centry[sname] = blk
    # rotation null centre/outer from v157 saved diffs (unweighted)
    rot = v157["rotation_null"]["controls"][cname]
    deltas = v157["rotation_null"]["deltas_deg"]
    diffs = np.array(rot["diff_x1e4_per_delta"]) * 1e-4
    s_un = out["controls"][cname]["schemes"]["unweighted"]
    shape_un = np.array(s_un["expected_diff_x1e4"]) * 1e-4
    diff_un = np.array(s_un["observed_diff_x1e4"]) * 1e-4
    rblk = {"source": "v157 rotation_null diff_x1e4_per_delta "
                      "(Galactic longitude shifts, descriptive only)",
            "deltas_deg": deltas, "models": {}}
    for model in ("A_plus_const", "A_only"):
        rblk["models"][model] = {}
        for sub_name in ("centre_0_0p5_bands0_3",
                         "outer_ge_0p5_bands4_10", "all11"):
            a = estimator_vector(shape_un, common_cov,
                                 SUBSETS[sub_name], model)
            vals = diffs @ a
            rblk["models"][model][sub_name] = {
                **null_summary(vals),
                "subset_step15deg": null_summary(
                    [v for dlt, v in zip(deltas, vals) if dlt % 15 == 0]),
                "values_per_delta": vals.tolist(),
                "A_observed": float(a @ diff_un)}
    centry["rotation_null_centre_outer"] = rblk
    sep["controls"][cname] = centry
    for model in ("A_plus_const", "A_only"):
        m = centry["unweighted"]["models"][model]
        print(cname, model,
              "A centre/outer/all",
              [round(m["subsets"][k]["A_common_cov"], 3) for k in
               ("centre_0_0p5_bands0_3", "outer_ge_0p5_bands4_10",
                "all11")],
              "SE", [round(m["subsets"][k]["A_formal_se_common_cov"], 3)
                     for k in ("centre_0_0p5_bands0_3",
                               "outer_ge_0p5_bands4_10", "all11")],
              "contrib centre/outer",
              round(m["all11_contribution_decomposition"]
                    ["centre_bands0_3_contribution"], 3),
              round(m["all11_contribution_decomposition"]
                    ["outer_bands4_10_contribution"], 3),
              "info incr frac centre",
              round(m["information"]
                    ["centre_increment_fraction_of_I_all"], 3),
              flush=True)
out["centre_outer_separation"] = sep

(BH / "v158_checks.json").write_text(json.dumps(out, indent=2))
print("json saved")


def fmt(v, nd=2):
    return " / ".join(f"{x:+.{nd}f}" for x in v)


lines = ["# v158 離散共変量の範囲外処理修正・中心/外側A分離", "",
         "共有なし。κ有意度は出さない。凍結規則v4・13件ラベル不変。",
         "ChatGPT v157-A への対応。定義はスクリプト冒頭に事前固定。"
         "Aは参考値（形式誤差）。", "",
         "## (1) E_tophat_r_lt_1 範囲外処理の修正", "",
         "離散分岐を使う共変量は E_tophat_r_lt_1 のみ"
         "（漏れ・E_gauss・E_inv は連続、r_env は固定ビン）。"
         "旧: 実範囲外の対照値を端ビンへ clip。"
         "修正: 実値集合にない対照値は重み0（共通サポート除外）、"
         "対照ビン割合は有効位置内で再計算。", ""]
for cname, label in [("abs_b_x_abs_beta_2d_stratified", "2次元層別"),
                     ("position_theta_pair_preserving", "ペア保持")]:
    fix = out["controls"][cname]["schemes"][
        "E_tophat_r_lt_1_matched_fixed_common_support"]
    old = out["controls"][cname]["schemes"][
        "E_tophat_r_lt_1_matched_old_clip"]
    wi = fix["weight_info"]
    r = cmp_fix[cname]
    lines.append(f"### {label}")
    lines.append(
        f"- 実範囲 {wi['real_range']}、対照範囲 {wi['control_range']}；"
        f"除外 {wi['n_excluded']}/{wi['n_pooled']}"
        f"（{100 * wi['frac_excluded']:.2f}%）、"
        f"共通サポート内 {wi['n_common_support']}；"
        f"除外値内訳 {wi['excluded_value_counts']}；"
        f"スタック当たり除外 min/median/max "
        f"{wi['excluded_per_stack_min_median_max']}")
    lines.append(
        f"- Kish ESS（重み集中度のみ）旧 {r['kish_ess_old']:.0f} → "
        f"修正 {r['kish_ess_fixed']:.0f}；重み付き共変量 mean "
        f"{wi['weighted_covariate_mean']:.3f} median "
        f"{wi['weighted_covariate_median']:.3f}"
        f"（実 mean {out['controls'][cname]['E_tophat_real_distribution']['mean']:.3f}）")
    lines.append(f"- 実測−対照 旧: {fmt(old['observed_diff_x1e4'])}")
    lines.append(f"- 実測−対照 修正: {fmt(fix['observed_diff_x1e4'])}")
    lines.append(f"- 変化（修正−旧）: "
                 f"{fmt(r['diff_change_fixed_minus_old_x1e4'], 3)}"
                 f"（max {r['max_abs_diff_change_x1e4']:.3f}）")
    lines.append(f"- 期待差 旧: {fmt(old['expected_diff_x1e4'], 3)}")
    lines.append(f"- 期待差 修正: {fmt(fix['expected_diff_x1e4'], 3)}")
    lines.append(f"- 残留 O−L 旧: {fmt(r['O_minus_L_old_x1e4'], 3)}")
    lines.append(f"- 残留 O−L 修正: {fmt(r['O_minus_L_fixed_x1e4'], 3)}")
    lines.append(
        f"- A 全11帯＋定数（共通共分散）旧 "
        f"{r['A_common_cov_all11_plus_const_old']:.3f} → 修正 "
        f"{r['A_common_cov_all11_plus_const_fixed']:.3f}；"
        f"スキーム共分散 旧 {r['A_scheme_cov_all11_plus_const_old']:.3f}"
        f" → 修正 {r['A_scheme_cov_all11_plus_const_fixed']:.3f}")
    lines.append("")

lines += ["## (2) 中心0–0.5θ（帯0–3）と外側（帯4–10）のA分離", "",
          "重みなし・期待形状・共通共分散。形式SEは参考値。", ""]
for cname, label in [("abs_b_x_abs_beta_2d_stratified", "2次元層別"),
                     ("position_theta_pair_preserving", "ペア保持")]:
    for model in ("A_plus_const", "A_only"):
        m = sep["controls"][cname]["unweighted"]["models"][model]
        lines.append(f"### {label}・{model}")
        for sub_name in SUBSETS:
            s = m["subsets"][sub_name]
            lines.append(
                f"- {sub_name}: A {s['A_common_cov']:.2f}"
                f"±{s['A_formal_se_common_cov']:.2f}"
                f"（スキーム共分散 {s['A_scheme_cov']:.2f}"
                f"±{s['A_formal_se_scheme_cov']:.2f}）")
        d = m["all11_contribution_decomposition"]
        lines.append(
            f"- 全11帯Aの寄与分解: 中心帯 {d['centre_bands0_3_contribution']:+.2f}"
            f" + 外側帯 {d['outer_bands4_10_contribution']:+.2f}"
            f" = {d['A_all11']:.2f}；diff=形状(A=1)なら中心割合 "
            f"{d['centre_fraction_if_diff_equals_shape_A1']:.2f} / "
            f"外側 {d['outer_fraction_if_diff_equals_shape_A1']:.2f}")
        inf = m["information"]
        lines.append(
            f"- Fisher情報（実効）: 中心のみ {inf['I_centre_only']:.3f}、"
            f"外側のみ {inf['I_outer_only']:.3f}、全11帯 {inf['I_all11']:.3f}；"
            f"増分割合 中心 {inf['centre_increment_fraction_of_I_all']:.2f} / "
            f"外側 {inf['outer_increment_fraction_of_I_all']:.2f}")
        co = m["centre_minus_outer"]
        lines.append(
            f"- A中心−A外側 {co['difference']:+.2f}"
            f"（形式SE {co['formal_se_of_difference_reference']:.2f}、"
            f"推定量相関 {co['corr_A_centre_A_outer']:+.2f}）")
        lb = m["leave_block_out"]
        lines.append(
            f"- ブロック除外: 中心除去でA {lb['A_all11']:.2f}→"
            f"{lb['A_without_centre_outer_only']:.2f}"
            f"（変化 {lb['shift_removing_centre']:+.2f}）、"
            f"外側除去で→{lb['A_without_outer_centre_only']:.2f}"
            f"（変化 {lb['shift_removing_outer']:+.2f}）")
        lines.append("")
    rblk = sep["controls"][cname]["rotation_null_centre_outer"]
    for model in ("A_plus_const", "A_only"):
        for sub_name in ("centre_0_0p5_bands0_3",
                         "outer_ge_0p5_bands4_10", "all11"):
            ns = rblk["models"][model][sub_name]
            lines.append(
                f"- 回転零分布 {label} {model} {sub_name}: n={ns['n']} "
                f"mean {ns['mean']:+.2f} sd {ns['sd_ddof1']:.2f} "
                f"median {ns['median']:+.2f} "
                f"q05/q95 {ns['q05_q16_q84_q95'][0]:+.2f}/"
                f"{ns['q05_q16_q84_q95'][3]:+.2f} "
                f"min/max {ns['min']:+.2f}/{ns['max']:+.2f}；"
                f"15°刻み sd {ns['subset_step15deg']['sd_ddof1']:.2f}；"
                f"観測 A {ns['A_observed']:.2f}")
    lines.append("")

lines.append(
    "ゲート: 旧E_tophat差 vs v157 最大差 "
    + "/".join(f"{gates[c]['max_abs_old_tophat_diff_vs_v157_x1e4']:.4f}"
               for c, _ in CONTROLS)
    + "、重みなし実測差 vs v152 最大差 "
    + "/".join(f"{gates[c]['max_abs_unweighted_diff_vs_v152_x1e4']:.4f}"
               for c, _ in CONTROLS)
    + "、期待差 vs v154 最大差 "
    + "/".join(f"{gates[c]['max_abs_unweighted_expected_vs_v154_x1e4']:.4f}"
               for c, _ in CONTROLS) + "（×10⁻⁴）。")
lines += ["", "## 判定（数値は上表、解釈は最小限）", "",
          "- κ有意度・共通振幅Aの確定は引き続き出さない。"]
(BH / "v158_checks.md").write_text("\n".join(lines) + "\n")
print("saved")
