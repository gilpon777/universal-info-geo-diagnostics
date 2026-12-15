"""v157: Planck simulation availability + map-rotation null
distribution of A; decile_weights target-fraction correction.
No sharing. No kappa significance (null distribution reported
descriptively: mean/sd/quantiles only, no p-value or sigma
conversion). Frozen rules / 13 labels untouched.

Responds to Claude v156 (simulation kappa maps / rotation null)
and ChatGPT v156-A 2.1 (decile target fractions).

Definitions fixed here before computing:

(1) Simulation availability (checked 2026-12-15, recorded in JSON):
    Planck 2018 lensing release includes 300 FFP10 simulation
    reconstructions (MV klm, lmax4096) via Planck Legacy Archive
    product COM_Lensing_4096_R3.00.tgz. Local data hold only
    MV dat_klm/mf_klm/mask (no sims). Streaming check of the PLA
    product and its outcome are recorded in the JSON
    (simulation_availability). If sims are not practically
    obtainable in-session, rotation null below is the substitute,
    per Claude v156 fallback.

(2) Rotation null: Galactic-longitude shifts of the kappa map.
    alm(kappa512, lmax1024) x smoothing beam (0.5deg, as pipeline)
    x exp(i m Delta), alm-space inner product with weight vectors
    (beam at l=1024 ~7e-4; Delta=0 gate validates truncation). Longitude
    shifts preserve latitude-dependent structure/systematics and
    break void alignment. Delta grid: 15..345 deg step 5 (67
    shifts, min circular distance from 0 is 15 deg); sensitivity
    subset step 15 deg (23 shifts). Adjacent shifts are correlated;
    sd is descriptive, not an independent-sample error.
    Diff per rotation via exact linear weight vectors
    w_real - w_control (11 bands, NSIDE256 pixels; band assignment
    and VALID256 identical to v156 measure; gate: Delta=0 diff vs
    v156 unweighted diff, and weight-vector diff on injection map
    vs v156 expected diff). A per rotation: GLS on unweighted-2D
    expected-diff shape + constant background (primary), common
    covariance (unweighted 2D 11x11 stack cov x (1+1/150)), as
    v156 common-covariance A. Also A_only, excl. innermost,
    excl. centre, and pair-preserving control variant.

(3) decile_weights correction (ChatGPT v156-A 2.1): bin target
    fraction = actual real-void fraction in bin (bincount/441),
    replacing uniform 0.1. Discrete-value branch already used
    actual fractions (unchanged). Every decile-matched scheme is
    computed both ways (corrected primary, *_oldtarget_uniform01
    for comparison); report weight/diff/A movement. All other
    v156 definitions unchanged (controls, seeds, maps, GLS).
    Gate: unweighted diff vs v152, expected vs v154 (as v156).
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


# ---- assemble ----
v152 = json.loads((BH / "v152_checks.json").read_text())
v154 = json.loads((BH / "v154_checks.json").read_text())

leak_real = {"centre_collapsed_0_0p5": O_bm[:, 0:4] @ CENTRE_AREA_W,
             "innermost_0_0p125": O_bm[:, 0]}

out = {"date": "2026-12-15", "n_voids": N, "version": "v157",
       "note": "no significance evaluation; A reference only",
       "band_edges_r_over_theta": EDGES11,
       "theory_band_template_x1e4": (template * 1e4).tolist(),
       "self_mean_x1e4": (S_mean * 1e4).tolist(),
       "other_mean_x1e4": (O_mean * 1e4).tolist(),
       "covariate_distributions_real": {},
       "controls": {}}
for name, x in [("leakage_centre_collapsed_x1e4",
                 leak_real["centre_collapsed_0_0p5"] * 1e4),
                ("leakage_innermost_x1e4",
                 leak_real["innermost_0_0p125"] * 1e4),
                ("r_env", r_env_real)] + \
               [(k, v) for k, v in E_real.items()]:
    out["covariate_distributions_real"][name] = dist_summary(x)

real_kappa_mean = real_bm[:, 0, :].mean(axis=0)

for cname, _ in CONTROLS:
    r_env_c, E_c = geom[cname]
    leak_ctrl = {"centre_collapsed_0_0p5":
                 ctrl_bm[cname][:, :, 1, 0:4] @ CENTRE_AREA_W,
                 "innermost_0_0p125": ctrl_bm[cname][:, :, 1, 0]}
    schemes = {}
    schemes["unweighted"] = (np.ones_like(r_env_c), None, None)
    w, info = fixed_bin_weights(
        r_env_c, r_env_real,
        [0.0, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0, np.inf])
    schemes["r_env_matched_v155"] = (w, info, ("r_env", r_env_c, r_env_real))
    for lname in leak_real:
        for mode, suffix in [("real_frac", ""),
                             ("uniform_0p1", "_oldtarget_uniform01")]:
            w, info = decile_weights(leak_ctrl[lname], leak_real[lname],
                                     target_mode=mode)
            schemes[f"leakage_{lname}_matched{suffix}"] = (
                w, info, (f"leakage_{lname}_x1e4",
                          leak_ctrl[lname] * 1e4, leak_real[lname] * 1e4))
    for ename in E_real:
        for mode, suffix in [("real_frac", ""),
                             ("uniform_0p1", "_oldtarget_uniform01")]:
            w, info = decile_weights(E_c[ename], E_real[ename],
                                     target_mode=mode)
            schemes[f"{ename}_matched{suffix}"] = (
                w, info, (ename, E_c[ename], E_real[ename]))
    w, info = joint_weights(r_env_c, E_c["E_gauss_exp_mr2_2"],
                            r_env_real, E_real["E_gauss_exp_mr2_2"])
    schemes["joint_r_env_x_E_gauss_matched"] = (
        w, info, ("E_gauss_exp_mr2_2", E_c["E_gauss_exp_mr2_2"],
                  E_real["E_gauss_exp_mr2_2"]))

    entry = {"covariate_distributions_control_unweighted": {},
             "schemes": {}}
    for name, x in [("leakage_centre_collapsed_x1e4",
                     leak_ctrl["centre_collapsed_0_0p5"] * 1e4),
                    ("leakage_innermost_x1e4",
                     leak_ctrl["innermost_0_0p125"] * 1e4),
                    ("r_env", r_env_c)] + \
                   [(k, v) for k, v in E_c.items()]:
        entry["covariate_distributions_control_unweighted"][name] = \
            dist_summary(x.ravel())

    for sname, (w, info, covar) in schemes.items():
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
        if covar is not None:
            cname_cov, xc, xr = covar
            sentry["covariate_balance"] = {
                "covariate": cname_cov,
                "real": dist_summary(xr),
                "control_unweighted": dist_summary(xc.ravel()),
                "control_weighted": dist_summary(xc, w)}
        entry["schemes"][sname] = sentry
        a = sentry["amplitude"]["shape_expected_diff"]
        print(cname, sname,
              "diff", np.round(diff * 1e4, 2),
              "O-L", np.round((O_mean - leakage) * 1e4, 3),
              "A+const all/excl-innermost/excl-centre",
              [round(a[k]["A_plus_const"]["A"], 3) for k in
               ("all11", "excl_innermost_0_0p125",
                "excl_centre_0_0p5_bands_ge_0p5")],
              flush=True)
    out["controls"][cname] = entry

# common-covariance A sensitivity: fixed unweighted 2D 11x11 stack
# covariance for every scheme/control, isolating diff/shape movement
# from covariance movement (Claude v155 used one covariance throughout)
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

# gates
gates = {}
for cname, _ in CONTROLS:
    u = out["controls"][cname]["schemes"]["unweighted"]
    gates[cname] = {
        "max_abs_expected_diff_vs_v154_x1e4": float(np.max(np.abs(
            np.array(u["expected_diff_x1e4"]) - np.array(
                v154["overlap_decomposition"]["controls"][cname]
                ["expected_diff_mean_x1e4"])))),
        "max_abs_observed_diff_vs_v152_x1e4": float(np.max(np.abs(
            np.array(u["observed_diff_x1e4"]) - np.array(
                v152["controls"][cname]["estimators"]["mean"]
                ["real_minus_centre"]) * 1e4)))}
out["gates"] = gates
print("gates", gates, flush=True)
for k in E_real:
    print(k, "real median", np.median(E_real[k]),
          "ctrl2d median",
          np.median(geom["abs_b_x_abs_beta_2d_stratified"][1][k]),
          flush=True)
print("leakage centre real mean/med x1e4",
      leak_real["centre_collapsed_0_0p5"].mean() * 1e4,
      np.median(leak_real["centre_collapsed_0_0p5"]) * 1e4,
      "ctrl2d",
      out["controls"]["abs_b_x_abs_beta_2d_stratified"]
      ["covariate_distributions_control_unweighted"]
      ["leakage_centre_collapsed_x1e4"]["mean"],
      flush=True)


# ---- decile target-fraction correction: old vs corrected ----
decile_cmp = {}
for cname, _ in CONTROLS:
    decile_cmp[cname] = {}
    for sname, sentry in out["controls"][cname]["schemes"].items():
        if sname.endswith("_oldtarget_uniform01"):
            continue
        old_name = sname + "_oldtarget_uniform01"
        if old_name not in out["controls"][cname]["schemes"]:
            continue
        old = out["controls"][cname]["schemes"][old_name]
        wi = sentry["weight_info"]
        decile_cmp[cname][sname] = {
            "real_frac_per_bin": wi.get("real_frac_per_bin"),
            "weight_per_bin_corrected": wi["weight_per_bin"],
            "weight_per_bin_old_uniform01":
                old["weight_info"]["weight_per_bin"],
            "max_abs_diff_change_x1e4": float(np.max(np.abs(
                np.array(sentry["observed_diff_x1e4"])
                - np.array(old["observed_diff_x1e4"])))),
            "diff_change_corrected_minus_old_x1e4": (
                np.array(sentry["observed_diff_x1e4"])
                - np.array(old["observed_diff_x1e4"])).tolist(),
            "A_common_cov_all11_plus_const_corrected":
                sentry["amplitude_common_cov_unweighted_2d"]["all11"]
                ["A_plus_const"]["A"],
            "A_common_cov_all11_plus_const_old":
                old["amplitude_common_cov_unweighted_2d"]["all11"]
                ["A_plus_const"]["A"],
            "kish_ess_corrected":
                wi["kish_ess_weight_concentration_only"],
            "kish_ess_old":
                old["weight_info"]["kish_ess_weight_concentration_only"]}
out["decile_target_correction_comparison"] = decile_cmp
for cname in decile_cmp:
    for sname, r in decile_cmp[cname].items():
        print("decile-cmp", cname, sname,
              "max|ddiff|", round(r["max_abs_diff_change_x1e4"], 4),
              "A corr/old",
              round(r["A_common_cov_all11_plus_const_corrected"], 4),
              round(r["A_common_cov_all11_plus_const_old"], 4),
              flush=True)

# ---- exact linear weight vectors for stack diffs (NSIDE256) ----
_src2 = r"""
#include <stdint.h>
#include <stdlib.h>
#define NB 11
void accum(const int64_t* pix, int64_t n, double cx, double cy, double cz,
           const double* ce, const double* vec, const uint8_t* valid,
           double scale, int64_t npix, double* w) {
  int8_t* band = (int8_t*)malloc(n > 0 ? n : 1);
  double cnt[NB] = {0};
  for (int64_t k=0;k<n;k++) {
    int64_t p = pix[k];
    double ca = vec[3*p]*cx + vec[3*p+1]*cy + vec[3*p+2]*cz;
    int b = -1;
    for (int i=0;i<NB;i++) if (ca >= ce[i]) { b=i; break; }
    if (b<0 || !valid[p]) b = -1;
    band[k] = (int8_t)b;
    if (b>=0) cnt[b] += 1.0;
  }
  for (int64_t k=0;k<n;k++) {
    int b = band[k];
    if (b>=0 && cnt[b]>0) w[b*npix + pix[k]] += scale / cnt[b];
  }
  free(band);
}
"""
_so2 = Path(tempfile.gettempdir()) / "v157_accum.so"
_c2 = Path(tempfile.gettempdir()) / "v157_accum.c"
_c2.write_text(_src2)
subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(_c2), "-o", str(_so2)],
               check=True)
_lib2 = ctypes.CDLL(str(_so2))
_lib2.accum.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
                        ctypes.c_double, ctypes.c_double] + \
                       [ctypes.c_void_p] * 3 + \
                       [ctypes.c_double, ctypes.c_int64, ctypes.c_void_p]
_lib2.accum.restype = None
NPIX256 = hp.nside2npix(256)


def build_w_chunk(args):
    lons, lats, ths, scale = args
    w = np.zeros((11, NPIX256))
    for i in range(len(lons)):
        lo, la, th = float(lons[i]), float(lats[i]), float(ths[i])
        c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
        pix = np.ascontiguousarray(
            hp.query_disc(256, c, np.deg2rad(EDGES11[-1] * th),
                          inclusive=True), dtype=np.int64)
        ce = np.ascontiguousarray(
            np.cos(np.deg2rad(np.array(EDGES11[1:]) * th)),
            dtype=np.float64)
        _lib2.accum(pix.ctypes.data, len(pix), float(c[0]), float(c[1]),
                    float(c[2]), ce.ctypes.data, VEC256.ctypes.data,
                    VALID_C.ctypes.data, float(scale), NPIX256,
                    w.ctypes.data)
    return w


def build_w(lons, lats, ths):
    scale = 1.0 / len(lons)
    idx = np.array_split(np.arange(len(lons)), 4)
    chunks = [(lons[i], lats[i], ths[i], scale) for i in idx]
    with Pool(4) as pool:
        parts = pool.map(build_w_chunk, chunks)
    return np.sum(parts, axis=0)


w_real = build_w(lon, lat, TH)
w_diff = {}
for cname, tasks in CONTROLS:
    plo = np.concatenate([t[0] for t in tasks])
    pla = np.concatenate([t[1] for t in tasks])
    pth = np.concatenate([t[2] for t in tasks])
    w_diff[cname] = w_real - build_w(plo, pla, pth)
    print("weight vector built", cname, flush=True)

# weight-vector gates vs v156 recorded diffs (this run, unweighted)
wv_gates = {}
for cname, _ in CONTROLS:
    u = out["controls"][cname]["schemes"]["unweighted"]
    d_k = w_diff[cname] @ MAP_LIST[0]
    d_i = w_diff[cname] @ MAP_LIST[1]
    wv_gates[cname] = {
        "max_abs_weightvec_diff_vs_measured_x1e4": float(np.max(np.abs(
            d_k * 1e4 - np.array(u["observed_diff_x1e4"])))),
        "max_abs_weightvec_expected_vs_measured_x1e4": float(np.max(np.abs(
            d_i * 1e4 - np.array(u["expected_diff_x1e4"]))))}
print("weight-vector gates", wv_gates, flush=True)

# ---- rotation null: Galactic longitude shifts ----
# diff(Delta) = w_diff . ud_grade(alm2map512(alm_sm * exp(i m Delta)))
# evaluated as alm-space inner product: w512 = w256[parent]/4,
# w_alm = map2alm(w512, lmax=1024, iter=0) (pixel quadrature adjoint),
# diff_b = (npix512/4pi) * [m=0 term + 2 Re sum_{m>0} conj(w_alm)
#          * alm_sm * exp(i m Delta)].
# alm_sm truncated lmax=1024 (0.5deg beam at l=1024 is exp(-7.2)
# ~ 7e-4; Delta=0 gate vs measured diff validates truncation).
ROT_LMAX = 1024
_alm = hp.map2alm(k512_raw, lmax=ROT_LMAX)
_ell = np.arange(ROT_LMAX + 1)
_beam = np.exp(-_ell * (_ell + 1) * _SIGMA ** 2 / 2.0)
ALM_SM = hp.almxfl(_alm, _beam)
_, _marr = hp.Alm.getlm(ROT_LMAX)
EXP_SHAPE = np.array(out["controls"]["abs_b_x_abs_beta_2d_stratified"]
                     ["schemes"]["unweighted"]["expected_diff_x1e4"]) * 1e-4
EXP_SHAPE_PAIR = np.array(
    out["controls"]["position_theta_pair_preserving"]["schemes"]
    ["unweighted"]["expected_diff_x1e4"]) * 1e-4

_nest256 = hp.ring2nest(256, np.arange(NPIX256))
_sub512 = hp.nest2ring(
    512, (_nest256[:, None] * 4 + np.arange(4)[None, :]).ravel())
_parent256 = np.repeat(np.arange(NPIX256), 4)


def w_alm_of(wd):
    w512 = np.zeros((11, hp.nside2npix(512)))
    for b in range(11):
        w512[b, _sub512] = wd[b, _parent256] / 4.0
    return np.array([hp.map2alm(w512[b], lmax=ROT_LMAX, iter=0)
                     for b in range(11)])


W_ALM = {cname: w_alm_of(w_diff[cname]) for cname, _ in CONTROLS}
print("weight alms built", flush=True)


def rotation_diff(delta_deg):
    phase = np.exp(1j * _marr * np.deg2rad(delta_deg))
    out_d = {}
    for cname, _ in CONTROLS:
        prod = np.conj(W_ALM[cname]) * (ALM_SM * phase)[None, :]
        m0 = prod[:, _marr == 0].real.sum(axis=1)
        mpos = prod[:, _marr > 0].sum(axis=1)
        out_d[cname] = (hp.nside2npix(512) / (4.0 * np.pi)) * \
            (m0 + 2.0 * mpos.real)
    return out_d


DELTAS = [float(d) for d in range(15, 346, 5)]
rot_results = [rotation_diff(d) for d in [0.0] + DELTAS]
gate_delta0 = {}
for cname, _ in CONTROLS:
    u = out["controls"][cname]["schemes"]["unweighted"]
    gate_delta0[cname] = float(np.max(np.abs(
        rot_results[0][cname] * 1e4
        - np.array(u["observed_diff_x1e4"]))))
print("rotation Delta=0 gate x1e4", gate_delta0, flush=True)


def null_summary(vals):
    v = np.array(vals, dtype=float)
    return {"n": int(len(v)), "mean": float(v.mean()),
            "sd_ddof1": float(v.std(ddof=1)),
            "median": float(np.median(v)),
            "q05_q16_q84_q95": np.quantile(
                v, [0.05, 0.16, 0.84, 0.95]).tolist(),
            "min": float(v.min()), "max": float(v.max())}


rotation_null = {"method": "Galactic longitude shifts of kappa map; "
                 "alm lmax1024 x 0.5deg beam x exp(i m Delta), "
                 "alm-space inner product with exact weight "
                 "vectors (Delta=0 gate vs measured diff)",
                 "deltas_deg": DELTAS,
                 "note": "descriptive null distribution only; no "
                         "p-value / sigma conversion; adjacent "
                         "5deg shifts correlated",
                 "weight_vector_gates": wv_gates,
                 "delta0_gate_max_abs_x1e4": gate_delta0,
                 "controls": {}}
for cname, _ in CONTROLS:
    shape = EXP_SHAPE if cname == "abs_b_x_abs_beta_2d_stratified" \
        else EXP_SHAPE_PAIR
    diffs = np.array([r[cname] for r in rot_results[1:]])
    subsets = {"all11": list(range(11)),
               "excl_innermost_0_0p125": list(range(1, 11)),
               "excl_centre_0_0p5_bands_ge_0p5": list(range(4, 11))}
    a_vals = {sn: {"A_plus_const": [], "A_only": []} for sn in subsets}
    for d in diffs:
        for sn, sub in subsets.items():
            g = gls_A(d, shape, common_cov, sub)
            a_vals[sn]["A_plus_const"].append(g["A_plus_const"]["A"])
            a_vals[sn]["A_only"].append(g["A_only"]["A"])
    obs = out["controls"][cname]["schemes"]["unweighted"][
        "amplitude_common_cov_unweighted_2d"]
    entry = {"diff_x1e4_per_delta": (diffs * 1e4).tolist(),
             "diff_band_mean_x1e4": (diffs.mean(axis=0) * 1e4).tolist(),
             "diff_band_sd_x1e4": (diffs.std(axis=0, ddof=1) * 1e4).tolist(),
             "observed_diff_x1e4": out["controls"][cname]["schemes"]
             ["unweighted"]["observed_diff_x1e4"],
             "A_null": {}, "A_observed_common_cov": {}}
    for sn in subsets:
        entry["A_null"][sn] = {
            model: {**null_summary(vals),
                    "values_per_delta": vals,
                    "subset_step15deg": null_summary(
                        [v for dlt, v in zip(DELTAS, vals)
                         if dlt % 15 == 0])}
            for model, vals in a_vals[sn].items()}
        entry["A_observed_common_cov"][sn] = {
            model: {"A": obs[sn][model]["A"],
                    "formal_se_reference":
                        obs[sn][model]["A_formal_se_reference"]}
            for model in ("A_plus_const", "A_only")}
    rotation_null["controls"][cname] = entry
    print("rotation null", cname,
          "A+const all11 mean/sd",
          round(entry["A_null"]["all11"]["A_plus_const"]["mean"], 3),
          round(entry["A_null"]["all11"]["A_plus_const"]["sd_ddof1"], 3),
          "obs A", round(obs["all11"]["A_plus_const"]["A"], 3),
          "formal SE",
          round(obs["all11"]["A_plus_const"]["A_formal_se_reference"], 3),
          flush=True)
out["rotation_null"] = rotation_null
out["simulation_availability"] = {
    "checked_date": "2026-12-15",
    "summary": "Planck 2018 lensing 300 FFP10 simulation "
               "reconstructions are public via Planck Legacy Archive "
               "(literature), but they are NOT inside "
               "COM_Lensing_4096_R3.00.tgz (full streamed listing, "
               "13 entries: MV/PP/TT dat_klm+mf_klm+nlkk, mask) and "
               "not in local data (only MV dat_klm/mf_klm/mask). "
               "Separate simulation-package file not identified "
               "in-session, so rotation null used as Claude v156 "
               "fallback.",
    "literature": [
        "Planck 2018 VIII (arXiv:1807.06210): 300 FFP10 sims, "
        "60 mean-field / 240 covariance",
        "arXiv:2009.06710: associated simulation package, 300 "
        "simulations, PLA, alm to L=2000, L<9 removed",
        "arXiv:2109.07387: sims without mean-field subtraction; "
        "mf from first 60, remaining 240 mf-subtracted"],
    "local_data": "info_geo_diag/void_validation/data/lensing/"
                  "COM_Lensing_4096_R3.00/{MV/dat_klm.fits,"
                  "MV/mf_klm.fits,mask.fits.gz} only",
    "pla_stream_check": {
        "product": "COM_Lensing_4096_R3.00.tgz",
        "endpoint": "pla.esac.esa.int/pla/aio/product-action?"
                    "COSMOLOGY.FILE_ID=COM_Lensing_4096_R3.00.tgz",
        "entries": ["MV/dat_klm.fits", "MV/mf_klm.fits",
                    "MV/nlkk.dat", "PP/dat_klm.fits",
                    "PP/mf_klm.fits", "PP/nlkk.dat",
                    "TT/dat_klm.fits", "TT/mf_klm.fits",
                    "TT/nlkk.dat", "mask.fits.gz"],
        "n_entries_incl_dirs": 13,
        "uncompressed_total_MB": 756.5,
        "simulations_inside": False},
    "decision": "rotation_null_fallback",
    "next_step_if_pursued": "identify separate PLA simulation "
                            "package file (or NERSC FFP10 library), "
                            "stream-extract MV sim klm subset, "
                            "subtract mf_klm, same pipeline"}

(BH / "v157_checks.json").write_text(json.dumps(out, indent=2))


def fmt(v, nd=2):
    return " / ".join(f"{x:+.{nd}f}" for x in v)


def afmt(blk, subset, model="A_plus_const"):
    r = blk["shape_expected_diff"][subset][model]
    return f"{r['A']:.2f}±{r['A_formal_se_reference']:.2f}"


lines = ["# v157 Planckシミュレーション入手確認・回転零分布・decile目標割合修正", "",
         "共有なし。κ有意度は出さない。凍結規則v4・13件ラベル不変。",
         "Claude v156 と ChatGPT v156-A 2.1 への対応。"
         "定義はスクリプト冒頭に事前固定。Aは参考値（形式誤差）。", "",
         "## 共変量分布（実 vs 2次元層別対照・重みなし）", ""]
rd = out["covariate_distributions_real"]
cd = out["controls"]["abs_b_x_abs_beta_2d_stratified"][
    "covariate_distributions_control_unweighted"]
for name in rd:
    lines.append(
        f"- {name}: 実 mean {rd[name]['mean']:.3f} median "
        f"{rd[name]['q10_q25_median_q75_q90'][2]:.3f} sd {rd[name]['sd']:.3f}；"
        f"対照 mean {cd[name]['mean']:.3f} median "
        f"{cd[name]['q10_q25_median_q75_q90'][2]:.3f} sd {cd[name]['sd']:.3f}")
lines += ["", "## スキーム別（11帯、平均、×10⁻⁴）", ""]
for cname, label in [("abs_b_x_abs_beta_2d_stratified", "2次元層別"),
                     ("position_theta_pair_preserving", "ペア保持")]:
    for sname, s in out["controls"][cname]["schemes"].items():
        lines.append(f"### {label}・{sname}")
        if s["weight_info"]:
            wi = s["weight_info"]
            lines.append(
                f"Kish ESS（重み集中度のみ） "
                f"{wi['kish_ess_weight_concentration_only']:.0f}"
                f"/{wi['n_pooled']}")
        if "covariate_balance" in s:
            b = s["covariate_balance"]
            lines.append(
                f"- バランス {b['covariate']}: 実 mean {b['real']['mean']:.3f}；"
                f"対照 重みなし {b['control_unweighted']['mean']:.3f} → "
                f"重み付き {b['control_weighted']['mean']:.3f}（median "
                f"{b['real']['q10_q25_median_q75_q90'][2]:.3f} / "
                f"{b['control_unweighted']['q10_q25_median_q75_q90'][2]:.3f} → "
                f"{b['control_weighted']['q10_q25_median_q75_q90'][2]:.3f}）")
        lines.append(f"- 実測−対照: {fmt(s['observed_diff_x1e4'])}")
        lines.append(f"- 期待差（注入）: {fmt(s['expected_diff_x1e4'], 3)}")
        lines.append(f"- 残留 O−L: "
                     f"{fmt(s['residual_overlap_O_minus_L_x1e4'], 3)}")
        blk = s["amplitude"]
        lines.append(
            f"- A（期待形状＋定数背景）: 全11帯 {afmt(blk, 'all11')}；"
            f"最内帯除外 {afmt(blk, 'excl_innermost_0_0p125')}；"
            f"中心0–0.5θ除外 {afmt(blk, 'excl_centre_0_0p5_bands_ge_0p5')}；"
            f"8帯畳み {blk['collapsed8']['all8']['A_plus_const']['A']:.2f}"
            f"±{blk['collapsed8']['all8']['A_plus_const']['A_formal_se_reference']:.2f}、"
            f"8帯中心除外 "
            f"{blk['collapsed8']['excl_centre_band']['A_plus_const']['A']:.2f}"
            f"±{blk['collapsed8']['excl_centre_band']['A_plus_const']['A_formal_se_reference']:.2f}")
        lines.append(
            f"- A（期待形状・背景なし）: 全11帯 {afmt(blk, 'all11', 'A_only')}；"
            f"最内帯除外 {afmt(blk, 'excl_innermost_0_0p125', 'A_only')}；"
            f"中心除外 {afmt(blk, 'excl_centre_0_0p5_bands_ge_0p5', 'A_only')}")
        cc = s["amplitude_common_cov_unweighted_2d"]
        lines.append(
            f"- A 共通共分散（重みなし2次元11×11固定、＋定数）: 全11帯 "
            f"{cc['all11']['A_plus_const']['A']:.2f}"
            f"±{cc['all11']['A_plus_const']['A_formal_se_reference']:.2f}；"
            f"最内帯除外 {cc['excl_innermost_0_0p125']['A_plus_const']['A']:.2f}"
            f"±{cc['excl_innermost_0_0p125']['A_plus_const']['A_formal_se_reference']:.2f}；"
            f"中心除外 "
            f"{cc['excl_centre_0_0p5_bands_ge_0p5']['A_plus_const']['A']:.2f}"
            f"±{cc['excl_centre_0_0p5_bands_ge_0p5']['A_plus_const']['A_formal_se_reference']:.2f}")
        lines.append("")

lines += ["## Planckシミュレーションκマップ入手確認", "",
          f"- {out['simulation_availability']['summary']}", ""]
lines += ["## 回転零分布（銀河経度シフト、記述のみ・有意度なし）", ""]
for cname, label in [("abs_b_x_abs_beta_2d_stratified", "2次元層別"),
                     ("position_theta_pair_preserving", "ペア保持")]:
    e = out["rotation_null"]["controls"][cname]
    for sn in ("all11", "excl_innermost_0_0p125",
               "excl_centre_0_0p5_bands_ge_0p5"):
        ns = e["A_null"][sn]["A_plus_const"]
        ob = e["A_observed_common_cov"][sn]["A_plus_const"]
        lines.append(
            f"- {label} {sn} A（＋定数背景）: 零分布 n={ns['n']} "
            f"mean {ns['mean']:+.2f} sd {ns['sd_ddof1']:.2f} "
            f"median {ns['median']:+.2f} "
            f"q05/q95 {ns['q05_q16_q84_q95'][0]:+.2f}/"
            f"{ns['q05_q16_q84_q95'][3]:+.2f} "
            f"min/max {ns['min']:+.2f}/{ns['max']:+.2f}；"
            f"15°刻み部分集合 sd {ns['subset_step15deg']['sd_ddof1']:.2f}；"
            f"観測 A {ob['A']:.2f}（形式SE {ob['formal_se_reference']:.2f}）")
    lines.append(f"- {label} 帯別diff零分布sd（×10⁻⁴）: "
                 f"{fmt(e['diff_band_sd_x1e4'])}")
    lines.append(f"- {label} 帯別diff零分布mean（×10⁻⁴）: "
                 f"{fmt(e['diff_band_mean_x1e4'])}")
lines += ["", "## decile目標割合修正（実割合 vs 一律0.1）", ""]
for cname, label in [("abs_b_x_abs_beta_2d_stratified", "2次元層別"),
                     ("position_theta_pair_preserving", "ペア保持")]:
    for sname, r in out["decile_target_correction_comparison"][cname].items():
        rf = r["real_frac_per_bin"]
        rf_txt = (f"実割合 {min(rf):.4f}–{max(rf):.4f}"
                  if rf else "離散値ビン（元から実割合）")
        lines.append(
            f"- {label} {sname}: {rf_txt}；max|Δdiff| "
            f"{r['max_abs_diff_change_x1e4']:.4f}×10⁻⁴；"
            f"A共通共分散 修正後 "
            f"{r['A_common_cov_all11_plus_const_corrected']:.3f} / "
            f"旧 {r['A_common_cov_all11_plus_const_old']:.3f}")
lines.append("")
lines.append(f"ゲート: 重みなし実測差 vs v152 最大差 "
             + "/".join(f"{gates[c]['max_abs_observed_diff_vs_v152_x1e4']:.4f}"
                        for c, _ in CONTROLS)
             + "、期待差 vs v154 最大差 "
             + "/".join(f"{gates[c]['max_abs_expected_diff_vs_v154_x1e4']:.4f}"
                        for c, _ in CONTROLS) + "（×10⁻⁴）。")
lines += ["", "## 判定（数値は上表、解釈は最小限）", "",
          "- 漏れ分布バランスは、一致させたスカラーの平均漏れを"
          "構成上 O の平均に近づける。見るべきは他帯の O−L、"
          "実測−対照の移動、A の移動である。",
          "- κ有意度・共通振幅Aの確定は引き続き出さない。"]
(BH / "v157_checks.md").write_text("\n".join(lines) + "\n")
print("saved")
