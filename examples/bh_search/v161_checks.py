#!/usr/bin/env python3
"""v161: covariance-model validity checks (ChatGPT v160-A response).

No sharing, no kappa significance, frozen rules v4 / 13 labels
unchanged. Formal errors are reference only; no p-value / sigma
conversion.

Questions:
(1) Is Cov(diff) = stack_cov * (1 + 1/150) defensible? That assumes
    Var(real stack) ~= Var(one control stack) and adds the variance
    of the mean of 150 control stacks. Compare, per control:
      - real-stack variance estimated internally from the 441
        per-void band values: Cov_mean = S_pervoid / N
        (delete-one jackknife of the mean is algebraically the same;
        verified numerically). This assumes per-void independence,
        so spatial overlap / common map structure is NOT captured;
        per-void dispersion also includes void-to-void heterogeneity
        (theta, environment, signal variation).
      - control-stack variance S_stack across the 150 stacks
        (includes position/theta draw sampling from the galaxy pool).
    Compare diagonal SDs and band-band correlation matrices
    (real per-void vs control stack; control pooled per-position
    correlation also recorded).
    Also try the separated model
        C_sep = Cov_real_mean + S_stack / 150
    vs current C_cur = S_stack * (1 + 1/150), for A (all11,
    centre-only, outer-only; A+const and A_only) and the joint
    A_centre/A_outer/shared-const model. Diff/shape per control
    from v158 unweighted (expected-diff shape); controls never
    share covariance.
(2) Covariance-estimation uncertainty: bootstrap resample the 150
    control stacks (B=2000, seed 20261216), recompute S_stack and
    A / formal SE / joint centre-outer difference.
      (a) covariance-only: diff fixed at observed value -- isolates
          covariance-estimation effect on A.
      (b) covariance+centre: diff recomputed with resampled control
          centre -- additionally includes control-mean sampling
          (already represented by the 1/150 term); reported
          separately, not as pure covariance uncertainty.
    Delete-one jackknife over the 150 stacks also recorded for (a).
(3) Matrix stability per control: eigenvalues / condition number /
    positive-definiteness / symmetry of S_stack and C_cur;
    Cholesky-whitened GLS vs explicit-inverse GLS agreement for
    all11 A+const and joint model.

Measurements recomputed with v158 definitions/seeds (kappa map
only): Planck MV kappa NSIDE512, 0.5deg smoothing lmax=1535,
ud_grade 256, 11 bands, pixel-centre assignment; 2D-stratified
draws rng 20261215, pair-preserving rng 20261221, 150 stacks each.
Gates vs v152 real mean and v158 unweighted diff / stack cov.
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
H = 0.674
EDGES11 = [0.0, 0.125, 0.25, 0.375, 0.5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0]
BANDS = [(20, 30), (30, 45), (45, 60), (60, 90)]
EBANDS = [(0, 20), (20, 40), (40, 60), (60, 90)]
B_BOOT = 2000
BOOT_SEED = 20261216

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
print("N", N, flush=True)

gal = np.loadtxt(DATA / "V2_nsa_v1_0_1_gal.txt", skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
g_ecl = np.abs(SkyCoord(l=gl * u.deg, b=gb * u.deg, frame="galactic")
               .barycentrictrueecliptic.lat.deg)

k512_raw = hp.read_map(DATA / "planck_kappa_mv_512.fits")
sm = hp.smoothing(k512_raw, fwhm=np.deg2rad(0.5), lmax=1535)
KMAP = np.ascontiguousarray(hp.ud_grade(sm, 256), dtype=np.float64)
KMAP_C = KMAP.ctypes.data
valid256 = np.isfinite(KMAP) & (KMAP > -1e20)
VALID_C = np.ascontiguousarray(valid256.astype(np.uint8))
VEC256 = np.ascontiguousarray(
    np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T,
    dtype=np.float64)

_src = r"""
#include <stdint.h>
#define NB 11
void measure(const int64_t* pix, int64_t n, double cx, double cy, double cz,
             const double* ce, const double* vec,
             const double* k0, const uint8_t* valid, double* bm) {
  double vsum[NB] = {0};
  double vcnt[NB] = {0};
  for (int64_t k=0;k<n;k++) {
    int64_t p = pix[k];
    double ca = vec[3*p]*cx + vec[3*p+1]*cy + vec[3*p+2]*cz;
    int b = -1;
    for (int i=0;i<NB;i++) if (ca >= ce[i]) { b=i; break; }
    if (b<0 || !valid[p]) continue;
    vcnt[b] += 1.0;
    vsum[b] += k0[p];
  }
  for (int i=0;i<NB;i++)
    bm[i] = vcnt[i]>0 ? vsum[i]/vcnt[i] : 0.0/0.0;
}
"""
_so = Path(tempfile.gettempdir()) / "v161_exact.so"
_c = Path(tempfile.gettempdir()) / "v161_exact.c"
_c.write_text(_src)
subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(_c), "-o", str(_so)],
               check=True)
_lib = ctypes.CDLL(str(_so))
_lib.measure.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
                         ctypes.c_double, ctypes.c_double] + \
                        [ctypes.c_void_p] * 5
_lib.measure.restype = None


def measure_centre(lo, la, th):
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = hp.query_disc(256, c, np.deg2rad(EDGES11[-1] * th), inclusive=True)
    pix = np.ascontiguousarray(pix, dtype=np.int64)
    ce = np.ascontiguousarray(
        np.cos(np.deg2rad(np.array(EDGES11[1:]) * th)), dtype=np.float64)
    bm = np.empty(11)
    _lib.measure(pix.ctypes.data, len(pix), float(c[0]), float(c[1]),
                 float(c[2]), ce.ctypes.data, VEC256.ctypes.data,
                 KMAP_C, VALID_C.ctypes.data, bm.ctypes.data)
    return bm


def measure_stack(args):
    lons, lats, ths = args
    out = np.empty((len(lons), 11))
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
# real_bm: (441,11) raw kappa; ctrl_bm[c]: (150,441,11)
real_mean = real_bm.mean(axis=0)
stacks = {c: ctrl_bm[c].mean(axis=1) for c, _ in CONTROLS}  # (150,11)

v152 = json.loads((BH / "v152_checks.json").read_text())
v158 = json.loads((BH / "v158_checks.json").read_text())
v160 = json.loads((BH / "v160_checks.json").read_text())

# ---- GLS helpers (x1e4 units) ----
def design(shape, subset, model):
    s = shape[subset]
    if model == "A_only":
        return s[:, None]
    return np.stack([s, np.ones(len(s))], axis=1)


def gls_inv(diff, shape, cov, subset, model):
    d = diff[subset]
    X = design(shape, subset, model)
    C = cov[np.ix_(subset, subset)]
    Ci = np.linalg.inv(C)
    F = X.T @ Ci @ X
    bcov = np.linalg.inv(F)
    beta = bcov @ (X.T @ Ci @ d)
    return beta, bcov


def gls_chol(diff, shape, cov, subset, model):
    d = diff[subset]
    X = design(shape, subset, model)
    C = cov[np.ix_(subset, subset)]
    L = np.linalg.cholesky(C)
    Xw = np.linalg.solve(L, X)
    dw = np.linalg.solve(L, d)
    F = Xw.T @ Xw
    bcov = np.linalg.inv(F)
    beta = bcov @ (Xw.T @ dw)
    return beta, bcov


def joint_design(shape):
    sc = shape.copy(); sc[4:] = 0.0
    so = shape.copy(); so[:4] = 0.0
    return np.stack([sc, so, np.ones(11)], axis=1)


def joint_fit(diff, shape, cov, method="inv"):
    X = joint_design(shape)
    if method == "chol":
        L = np.linalg.cholesky(cov)
        Xw = np.linalg.solve(L, X); dw = np.linalg.solve(L, diff)
        F = Xw.T @ Xw
        bcov = np.linalg.inv(F)
        beta = bcov @ (Xw.T @ dw)
    else:
        Ci = np.linalg.inv(cov)
        F = X.T @ Ci @ X
        bcov = np.linalg.inv(F)
        beta = bcov @ (X.T @ Ci @ diff)
    v = np.array([1.0, -1.0, 0.0])
    return {"A_centre": float(beta[0]),
            "A_centre_formal_se": float(np.sqrt(bcov[0, 0])),
            "A_outer": float(beta[1]),
            "A_outer_formal_se": float(np.sqrt(bcov[1, 1])),
            "const_x1e4": float(beta[2]),
            "const_formal_se_x1e4": float(np.sqrt(bcov[2, 2])),
            "A_centre_minus_A_outer": float(v @ beta),
            "A_centre_minus_A_outer_formal_se":
                float(np.sqrt(v @ bcov @ v)),
            "_beta": beta, "_bcov": bcov}


def model_block(diff, shape, cov):
    subsets = {"centre_0_0p5_bands0_3": list(range(0, 4)),
               "outer_ge_0p5_bands4_10": list(range(4, 11)),
               "all11": list(range(11))}
    out = {}
    for model in ("A_plus_const", "A_only"):
        out[model] = {}
        for name, sub in subsets.items():
            beta, bcov = gls_inv(diff, shape, cov, sub, model)
            out[model][name] = {
                "A": float(beta[0]),
                "A_formal_se_reference": float(np.sqrt(bcov[0, 0])),
                "const_x1e4": float(beta[1]) if len(beta) > 1 else None,
                "const_formal_se_x1e4":
                    float(np.sqrt(bcov[1, 1])) if len(beta) > 1 else None}
    jj = joint_fit(diff, shape, cov)
    out["joint_A_centre_A_outer_shared_const"] = {
        k: v for k, v in jj.items() if not k.startswith("_")}
    return out


def corr_of(cov):
    d = np.sqrt(np.diag(cov))
    return cov / np.outer(d, d)


def corr_compare(c1, c2):
    r1, r2 = corr_of(c1), corr_of(c2)
    iu = np.triu_indices(11, k=1)
    d = r1[iu] - r2[iu]
    return {"offdiag_mean_1": float(r1[iu].mean()),
            "offdiag_mean_2": float(r2[iu].mean()),
            "offdiag_mean_abs_diff": float(np.abs(d).mean()),
            "offdiag_max_abs_diff": float(np.abs(d).max()),
            "offdiag_rms_diff": float(np.sqrt(np.mean(d ** 2))),
            "frobenius_diff_full": float(np.linalg.norm(r1 - r2)),
            "adjacent_band_corr_1": [float(r1[i, i + 1])
                                     for i in range(10)],
            "adjacent_band_corr_2": [float(r2[i, i + 1])
                                     for i in range(10)]}


def summarise(vals):
    v = np.asarray(vals, dtype=float)
    return {"n": int(len(v)), "mean": float(v.mean()),
            "sd_ddof1": float(v.std(ddof=1)),
            "median": float(np.median(v)),
            "q05_q16_q84_q95": np.quantile(
                v, [0.05, 0.16, 0.84, 0.95]).tolist(),
            "min": float(v.min()), "max": float(v.max())}


# ---- real-stack internal variance ----
S_real_pervoid = np.cov(real_bm.T) * 1e8          # (x1e4)^2, per void
Cov_real_mean = S_real_pervoid / N
# delete-one jackknife covariance of the mean (algebraic check)
loo_means = (real_bm.sum(axis=0)[None, :] - real_bm) / (N - 1)
jack_cov = ((N - 1) ** 2 / N) * np.cov(loo_means.T, ddof=0) * 1e8
# note: standard jackknife Var(mean) = (N-1)/N * sum (loo-mean)^2
jack_cov2 = ((N - 1) / N) * np.sum(
    (loo_means - real_mean[None, :])[:, :, None]
    * (loo_means - real_mean[None, :])[:, None, :], axis=0) * 1e8

out = {"date": "2026-12-16", "version": "v161",
       "note": "covariance-model validity; formal SE reference only; "
               "no kappa significance; frozen rules/labels unchanged",
       "band_edges_r_over_theta": EDGES11, "n_voids": N,
       "n_control_stacks": 150, "bootstrap_B": B_BOOT,
       "bootstrap_seed": BOOT_SEED,
       "real_stack": {
           "mean_x1e4": (real_mean * 1e4).tolist(),
           "per_void_sd_x1e4": np.sqrt(np.diag(S_real_pervoid)).tolist(),
           "per_void_covariance_x1e4_sq": S_real_pervoid.tolist(),
           "per_void_correlation": corr_of(S_real_pervoid).tolist(),
           "cov_of_mean_S_over_N_x1e4_sq": Cov_real_mean.tolist(),
           "sd_of_mean_x1e4": np.sqrt(np.diag(Cov_real_mean)).tolist(),
           "jackknife_cov_of_mean_x1e4_sq": jack_cov2.tolist(),
           "jackknife_vs_S_over_N_max_abs_diff":
               float(np.abs(jack_cov2 - Cov_real_mean).max()),
           "caveat": "S/N assumes per-void independence; spatial "
                     "overlap/common map structure not captured; "
                     "per-void dispersion includes void-to-void "
                     "heterogeneity"},
       "controls": {}, "gates": {}}
out["gates"]["real_mean_vs_v152_max_abs_diff_x1e4"] = float(np.max(np.abs(
    real_mean * 1e4
    - np.array(v152["real"]["mean"]["band_values"]) * 1e4)))

rng_boot = np.random.default_rng(BOOT_SEED)
for cname, _ in CONTROLS:
    st = stacks[cname] * 1e4                      # (150,11) x1e4
    S_stack = np.cov(st.T)                        # (x1e4)^2
    centre = st.mean(axis=0)
    s158 = v158["controls"][cname]["schemes"]["unweighted"]
    diff = np.array(s158["observed_diff_x1e4"])
    shape = np.array(s158["expected_diff_x1e4"])
    C_cur = S_stack * (1.0 + 1.0 / 150.0)
    C_sep = Cov_real_mean + S_stack / 150.0
    # pooled per-position control dispersion
    pooled = ctrl_bm[cname].reshape(-1, 11) * 1e4
    S_pooled = np.cov(pooled.T)

    entry = {}
    entry["control_centre_x1e4"] = centre.tolist()
    entry["diff_x1e4"] = diff.tolist()
    entry["shape_expected_diff_x1e4"] = shape.tolist()
    # (1) variance / correlation comparison
    entry["variance_comparison"] = {
        "real_sd_of_mean_x1e4": np.sqrt(np.diag(Cov_real_mean)).tolist(),
        "control_stack_sd_x1e4": np.sqrt(np.diag(S_stack)).tolist(),
        "sd_ratio_real_over_control_stack":
            (np.sqrt(np.diag(Cov_real_mean))
             / np.sqrt(np.diag(S_stack))).tolist(),
        "var_ratio_real_over_control_stack":
            (np.diag(Cov_real_mean) / np.diag(S_stack)).tolist(),
        "control_pooled_per_position_sd_x1e4":
            np.sqrt(np.diag(S_pooled)).tolist(),
        "real_per_void_sd_x1e4":
            np.sqrt(np.diag(S_real_pervoid)).tolist(),
        "per_position_sd_ratio_real_over_control_pooled":
            (np.sqrt(np.diag(S_real_pervoid))
             / np.sqrt(np.diag(S_pooled))).tolist(),
        "corr_real_pervoid_vs_control_stack":
            corr_compare(S_real_pervoid, S_stack),
        "corr_real_pervoid_vs_control_pooled":
            corr_compare(S_real_pervoid, S_pooled),
        "corr_control_stack_vs_control_pooled":
            corr_compare(S_stack, S_pooled),
        "real_per_void_correlation": corr_of(S_real_pervoid).tolist(),
        "control_stack_correlation": corr_of(S_stack).tolist(),
        "control_pooled_correlation": corr_of(S_pooled).tolist(),
        "note": "1=real per-void, 2=control in corr_compare blocks; "
                "real Cov(mean)=S_pervoid/N (independence assumed)"}
    # separated vs current covariance model
    entry["covariance_models"] = {
        "current_S_stack_x_1plus1over150": {
            "covariance_11x11_x1e4_sq": C_cur.tolist(),
            "sd_per_band_x1e4": np.sqrt(np.diag(C_cur)).tolist(),
            **model_block(diff, shape, C_cur)},
        "separated_real_mean_plus_S_stack_over150": {
            "covariance_11x11_x1e4_sq": C_sep.tolist(),
            "sd_per_band_x1e4": np.sqrt(np.diag(C_sep)).tolist(),
            "sd_ratio_separated_over_current":
                (np.sqrt(np.diag(C_sep))
                 / np.sqrt(np.diag(C_cur))).tolist(),
            **model_block(diff, shape, C_sep)}}
    # (3) matrix stability
    stab = {}
    for mname, M in (("S_stack", S_stack), ("C_current", C_cur),
                     ("C_separated", C_sep)):
        ev = np.linalg.eigvalsh((M + M.T) / 2.0)
        try:
            np.linalg.cholesky(M)
            chol_ok = True
        except np.linalg.LinAlgError:
            chol_ok = False
        stab[mname] = {
            "eigenvalues_x1e4_sq": ev.tolist(),
            "min_eigenvalue": float(ev.min()),
            "max_eigenvalue": float(ev.max()),
            "condition_number": float(ev.max() / ev.min()),
            "positive_definite_min_eig_gt_0": bool(ev.min() > 0),
            "cholesky_succeeds": bool(chol_ok),
            "max_asymmetry": float(np.abs(M - M.T).max())}
    # Cholesky vs inverse GLS
    beta_i, bcov_i = gls_inv(diff, shape, C_cur, list(range(11)),
                             "A_plus_const")
    beta_c, bcov_c = gls_chol(diff, shape, C_cur, list(range(11)),
                              "A_plus_const")
    jj_i = joint_fit(diff, shape, C_cur, "inv")
    jj_c = joint_fit(diff, shape, C_cur, "chol")
    stab["cholesky_vs_inverse_GLS"] = {
        "all11_A_plus_const_beta_inv": beta_i.tolist(),
        "all11_A_plus_const_beta_chol": beta_c.tolist(),
        "all11_max_abs_beta_diff": float(np.abs(beta_i - beta_c).max()),
        "all11_max_abs_bcov_diff": float(np.abs(bcov_i - bcov_c).max()),
        "joint_beta_inv": jj_i["_beta"].tolist(),
        "joint_beta_chol": jj_c["_beta"].tolist(),
        "joint_max_abs_beta_diff":
            float(np.abs(jj_i["_beta"] - jj_c["_beta"]).max()),
        "joint_max_abs_bcov_diff":
            float(np.abs(jj_i["_bcov"] - jj_c["_bcov"]).max())}
    entry["matrix_stability"] = stab

    # (2) bootstrap over 150 stacks
    keys = ["A_all11_plus_const", "A_all11_plus_const_se",
            "A_centre_joint", "A_outer_joint",
            "A_centre_minus_outer_joint",
            "A_centre_minus_outer_joint_se"]
    boot = {"covariance_only_diff_fixed": {k: [] for k in keys},
            "covariance_plus_centre": {k: [] for k in keys}}
    diag_rel = []
    corr_offdiag_sd_accum = []
    eig_min, eig_max, conds = [], [], []
    base_corr = corr_of(S_stack)
    iu = np.triu_indices(11, k=1)
    for b in range(B_BOOT):
        ix = rng_boot.integers(0, 150, 150)
        stb = st[ix]
        Sb = np.cov(stb.T)
        Cb = Sb * (1.0 + 1.0 / 150.0)
        diag_rel.append(np.diag(Sb) / np.diag(S_stack))
        corr_offdiag_sd_accum.append(corr_of(Sb)[iu])
        ev = np.linalg.eigvalsh(Sb)
        eig_min.append(ev.min()); eig_max.append(ev.max())
        conds.append(ev.max() / ev.min())
        for mode, d_b in (("covariance_only_diff_fixed", diff),
                          ("covariance_plus_centre",
                           real_mean * 1e4 - stb.mean(axis=0))):
            beta, bcov = gls_inv(d_b, shape, Cb, list(range(11)),
                                 "A_plus_const")
            jj = joint_fit(d_b, shape, Cb)
            boot[mode]["A_all11_plus_const"].append(beta[0])
            boot[mode]["A_all11_plus_const_se"].append(
                np.sqrt(bcov[0, 0]))
            boot[mode]["A_centre_joint"].append(jj["A_centre"])
            boot[mode]["A_outer_joint"].append(jj["A_outer"])
            boot[mode]["A_centre_minus_outer_joint"].append(
                jj["A_centre_minus_A_outer"])
            boot[mode]["A_centre_minus_outer_joint_se"].append(
                jj["A_centre_minus_A_outer_formal_se"])
    diag_rel = np.array(diag_rel)
    corr_boot = np.array(corr_offdiag_sd_accum)
    boot_out = {
        "B": B_BOOT, "seed": BOOT_SEED,
        "covariance_diag_ratio_to_original_per_band": {
            "sd_of_ratio": diag_rel.std(axis=0, ddof=1).tolist(),
            "q05": np.quantile(diag_rel, 0.05, axis=0).tolist(),
            "q95": np.quantile(diag_rel, 0.95, axis=0).tolist()},
        "correlation_offdiag_bootstrap_sd": {
            "mean_over_pairs": float(corr_boot.std(axis=0, ddof=1).mean()),
            "max_over_pairs": float(corr_boot.std(axis=0, ddof=1).max())},
        "S_stack_eigenvalue_bootstrap": {
            "min_eig": summarise(eig_min),
            "max_eig": summarise(eig_max),
            "condition_number": summarise(conds)},
        "modes": {}}
    for mode in boot:
        boot_out["modes"][mode] = {k: summarise(v)
                                   for k, v in boot[mode].items()}
    # delete-one jackknife over stacks, covariance-only
    jk = {k: [] for k in keys}
    for i in range(150):
        mask = np.ones(150, dtype=bool); mask[i] = False
        Sb = np.cov(st[mask].T)
        Cb = Sb * (1.0 + 1.0 / 150.0)
        beta, bcov = gls_inv(diff, shape, Cb, list(range(11)),
                             "A_plus_const")
        jj = joint_fit(diff, shape, Cb)
        jk["A_all11_plus_const"].append(beta[0])
        jk["A_all11_plus_const_se"].append(np.sqrt(bcov[0, 0]))
        jk["A_centre_joint"].append(jj["A_centre"])
        jk["A_outer_joint"].append(jj["A_outer"])
        jk["A_centre_minus_outer_joint"].append(
            jj["A_centre_minus_A_outer"])
        jk["A_centre_minus_outer_joint_se"].append(
            jj["A_centre_minus_A_outer_formal_se"])
    # jackknife SE of the statistic wrt stack resampling:
    # sqrt((n-1)/n * sum (theta_i - mean)^2) *? standard:
    # Var_jk = (n-1)/n * sum_i (theta_(i)-theta_(.))^2 ... times?
    # Use Var = ((n-1)^2/n) * var(theta_(i), ddof=0) equivalent form.
    jk_out = {}
    for k, v in jk.items():
        v = np.asarray(v)
        jk_out[k] = {
            "delete_one_values_summary": summarise(v),
            "jackknife_se_wrt_stack_sampling":
                float(np.sqrt(((150 - 1) ** 2 / 150)
                              * np.var(v, ddof=0)))}
    boot_out["jackknife_delete_one_stack_covariance_only"] = jk_out
    entry["stack_resampling"] = boot_out

    out["controls"][cname] = entry
    out["gates"][cname] = {
        "diff_vs_v158_max_abs_x1e4": float(np.max(np.abs(
            (real_mean * 1e4 - centre) - diff))),
        "S_stack_vs_v158_max_abs_x1e4_sq": float(np.max(np.abs(
            S_stack - np.array(s158["amplitude"]
                               ["stack_covariance_11x11"]) * 1e8))),
        "A_all11_plus_const_current_vs_v160": {
            "v161": entry["covariance_models"]
            ["current_S_stack_x_1plus1over150"]["A_plus_const"]
            ["all11"]["A"],
            "v160": v160["controls"][cname]["models"]["A_plus_const"]
            ["all11"]["A"]}}
    vc = entry["variance_comparison"]
    print(cname, "sd_ratio real/ctrl",
          np.round(vc["sd_ratio_real_over_control_stack"], 3), flush=True)
    print(cname, "A cur/sep",
          entry["covariance_models"]["current_S_stack_x_1plus1over150"]
          ["A_plus_const"]["all11"],
          entry["covariance_models"]
          ["separated_real_mean_plus_S_stack_over150"]["A_plus_const"]
          ["all11"], flush=True)
    print(cname, "boot cov-only A sd",
          boot_out["modes"]["covariance_only_diff_fixed"]
          ["A_all11_plus_const"]["sd_ddof1"],
          "cov+centre A sd",
          boot_out["modes"]["covariance_plus_centre"]
          ["A_all11_plus_const"]["sd_ddof1"], flush=True)

out["corrected_wording"] = (
    "Cov(diff)=S_stack*(1+1/150) assumes Var(real stack) equals "
    "Var(one control stack). Internal real estimate S_pervoid/N "
    "(independence assumed) and separated model "
    "C_sep=S_pervoid/N + S_stack/150 are reported alongside; "
    "formal SEs remain reference only, no significance.")
json.dump(out, open(BH / "v161_checks.json", "w"), indent=1)

# ---- markdown ----
def fmt(v, nd=2):
    return " / ".join(f"{x:.{nd}f}" for x in v)


L = ["# v161 共分散モデルの妥当性・推定不確実性・行列安定性", "",
     "共有なし。κ有意度は出さない。凍結規則v4・13件ラベル不変。",
     "ChatGPT v160-A への対応。形式SEは参考値（p値・σ換算なし）。",
     "現行 Cov(diff)=S_stack×(1+1/150) は「実測スタック分散＝"
     "対照スタック1回分の分散」を仮定する。実測側は441件の"
     "per-void分散から S/N（独立仮定、空間重なり未包含）で内部推定し、"
     "分離モデル C_sep=S/N+S_stack/150 と比較する。", "",
     f"- 実測 per-void SD (×10⁻⁴): "
     f"{fmt(out['real_stack']['per_void_sd_x1e4'],1)}",
     f"- 実測 平均のSD推定 √(S/N) (×10⁻⁴): "
     f"{fmt(out['real_stack']['sd_of_mean_x1e4'],2)}",
     f"- jackknife共分散 vs S/N 最大差: "
     f"{out['real_stack']['jackknife_vs_S_over_N_max_abs_diff']:.2e}"
     "（平均のdelete-one jackknifeは代数的にS/Nと一致）", ""]
for cname, label in [("abs_b_x_abs_beta_2d_stratified", "2次元層別"),
                     ("position_theta_pair_preserving", "ペア保持")]:
    e = out["controls"][cname]
    vc = e["variance_comparison"]
    L += [f"## {label}", "",
          "### (1) 分散・帯間相関の比較", "",
          f"- 対照スタックSD (×10⁻⁴): {fmt(vc['control_stack_sd_x1e4'],2)}",
          f"- SD比 実測平均推定/対照スタック: "
          f"{fmt(vc['sd_ratio_real_over_control_stack'],3)}",
          f"- 分散比: {fmt(vc['var_ratio_real_over_control_stack'],3)}",
          f"- per-position SD比 実測/対照pooled: "
          f"{fmt(vc['per_position_sd_ratio_real_over_control_pooled'],3)}"]
    for nm, cc in (("実per-void vs 対照スタック",
                    vc["corr_real_pervoid_vs_control_stack"]),
                   ("実per-void vs 対照pooled",
                    vc["corr_real_pervoid_vs_control_pooled"]),
                   ("対照スタック vs 対照pooled",
                    vc["corr_control_stack_vs_control_pooled"])):
        L.append(f"- 相関 {nm}: 非対角平均 {cc['offdiag_mean_1']:.3f} vs "
                 f"{cc['offdiag_mean_2']:.3f}、平均|差| "
                 f"{cc['offdiag_mean_abs_diff']:.3f}、最大|差| "
                 f"{cc['offdiag_max_abs_diff']:.3f}、RMS差 "
                 f"{cc['offdiag_rms_diff']:.3f}")
    L.append(f"- 隣接帯相関 実: "
             f"{fmt(vc['corr_real_pervoid_vs_control_stack']['adjacent_band_corr_1'],2)}")
    L.append(f"- 隣接帯相関 対照スタック: "
             f"{fmt(vc['corr_real_pervoid_vs_control_stack']['adjacent_band_corr_2'],2)}")
    for mname, mlabel in (
            ("current_S_stack_x_1plus1over150", "現行 C=S_stack×(1+1/150)"),
            ("separated_real_mean_plus_S_stack_over150",
             "分離 C_sep=S/N+S_stack/150")):
        m = e["covariance_models"][mname]
        L += ["", f"#### {mlabel}", "",
              f"- 帯SD (×10⁻⁴): {fmt(m['sd_per_band_x1e4'],2)}"]
        if "sd_ratio_separated_over_current" in m:
            L.append(f"- SD比 分離/現行: "
                     f"{fmt(m['sd_ratio_separated_over_current'],3)}")
        for model in ("A_plus_const", "A_only"):
            L.append(f"- {model}: " + "；".join(
                f"{k} A {v['A']:.3f}±{v['A_formal_se_reference']:.3f}"
                for k, v in m[model].items()))
        jj = m["joint_A_centre_A_outer_shared_const"]
        L.append(f"- joint: A_centre {jj['A_centre']:.3f}"
                 f"±{jj['A_centre_formal_se']:.3f}、A_outer "
                 f"{jj['A_outer']:.3f}±{jj['A_outer_formal_se']:.3f}、"
                 f"差 {jj['A_centre_minus_A_outer']:.3f}"
                 f"±{jj['A_centre_minus_A_outer_formal_se']:.3f}、"
                 f"const {jj['const_x1e4']:.3f}"
                 f"±{jj['const_formal_se_x1e4']:.3f} ×10⁻⁴")
    sr = e["stack_resampling"]
    L += ["", "### (2) 150対照スタック再標本化", "",
          f"- bootstrap B={sr['B']} seed={sr['seed']}；"
          f"共分散対角比のSD（帯別）: "
          f"{fmt(sr['covariance_diag_ratio_to_original_per_band']['sd_of_ratio'],3)}",
          f"- 相関非対角のbootstrap SD 平均/最大: "
          f"{sr['correlation_offdiag_bootstrap_sd']['mean_over_pairs']:.3f} / "
          f"{sr['correlation_offdiag_bootstrap_sd']['max_over_pairs']:.3f}",
          f"- S_stack条件数 bootstrap median "
          f"{sr['S_stack_eigenvalue_bootstrap']['condition_number']['median']:.1f}"
          f" q05/q95 {sr['S_stack_eigenvalue_bootstrap']['condition_number']['q05_q16_q84_q95'][0]:.1f}/"
          f"{sr['S_stack_eigenvalue_bootstrap']['condition_number']['q05_q16_q84_q95'][3]:.1f}"]
    for mode, mlabel in (
            ("covariance_only_diff_fixed",
             "共分散のみ（diff固定＝共分散推定誤差の分離）"),
            ("covariance_plus_centre",
             "共分散＋対照中心（中心サンプリング含む）")):
        mm = sr["modes"][mode]
        L.append(f"- {mlabel}:")
        for k, v in mm.items():
            L.append(f"  - {k}: mean {v['mean']:.3f} sd {v['sd_ddof1']:.3f} "
                     f"median {v['median']:.3f} q05/q95 "
                     f"{v['q05_q16_q84_q95'][0]:.3f}/"
                     f"{v['q05_q16_q84_q95'][3]:.3f} "
                     f"min/max {v['min']:.3f}/{v['max']:.3f}")
    jk = sr["jackknife_delete_one_stack_covariance_only"]
    L.append("- jackknife（スタックdelete-one、共分散のみ）SE: "
             + "；".join(f"{k} {v['jackknife_se_wrt_stack_sampling']:.3f}"
                         for k, v in jk.items()))
    L += ["", "### (3) 行列安定性", ""]
    for mname in ("S_stack", "C_current", "C_separated"):
        s = e["matrix_stability"][mname]
        L.append(f"- {mname}: 固有値 min {s['min_eigenvalue']:.4g} "
                 f"max {s['max_eigenvalue']:.4g} (×10⁻⁴)²、条件数 "
                 f"{s['condition_number']:.2f}、正定値 "
                 f"{s['positive_definite_min_eig_gt_0']}、Cholesky "
                 f"{s['cholesky_succeeds']}、非対称性最大 "
                 f"{s['max_asymmetry']:.2e}")
        L.append(f"  - 固有値: {fmt(s['eigenvalues_x1e4_sq'],3)}")
    ch = e["matrix_stability"]["cholesky_vs_inverse_GLS"]
    L.append(f"- Cholesky vs 逆行列 GLS: all11 β最大差 "
             f"{ch['all11_max_abs_beta_diff']:.2e}、bcov最大差 "
             f"{ch['all11_max_abs_bcov_diff']:.2e}；joint β最大差 "
             f"{ch['joint_max_abs_beta_diff']:.2e}、bcov最大差 "
             f"{ch['joint_max_abs_bcov_diff']:.2e}")
    L.append("")
L += ["## ゲート", "",
      f"- 実測平均 vs v152 最大差 "
      f"{out['gates']['real_mean_vs_v152_max_abs_diff_x1e4']:.2e} ×10⁻⁴"]
for cname, label in [("abs_b_x_abs_beta_2d_stratified", "2次元層別"),
                     ("position_theta_pair_preserving", "ペア保持")]:
    g = out["gates"][cname]
    L.append(f"- {label}: diff vs v158 最大差 {g['diff_vs_v158_max_abs_x1e4']:.2e}"
             f" ×10⁻⁴、S_stack vs v158 最大差 "
             f"{g['S_stack_vs_v158_max_abs_x1e4_sq']:.2e} (×10⁻⁴)²、"
             f"A現行 v161 {g['A_all11_plus_const_current_vs_v160']['v161']:.6f}"
             f" vs v160 {g['A_all11_plus_const_current_vs_v160']['v160']:.6f}")
L += ["", "## 判定（数値は上表、解釈は最小限）", "",
      "- κ有意度・共通振幅Aの確定は引き続き出さない。",
      "- 実測側分散の内部推定は独立仮定に基づくため、現行仮定の"
      "完全な検証ではない。分離モデルとの差は上表のとおり。", ""]
(BH / "v161_checks.md").write_text("\n".join(L))
print("\n".join(L))
