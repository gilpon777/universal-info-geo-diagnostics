#!/usr/bin/env python3
"""v169: (A) mask-boundary smoothing-leakage test (ChatGPT v164-167 A)
and (B) BOSS 1228 all-void NSIDE4096 coverage (ChatGPT v164-167 C).

No sharing, no kappa significance, frozen rules v4 / 13 labels
unchanged. Formal errors reference only; no p/sigma conversion.
PR4 is 2018-like MV, not noise-independent of PR3.

Part A definitions fixed before computing: identical fixed design to
v164 (441 voids, comoving theta, 11 bands, NSIDE256 pixel-centre
means, maps alm(dat-mf,lmax1024)->512->0.5deg smoothing->ud256,
same 2 controls x150 same seeds, diff, current/separated covariance,
original v158 shape + masked-recomputed injection shape).
Variants: unmasked_finite, common_t0p99 (v164 primary), and common
mask eroded by 0.5/0.75/1.0 deg: an NSIDE256 pixel is valid iff it
is in common_t0p99 AND its centre is > r from every invalid
NSIDE2048 common-mask pixel centre (exact nearest-invalid distance
via KD-tree on unit sphere). Same valid set for PR3/PR4/injection/
real/all controls within a variant. Primary readout: A+const
bands0-6 (0-1.8theta) and all11, diff profile, coverage; stability
across erosion radii tests whether 0.5deg smoothing leakage across
the mask boundary moves the result. Also mean kappa vs distance
from mask boundary (inside) recorded.

Part B definitions: BOSS Mao2017 quality-cut 1228, theta=atan(Reff/Dc)
as v166, ACT mask4096 >=0.99 valid, pixel-centre band assignment at
NSIDE4096 for ALL 1228 voids (no candidate restriction), 11 bands.
Pixel-centre and area-weighted (identical at 4096 by construction:
valid is binary at native resolution) recorded; selections
bands0-6>=0.9, all11>=0.9, all11>=0.5 with IDs, compared with
v166 1024/4096-candidate counts. No kappa read in Part B.
"""
from __future__ import annotations
import ctypes, hashlib, json, subprocess, tempfile, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.cosmology import Planck18
from astropy.io import fits
from scipy.spatial import cKDTree

BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
PR4_DIR = DATA / "planck_pr4_lensing"
H = 0.674
EDGES11 = [0.0, 0.125, 0.25, 0.375, 0.5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0]
BANDS = [(20, 30), (30, 45), (45, 60), (60, 90)]
EBANDS = [(0, 20), (20, 40), (40, 60), (60, 90)]
t_start = time.time()

# ================= Part A =================
vraw = np.loadtxt(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_xyz, v_z = vraw[:, 0:3], vraw[:, 3]
v_ra, v_dec, v_rad = vraw[:, 4], vraw[:, 5], vraw[:, 6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_gal = SkyCoord(ra=v_ra * u.deg, dec=v_dec * u.deg).galactic
sel = (v_z > 0.02) & (v_z < 0.114) & (v_rad >= 12.0) & (np.abs(v_gal.b.deg) > 20.0)
lon, lat = v_gal.l.deg[sel], v_gal.b.deg[sel]
zz = v_z[sel]; Rv = v_rad[sel] / H; Dc = v_dc[sel] / H
TH = np.degrees(np.arctan2(Rv, Dc)); N = int(sel.sum())
assert N == 441
void_ecl = np.abs(SkyCoord(l=lon * u.deg, b=lat * u.deg, frame="galactic")
                  .barycentrictrueecliptic.lat.deg)
gal = np.loadtxt(DATA / "V2_nsa_v1_0_1_gal.txt", skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
g_ecl = np.abs(SkyCoord(l=gl * u.deg, b=gb * u.deg, frame="galactic")
               .barycentrictrueecliptic.lat.deg)
print("A: N voids", N, "pool", len(gl), flush=True)


def trunc_alm(alm, lmax=1024):
    alm = alm.astype(np.complex128)
    lmax0 = hp.Alm.getlmax(len(alm)); ls, ms = hp.Alm.getlm(lmax)
    return alm[hp.Alm.getidx(lmax0, ls, ms)]


def kappa256_from_alm(alm):
    m512 = hp.alm2map(trunc_alm(alm, 1024), 512)
    sm = hp.smoothing(m512, fwhm=np.deg2rad(0.5), lmax=1535)
    return np.ascontiguousarray(hp.ud_grade(sm, 256), dtype=np.float64)


pr3_alm = (hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits").astype(np.complex128)
           - hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits").astype(np.complex128))
pr4_alm = (hp.read_alm(PR4_DIR / "PR4_variations/PR42018like_klm_dat_MV.fits").astype(np.complex128)
           - hp.read_alm(PR4_DIR / "PR4_variations/PR42018like_klm_mf_MV.fits").astype(np.complex128))
k_pr3 = kappa256_from_alm(pr3_alm); k_pr4 = kappa256_from_alm(pr4_alm)
del pr3_alm, pr4_alm

PROF_R = np.array([0.0, 0.5, 0.8, 0.95, 1.07, 1.25, 1.6, 2.0])
PROF_G = np.array([0.007, 0.05, 0.25, 0.70, 1.55, 1.15, 1.02, 1.00])


def delta_of(x):
    return np.interp(x, PROF_R, PROF_G, left=PROF_G[0], right=1.0) - 1.0


def los_int(b, n=800):
    lmax_ = np.sqrt(max(4.0 - b * b, 0.0))
    if lmax_ == 0: return 0.0
    ls = np.linspace(-lmax_, lmax_, n)
    return np.trapezoid(delta_of(np.sqrt(b * b + ls * ls)), ls)


_BTAB = np.linspace(0.0, 2.0, 801)
_LTAB = np.array([los_int(b) for b in _BTAB])
H0 = Planck18.H0.value; Om = Planck18.Om0; c_light = 299792.458
chi_s = Planck18.comoving_distance(1100).value
pref = 1.5 * Om * (H0 / c_light) ** 2 * (1 + zz) * Dc * (1 - Dc / chi_s) * Rv
VEC512 = np.array(hp.pix2vec(512, np.arange(hp.nside2npix(512)))).T
inj512 = np.zeros(hp.nside2npix(512))
for k in range(N):
    c = hp.ang2vec(np.deg2rad(90.0 - lat[k]), np.deg2rad(lon[k]))
    pix = hp.query_disc(512, c, np.deg2rad(2.0 * TH[k]), inclusive=True)
    cosang = np.clip(VEC512[pix] @ c, -1.0, 1.0)
    x = np.degrees(np.arccos(cosang)) / TH[k]
    inj512[pix] += pref[k] * np.interp(x, _BTAB, _LTAB, left=_LTAB[0], right=0.0)
k_inj = np.ascontiguousarray(
    hp.ud_grade(hp.smoothing(inj512, fwhm=np.deg2rad(0.5), lmax=1535), 256),
    dtype=np.float64)
del VEC512, inj512
print("A: injection built", round(time.time() - t_start, 1), flush=True)

pr3_mask2048 = hp.read_map(DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz").astype(float)
pr4_mask2048 = hp.read_map(PR4_DIR / "PR4_variations/mask.fits.gz").astype(float)
common2048 = (pr3_mask2048 > 0.5) & (pr4_mask2048 > 0.5)
pr3_cov256 = hp.ud_grade(pr3_mask2048, 256)
pr4_cov256 = hp.ud_grade(pr4_mask2048, 256)
del pr3_mask2048, pr4_mask2048
finite_both = (np.isfinite(k_pr3) & (k_pr3 > -1e20) & np.isfinite(k_pr4)
               & (k_pr4 > -1e20) & np.isfinite(k_inj))
common256 = finite_both & (pr3_cov256 >= 0.99) & (pr4_cov256 >= 0.99)

# distance from each NSIDE256 pixel centre to nearest invalid 2048 centre
inv_pix = np.where(~common2048)[0]
inv_vec = np.array(hp.pix2vec(2048, inv_pix)).T
tree = cKDTree(inv_vec)
vec256_all = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
chord, _ = tree.query(vec256_all, workers=4)
dist_deg = np.degrees(2.0 * np.arcsin(np.clip(chord / 2.0, 0, 1)))
del inv_vec, tree, chord, common2048
print("A: boundary distances done", round(time.time() - t_start, 1), flush=True)

VARIANTS = [("unmasked_finite", finite_both),
            ("common_t0p99", common256),
            ("common_erode0p5deg", common256 & (dist_deg > 0.5)),
            ("common_erode0p75deg", common256 & (dist_deg > 0.75)),
            ("common_erode1p0deg", common256 & (dist_deg > 1.0))]
# nestedness assert (input ledger proof)
for i in range(2, len(VARIANTS)):
    assert not np.any(VARIANTS[i][1] & ~VARIANTS[i - 1][1])
assert not np.any(VARIANTS[1][1] & ~VARIANTS[0][1])
NV = len(VARIANTS)
MAPS = [("planck_pr3_mv", k_pr3), ("planck_pr4_2018like_mv", k_pr4),
        ("injection441", k_inj)]
NM = len(MAPS)

# kappa vs boundary distance (inside common mask)
dist_bins = [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0),
             (1.0, 1.5), (1.5, 2.5), (2.5, 5.0), (5.0, 180.0)]
kappa_vs_dist = {}
for mname, kmap in MAPS[:2]:
    rows = []
    for a, b in dist_bins:
        m = common256 & (dist_deg > a) & (dist_deg <= b)
        x = kmap[m] * 1e4
        rows.append({"dist_deg_range": [a, b], "n_pix256": int(m.sum()),
                     "mean_x1e4": float(x.mean()) if len(x) else None,
                     "sd_x1e4": float(x.std()) if len(x) else None})
    m = ~common256 & finite_both
    x = kmap[m] * 1e4
    kappa_vs_dist[mname] = {"inside_by_dist": rows,
                            "outside_common": {"n_pix256": int(m.sum()),
                                               "mean_x1e4": float(x.mean()),
                                               "sd_x1e4": float(x.std())}}

# controls: same draws/seeds as v162/v164
void_2d = [[int(np.sum((np.abs(lat) >= a) & (np.abs(lat) < b)
                        & (void_ecl >= c) & (void_ecl < d)))
            for c, d in EBANDS] for a, b in BANDS]
rng3 = np.random.default_rng(20261215)


def draw_2d():
    lo_all, la_all, th_all = [], [], []
    for i, (a, b) in enumerate(BANDS):
        for j, (c, d) in enumerate(EBANDS):
            nv = void_2d[i][j]
            if nv == 0: continue
            pool_ix = np.where((np.abs(gb) >= a) & (np.abs(gb) < b)
                               & (g_ecl >= c) & (g_ecl < d))[0]
            ix = rng3.choice(pool_ix, nv, replace=True)
            th_pool = TH[(np.abs(lat) >= a) & (np.abs(lat) < b)
                         & (void_ecl >= c) & (void_ecl < d)]
            lo_all.append(gl[ix]); la_all.append(gb[ix])
            th_all.append(rng3.choice(th_pool, nv, replace=True))
    return np.concatenate(lo_all), np.concatenate(la_all), np.concatenate(th_all)


def cell_of(absb, absecl):
    i = next(i for i, (a, b) in enumerate(BANDS) if a <= absb < b)
    j = next(j for j, (c, d) in enumerate(EBANDS) if c <= absecl < d)
    return i, j


void_cell = [cell_of(abs(lat[k]), void_ecl[k]) for k in range(N)]
cell_pool = {(i, j): np.where((np.abs(gb) >= a) & (np.abs(gb) < b)
                              & (g_ecl >= c) & (g_ecl < d))[0]
             for i, (a, b) in enumerate(BANDS) for j, (c, d) in enumerate(EBANDS)}
rng_pair = np.random.default_rng(20261221)


def draw_pair():
    lo_all = np.empty(N); la_all = np.empty(N)
    for k in range(N):
        pool_ix = cell_pool[void_cell[k]]
        ix = pool_ix[rng_pair.integers(0, len(pool_ix))]
        lo_all[k] = gl[ix]; la_all[k] = gb[ix]
    return lo_all, la_all, TH.copy()


CONTROLS = [("abs_b_x_abs_beta_2d_stratified", [draw_2d() for _ in range(150)]),
            ("position_theta_pair_preserving", [draw_pair() for _ in range(150)])]

# C ring kernel (same as v164, NV/NM substituted)
VEC256 = np.ascontiguousarray(vec256_all, dtype=np.float64)
_theta_pix, _phi_pix = hp.pix2ang(256, np.arange(hp.nside2npix(256)))
_ring_start = [0]
for _i in range(1, len(_theta_pix)):
    if _theta_pix[_i] != _theta_pix[_i - 1]:
        _ring_start.append(_i)
_ring_start.append(len(_theta_pix))
RING_START = np.ascontiguousarray(_ring_start, dtype=np.int64)
NRING = len(RING_START) - 1
RING_Z = np.ascontiguousarray(np.cos(_theta_pix[RING_START[:-1]]), dtype=np.float64)
RING_PHI0 = np.ascontiguousarray(_phi_pix[RING_START[:-1]], dtype=np.float64)
RING_DPHI = np.ascontiguousarray(
    2.0 * np.pi / (RING_START[1:] - RING_START[:-1]).astype(np.float64), dtype=np.float64)
_src = r"""
#include <stdint.h>
#include <string.h>
#include <math.h>
#define NB 11
#define NV NVVAL
#define NM NMVAL
static void accum(double vsum[32][NM][NB], double vc[32][NB],
                  double* tcnt, int64_t p, double ca, const double* ce,
                  const double* maps, const uint8_t* bits) {
  if (ca < ce[NB-1]) return;
  int lo = 0, hi = NB - 1;
  while (lo < hi) { int mid = (lo + hi) / 2;
    if (ca >= ce[mid]) hi = mid; else lo = mid + 1; }
  int b = lo; tcnt[b] += 1.0;
  int cat = bits[p]; vc[cat][b] += 1.0;
  for (int m=0;m<NM;m++) vsum[cat][m][b] += maps[m*NPIXVAL + p];
}
void measure_ring(double cx, double cy, double cz,
             const double* ce, const double* vec,
             const double* maps, const uint8_t* bits,
             const int64_t* ring_start, const double* ring_z,
             const double* ring_phi0, const double* ring_dphi,
             int64_t nring, double* bm, double* vcnt, double* tcnt) {
  double vsum[32][NM][NB]; double vc[32][NB];
  memset(vsum, 0, sizeof(vsum)); memset(vc, 0, sizeof(vc));
  double cosR = ce[NB-1];
  double sc = sqrt(cx*cx + cy*cy);
  double phi_c = atan2(cy, cx);
  for (int64_t r=0;r<nring;r++) {
    int64_t start = ring_start[r];
    int64_t np = ring_start[r+1] - start;
    double zr = ring_z[r];
    double sr = sqrt(1.0 - zr*zr);
    double A = cz * zr, B = sc * sr;
    int64_t i0, cnt;
    if (A - B >= cosR) { i0 = 0; cnt = np; }
    else if (A + B < cosR) { continue; }
    else {
      double ratio = (cosR - A) / B;
      if (ratio < -1.0) ratio = -1.0;
      if (ratio > 1.0) ratio = 1.0;
      double dphi_max = acos(ratio);
      double dphi = ring_dphi[r];
      double rel = (phi_c - ring_phi0[r]) / dphi;
      double half = dphi_max / dphi;
      i0 = (int64_t)floor(rel - half) - 1;
      int64_t i1 = (int64_t)ceil(rel + half) + 1;
      cnt = i1 - i0 + 1;
      if (cnt > np) { i0 = 0; cnt = np; }
    }
    for (int64_t k=0;k<cnt;k++) {
      int64_t ii = (i0 + k) % np; if (ii < 0) ii += np;
      int64_t p = start + ii;
      double ca = vec[3*p]*cx + vec[3*p+1]*cy + vec[3*p+2]*cz;
      accum(vsum, vc, tcnt, p, ca, ce, maps, bits);
    }
  }
  for (int v=0;v<NV;v++) {
    double cnt[NB] = {0}; double sum[NM][NB] = {{0}};
    for (int cat=0;cat<32;cat++) if (cat & (1 << v)) {
      for (int i=0;i<NB;i++) { cnt[i] += vc[cat][i];
        for (int m=0;m<NM;m++) sum[m][i] += vsum[cat][m][i]; }
    }
    for (int i=0;i<NB;i++) vcnt[v*NB+i] = cnt[i];
    for (int m=0;m<NM;m++)
      for (int i=0;i<NB;i++)
        bm[(v*NM+m)*NB+i] = cnt[i]>0 ? sum[m][i]/cnt[i] : 0.0/0.0;
  }
}
""".replace("NVVAL", str(NV)).replace("NMVAL", str(NM)).replace(
    "NPIXVAL", str(hp.nside2npix(256)))
_tmp = Path(tempfile.mkdtemp())
(_tmp / "k.c").write_text(_src)
subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(_tmp / "k.c"),
                "-o", str(_tmp / "k.so")], check=True)
_lib = ctypes.CDLL(str(_tmp / "k.so"))
_lib.measure_ring.argtypes = ([ctypes.c_double] * 3 + [ctypes.c_void_p] * 8
                              + [ctypes.c_int64] + [ctypes.c_void_p] * 3)
_lib.measure_ring.restype = None
MAPS_C = np.ascontiguousarray(np.stack([m for _, m in MAPS]), dtype=np.float64)
BITS_C = np.ascontiguousarray(
    sum(v.astype(np.uint8) << i for i, (_, v) in enumerate(VARIANTS)), dtype=np.uint8)


def measure_centre(lo, la, th):
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    bm = np.empty(NV * NM * 11); vc = np.empty(NV * 11); tc = np.zeros(11)
    ce = np.ascontiguousarray(np.cos(np.deg2rad(np.array(EDGES11[1:]) * th)),
                              dtype=np.float64)
    _lib.measure_ring(float(c[0]), float(c[1]), float(c[2]), ce.ctypes.data,
                      VEC256.ctypes.data, MAPS_C.ctypes.data, BITS_C.ctypes.data,
                      RING_START.ctypes.data, RING_Z.ctypes.data,
                      RING_PHI0.ctypes.data, RING_DPHI.ctypes.data, NRING,
                      bm.ctypes.data, vc.ctypes.data, tc.ctypes.data)
    return bm.reshape(NV, NM, 11), vc.reshape(NV, 11), tc


def measure_stack(args):
    lons, lats, ths = args
    bm = np.empty((len(lons), NV, NM, 11)); vc = np.empty((len(lons), NV, 11))
    tc = np.empty((len(lons), 11))
    for i in range(len(lons)):
        bm[i], vc[i], tc[i] = measure_centre(float(lons[i]), float(lats[i]),
                                             float(ths[i]))
    return bm, vc, tc


with Pool(4) as pool:
    real_bm, real_vc, real_tc = pool.map(measure_stack, [(lon, lat, TH)])[0]
    ctrl_raw = {}
    for cname, tasks in CONTROLS:
        ctrl_raw[cname] = pool.map(measure_stack, tasks)
        print("A:", cname, "measured", round(time.time() - t_start, 1), flush=True)


def gls(diff, shape, cov, subset):
    d = diff[subset]; s = shape[subset]
    X = np.stack([s, np.ones(len(s))], axis=1)
    C = cov[np.ix_(subset, subset)]; Ci = np.linalg.inv(C)
    bcov = np.linalg.inv(X.T @ Ci @ X); beta = bcov @ (X.T @ Ci @ d)
    return {"A": float(beta[0]), "A_formal_se_reference": float(np.sqrt(bcov[0, 0])),
            "const_x1e4": float(beta[1])}


def joint_fit(diff, shape, cov):
    sc = shape.copy(); sc[4:] = 0.0
    so = shape.copy(); so[:4] = 0.0
    X = np.stack([sc, so, np.ones(11)], axis=1)
    Ci = np.linalg.inv(cov); bcov = np.linalg.inv(X.T @ Ci @ X)
    beta = bcov @ (X.T @ Ci @ diff); v = np.array([1.0, -1.0, 0.0])
    return {"A_centre": float(beta[0]), "A_outer": float(beta[1]),
            "const_x1e4": float(beta[2]),
            "A_centre_minus_A_outer": float(v @ beta),
            "A_centre_minus_A_outer_formal_se": float(np.sqrt(v @ bcov @ v))}


def s_real_mean_pairwise(bm_x1e4):
    S = np.empty((11, 11)); npair = np.empty((11, 11), dtype=int)
    for i in range(11):
        for j in range(11):
            ok = np.isfinite(bm_x1e4[:, i]) & np.isfinite(bm_x1e4[:, j])
            npair[i, j] = int(ok.sum())
            xi = bm_x1e4[ok, i] - bm_x1e4[ok, i].mean()
            xj = bm_x1e4[ok, j] - bm_x1e4[ok, j].mean()
            S[i, j] = float(xi @ xj) / (ok.sum() - 1) / ok.sum()
    return S, npair


v158 = json.loads((BH / "v158_checks.json").read_text())
v164 = json.loads((BH / "v164_checks.json").read_text())
shape_orig = {cname: np.array(
    v158["controls"][cname]["schemes"]["unweighted"]["expected_diff_x1e4"])
    for cname, _ in CONTROLS}
CUR = "current_S_stack_x_1plus1over150"
SEP = "separated_pairwise_real_mean_plus_S_stack_over150"

results = {}
for vi, (vname, valid) in enumerate(VARIANTS):
    cov_frac = np.where(real_tc > 0, real_vc[:, vi] / np.maximum(real_tc, 1), 0.0)
    pix_centre = hp.ang2pix(256, np.deg2rad(90 - lat), np.deg2rad(lon))
    vent = {"fsky_valid256": float(valid.mean()),
            "n_valid256": int(valid.sum()),
            "real_coverage": {
                "mean_band_coverage": cov_frac.mean(axis=0).tolist(),
                "n_voids_centre_valid": int(valid[pix_centre].sum()),
                "n_voids_any_empty_band": int((real_vc[:, vi] == 0).any(axis=1).sum()),
                "n_finite_per_band": np.isfinite(real_bm[:, vi, 0]).sum(axis=0).astype(int).tolist()},
            "maps": {}}
    for mi, (mname, _) in enumerate(MAPS[:2]):
        real_mean = np.nanmean(real_bm[:, vi, mi], axis=0) * 1e4
        S_real, npair = s_real_mean_pairwise(real_bm[:, vi, mi] * 1e4)
        ment = {"real_mean_x1e4": real_mean.tolist(), "controls": {}}
        for cname, _ in CONTROLS:
            stacks = np.array([np.nanmean(r[0][:, vi, mi], axis=0)
                               for r in ctrl_raw[cname]]) * 1e4
            stacks_inj = np.array([np.nanmean(r[0][:, vi, 2], axis=0)
                                   for r in ctrl_raw[cname]]) * 1e4
            ctrl_vc = np.array([r[1][:, vi] for r in ctrl_raw[cname]])
            ctrl_tc = np.array([r[2] for r in ctrl_raw[cname]])
            ctrl_cov = np.where(ctrl_tc > 0, ctrl_vc / np.maximum(ctrl_tc, 1), 0.0)
            centre = stacks.mean(axis=0); diff = real_mean - centre
            shape_masked = (np.nanmean(real_bm[:, vi, 2], axis=0) * 1e4
                            - stacks_inj.mean(axis=0))
            S_stack = np.cov(stacks.T)
            covs = {CUR: S_stack * (1.0 + 1.0 / 150.0),
                    SEP: S_real + S_stack / 150.0}
            cent = {"control_centre_x1e4": centre.tolist(),
                    "diff_x1e4": diff.tolist(),
                    "shape_masked_recomputed_x1e4": shape_masked.tolist(),
                    "control_mean_band_coverage": ctrl_cov.mean(axis=(0, 1)).tolist(),
                    "shapes": {}}
            for sname, shape in (("original_v158", shape_orig[cname]),
                                 ("masked_recomputed", shape_masked)):
                cent["shapes"][sname] = {}
                for cm, C in covs.items():
                    cent["shapes"][sname][cm] = {
                        "A_plus_const_bands0_6": gls(diff, shape, C, list(range(7))),
                        "A_plus_const_all11": gls(diff, shape, C, list(range(11))),
                        "joint": joint_fit(diff, shape, C)}
            ment["controls"][cname] = cent
            a = cent["shapes"]["original_v158"]
            print(vname, mname, cname, "diff", np.round(diff, 2),
                  "A7 cur/sep", round(a[CUR]["A_plus_const_bands0_6"]["A"], 3),
                  round(a[SEP]["A_plus_const_bands0_6"]["A"], 3),
                  "A11 cur/sep", round(a[CUR]["A_plus_const_all11"]["A"], 3),
                  round(a[SEP]["A_plus_const_all11"]["A"], 3), flush=True)
        vent["maps"][mname] = ment
    results[vname] = vent

# gates vs v164 (unmasked + common_t0p99)
gates = {}
for vname in ("unmasked_finite", "common_t0p99"):
    for mname in ("planck_pr3_mv", "planck_pr4_2018like_mv"):
        for cname, _ in CONTROLS:
            new = results[vname]["maps"][mname]["controls"][cname]
            old = v164["variants"][vname]["maps"][mname]["controls"][cname]
            gates[f"{vname}|{mname}|{cname}"] = {
                "max_abs_diff_delta_x1e4": float(np.max(np.abs(
                    np.array(new["diff_x1e4"]) - np.array(old["diff_x1e4"])))),
                "A11_current_new": new["shapes"]["original_v158"][CUR]["A_plus_const_all11"]["A"],
                "A11_current_v164": old["shapes"]["original_v158"][CUR]["A_plus_const"]["all11"]["A"]}
print("gates max", max(g["max_abs_diff_delta_x1e4"] for g in gates.values()), flush=True)
del real_bm, ctrl_raw, MAPS_C

# ================= Part B: BOSS all 1228 at NSIDE4096 =================
MRT = DATA / "boss_voids/mao2017_mrt.txt"
MASK4096 = DATA / "act_dr6_lensing_v1/mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits"
rows = []
for line in MRT.read_text().splitlines():
    p = line.split()
    if len(p) == 14 and p[0] in ("CMASS", "LOWZ"):
        rows.append((f"{p[0]} {p[1]}", int(p[2]), float(p[3]), float(p[4]),
                     float(p[5]), float(p[8])))
assert len(rows) == 1228
b_sample = [r[0] for r in rows]; b_id = [r[1] for r in rows]
b_ra = np.array([r[2] for r in rows]); b_dec = np.array([r[3] for r in rows])
b_z = np.array([r[4] for r in rows]); b_reff = np.array([r[5] for r in rows])
zzg = np.linspace(0, 1.0, 20001)
Ez = np.sqrt(0.315 * (1 + zzg) ** 3 + 0.685)
Dc_grid = 2997.92458 * np.concatenate([[0], np.cumsum(
    0.5 * (1 / Ez[1:] + 1 / Ez[:-1]) * np.diff(zzg))])
b_dc = np.interp(b_z, zzg, Dc_grid)
b_theta = np.degrees(np.arctan(b_reff / b_dc))

npix4096 = hp.nside2npix(4096)
valid4096 = np.zeros(npix4096, dtype=np.uint8)
with fits.open(MASK4096, memmap=True) as hdul:
    flat = hdul[1].data["T"].reshape(-1)
    assert flat.size == npix4096
    CH = 8_000_000
    for s in range(0, npix4096, CH):
        vals = np.asarray(flat[s:s + CH], dtype=np.float64)
        valid4096[s:s + CH] = (vals >= 0.99).astype(np.uint8)
print("B: valid4096 loaded, fsky", float(valid4096.mean()),
      round(time.time() - t_start, 1), flush=True)

# ring geometry at 4096 (no per-pixel vec storage)
_th4096, _ph4096 = hp.pix2ang(4096, np.arange(npix4096))
_rs = [0]
# theta changes only at ring boundaries; find via diff on chunked array
_d = np.where(np.diff(_th4096) != 0)[0] + 1
RING_START4 = np.ascontiguousarray(np.concatenate([[0], _d, [npix4096]]),
                                   dtype=np.int64)
NRING4 = len(RING_START4) - 1
assert NRING4 == 4 * 4096 - 1, NRING4
RING_Z4 = np.ascontiguousarray(np.cos(_th4096[RING_START4[:-1]]), dtype=np.float64)
RING_PHI04 = np.ascontiguousarray(_ph4096[RING_START4[:-1]], dtype=np.float64)
RING_DPHI4 = np.ascontiguousarray(
    2.0 * np.pi / (RING_START4[1:] - RING_START4[:-1]).astype(np.float64),
    dtype=np.float64)
del _th4096, _ph4096, _d

_src4 = r"""
#include <stdint.h>
#include <math.h>
#define NB 11
void measure4096(double cx, double cy, double cz, const double* ce,
             const uint8_t* valid,
             const int64_t* ring_start, const double* ring_z,
             const double* ring_phi0, const double* ring_dphi,
             int64_t nring, double* tcnt, double* vcnt) {
  for (int i=0;i<NB;i++) tcnt[i]=vcnt[i]=0.0;
  double cosR = ce[NB-1];
  double sc = sqrt(cx*cx + cy*cy);
  double phi_c = atan2(cy, cx);
  for (int64_t r=0;r<nring;r++) {
    int64_t start = ring_start[r];
    int64_t np = ring_start[r+1] - start;
    double zr = ring_z[r];
    double sr = sqrt(1.0 - zr*zr);
    double A = cz * zr, B = sc * sr;
    int64_t i0, cnt;
    if (A - B >= cosR) { i0 = 0; cnt = np; }
    else if (A + B < cosR) { continue; }
    else {
      double ratio = (cosR - A) / B;
      if (ratio < -1.0) ratio = -1.0;
      if (ratio > 1.0) ratio = 1.0;
      double dphi = ring_dphi[r];
      double rel = (phi_c - ring_phi0[r]) / dphi;
      double half = acos(ratio) / dphi;
      i0 = (int64_t)floor(rel - half) - 1;
      int64_t i1 = (int64_t)ceil(rel + half) + 1;
      cnt = i1 - i0 + 1;
      if (cnt > np) { i0 = 0; cnt = np; }
    }
    double dphi = ring_dphi[r];
    double phi = ring_phi0[r] + (double)i0 * dphi;
    double cphi = cos(phi), sphi = sin(phi);
    double cd = cos(dphi), sd = sin(dphi);
    for (int64_t k=0;k<cnt;k++) {
      int64_t ii = (i0 + k) % np; if (ii < 0) ii += np;
      double ca = A + B * (cphi * (cx/sc) + sphi * (cy/sc));
      if (ca >= cosR) {
        int lo = 0, hi = NB - 1;
        while (lo < hi) { int mid = (lo + hi) / 2;
          if (ca >= ce[mid]) hi = mid; else lo = mid + 1; }
        tcnt[lo] += 1.0;
        if (valid[start + ii]) vcnt[lo] += 1.0;
      }
      double nc = cphi * cd - sphi * sd;
      sphi = sphi * cd + cphi * sd; cphi = nc;
      if ((k & 8191) == 8191) { double nrm = sqrt(cphi*cphi+sphi*sphi);
        cphi /= nrm; sphi /= nrm; }
    }
  }
}
"""
(_tmp / "k4.c").write_text(_src4)
subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(_tmp / "k4.c"),
                "-o", str(_tmp / "k4.so")], check=True)
_lib4 = ctypes.CDLL(str(_tmp / "k4.so"))
_lib4.measure4096.argtypes = ([ctypes.c_double] * 3 + [ctypes.c_void_p] * 6
                              + [ctypes.c_int64] + [ctypes.c_void_p] * 2)
_lib4.measure4096.restype = None
VALID4_C = np.ascontiguousarray(valid4096)


def boss_one(i):
    c = hp.ang2vec(np.deg2rad(90 - b_dec[i]), np.deg2rad(b_ra[i]))
    ce = np.ascontiguousarray(
        np.cos(np.deg2rad(np.array(EDGES11[1:]) * b_theta[i])), dtype=np.float64)
    t = np.zeros(11); v = np.zeros(11)
    _lib4.measure4096(float(c[0]), float(c[1]), float(c[2]), ce.ctypes.data,
                      VALID4_C.ctypes.data, RING_START4.ctypes.data,
                      RING_Z4.ctypes.data, RING_PHI04.ctypes.data,
                      RING_DPHI4.ctypes.data, NRING4,
                      t.ctypes.data, v.ctypes.data)
    return t, v


# validate ring kernel vs query_disc on 3 voids (exact counts)
for i in (0, 500, 1227):
    t, v = boss_one(i)
    c = hp.ang2vec(np.deg2rad(90 - b_dec[i]), np.deg2rad(b_ra[i]))
    pix = hp.query_disc(4096, c, np.deg2rad(7.0 * b_theta[i]), inclusive=True)
    thp, php = hp.pix2ang(4096, pix)
    ca = (np.cos(thp) * c[2] + np.sin(thp) * (np.cos(php) * c[0] + np.sin(php) * c[1]))
    ce = np.cos(np.deg2rad(np.array(EDGES11[1:]) * b_theta[i]))
    band = np.searchsorted(-ce, -ca)
    m = band < 11
    t_ref = np.bincount(band[m], minlength=11).astype(float)
    v_ref = np.bincount(band[m], weights=valid4096[pix[m]].astype(float),
                         minlength=11)
    assert np.array_equal(t, t_ref) and np.array_equal(v, v_ref), (i, t, t_ref)
print("B: ring kernel exact vs query_disc on 3 voids", flush=True)

with Pool(4) as pool:
    boss_res = pool.map(boss_one, range(len(rows)), chunksize=8)
print("B: all 1228 done", round(time.time() - t_start, 1), flush=True)
b_tcnt = np.array([r[0] for r in boss_res]); b_vcnt = np.array([r[1] for r in boss_res])
b_cov = np.divide(b_vcnt, b_tcnt, out=np.zeros_like(b_vcnt), where=b_tcnt > 0)
pix_c4 = hp.ang2pix(4096, np.deg2rad(90 - b_dec), np.deg2rad(b_ra))
centre_valid4 = valid4096[pix_c4].astype(bool)

def sel_ids(mask):
    return [{"sample": b_sample[i], "id": int(b_id[i])}
            for i in np.where(mask)[0]]

sel06 = b_cov[:, :7].min(1) >= 0.9
sel11 = b_cov.min(1) >= 0.9
sel11_50 = b_cov.min(1) >= 0.5
sel_centre4 = b_cov[:, :4].min(1) >= 0.9
v166 = json.loads((BH / "v166_checks.json").read_text())
boss_out = {
    "n_voids": 1228,
    "n_centre_valid": int(centre_valid4.sum()),
    "n_centre_bands0_3_ge_0p9": int(sel_centre4.sum()),
    "n_bands0_6_ge_0p9": int(sel06.sum()),
    "n_all11_ge_0p9": int(sel11.sum()),
    "n_all11_ge_0p5": int(sel11_50.sum()),
    "ids_bands0_6_ge_0p9": sel_ids(sel06),
    "ids_all11_ge_0p9": sel_ids(sel11),
    "ids_all11_ge_0p5": sel_ids(sel11_50),
    "mean_band_coverage": b_cov.mean(0).tolist(),
    "band_pixel_count_median": np.median(b_tcnt, 0).tolist(),
    "per_void_coverage": b_cov.tolist(),
    "per_void_sample": b_sample, "per_void_id": [int(x) for x in b_id],
    "per_void_theta_deg": b_theta.tolist(),
    "v166_comparison": {
        "nside1024_bands0_6": v166["per_nside"]["1024"]["n_bands0_6_ge_0p9"],
        "nside1024_all11": v166["per_nside"]["1024"]["n_all11_ge_0p9"],
        "nside1024_all11_ge_0p5": v166["per_nside"]["1024"]["n_all11_ge_0p5"],
        "nside4096_candidate_bands0_6": v166["nside4096_candidates"]["n_bands0_6_ge_0p9_at_4096"],
        "nside4096_candidate_all11": v166["nside4096_candidates"]["n_all11_ge_0p9_at_4096"]},
    "note": "all 1228 evaluated at native 4096; pixel-centre = area-weighted "
            "at native resolution (binary valid)"}
print("B counts centre/06/11/11@50:",
      boss_out["n_centre_valid"], boss_out["n_bands0_6_ge_0p9"],
      boss_out["n_all11_ge_0p9"], boss_out["n_all11_ge_0p5"], flush=True)

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()

out = {"date": "2026-12-17", "version": "v169",
       "note": "mask-boundary erosion leakage test + BOSS all-1228 NSIDE4096 "
               "coverage (ChatGPT v164-167 A/C); formal SE reference only; "
               "no kappa significance; frozen rules/labels unchanged; "
               "PR4 2018-like MV not noise-independent",
       "band_edges_r_over_theta": EDGES11,
       "partA_definitions": {
           "erosion": "NSIDE256 pixel valid iff common_t0p99 and centre "
                      "distance to nearest invalid NSIDE2048 common-mask "
                      "pixel centre > r deg (r=0.5/0.75/1.0)",
           "primary_readout": "A+const bands0-6 and all11, original shape; "
                              "masked-recomputed shape also recorded"},
       "gates_vs_v164": gates,
       "kappa_vs_boundary_distance": kappa_vs_dist,
       "variants": results,
       "partB_boss4096": boss_out,
       "provenance": {"act_mask4096_sha256": sha256(MASK4096),
                      "boss_mrt_sha256": sha256(MRT)}}
json.dump(out, open(BH / "v169_checks.json", "w"), indent=1)


def fmt(v, nd=2):
    return "/".join(f"{x:.{nd}f}" for x in v)


lines = ["# v169: マスク境界の平滑化漏れ検査 + BOSS全件4096被覆率", "",
         "共有なし。κ有意度は出さない。凍結規則v4・13件ラベル不変。"
         "形式誤差は参考値のみ。PR4は2018-like MVでPR3と雑音独立ではない。", "",
         "## A. マスク縮小（erosion）感度", "",
         "共通マスクを境界から0.5/0.75/1.0°内側に縮小し、実測・対照・注入に"
         "同じ有効集合を適用。0.5°平滑化がマスク外の値を内側へ漏らすなら、"
         "縮小でA/diffが系統的に動くはず。", ""]
for vname, _ in VARIANTS:
    rc = results[vname]["real_coverage"]
    lines.append(f"- {vname}: fsky {results[vname]['fsky_valid256']:.4f}、"
                 f"中心有効 {rc['n_voids_centre_valid']}/441、"
                 f"空帯あり {rc['n_voids_any_empty_band']}/441、"
                 f"実測帯平均被覆 {fmt(rc['mean_band_coverage'], 3)}")
lines += ["", f"ゲート（v164再現）: diff最大差 "
          f"{max(g['max_abs_diff_delta_x1e4'] for g in gates.values()):.2e}×10⁻⁴。", "",
          "| variant | map | control | A7 current | A7 separated | A11 current | A11 separated | joint centre−outer (cur) |",
          "|---|---|---|---|---|---|---|---|"]
for vname, _ in VARIANTS:
    for mname in ("planck_pr3_mv", "planck_pr4_2018like_mv"):
        for cname, _ in CONTROLS:
            a = results[vname]["maps"][mname]["controls"][cname]["shapes"]["original_v158"]
            lines.append(
                f"| {vname} | {mname} | {cname} | "
                f"{a[CUR]['A_plus_const_bands0_6']['A']:.2f} | "
                f"{a[SEP]['A_plus_const_bands0_6']['A']:.2f} | "
                f"{a[CUR]['A_plus_const_all11']['A']:.2f} | "
                f"{a[SEP]['A_plus_const_all11']['A']:.2f} | "
                f"{a[CUR]['joint']['A_centre_minus_A_outer']:.2f} |")
lines += ["", "帯別diff（×10⁻⁴、原版形状とは無関係の実測−対照）:"]
for vname, _ in VARIANTS:
    for mname in ("planck_pr3_mv",):
        for cname, _ in CONTROLS[:1]:
            d = results[vname]["maps"][mname]["controls"][cname]["diff_x1e4"]
            lines.append(f"- {vname} {mname} {cname}: {fmt(d)}")
lines += ["", "κ平均 vs マスク境界からの距離（共通マスク内、×10⁻⁴）:"]
for mname, kv in kappa_vs_dist.items():
    lines.append(f"- {mname}: " + ", ".join(
        f"{r['dist_deg_range'][0]}–{r['dist_deg_range'][1]}°: {r['mean_x1e4']:.1f}"
        f"(n={r['n_pix256']})" for r in kv["inside_by_dist"])
        + f"; 外: {kv['outside_common']['mean_x1e4']:.1f}")
lines += ["", "## B. BOSS 1,228件全件 NSIDE4096被覆率（κ未参照）", "",
          f"- 中心有効 {boss_out['n_centre_valid']}/1228、"
          f"中心帯0–3各≥90% {boss_out['n_centre_bands0_3_ge_0p9']}、"
          f"帯0–6各≥90% **{boss_out['n_bands0_6_ge_0p9']}**、"
          f"全11帯各≥90% **{boss_out['n_all11_ge_0p9']}**、"
          f"全11帯各≥50% {boss_out['n_all11_ge_0p5']}。",
          f"- v166比較: 1024で252/56/200、4096候補評価で253/56。"
          "本版は全件を4096元マスクで直接評価（候補制限なし）。",
          f"- 帯平均被覆 {fmt(boss_out['mean_band_coverage'], 3)}",
          "- 採用ID一覧と per-void 被覆率はJSONに保存。"
          "標本の最終固定は本人の判断（κを見る前に固定すること）。",
          "", "## 注意",
          "- erosionは画素中心距離による定義（256画素中心 vs 2048無効画素中心）。"
          "縮小で被覆率が下がり空帯が増えるため、Aの変化には標本構成の変化も混ざる。",
          "- BOSS被覆率は画素中心方式。4096では二値有効のため面積重みと一致する。"]
(BH / "v169_checks.md").write_text("\n".join(lines) + "\n")
print("wrote v169_checks.json/.md", round(time.time() - t_start, 1), "s", flush=True)
