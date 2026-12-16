#!/usr/bin/env python3
"""v164: PR3/PR4 common-mask fixed-design remeasurement
(ChatGPT v162-A mandatory fix 1).

No sharing, no kappa significance, frozen rules v4 / 13 labels
unchanged. Formal errors reference only; no p-value / sigma
conversion. PR4 here is 2018-like MV, not noise-independent of PR3;
nothing in this round makes it an independent reproduction.

Issue: v162 read the PR4 mask and computed footprint coverage, but
the fixed-design measurement used valid = finite pixels only, i.e.
mask-exterior reconstruction values entered the PR3/PR4 A values on
the same footing as in-mask pixels.

Definitions fixed here before computing (all other fixed-design
definitions identical to v148-v162):
  441 voids, comoving theta, 11 bands 0-7 theta, NSIDE256
  pixel-centre band means; maps alm(dat-mf, lmax=1024) -> NSIDE512
  -> 0.5 deg smoothing (lmax=1535) -> ud_grade 256. Controls:
  2D-stratified (rng 20261215) and position-theta pair-preserving
  (rng 20261221), 150 stacks, same draws as v162. diff = real
  per-band nanmean - control centre. Covariance per control:
  current C_cur = S_stack*(1+1/150); separated
  C_sep = S_real_mean + S_stack/150 (see pairwise note below).
  A+const all11 primary; A_only / subsets / joint recorded.

Mask variants (valid pixel sets at NSIDE256, galactic; mask
coverage fraction = ud_grade(binary NSIDE2048 mask, 256), i.e.
fraction of the 64 subpixels valid; t=0.99 therefore means all 64
subpixels valid):
  unmasked_finite   v162 reproduction (valid = finite, both maps)
  common_t0p99      PRIMARY: PR3 cov>=0.99 AND PR4 cov>=0.99
  common_t0p90      sensitivity
  common_t0p50      sensitivity
  pr3_only_t0p99    auxiliary
  pr4_only_t0p99    auxiliary
  Same valid set applied to PR3, PR4, the injection map, real
  centres and every control centre within a variant. All variants
  measured in a single pass per centre (band assignment shared).

Shapes (expected diff), both reported for every variant:
  original_v158     unmasked injection shape used in v158-v162;
                    before/after A comparison on this shape isolates
                    the mask effect on diff + covariance.
  masked_recomputed injection map (441 simultaneous, built exactly
                    as v158) measured under the same variant valid
                    set: nanmean real inj - control inj centre.
                    Self-consistent expectation under the mask.
  Gate: masked_recomputed at unmasked_finite reproduces original.

Empty bands: under a mask some void/control band means are NaN
(no valid pixel). Per-band nanmean then drops those centres for
that band; n finite per band is recorded (real and controls).
Separated covariance: S_real_mean is pairwise-complete per-void
covariance divided by the pair count n_pair(i,j) (v161/v162
unmasked case had no NaNs and reduces to S_pervoid/N); n_pair
range and complete-case count recorded, plus a complete-case
separated variant as auxiliary. Current model unchanged in form.

Coverage records: real per-void valid counts / total counts /
coverage per band (primary variant in full; summaries for all
variants); control mean coverage and mean valid count per band,
empty-band fractions, centre-valid fractions.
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
PR4_DIR = DATA / "planck_pr4_lensing"
H = 0.674
EDGES11 = [0.0, 0.125, 0.25, 0.375, 0.5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0]
BANDS = [(20, 30), (30, 45), (45, 60), (60, 90)]
EBANDS = [(0, 20), (20, 40), (40, 60), (60, 90)]

# ---- voids / galaxy pool (fixed design, as v162) ----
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
gal = np.loadtxt(DATA / "V2_nsa_v1_0_1_gal.txt", skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
g_ecl = np.abs(SkyCoord(l=gl * u.deg, b=gb * u.deg, frame="galactic")
               .barycentrictrueecliptic.lat.deg)
print("N voids", N, "pool", len(gl), flush=True)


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
k_pr3 = kappa256_from_alm(pr3_alm)
k_pr4 = kappa256_from_alm(pr4_alm)

# ---- injection map (exactly as v158) ----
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
    inj512[pix] += pref[k] * los_int_fast(x)
k_inj = np.ascontiguousarray(
    hp.ud_grade(hp.smoothing(inj512, fwhm=np.deg2rad(0.5), lmax=1535), 256),
    dtype=np.float64)
print("injection map built", flush=True)

# ---- masks / variants ----
pr3_mask2048 = hp.read_map(DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz").astype(float)
pr4_mask2048 = hp.read_map(PR4_DIR / "PR4_variations/mask.fits.gz").astype(float)
pr3_cov256 = hp.ud_grade(pr3_mask2048, 256)
pr4_cov256 = hp.ud_grade(pr4_mask2048, 256)
finite_both = (np.isfinite(k_pr3) & (k_pr3 > -1e20)
               & np.isfinite(k_pr4) & (k_pr4 > -1e20)
               & np.isfinite(k_inj))
VARIANTS = [
    ("unmasked_finite", finite_both),
    ("common_t0p99", finite_both & (pr3_cov256 >= 0.99) & (pr4_cov256 >= 0.99)),
    ("common_t0p90", finite_both & (pr3_cov256 >= 0.90) & (pr4_cov256 >= 0.90)),
    ("common_t0p50", finite_both & (pr3_cov256 >= 0.50) & (pr4_cov256 >= 0.50)),
    ("pr3_only_t0p99", finite_both & (pr3_cov256 >= 0.99)),
    ("pr4_only_t0p99", finite_both & (pr4_cov256 >= 0.99)),
]
NV = len(VARIANTS)
MAPS = [("planck_pr3_mv", k_pr3), ("planck_pr4_2018like_mv", k_pr4),
        ("injection441", k_inj)]
NM = len(MAPS)
mask_info = {
    "pr3_mask_nside": int(hp.get_nside(pr3_mask2048)),
    "pr4_mask_nside": int(hp.get_nside(pr4_mask2048)),
    "pr3_fsky_2048": float((pr3_mask2048 > 0.5).mean()),
    "pr4_fsky_2048": float((pr4_mask2048 > 0.5).mean()),
    "subset_2048": {
        "pr3_only_frac": float(((pr3_mask2048 > 0.5)
                                & ~(pr4_mask2048 > 0.5)).mean()),
        "pr4_only_frac": float(((pr4_mask2048 > 0.5)
                                & ~(pr3_mask2048 > 0.5)).mean())},
    "cov256_corr_pr3_pr4": float(np.corrcoef(pr3_cov256, pr4_cov256)[0, 1]),
    "variants": {}}
for vname, valid in VARIANTS:
    mask_info["variants"][vname] = {
        "fsky_valid256": float(valid.mean()),
        "n_valid256": int(valid.sum())}
for t in (0.99, 0.90, 0.50):
    a, b = pr3_cov256 >= t, pr4_cov256 >= t
    mask_info["variants"][f"subset_256_t{t}"] = {
        "pr3_only_frac": float((a & ~b).mean()),
        "pr4_only_frac": float((b & ~a).mean()),
        "common_eq_pr4_only": bool(np.array_equal(a & b, b)),
        "common_eq_pr3_only": bool(np.array_equal(a & b, a))}
print("mask fsky", {k: round(v["fsky_valid256"], 4)
                    for k, v in mask_info["variants"].items()
                    if "fsky_valid256" in v}, flush=True)

# ---- control draws (same seeds/order as v162 make_draws(all, all)) ----
void_2d = [[int(np.sum((np.abs(lat) >= a) & (np.abs(lat) < b)
                        & (void_ecl >= c) & (void_ecl < d)))
            for c, d in EBANDS] for a, b in BANDS]
rng3 = np.random.default_rng(20261215)


def draw_2d():
    lo_all, la_all, th_all, ix_all = [], [], [], []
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
            ix_all.append(ix)
    return (np.concatenate(lo_all), np.concatenate(la_all),
            np.concatenate(th_all), np.concatenate(ix_all))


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
    ix_all = np.empty(N, dtype=int)
    for k in range(N):
        pool_ix = cell_pool[void_cell[k]]
        ix = pool_ix[rng_pair.integers(0, len(pool_ix))]
        lo_all[k] = gl[ix]; la_all[k] = gb[ix]; ix_all[k] = ix
    return lo_all, la_all, TH.copy(), ix_all


CONTROLS = [("abs_b_x_abs_beta_2d_stratified",
             [draw_2d() for _ in range(150)]),
            ("position_theta_pair_preserving",
             [draw_pair() for _ in range(150)])]

# ---- C kernel: all variants x maps in one pass ----
# Pixel enumeration by HEALPix iso-latitude rings in C (query_disc
# inclusive=True was the bottleneck); ring phi-range is a padded
# superset and band assignment filters by the same cos-angle
# comparisons as v162, so results are identical. Validated below
# against the query_disc reference on sample centres (exact).
VEC256 = np.ascontiguousarray(
    np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T, dtype=np.float64)
_theta_pix, _phi_pix = hp.pix2ang(256, np.arange(hp.nside2npix(256)))
_ring_start = [0]
for _i in range(1, len(_theta_pix)):
    if _theta_pix[_i] != _theta_pix[_i - 1]:
        _ring_start.append(_i)
_ring_start.append(len(_theta_pix))
RING_START = np.ascontiguousarray(_ring_start, dtype=np.int64)
NRING = len(RING_START) - 1
RING_Z = np.ascontiguousarray(
    np.cos(_theta_pix[RING_START[:-1]]), dtype=np.float64)
RING_PHI0 = np.ascontiguousarray(_phi_pix[RING_START[:-1]], dtype=np.float64)
RING_N = (RING_START[1:] - RING_START[:-1]).astype(np.float64)
RING_DPHI = np.ascontiguousarray(2.0 * np.pi / RING_N, dtype=np.float64)
assert NRING == 4 * 256 - 1
_src = r"""
#include <stdint.h>
#include <string.h>
#include <math.h>
#define NB 11
#define NV NVVAL
#define NM NMVAL
static void accum(double vsum[64][NM][NB], double vc[64][NB],
                  double* tcnt, int64_t p, double ca, const double* ce,
                  const double* maps, const uint8_t* bits) {
  if (ca < ce[NB-1]) return;
  int lo = 0, hi = NB - 1;
  while (lo < hi) { int mid = (lo + hi) / 2;
    if (ca >= ce[mid]) hi = mid; else lo = mid + 1; }
  int b = lo;
  tcnt[b] += 1.0;
  int cat = bits[p];
  vc[cat][b] += 1.0;
  for (int m=0;m<NM;m++) vsum[cat][m][b] += maps[m*npix_global + p];
}
static void combine(double vsum[64][NM][NB], double vc[64][NB],
                    double* bm, double* vcnt) {
  for (int v=0;v<NV;v++) {
    double cnt[NB] = {0};
    double sum[NM][NB] = {{0}};
    for (int cat=0;cat<64;cat++) if (cat & (1 << v)) {
      for (int i=0;i<NB;i++) {
        cnt[i] += vc[cat][i];
        for (int m=0;m<NM;m++) sum[m][i] += vsum[cat][m][i];
      }
    }
    for (int i=0;i<NB;i++) vcnt[v*NB+i] = cnt[i];
    for (int m=0;m<NM;m++)
      for (int i=0;i<NB;i++)
        bm[(v*NM+m)*NB+i] = cnt[i]>0 ? sum[m][i]/cnt[i] : 0.0/0.0;
  }
}
/* reference: explicit pixel list (query_disc) */
void measure_ref(const int64_t* pix, int64_t n, double cx, double cy, double cz,
             const double* ce, const double* vec,
             const double* maps, const uint8_t* bits,
             double* bm, double* vcnt, double* tcnt) {
  double vsum[64][NM][NB]; double vc[64][NB];
  memset(vsum, 0, sizeof(vsum)); memset(vc, 0, sizeof(vc));
  for (int64_t k=0;k<n;k++) { int64_t p = pix[k];
    double ca = vec[3*p]*cx + vec[3*p+1]*cy + vec[3*p+2]*cz;
    accum(vsum, vc, tcnt, p, ca, ce, maps, bits);
  }
  combine(vsum, vc, bm, vcnt);
}
/* production: ring enumeration, padded superset, same ca filter */
void measure_ring(double cx, double cy, double cz,
             const double* ce, const double* vec,
             const double* maps, const uint8_t* bits,
             const int64_t* ring_start, const double* ring_z,
             const double* ring_phi0, const double* ring_dphi,
             int64_t nring,
             double* bm, double* vcnt, double* tcnt) {
  double vsum[64][NM][NB]; double vc[64][NB];
  memset(vsum, 0, sizeof(vsum)); memset(vc, 0, sizeof(vc));
  double cosR = ce[NB-1];
  double sc = sqrt(cx*cx + cy*cy);
  double phi_c = atan2(cy, cx);
  for (int64_t r=0;r<nring;r++) {
    int64_t start = ring_start[r];
    int64_t np = ring_start[r+1] - start;
    double zr = ring_z[r];
    double sr = sqrt(1.0 - zr*zr);
    double A = cz * zr;
    double B = sc * sr;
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
  combine(vsum, vc, bm, vcnt);
}
""".replace("NVVAL", str(NV)).replace("NMVAL", str(NM))
_src = _src.replace("npix_global", str(hp.nside2npix(256)))
_so = Path(tempfile.gettempdir()) / "v164_exact.so"
_c = Path(tempfile.gettempdir()) / "v164_exact.c"
_c.write_text(_src)
subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(_c), "-o", str(_so)],
               check=True)
_lib = ctypes.CDLL(str(_so))
_lib.measure_ref.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
                             ctypes.c_double, ctypes.c_double] + [ctypes.c_void_p] * 7
_lib.measure_ref.restype = None
_lib.measure_ring.argtypes = ([ctypes.c_double] * 3
                              + [ctypes.c_void_p] * 8 + [ctypes.c_int64]
                              + [ctypes.c_void_p] * 3)
_lib.measure_ring.restype = None
MAPS_C = np.ascontiguousarray(np.stack([m for _, m in MAPS]), dtype=np.float64)
BITS_C = np.ascontiguousarray(
    sum(v.astype(np.uint8) << i for i, (_, v) in enumerate(VARIANTS)),
    dtype=np.uint8)
print("mask bit-pattern categories present",
      sorted(np.unique(BITS_C).astype(int).tolist()), flush=True)


def _ce(th):
    return np.ascontiguousarray(
        np.cos(np.deg2rad(np.array(EDGES11[1:]) * th)), dtype=np.float64)


def measure_centre_ref(lo, la, th):
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = np.ascontiguousarray(
        hp.query_disc(256, c, np.deg2rad(EDGES11[-1] * th), inclusive=True),
        dtype=np.int64)
    bm = np.empty(NV * NM * 11); vc = np.empty(NV * 11); tc = np.zeros(11)
    ce = _ce(th)
    _lib.measure_ref(pix.ctypes.data, len(pix), float(c[0]), float(c[1]),
                     float(c[2]), ce.ctypes.data, VEC256.ctypes.data,
                     MAPS_C.ctypes.data, BITS_C.ctypes.data,
                     bm.ctypes.data, vc.ctypes.data, tc.ctypes.data)
    return bm.reshape(NV, NM, 11), vc.reshape(NV, 11), tc


def measure_centre(lo, la, th):
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    bm = np.empty(NV * NM * 11); vc = np.empty(NV * 11); tc = np.zeros(11)
    ce = _ce(th)
    _lib.measure_ring(float(c[0]), float(c[1]), float(c[2]),
                      ce.ctypes.data, VEC256.ctypes.data,
                      MAPS_C.ctypes.data, BITS_C.ctypes.data,
                      RING_START.ctypes.data, RING_Z.ctypes.data,
                      RING_PHI0.ctypes.data, RING_DPHI.ctypes.data,
                      NRING,
                      bm.ctypes.data, vc.ctypes.data, tc.ctypes.data)
    return bm.reshape(NV, NM, 11), vc.reshape(NV, 11), tc


# exactness validation vs query_disc reference (sample centres,
# including largest theta and control centres)
_val_idx = [0, 1, int(np.argmax(TH)), int(np.argmin(TH)), 100, 200, 440]
_val_cases = [(float(lon[i]), float(lat[i]), float(TH[i])) for i in _val_idx]
for _cname, _tasks in CONTROLS:
    for _s in (0, 75, 149):
        _t = _tasks[_s]
        for _i in (0, 220, 440):
            _val_cases.append((float(_t[0][_i]), float(_t[1][_i]),
                               float(_t[2][_i])))
for _lo, _la, _th in _val_cases:
    _a = measure_centre_ref(_lo, _la, _th)
    _b = measure_centre(_lo, _la, _th)
    assert np.array_equal(_a[1], _b[1]) and np.array_equal(_a[2], _b[2])
    assert np.nanmax(np.abs(_a[0] - _b[0])) < 1e-15
print(f"ring kernel counts exact, bm <1e-15 vs query_disc on "
      f"{len(_val_cases)} centres",
      flush=True)


def measure_stack(args):
    lons, lats, ths = args
    bm = np.empty((len(lons), NV, NM, 11))
    vc = np.empty((len(lons), NV, 11))
    tc = np.empty((len(lons), 11))
    for i in range(len(lons)):
        bm[i], vc[i], tc[i] = measure_centre(float(lons[i]), float(lats[i]),
                                             float(ths[i]))
    return bm, vc, tc


import time as _time
with Pool(4) as pool:
    _t0 = _time.time()
    real_bm, real_vc, real_tc = pool.map(
        measure_stack, [(lon, lat, TH)], chunksize=1)[0]
    ctrl_raw = {}
    for cname, tasks in CONTROLS:
        ctrl_raw[cname] = pool.map(
            measure_stack, [(t[0], t[1], t[2]) for t in tasks], chunksize=1)
        print(cname, "measured", round(_time.time() - _t0, 1), "s",
              flush=True)

# ---- GLS helpers (as v162) ----
def gls(diff, shape, cov, subset, model):
    d = diff[subset]; s = shape[subset]
    X = s[:, None] if model == "A_only" else np.stack([s, np.ones(len(s))], axis=1)
    C = cov[np.ix_(subset, subset)]
    Ci = np.linalg.inv(C)
    bcov = np.linalg.inv(X.T @ Ci @ X)
    beta = bcov @ (X.T @ Ci @ d)
    return beta, bcov


def joint_fit(diff, shape, cov):
    sc = shape.copy(); sc[4:] = 0.0
    so = shape.copy(); so[:4] = 0.0
    X = np.stack([sc, so, np.ones(11)], axis=1)
    Ci = np.linalg.inv(cov)
    bcov = np.linalg.inv(X.T @ Ci @ X)
    beta = bcov @ (X.T @ Ci @ diff)
    v = np.array([1.0, -1.0, 0.0])
    return {"A_centre": float(beta[0]),
            "A_centre_formal_se": float(np.sqrt(bcov[0, 0])),
            "A_outer": float(beta[1]),
            "A_outer_formal_se": float(np.sqrt(bcov[1, 1])),
            "const_x1e4": float(beta[2]),
            "A_centre_minus_A_outer": float(v @ beta),
            "A_centre_minus_A_outer_formal_se": float(np.sqrt(v @ bcov @ v))}


def amplitude_block(diff, shape, cov):
    subsets = {"centre_0_0p5_bands0_3": list(range(0, 4)),
               "outer_ge_0p5_bands4_10": list(range(4, 11)),
               "bands0_6_0_1p8theta": list(range(0, 7)),
               "all11": list(range(11))}
    out = {}
    for model in ("A_plus_const", "A_only"):
        out[model] = {}
        for name, sub in subsets.items():
            beta, bcov = gls(diff, shape, cov, sub, model)
            out[model][name] = {
                "A": float(beta[0]),
                "A_formal_se_reference": float(np.sqrt(bcov[0, 0])),
                "const_x1e4": float(beta[1]) if len(beta) > 1 else None}
    out["joint_A_centre_A_outer_shared_const"] = joint_fit(diff, shape, cov)
    return out


def s_real_mean_pairwise(bm_x1e4):
    """Pairwise-complete per-void covariance / pair count.
    bm_x1e4: (n,11) with possible NaN. Returns (11,11), n_pair."""
    n = bm_x1e4.shape[0]
    S = np.empty((11, 11)); npair = np.empty((11, 11), dtype=int)
    for i in range(11):
        for j in range(11):
            ok = np.isfinite(bm_x1e4[:, i]) & np.isfinite(bm_x1e4[:, j])
            npair[i, j] = int(ok.sum())
            if ok.sum() > 1:
                xi = bm_x1e4[ok, i] - bm_x1e4[ok, i].mean()
                xj = bm_x1e4[ok, j] - bm_x1e4[ok, j].mean()
                S[i, j] = float(xi @ xj) / (ok.sum() - 1) / ok.sum()
            else:
                S[i, j] = np.nan
    return S, npair


v158 = json.loads((BH / "v158_checks.json").read_text())
v162 = json.loads((BH / "v162_checks.json").read_text())
shape_orig = {cname: np.array(
    v158["controls"][cname]["schemes"]["unweighted"]["expected_diff_x1e4"])
    for cname, _ in CONTROLS}

results = {}
for vi, (vname, valid) in enumerate(VARIANTS):
    real_cov_frac = np.where(real_tc > 0, real_vc[:, vi] / np.maximum(real_tc, 1), 0.0)
    pix_centre = hp.ang2pix(256, np.deg2rad(90 - lat), np.deg2rad(lon))
    vent = {
        "fsky_valid256": float(valid.mean()),
        "real_coverage": {
            "mean_band_coverage": real_cov_frac.mean(axis=0).tolist(),
            "median_band_coverage": np.median(real_cov_frac, axis=0).tolist(),
            "n_voids_centre_valid": int(valid[pix_centre].sum()),
            "n_voids_all11_cov_ge_0p9": int((real_cov_frac.min(axis=1) >= 0.9).sum()),
            "n_voids_any_empty_band": int((real_vc[:, vi] == 0).any(axis=1).sum()),
            "n_empty_per_band": (real_vc[:, vi] == 0).sum(axis=0).astype(int).tolist(),
            "n_finite_per_band": np.isfinite(real_bm[:, vi, 0]).sum(axis=0).astype(int).tolist(),
            "mean_valid_count_per_band": real_vc[:, vi].mean(axis=0).tolist(),
            "mean_total_count_per_band": real_tc.mean(axis=0).tolist()},
        "maps": {}}
    if vname == "common_t0p99":
        vent["real_coverage"]["per_void_valid_count"] = \
            real_vc[:, vi].astype(int).tolist()
        vent["real_coverage"]["per_void_total_count"] = \
            real_tc.astype(int).tolist()
        vent["real_coverage"]["per_void_coverage"] = real_cov_frac.tolist()
    for mi, (mname, _) in enumerate(MAPS[:2]):
        real_mean = np.nanmean(real_bm[:, vi, mi], axis=0) * 1e4
        S_real, npair = s_real_mean_pairwise(real_bm[:, vi, mi] * 1e4)
        complete = np.isfinite(real_bm[:, vi, mi]).all(axis=1)
        S_real_cc = (np.cov((real_bm[complete, vi, mi] * 1e4).T)
                     / int(complete.sum()))
        ment = {"real_mean_x1e4": real_mean.tolist(),
                "n_complete_voids_all11": int(complete.sum()),
                "s_real_npair_min": int(npair.min()),
                "s_real_npair_max": int(npair.max()),
                "controls": {}}
        for cname, _ in CONTROLS:
            stacks = np.array([np.nanmean(r[0][:, vi, mi], axis=0)
                               for r in ctrl_raw[cname]]) * 1e4
            stacks_inj = np.array([np.nanmean(r[0][:, vi, 2], axis=0)
                                   for r in ctrl_raw[cname]]) * 1e4
            ctrl_vc = np.array([r[1][:, vi] for r in ctrl_raw[cname]])
            ctrl_tc = np.array([r[2] for r in ctrl_raw[cname]])
            ctrl_cov_frac = np.where(ctrl_tc > 0,
                                     ctrl_vc / np.maximum(ctrl_tc, 1), 0.0)
            centre = stacks.mean(axis=0)
            diff = real_mean - centre
            shape_masked = (np.nanmean(real_bm[:, vi, 2], axis=0) * 1e4
                            - stacks_inj.mean(axis=0))
            S_stack = np.cov(stacks.T)
            covs = {
                "current_S_stack_x_1plus1over150": S_stack * (1.0 + 1.0 / 150.0),
                "separated_pairwise_real_mean_plus_S_stack_over150":
                    S_real + S_stack / 150.0,
                "separated_completecase_aux":
                    S_real_cc + S_stack / 150.0}
            cent = {
                "control_centre_x1e4": centre.tolist(),
                "diff_x1e4": diff.tolist(),
                "shape_original_v158_x1e4": shape_orig[cname].tolist(),
                "shape_masked_recomputed_x1e4": shape_masked.tolist(),
                "control_coverage": {
                    "mean_band_coverage":
                        ctrl_cov_frac.mean(axis=(0, 1)).tolist(),
                    "mean_valid_count_per_band":
                        ctrl_vc.mean(axis=(0, 1)).tolist(),
                    "frac_empty_centre_bands":
                        (ctrl_vc == 0).mean(axis=(0, 1)).tolist(),
                    "stack_mean_coverage_q05_q95": [
                        np.quantile(ctrl_cov_frac.mean(axis=1), 0.05, axis=0).tolist(),
                        np.quantile(ctrl_cov_frac.mean(axis=1), 0.95, axis=0).tolist()]},
                "stack_covariance_11x11_x1e4_sq": S_stack.tolist(),
                "shapes": {}}
            for sname, shape in (("original_v158", shape_orig[cname]),
                                 ("masked_recomputed", shape_masked)):
                cent["shapes"][sname] = {
                    cm: amplitude_block(diff, shape, C)
                    for cm, C in covs.items()}
            ment["controls"][cname] = cent
            a = cent["shapes"]["original_v158"]
            print(vname, mname, cname, "diff", np.round(diff, 2),
                  "A cur/sep(orig shape)",
                  round(a["current_S_stack_x_1plus1over150"]
                        ["A_plus_const"]["all11"]["A"], 3),
                  round(a["separated_pairwise_real_mean_plus_S_stack_over150"]
                        ["A_plus_const"]["all11"]["A"], 3), flush=True)
        vent["maps"][mname] = ment
    results[vname] = vent

# ---- gates vs v162 (unmasked) and v158 shape ----
gates = {}
for mname in ("planck_pr3_mv", "planck_pr4_2018like_mv"):
    for cname, _ in CONTROLS:
        new = results["unmasked_finite"]["maps"][mname]["controls"][cname]
        old = v162["fixed_design"][mname]["controls"][cname]
        gates[f"{mname}|{cname}"] = {
            "max_abs_diff_delta_x1e4": float(np.max(np.abs(
                np.array(new["diff_x1e4"]) - np.array(old["diff_x1e4"])))),
            "A_current_new": new["shapes"]["original_v158"]
            ["current_S_stack_x_1plus1over150"]["A_plus_const"]["all11"]["A"],
            "A_current_v162": old["covariance_models"]
            ["current_S_stack_x_1plus1over150"]["A_plus_const"]["all11"]["A"],
            "A_separated_pairwise_new": new["shapes"]["original_v158"]
            ["separated_pairwise_real_mean_plus_S_stack_over150"]
            ["A_plus_const"]["all11"]["A"],
            "A_separated_v162": old["covariance_models"]
            ["separated_real_mean_plus_S_stack_over150"]
            ["A_plus_const"]["all11"]["A"],
            "max_abs_shape_masked_minus_original_x1e4": float(np.max(np.abs(
                np.array(new["shape_masked_recomputed_x1e4"])
                - np.array(new["shape_original_v158_x1e4"]))))}
print("gates", json.dumps(gates, indent=1), flush=True)

# ---- before/after comparison (primary + sensitivities) ----
comparison = {}
for vname, _ in VARIANTS[1:]:
    comparison[vname] = {}
    for mname in ("planck_pr3_mv", "planck_pr4_2018like_mv"):
        comparison[vname][mname] = {}
        for cname, _ in CONTROLS:
            new = results[vname]["maps"][mname]["controls"][cname]
            old = results["unmasked_finite"]["maps"][mname]["controls"][cname]
            entry = {"delta_diff_x1e4": (np.array(new["diff_x1e4"])
                                         - np.array(old["diff_x1e4"])).tolist(),
                     "delta_shape_masked_minus_original_x1e4":
                         (np.array(new["shape_masked_recomputed_x1e4"])
                          - np.array(new["shape_original_v158_x1e4"])).tolist()}
            for sname in ("original_v158", "masked_recomputed"):
                for cm in ("current_S_stack_x_1plus1over150",
                           "separated_pairwise_real_mean_plus_S_stack_over150"):
                    a_new = new["shapes"][sname][cm]["A_plus_const"]["all11"]
                    a_old = old["shapes"][sname][cm]["A_plus_const"]["all11"]
                    entry[f"A_{sname}|{cm}"] = {
                        "before_unmasked": a_old["A"],
                        "after_masked": a_new["A"],
                        "delta": a_new["A"] - a_old["A"],
                        "formal_se_before": a_old["A_formal_se_reference"],
                        "formal_se_after": a_new["A_formal_se_reference"]}
            comparison[vname][mname][cname] = entry

_primary_valid = dict(VARIANTS)["common_t0p99"]
mask_contrast = {}
for _mname, _kmap in MAPS[:2]:
    mask_contrast[_mname] = {}
    for _lab, _sel in (("in_common_mask", _primary_valid),
                       ("out_common_mask", ~_primary_valid)):
        _x = _kmap[_sel] * 1e4
        mask_contrast[_mname][_lab] = {
            "frac": float(_sel.mean()), "mean_x1e4": float(_x.mean()),
            "sd_x1e4": float(_x.std()),
            "q01_q50_q99_x1e4": np.quantile(_x, [0.01, 0.5, 0.99]).tolist()}
out = {"date": "2026-12-16", "version": "v164",
       "note": "PR3/PR4 common-mask fixed-design remeasurement "
               "(ChatGPT v162-A fix 1); formal SE reference only; "
               "no kappa significance; frozen rules/labels unchanged; "
               "PR4 2018-like MV is not noise-independent of PR3",
       "band_edges_r_over_theta": EDGES11, "n_voids": N,
       "primary_variant": "common_t0p99",
       "mask_info": mask_info,
       "definitions": {
           "mask_coverage256": "ud_grade(binary NSIDE2048 mask,256); "
                               "t=0.99 means all 64 subpixels valid",
           "separated_covariance": "pairwise-complete per-void "
                                   "covariance / n_pair + S_stack/150; "
                                   "complete-case auxiliary recorded",
           "empty_bands": "per-band nanmean drops centres with no "
                          "valid pixel in that band; counts recorded",
           "shapes": "original_v158 (unmasked injection) and "
                     "masked_recomputed (injection measured under "
                     "the same variant valid set)"},
       "gates_vs_v162_unmasked": gates,
       "mask_contrast_primary": mask_contrast,
       "variants": results,
       "comparison_masked_minus_unmasked": comparison}
json.dump(out, open(BH / "v164_checks.json", "w"), indent=1)


def fmt(v, nd=2):
    return "/".join(f"{x:.{nd}f}" for x in v)


def a_all(vname, mname, cname, sname, cm):
    e = results[vname]["maps"][mname]["controls"][cname]["shapes"][sname][cm]
    a = e["A_plus_const"]["all11"]
    return a["A"], a["A_formal_se_reference"]


CUR = "current_S_stack_x_1plus1over150"
SEP = "separated_pairwise_real_mean_plus_S_stack_over150"
lines = []
lines.append("# v164: PR3/PR4 共通マスクによる固定設計の再測定\n")
lines.append("共有なし。κ有意度は出さない。凍結規則v4・13件ラベル不変。"
             "形式誤差は参考値のみ（p値・σ換算なし）。"
             "PR4 は 2018-like MV で PR3 と雑音独立ではない。\n")
lines.append("## 修正内容\n")
lines.append("v162 では PR4 マスクの被覆率を計算しながら、固定設計の測定は"
             "有限画素のみ（マスク外含む）だった。本版では PR3・PR4 共通"
             "有効マスクを両マップ・実測・全対照・注入形状に同じく適用し、"
             "マスク適用前後で帯別差分と A を比較する。"
             "主解析 common_t0p99（NSIDE256 被覆率≥0.99、すなわち64サブ画素"
             "すべて有効）、感度 t0.90/t0.50、補助 pr3_only/pr4_only。\n")
mi = mask_info
lines.append(f"- マスク: PR3/PR4 とも二値 NSIDE2048、fsky "
             f"{mi['pr3_fsky_2048']:.3f}/{mi['pr4_fsky_2048']:.3f}。"
             f"2048 で PR3 のみ {mi['subset_2048']['pr3_only_frac']:.5f}、"
             f"PR4 のみ {mi['subset_2048']['pr4_only_frac']:.5f}"
             "（PR4 マスクは PR3 マスクの部分集合）。"
             f"被覆率256 相関 {mi['cov256_corr_pr3_pr4']:.4f}。")
for vname, _ in VARIANTS:
    rc = results[vname]["real_coverage"]
    lines.append(f"- {vname}: fsky {results[vname]['fsky_valid256']:.4f}、"
                 f"中心有効 {rc['n_voids_centre_valid']}/441、"
                 f"全11帯被覆≥90% {rc['n_voids_all11_cov_ge_0p9']}/441、"
                 f"空帯のあるボイド {rc['n_voids_any_empty_band']}/441、"
                 f"帯平均被覆 {fmt(rc['mean_band_coverage'], 3)}")
lines.append("\n## ゲート（マスクなし = v162 再現）\n")
for k, g in gates.items():
    lines.append(f"- {k}: diff 最大差 {g['max_abs_diff_delta_x1e4']:.2e}×10⁻⁴、"
                 f"A current {g['A_current_new']:.4f} (v162 {g['A_current_v162']:.4f})、"
                 f"A separated {g['A_separated_pairwise_new']:.4f} "
                 f"(v162 {g['A_separated_v162']:.4f})、"
                 f"形状再計算−原版 最大差 "
                 f"{g['max_abs_shape_masked_minus_original_x1e4']:.2e}×10⁻⁴")
lines.append("\n## 主解析 common_t0p99: マスク前後\n")
for mname in ("planck_pr3_mv", "planck_pr4_2018like_mv"):
    lines.append(f"### {mname}")
    for cname, _ in CONTROLS:
        old = results["unmasked_finite"]["maps"][mname]["controls"][cname]
        new = results["common_t0p99"]["maps"][mname]["controls"][cname]
        cmp_ = comparison["common_t0p99"][mname][cname]
        lines.append(f"- {cname}")
        lines.append(f"  - diff 前 ×10⁻⁴ {fmt(old['diff_x1e4'])}")
        lines.append(f"  - diff 後 ×10⁻⁴ {fmt(new['diff_x1e4'])}")
        lines.append(f"  - Δdiff ×10⁻⁴ {fmt(cmp_['delta_diff_x1e4'])}")
        lines.append(f"  - 形状(マスク再計算−原版) ×10⁻⁴ "
                     f"{fmt(cmp_['delta_shape_masked_minus_original_x1e4'], 3)}")
        for sname in ("original_v158", "masked_recomputed"):
            for cm, lab in ((CUR, "current"), (SEP, "separated")):
                e = cmp_[f"A_{sname}|{cm}"]
                lines.append(
                    f"  - A+const all11 [{sname}/{lab}]: "
                    f"{e['before_unmasked']:.2f}±{e['formal_se_before']:.2f} → "
                    f"{e['after_masked']:.2f}±{e['formal_se_after']:.2f} "
                    f"(Δ{e['delta']:+.2f}, 形式SE参考)")
        for sname in ("original_v158",):
            jo = old["shapes"][sname][CUR]["joint_A_centre_A_outer_shared_const"]
            jn = new["shapes"][sname][CUR]["joint_A_centre_A_outer_shared_const"]
            lines.append(
                f"  - joint A_centre/A_outer/const [{sname}/current]: "
                f"{jo['A_centre']:.2f}/{jo['A_outer']:.2f}/{jo['const_x1e4']:.2f} → "
                f"{jn['A_centre']:.2f}/{jn['A_outer']:.2f}/{jn['const_x1e4']:.2f} "
                f"(centre−outer {jo['A_centre_minus_A_outer']:.2f} → "
                f"{jn['A_centre_minus_A_outer']:.2f})")
        cc = new["control_coverage"]
        lines.append(f"  - 対照帯平均被覆 {fmt(cc['mean_band_coverage'], 3)}、"
                     f"空帯割合 {fmt(cc['frac_empty_centre_bands'], 3)}")
lines.append("\n## マスク内外のκ対比（主解析マスク、機構の確認）\n")
for mname in ("planck_pr3_mv", "planck_pr4_2018like_mv"):
    mc = mask_contrast[mname]
    lines.append(
        f"- {mname}: 内 mean {mc['in_common_mask']['mean_x1e4']:.1f}×10⁻⁴ "
        f"(sd {mc['in_common_mask']['sd_x1e4']:.1f})、"
        f"外 mean {mc['out_common_mask']['mean_x1e4']:.1f}×10⁻⁴ "
        f"(sd {mc['out_common_mask']['sd_x1e4']:.1f})。"
        "内外平均差が約550×10⁻⁴あるため、実測と対照の帯被覆率の"
        "1%級の差でも diff が数×10⁻⁴動く。マスク外画素を含めた"
        "v162 以前の diff/A はこの漏れを含む。")
lines.append("\n## 感度・補助（A+const all11、原版形状）\n")
lines.append("| variant | map | control | A current | A separated |")
lines.append("|---|---|---|---|---|")
for vname, _ in VARIANTS:
    for mname in ("planck_pr3_mv", "planck_pr4_2018like_mv"):
        for cname, _ in CONTROLS:
            ac, _ = a_all(vname, mname, cname, "original_v158", CUR)
            as_, _ = a_all(vname, mname, cname, "original_v158", SEP)
            lines.append(f"| {vname} | {mname} | {cname} | {ac:.2f} | {as_:.2f} |")
lines.append("\n## 注意\n")
lines.append("- 空帯のあるボイドは帯ごとに nanmean から落ちる"
             "（主解析で最内帯の有限数等は JSON real_coverage）。"
             "分離共分散の実測側は pairwise-complete 定義"
             "（complete-case 補助も JSON に記録）。")
lines.append("- 共通マスクは PR4 マスクの部分集合性により、"
             "t0.99 では pr4_only と一致するかどうかを JSON mask_info に記録。")
lines.append("- マスク適用後も PR4 は PR3 と同系統・雑音非独立であり、"
             "独立再現とは言えない。ACT フィルター応答・空間ブロック"
             "共分散は本版の範囲外（v162-A 修正2・3、未実施）。")
(BH / "v164_checks.md").write_text("\n".join(lines) + "\n")
print("wrote v164_checks.json/.md", flush=True)
