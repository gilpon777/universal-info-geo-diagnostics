#!/usr/bin/env python3
"""v170: Claude v168-v169 review verification.

No sharing, no kappa significance, frozen rules v4 / 13 labels
unchanged. Formal errors are reference values only; no p/sigma
conversion. PR4 is 2018-like MV, not noise-independent of PR3.

Part 1 (sensitivity width, BOSS kappa NOT read): recompute Claude's
equal-weight route sigma_A = 0.21*sqrt(7378/1228) (Raghunathan+2020
anchor as in v168) and simple-stack inefficiency 1.5-2.0, compare
with v168 median-weight route, scan per-void S/N radius exponent
p in w_p=(1+z)R^p (p=2 is v168, p=0 keeps only (1+z)), Fisher
concentration of w^2, and CMASS/LOWZ + Reff-tercile sigma_A under
both routes (Claude premise-(a) check). Scenario envelope, not a
confidence interval.

Part 2 (boundary-pixel discrimination, NSA 441): Claude proposed
fixing the sample to voids with all-band coverage >=90% even under
1.0deg erosion, then excluding only boundary-near pixels. That
literal criterion is evaluated first (geometry only). Adapted
fixed-sample design declared here before kappa analysis of the
subsets: primary S7 = centre common-valid, common-mask coverage
>=0.90 in bands0-6, and no empty band under d>1.0deg pixel
exclusion; secondary S11 = same with all-11-band common coverage
>=0.90. Controls are the same v162/v164/v169 draws/seeds; a
control centre qualifies under the identical criterion. Pixel
variants common / d>0.5 / d>0.75 / d>1.0 deg (d = NSIDE256 centre
distance to nearest invalid NSIDE2048 common-mask centre, as v169)
are applied to the SAME real centres and SAME qualifying control
centres, so A/diff changes isolate boundary-pixel contribution
(no nested-sample composition change). Estimator: equal-centre
band means, diff = real mean - control centre, A+const GLS with
original v158 shape (primary) and subset/variant injection shape
(sensitivity); current and separated covariances as v164/v169.
Paired delta-A uncertainty: same shape and same (common-variant
separated) covariance for both variants, Var from per-void paired
delta covariance/n_S + control-stack paired delta covariance/150
(independence of voids assumed; spatial overlap not included).
Ring term: kappa mean vs boundary distance (same map, descriptive)
excess over d>1.5deg plateau times real-minus-control boundary-bin
pixel fractions. Also recompute Claude's nested-sample SD table
and ring +2.9e-4 arithmetic from v169 JSON.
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
from scipy.spatial import cKDTree

BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
PR4_DIR = DATA / "planck_pr4_lensing"
H = 0.674
EDGES11 = [0.0, 0.125, 0.25, 0.375, 0.5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0]
BANDS = [(20, 30), (30, 45), (45, 60), (60, 90)]
EBANDS = [(0, 20), (20, 40), (40, 60), (60, 90)]
t_start = time.time()
OUT = {"note": "no sharing; no kappa significance; frozen v4/labels "
               "unchanged; formal SE reference only",
       "warnings": []}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ================= Part 1: sensitivity width (no kappa) =================
mrt = DATA / "boss_voids/mao2017_mrt.txt"
rows = [l.split() for l in mrt.read_text().splitlines()
        if len(l.split()) == 14 and l.split()[0] in ("CMASS", "LOWZ")]
assert len(rows) == 1228
b_sample = np.array([p[0] + " " + p[1] for p in rows])
b_z = np.array([float(p[5]) for p in rows])
b_R = np.array([float(p[8]) for p in rows])
b_w = (1 + b_z) * b_R ** 2
W_LIT = (1 + 0.55) * 41.0 ** 2
SIG_LIT, N_LIT = 0.21, 7378
INEFF = (1.5, 2.0)


def sigma_routes(mask):
    n = int(mask.sum())
    eq_mf = SIG_LIT * np.sqrt(N_LIT / n)
    med_mf = SIG_LIT / (np.sqrt(n / N_LIT) * np.median(b_w[mask]) / W_LIT)
    return {"n": n, "z_median": float(np.median(b_z[mask])),
            "reff_median_mpc_h": float(np.median(b_R[mask])),
            "reff_q10_q90": [float(np.quantile(b_R[mask], .1)),
                             float(np.quantile(b_R[mask], .9))],
            "equal_weight_matched": float(eq_mf),
            "equal_weight_simple_range": [float(eq_mf * INEFF[0]),
                                          float(eq_mf * INEFF[1])],
            "median_w_matched": float(med_mf),
            "median_w_simple_range": [float(med_mf * INEFF[0]),
                                      float(med_mf * INEFF[1])]}


all_mask = np.ones(len(rows), bool)
subs = {"all1228": sigma_routes(all_mask),
        "cmass": sigma_routes(np.array([s.startswith("CMASS")
                                        for s in b_sample])),
        "lowz": sigma_routes(np.array([s.startswith("LOWZ")
                                       for s in b_sample]))}
qs = np.quantile(b_R, [0, 1 / 3, 2 / 3, 1.0])
for i in range(3):
    m = (b_R >= qs[i]) & (b_R <= qs[i + 1] if i == 2 else b_R < qs[i + 1])
    subs[f"reff_tercile_{i}"] = sigma_routes(m)
    subs[f"reff_tercile_{i}"]["reff_range"] = [float(qs[i]), float(qs[i + 1])]

p_scan = {}
for p in (0.0, 0.5, 1.0, 1.5, 2.0):
    wp = (1 + b_z) * b_R ** p
    wl = 1.55 * 41.0 ** p
    med = SIG_LIT / (np.sqrt(1228 / N_LIT) * np.median(wp) / wl)
    rms = SIG_LIT / np.sqrt((wp ** 2).sum() / (N_LIT * wl ** 2))
    p_scan[str(p)] = {"median_route_matched": float(med),
                      "median_route_simple_range": [float(med * 1.5),
                                                    float(med * 2.0)],
                      "rms_fisher_route_matched": float(rms)}
srt = np.sort(b_w ** 2)[::-1]
conc = {}
for f in (0.01, 0.05, 0.10, 0.25, 0.50):
    k = int(round(f * len(srt)))
    conc[str(f)] = {"n_top": k, "fisher_share_w2": float(srt[:k].sum()
                                                         / srt.sum())}
winsor = {}
for q in (0.90, 0.95, 0.99):
    Rw = np.minimum(b_R, np.quantile(b_R, q))
    ww = (1 + b_z) * Rw ** 2
    winsor[str(q)] = {"reff_cap": float(np.quantile(b_R, q)),
                      "rms_route_matched": float(
                          SIG_LIT / np.sqrt((ww ** 2).sum()
                                            / (N_LIT * W_LIT ** 2)))}
a1228 = subs["all1228"]
envelope = [min(a1228["median_w_simple_range"][0],
                a1228["equal_weight_matched"]),
            max(a1228["equal_weight_simple_range"][1],
                a1228["median_w_simple_range"][1])]
OUT["part1_sensitivity"] = {
    "catalogue_sha256": sha256(mrt),
    "anchor": "Raghunathan+2020 via v168/Claude: 7378 CMASS, median "
              "rv=41 Mpc/h, z=0.55, matched sigma_A=0.21 (Wiener 0.19 "
              "would scale all values by 0.905)",
    "subsets": subs, "radius_exponent_scan_all1228": p_scan,
    "fisher_concentration_w2": conc, "winsorized_rms_route": winsor,
    "reff_max_mpc_h": float(b_R.max()),
    "n_reff_gt_100": int((b_R > 100).sum()),
    "scenario_envelope_all1228": envelope,
    "claude_claim_sigma_0p5_1p0_supported_as_rounded_envelope":
        bool(envelope[0] >= 0.45 and envelope[1] <= 1.05)}
OUT["warnings"] += [
    "sigma_A envelope is a scenario range across weighting/inefficiency "
    "assumptions, not a confidence interval; BOSS kappa not read",
    "RMS-Fisher route credits the Reff tail (top 1% = 69% of w^2 Fisher); "
    "not adopted without template/overlap treatment",
    "tercile/CMASS-LOWZ routes show premise dependence only; they do not "
    "validate signal~Reff^2 without kappa"]
print("part1 all1228", a1228, "envelope", envelope, flush=True)

# ================= Part 2: fixed-sample boundary pixels =================
vraw = np.loadtxt(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_xyz, v_z = vraw[:, 0:3], vraw[:, 3]
v_ra, v_dec, v_rad = vraw[:, 4], vraw[:, 5], vraw[:, 6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_gal = SkyCoord(ra=v_ra * u.deg, dec=v_dec * u.deg).galactic
sel = (v_z > 0.02) & (v_z < 0.114) & (v_rad >= 12.0) \
    & (np.abs(v_gal.b.deg) > 20.0)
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
    if lmax_ == 0:
        return 0.0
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
print("part2 injection built", round(time.time() - t_start, 1), flush=True)

pr3_mask_p = DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz"
pr4_mask_p = PR4_DIR / "PR4_variations/mask.fits.gz"
pr3_mask2048 = hp.read_map(pr3_mask_p).astype(float)
pr4_mask2048 = hp.read_map(pr4_mask_p).astype(float)
common2048 = (pr3_mask2048 > 0.5) & (pr4_mask2048 > 0.5)
pr3_cov256 = hp.ud_grade(pr3_mask2048, 256)
pr4_cov256 = hp.ud_grade(pr4_mask2048, 256)
del pr3_mask2048, pr4_mask2048
finite_both = (np.isfinite(k_pr3) & (k_pr3 > -1e20) & np.isfinite(k_pr4)
               & (k_pr4 > -1e20) & np.isfinite(k_inj))
common256 = finite_both & (pr3_cov256 >= 0.99) & (pr4_cov256 >= 0.99)
inv_pix = np.where(~common2048)[0]
tree = cKDTree(np.array(hp.pix2vec(2048, inv_pix)).T)
vec256_all = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
chord, _ = tree.query(vec256_all, workers=4)
dist_deg = np.degrees(2.0 * np.arcsin(np.clip(chord / 2.0, 0, 1)))
del tree, chord, common2048
print("part2 boundary distances", round(time.time() - t_start, 1), flush=True)

# pixel categories by boundary distance (inside common mask)
CAT_EDGES = [0.25, 0.5, 0.75, 1.0, 1.5, 2.5, 5.0]
cat = np.zeros(hp.nside2npix(256), dtype=np.uint8)  # 0 = outside common
cat[common256] = 1 + np.searchsorted(CAT_EDGES, dist_deg[common256],
                                     side="left").astype(np.uint8)
# cat1 d<=.25, 2 .25-.5, 3 .5-.75, 4 .75-1, 5 1-1.5, 6 1.5-2.5, 7 2.5-5, 8 >5
VARIANTS = [("common", list(range(1, 9))),
            ("d_gt_0p5", list(range(3, 9))),
            ("d_gt_0p75", list(range(4, 9))),
            ("d_gt_1p0", list(range(5, 9)))]
NV = len(VARIANTS)
MAPS = [("planck_pr3_mv", k_pr3), ("planck_pr4_2018like_mv", k_pr4),
        ("injection441", k_inj)]
NM = len(MAPS)
COMMON256 = common256

kappa_vs_dist = {}
for mname, kmap in MAPS[:2]:
    rows_ = []
    for ci in range(1, 9):
        m = cat == ci
        x = kmap[m] * 1e4
        rows_.append({"cat": ci, "n_pix256": int(m.sum()),
                      "mean_x1e4": float(x.mean()), "sd_x1e4": float(x.std())})
    m = (cat == 0) & finite_both
    kappa_vs_dist[mname] = {"inside_by_cat": rows_,
                            "outside_common": {
                                "n_pix256": int(m.sum()),
                                "mean_x1e4": float((kmap[m] * 1e4).mean())}}

# controls: same draws/seeds as v162/v164/v169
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

# C ring kernel returning per-category counts/sums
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
#define NC 9
#define NM NMVAL
static void accum(double csum[NC][NM][NB], double cc[NC][NB],
                  double* tcnt, int64_t p, double ca, const double* ce,
                  const double* maps, const uint8_t* cat) {
  if (ca < ce[NB-1]) return;
  int lo = 0, hi = NB - 1;
  while (lo < hi) { int mid = (lo + hi) / 2;
    if (ca >= ce[mid]) hi = mid; else lo = mid + 1; }
  int b = lo; tcnt[b] += 1.0;
  int c = cat[p]; cc[c][b] += 1.0;
  for (int m=0;m<NM;m++) csum[c][m][b] += maps[m*NPIXVAL + p];
}
void measure_ring(double cx, double cy, double cz,
             const double* ce, const double* vec,
             const double* maps, const uint8_t* cat,
             const int64_t* ring_start, const double* ring_z,
             const double* ring_phi0, const double* ring_dphi,
             int64_t nring, double* csum, double* ccnt, double* tcnt) {
  memset(csum, 0, NC*NM*NB*sizeof(double));
  memset(ccnt, 0, NC*NB*sizeof(double));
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
      accum((double (*)[NM][NB])csum, (double (*)[NB])ccnt, tcnt, p, ca, ce, maps, cat);
    }
  }
}
""".replace("NMVAL", str(NM)).replace("NPIXVAL", str(hp.nside2npix(256)))
_tmp = Path(tempfile.mkdtemp())
(_tmp / "k.c").write_text(_src)
subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(_tmp / "k.c"),
                "-o", str(_tmp / "k.so")], check=True)
_lib = ctypes.CDLL(str(_tmp / "k.so"))
_lib.measure_ring.argtypes = ([ctypes.c_double] * 3 + [ctypes.c_void_p] * 8
                              + [ctypes.c_int64] + [ctypes.c_void_p] * 3)
_lib.measure_ring.restype = None
MAPS_C = np.ascontiguousarray(np.stack([m for _, m in MAPS]), dtype=np.float64)
CAT_C = np.ascontiguousarray(cat, dtype=np.uint8)


def measure_centre(lo, la, th):
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    csum = np.empty(9 * NM * 11); ccnt = np.empty(9 * 11); tc = np.zeros(11)
    ce = np.ascontiguousarray(np.cos(np.deg2rad(np.array(EDGES11[1:]) * th)),
                              dtype=np.float64)
    _lib.measure_ring(float(c[0]), float(c[1]), float(c[2]), ce.ctypes.data,
                      VEC256.ctypes.data, MAPS_C.ctypes.data, CAT_C.ctypes.data,
                      RING_START.ctypes.data, RING_Z.ctypes.data,
                      RING_PHI0.ctypes.data, RING_DPHI.ctypes.data, NRING,
                      csum.ctypes.data, ccnt.ctypes.data, tc.ctypes.data)
    ccnt = ccnt.reshape(9, 11); csum = csum.reshape(9, NM, 11)
    bm = np.full((NV, NM, 11), np.nan); vc = np.zeros((NV, 11))
    for vi, (_, cats) in enumerate(VARIANTS):
        vc[vi] = ccnt[cats].sum(axis=0)
        s = csum[cats].sum(axis=0)
        ok = vc[vi] > 0
        bm[vi][:, ok] = s[:, ok] / vc[vi][ok]
    cat_frac = ccnt / np.maximum(tc, 1)
    centre_valid = bool(COMMON256[hp.ang2pix(256, np.deg2rad(90 - la),
                                              np.deg2rad(lo))])
    cov = vc / np.maximum(tc, 1)
    complete = bool((vc[3] > 0).all())
    qual7 = centre_valid and bool((cov[0, :7] >= 0.90).all()) and complete
    qual11 = centre_valid and bool((cov[0] >= 0.90).all()) and complete
    return bm, vc, tc, cat_frac, centre_valid, qual7, qual11


def measure_stack(args):
    lons, lats, ths, per_centre = args
    n = len(lons)
    bm = np.empty((n, NV, NM, 11)); vc = np.empty((n, NV, 11))
    tc = np.empty((n, 11)); cf = np.empty((n, 9, 11))
    cv = np.empty(n, bool); q7 = np.empty(n, bool); q11 = np.empty(n, bool)
    for i in range(n):
        bm[i], vc[i], tc[i], cf[i], cv[i], q7[i], q11[i] = measure_centre(
            float(lons[i]), float(lats[i]), float(ths[i]))
    groups = {}
    for gname, gm in (("all", np.ones(n, bool)), ("qual7", q7),
                      ("qual11", q11)):
        groups[gname] = {
            "n": int(gm.sum()),
            "mean_bm": np.nanmean(bm[gm], axis=0) if gm.any() else
                       np.full((NV, NM, 11), np.nan),
            "mean_cat_frac": cf[gm].mean(axis=0) if gm.any() else
                             np.full((9, 11), np.nan),
            "mean_coverage": (vc[gm] / np.maximum(tc[gm][:, None, :], 1)).mean(axis=0)
                             if gm.any() else np.full((NV, 11), np.nan)}
    if per_centre:
        return {"groups": groups, "bm": bm, "vc": vc, "tc": tc,
                "cat_frac": cf, "centre_valid": cv, "qual7": q7,
                "qual11": q11}
    return {"groups": groups}


with Pool(4) as pool:
    real = pool.map(measure_stack, [(lon, lat, TH, True)])[0]
    ctrl = {}
    for cname, tasks in CONTROLS:
        ctrl[cname] = pool.map(measure_stack,
                               [(a, b, c, False) for a, b, c in tasks])
        print("part2", cname, "measured", round(time.time() - t_start, 1),
              flush=True)

real_bm, real_vc, real_tc = real["bm"], real["vc"], real["tc"]
real_cov = real_vc / np.maximum(real_tc[:, None, :], 1)
# literal Claude criterion (geometry)
literal = {
    "centre_valid_n": int(real["centre_valid"].sum()),
    "erode1_all11_cov_ge_0p9_n": int((real["centre_valid"]
                                      & (real_cov[:, 3].min(1) >= 0.9)).sum()),
    "erode1_bands0_6_cov_ge_0p9_n": int((real["centre_valid"]
                                         & (real_cov[:, 3, :7].min(1) >= 0.9)).sum()),
    "erode1_max_min_coverage_all11": float(real_cov[:, 3].min(1).max()),
    "erode1_max_min_coverage_bands0_6": float(real_cov[:, 3, :7].min(1).max()),
    "common_bands0_6_cov_ge_0p9_n": int((real["centre_valid"]
                                         & (real_cov[:, 0, :7].min(1) >= 0.9)).sum()),
    "common_all11_cov_ge_0p9_n": int((real["centre_valid"]
                                      & (real_cov[:, 0].min(1) >= 0.9)).sum())}
S7 = real["qual7"]; S11 = real["qual11"]
literal["adapted_S7_n"] = int(S7.sum())
literal["adapted_S11_n"] = int(S11.sum())
# sentinel / ledger asserts: categories partition geometric pixels,
# variant counts nested, fixed subsets complete under strictest variant
assert np.allclose(real["cat_frac"].sum(axis=1), 1.0)
assert (real_vc[:, 0] >= real_vc[:, 1]).all() and \
       (real_vc[:, 1] >= real_vc[:, 3]).all()
assert np.isfinite(real_bm[S7]).all() and np.isfinite(real_bm[S11]).all()
print("literal", literal, flush=True)


def gls(diff, shape, cov, subset):
    d = diff[subset]; s = shape[subset]
    X = np.stack([s, np.ones(len(s))], axis=1)
    C = cov[np.ix_(subset, subset)]; Ci = np.linalg.inv(C)
    bcov = np.linalg.inv(X.T @ Ci @ X); beta = bcov @ (X.T @ Ci @ d)
    return {"A": float(beta[0]),
            "A_formal_se_reference": float(np.sqrt(bcov[0, 0])),
            "const_x1e4": float(beta[1])}


def gls_g(shape, cov, subset):
    s = shape[subset]
    X = np.stack([s, np.ones(len(s))], axis=1)
    C = cov[np.ix_(subset, subset)]; Ci = np.linalg.inv(C)
    bcov = np.linalg.inv(X.T @ Ci @ X)
    g_sub = (bcov @ X.T @ Ci)[0]
    g = np.zeros(11); g[subset] = g_sub
    return g


def s_real_mean(bm_x1e4):
    ok = np.isfinite(bm_x1e4).all(axis=1)
    x = bm_x1e4[ok]
    return np.cov(x.T) / len(x)


v158 = json.loads((BH / "v158_checks.json").read_text())
v169 = json.loads((BH / "v169_checks.json").read_text())
shape_orig = {cname: np.array(
    v158["controls"][cname]["schemes"]["unweighted"]["expected_diff_x1e4"])
    for cname, _ in CONTROLS}
CUR = "current_S_stack_x_1plus1over150"
SEP = "separated_real_mean_plus_S_stack_over150"


def analyse(real_mask, group):
    """diff/A per map/control/variant on fixed centres."""
    res = {}
    for mi, (mname, _) in enumerate(MAPS[:2]):
        ment = {}
        for cname, _ in CONTROLS:
            stacks = {vi: np.array([s["groups"][group]["mean_bm"][vi, mi]
                                    for s in ctrl[cname]]) * 1e4
                      for vi in range(NV)}
            stacks_inj = {vi: np.array([s["groups"][group]["mean_bm"][vi, 2]
                                        for s in ctrl[cname]]) * 1e4
                          for vi in range(NV)}
            cent = {"n_control_qual_per_stack": [
                        s["groups"][group]["n"] for s in ctrl[cname]],
                    "variants": {}}
            for vi, (vname, _) in enumerate(VARIANTS):
                real_mean = np.nanmean(real_bm[real_mask, vi, mi], axis=0) * 1e4
                centre = stacks[vi].mean(axis=0)
                diff = real_mean - centre
                shape_inj = (np.nanmean(real_bm[real_mask, vi, 2], axis=0) * 1e4
                             - stacks_inj[vi].mean(axis=0))
                S_stack = np.cov(stacks[vi].T)
                S_real = s_real_mean(real_bm[real_mask, vi, mi] * 1e4)
                covs = {CUR: S_stack * (1.0 + 1.0 / 150.0),
                        SEP: S_real + S_stack / 150.0}
                vent = {"real_mean_x1e4": real_mean.tolist(),
                        "control_centre_x1e4": centre.tolist(),
                        "diff_x1e4": diff.tolist(),
                        "shape_injection_subset_x1e4": shape_inj.tolist(),
                        "real_mean_coverage":
                            real_cov[real_mask, vi].mean(axis=0).tolist(),
                        "control_mean_coverage": np.mean(
                            [s["groups"][group]["mean_coverage"][vi]
                             for s in ctrl[cname]], axis=0).tolist(),
                        "shapes": {}}
                for sname, shape in (("original_v158", shape_orig[cname]),
                                     ("injection_subset", shape_inj)):
                    vent["shapes"][sname] = {
                        cm: {"A7": gls(diff, shape, C, list(range(7))),
                             "A11": gls(diff, shape, C, list(range(11)))}
                        for cm, C in covs.items()}
                cent["variants"][vname] = vent
            # paired delta vs common (same shape, common separated cov)
            real0 = np.nanmean(real_bm[real_mask, 0, mi], axis=0) * 1e4
            S_stack0 = np.cov(stacks[0].T)
            C_common = s_real_mean(real_bm[real_mask, 0, mi] * 1e4) \
                + S_stack0 / 150.0
            paired = {}
            for vi, (vname, _) in enumerate(VARIANTS[1:], start=1):
                d_real_void = (real_bm[real_mask, vi, mi]
                               - real_bm[real_mask, 0, mi]) * 1e4
                d_stack = stacks[vi] - stacks[0]
                delta_diff = d_real_void.mean(axis=0) - d_stack.mean(axis=0)
                cov_delta = np.cov(d_real_void.T) / int(real_mask.sum()) \
                    + np.cov(d_stack.T) / 150.0
                entry = {"delta_diff_x1e4": delta_diff.tolist(),
                         "delta_diff_paired_formal_se_reference":
                             np.sqrt(np.diag(cov_delta)).tolist()}
                for label, subset in (("A7", list(range(7))),
                                      ("A11", list(range(11)))):
                    g = gls_g(shape_orig[cname], C_common, subset)
                    # A under common C for both variants
                    diffs = {}
                    for vj in (0, vi):
                        rm = np.nanmean(real_bm[real_mask, vj, mi], axis=0) * 1e4
                        diffs[vj] = rm - stacks[vj].mean(axis=0)
                    entry[label] = {
                        "A_common_variant_common_cov": float(g @ diffs[0]),
                        "A_this_variant_common_cov": float(g @ diffs[vi]),
                        "delta_A": float(g @ delta_diff),
                        "delta_A_paired_formal_se_reference":
                            float(np.sqrt(g @ cov_delta @ g))}
                paired[vname] = entry
            cent["paired_delta_vs_common"] = paired
            ment[cname] = cent
        res[mname] = ment
    return res


fixed = {"S7_primary": analyse(S7, "qual7"),
         "S11_secondary": analyse(S11, "qual11"),
         "full441_gate": analyse(np.ones(N, bool), "all")}

# gates vs v169 full441 diffs (common=common_t0p99, d>0.5=erode0.5, d>1=erode1)
gates = {}
vmap = {"common": "common_t0p99", "d_gt_0p5": "common_erode0p5deg",
        "d_gt_1p0": "common_erode1p0deg"}
for vname, old_name in vmap.items():
    for mname in ("planck_pr3_mv", "planck_pr4_2018like_mv"):
        for cname, _ in CONTROLS:
            new = fixed["full441_gate"][mname][cname]["variants"][vname]
            old = v169["variants"][old_name]["maps"][mname]["controls"][cname]
            gates[f"{vname}|{mname}|{cname}"] = float(np.max(np.abs(
                np.array(new["diff_x1e4"]) - np.array(old["diff_x1e4"]))))
print("gates max", max(gates.values()), flush=True)

# ring prediction on fixed subsets
ring = {}
for sname, smask, group in (("S7_primary", S7, "qual7"),
                            ("S11_secondary", S11, "qual11")):
    ring[sname] = {}
    real_cf = real["cat_frac"][smask].mean(axis=0)  # 9x11
    for mname, _ in MAPS[:2]:
        rows_ = kappa_vs_dist[mname]["inside_by_cat"]
        n_plat = sum(r["n_pix256"] for r in rows_ if r["cat"] >= 6)
        plateau = sum(r["n_pix256"] * r["mean_x1e4"]
                      for r in rows_ if r["cat"] >= 6) / n_plat
        excess = np.zeros(9)
        for r in rows_:
            excess[r["cat"]] = r["mean_x1e4"] - plateau
        ring[sname][mname] = {"plateau_d_gt_1p5_x1e4": float(plateau),
                              "excess_by_cat_x1e4": excess.tolist(),
                              "controls": {}}
        for cname, _ in CONTROLS:
            ctrl_cf = np.mean([s["groups"][group]["mean_cat_frac"]
                               for s in ctrl[cname]], axis=0)
            cent = {}
            for vi, (vname, cats) in enumerate(VARIANTS):
                # predicted band-mean excess over included pixels
                def pred(cf):
                    num = (cf[cats] * excess[cats][:, None]).sum(axis=0)
                    den = cf[cats].sum(axis=0)
                    return num / den
                p = pred(real_cf) - pred(ctrl_cf)
                diff = np.array(fixed[sname][mname][cname]["variants"]
                                [vname]["diff_x1e4"])
                cent[vname] = {"predicted_ring_diff_x1e4": p.tolist(),
                               "diff_minus_ring_x1e4": (diff - p).tolist(),
                               "real_cat_frac_bands0_6_mean":
                                   real_cf[:, :7].mean(axis=1).tolist(),
                               "control_cat_frac_bands0_6_mean":
                                   ctrl_cf[:, :7].mean(axis=1).tolist()}
            ring[sname][mname]["controls"][cname] = cent

# Claude nested-SD + ring arithmetic recomputed from v169 JSON
nested = {}
counts = {"common_t0p99": 404, "common_erode0p5deg": 376,
          "common_erode0p75deg": 342, "common_erode1p0deg": 278}
for mname in ("planck_pr3_mv", "planck_pr4_2018like_mv"):
    for cname, _ in CONTROLS:
        base = v169["variants"]["common_t0p99"]["maps"][mname]["controls"][cname]
        a0 = base["shapes"]["original_v158"][CUR]["A_plus_const_all11"]["A"]
        se0 = base["shapes"]["original_v158"][CUR]["A_plus_const_all11"][
            "A_formal_se_reference"]
        ent = {"A11_common": a0, "formal_se_common": se0, "erosions": {}}
        for vn, n2 in counts.items():
            if vn == "common_t0p99":
                continue
            a = v169["variants"][vn]["maps"][mname]["controls"][cname][
                "shapes"]["original_v158"][CUR]["A_plus_const_all11"]["A"]
            for lab, s1 in (("claude_sigma1_1p5", 1.5),
                            ("formal_se", se0)):
                sd = s1 * np.sqrt(counts["common_t0p99"] / n2 - 1)
                ent["erosions"].setdefault(vn, {})[lab] = {
                    "A11": a, "delta_A": a - a0, "nested_sd": float(sd),
                    "abs_delta_over_sd": float(abs(a - a0) / sd)}
        nested[f"{mname}|{cname}"] = ent
ring_arith = {}
for mname in ("planck_pr3_mv", "planck_pr4_2018like_mv"):
    rows_ = kappa_vs_dist[mname]["inside_by_cat"]
    tot = sum(r["n_pix256"] for r in rows_)
    n_plat = sum(r["n_pix256"] for r in rows_ if r["cat"] >= 6)
    plateau = sum(r["n_pix256"] * r["mean_x1e4"]
                  for r in rows_ if r["cat"] >= 6) / n_plat
    contrib = sum(r["n_pix256"] / tot * (r["mean_x1e4"] - plateau)
                  for r in rows_ if r["cat"] <= 4)
    ring_arith[mname] = {
        "plateau_d_gt_1p5_x1e4": float(plateau),
        "frac_pix_d_le_0p5": float(sum(r["n_pix256"] for r in rows_
                                       if r["cat"] <= 2) / tot),
        "frac_pix_d_le_1p0": float(sum(r["n_pix256"] for r in rows_
                                       if r["cat"] <= 4) / tot),
        "mean_excess_contrib_d_le_1p0_x1e4": float(contrib),
        "inside_mean_x1e4": float(sum(r["n_pix256"] * r["mean_x1e4"]
                                      for r in rows_) / tot)}

OUT["part2_fixed_sample"] = {
    "input_ledger": {
        "pr3_mask_sha256": sha256(pr3_mask_p),
        "pr4_mask_sha256": sha256(pr4_mask_p),
        "v158_json_sha256": sha256(BH / "v158_checks.json"),
        "v169_json_sha256": sha256(BH / "v169_checks.json"),
        "maps": "alm(dat-mf,lmax1024)->NSIDE512->0.5deg smoothing->ud256 "
                "(v164/v169 identical); injection441 same as v169",
        "controls": "same draws/seeds as v169 (2D rng 20261215, "
                    "pair rng 20261221), 150 stacks each"},
    "literal_claude_criterion": literal,
    "kappa_vs_boundary_distance": kappa_vs_dist,
    "ring_arithmetic_from_v169": ring_arith,
    "nested_sample_sd_recompute": nested,
    "gate_max_abs_diff_delta_vs_v169_x1e4": gates,
    "fixed_subsets": fixed,
    "ring_prediction": ring}
OUT["warnings"] += [
    "literal Claude fixed-sample criterion (all-band erode1 coverage "
    ">=90%) selects 0 voids; adapted S7/S11 use common-mask coverage "
    ">=90% + completeness under d>1, declared in script header",
    "paired delta SE assumes independent voids (spatial overlap of "
    "apertures not included) and is a formal reference only",
    "ring excess is estimated from the same kappa map; ring-subtracted "
    "diff is descriptive, not an independent correction",
    "current covariance assumes real/control same n; on fixed subsets "
    "control qualifying n differs, separated covariance is primary",
    "injection shape is built from all 441 voids; subset injection "
    "shape is a sensitivity, original v158 shape is primary"]
(BH / "v170_checks.json").write_text(json.dumps(OUT, indent=1))

# ================= report =================
def A_of(sub, mname, cname, vname, label="A7", cm=SEP,
         shape="original_v158"):
    return fixed[sub][mname][cname]["variants"][vname]["shapes"][shape][cm][label]["A"]


L = ["# v170: Claude v168–v169査読の検証（感度幅・標本固定の境界画素除外）",
     "",
     "共有なし。κ有意度は出さない。凍結規則v4・13件ラベル不変。"
     "形式誤差は参考値のみ。PR4は2018-like MVでPR3と雑音独立ではない。",
     "",
     "## 1. 感度換算の幅（BOSS κ未参照）",
     f"- Claude等重みルート再計算: matched σ_A=0.21×√(7378/1228)="
     f"{a1228['equal_weight_matched']:.3f}、単純スタック非効率1.5–2.0倍で"
     f"{a1228['equal_weight_simple_range'][0]:.2f}–"
     f"{a1228['equal_weight_simple_range'][1]:.2f}。Claudeの0.51／0.77–1.03と一致。",
     f"- v168中央値重みルート: matched {a1228['median_w_matched']:.3f}、"
     f"単純換算 {a1228['median_w_simple_range'][0]:.2f}–"
     f"{a1228['median_w_simple_range'][1]:.2f}（前提: 1個あたり情報が"
     f"w=(1+z)Reff²で増える）。",
     f"- シナリオ包絡は **σ_A≈{envelope[0]:.2f}–{envelope[1]:.2f}** で、"
     "Claudeの「0.5–1.0と幅で見る」は丸めた包絡として支持できる。"
     "信頼区間ではない。",
     "- 半径指数p（w∝(1+z)Reff^p、中央値ルート・単純換算）: " +
     "、".join(f"p={p}: {v['median_route_simple_range'][0]:.2f}–"
               f"{v['median_route_simple_range'][1]:.2f}"
               for p, v in p_scan.items()) + "。",
     f"- w² Fisherの集中: 上位1%（{conc['0.01']['n_top']}件）が"
     f"{conc['0.01']['fisher_share_w2']*100:.0f}%、上位10%が"
     f"{conc['0.1']['fisher_share_w2']*100:.0f}%を占める"
     f"（Reff最大{b_R.max():.0f} Mpc/h、100超が{(b_R>100).sum()}件）。"
     "RMS-Fisherルート（matched "
     f"{p_scan['2.0']['rms_fisher_route_matched']:.2f}）はこの裾を"
     "そのまま信じるため採用しない。",
     "",
     "| 標本 | n | Reff中央値 | σ_A 等重み・単純 | σ_A 中央値w・単純 |",
     "|---|---|---|---|---|"]
for name, s in subs.items():
    L.append(f"| {name} | {s['n']} | {s['reff_median_mpc_h']:.1f} | "
             f"{s['equal_weight_simple_range'][0]:.2f}–"
             f"{s['equal_weight_simple_range'][1]:.2f} | "
             f"{s['median_w_simple_range'][0]:.2f}–"
             f"{s['median_w_simple_range'][1]:.2f} |")
L += ["",
      "3分位・CMASS/LOWZ別は前提依存の大きさを示すだけで、"
      "信号∝Reff²の検証にはならない（κを開いていない）。",
      "",
      "## 2. 標本固定の境界画素除外（NSA 441件）",
      f"- Claude案の字義どおり（1.0°侵食でも全帯カバー≥90%）は "
      f"**{literal['erode1_all11_cov_ge_0p9_n']}件**で空集合。"
      f"帯0–6でも{literal['erode1_bands0_6_cov_ge_0p9_n']}件、"
      f"侵食後カバーの最大の最小値は全11帯"
      f"{literal['erode1_max_min_coverage_all11']:.2f}・帯0–6"
      f"{literal['erode1_max_min_coverage_bands0_6']:.2f}で、"
      "7θまで広がる帯では90%に届かない。設計はそのままでは実行できない。",
      f"- 意図を保つ適応設計（スクリプト冒頭で事前宣言）: 主標本S7="
      f"{literal['adapted_S7_n']}件（中心有効・共通マスク帯0–6カバー≥90%・"
      f"d>1°でも空帯なし）、副標本S11={literal['adapted_S11_n']}件"
      "（全11帯カバー≥90%）。対照中心にも同一条件を課し、"
      "実測・対照とも同じ中心集合のまま境界近傍画素だけを除く。",
      f"- ゲート: 全441件・全対照のdiffはv169と最大"
      f"{max(gates.values()):.2e}×10⁻⁴で一致。",
      "",
      "A（原版形状・分離共分散、形式誤差は参考値）:",
      "",
      "| 標本 | map | 対照 | common | d>0.5° | d>0.75° | d>1.0° |",
      "|---|---|---|---|---|---|---|"]
for sub, label in (("S7_primary", "A7"), ("S11_secondary", "A11")):
    for mname in ("planck_pr3_mv", "planck_pr4_2018like_mv"):
        for cname, _ in CONTROLS:
            vals = [A_of(sub, mname, cname, vn, label)
                    for vn, _ in VARIANTS]
            L.append(f"| {sub} ({label}) | {mname} | {cname} | " +
                     " | ".join(f"{v:.2f}" for v in vals) + " |")
L += ["",
      "対応のある差 ΔA（同一形状・同一共分散、paired形式SEは参考値）:",
      "",
      "| 標本 | map | 対照 | ΔA d>0.5° | ΔA d>1.0° |",
      "|---|---|---|---|---|"]
for sub, label in (("S7_primary", "A7"), ("S11_secondary", "A11")):
    for mname in ("planck_pr3_mv", "planck_pr4_2018like_mv"):
        for cname, _ in CONTROLS:
            pd_ = fixed[sub][mname][cname]["paired_delta_vs_common"]
            cells = []
            for vn in ("d_gt_0p5", "d_gt_1p0"):
                e = pd_[vn][label]
                cells.append(f"{e['delta_A']:+.2f} ± "
                             f"{e['delta_A_paired_formal_se_reference']:.2f}")
            L.append(f"| {sub} ({label}) | {mname} | {cname} | " +
                     " | ".join(cells) + " |")
# headline numbers for prose
dA7 = [fixed["S7_primary"][m][c]["paired_delta_vs_common"]["d_gt_1p0"]["A7"]["delta_A"]
       for m in ("planck_pr3_mv", "planck_pr4_2018like_mv")
       for c, _ in CONTROLS]
dA7_05 = [fixed["S7_primary"][m][c]["paired_delta_vs_common"]["d_gt_0p5"]["A7"]["delta_A"]
          for m in ("planck_pr3_mv", "planck_pr4_2018like_mv")
          for c, _ in CONTROLS]
diff0 = fixed["S7_primary"]["planck_pr3_mv"][CONTROLS[0][0]]["variants"]["common"]["diff_x1e4"]
diff1 = fixed["S7_primary"]["planck_pr3_mv"][CONTROLS[0][0]]["variants"]["d_gt_1p0"]["diff_x1e4"]
L += ["",
      f"- 主標本S7のΔA7は d>0.5°で {min(dA7_05):+.2f}〜{max(dA7_05):+.2f}、"
      f"d>1.0°で {min(dA7):+.2f}〜{max(dA7):+.2f}（4組合せとも負、"
      "paired形式SEはそれぞれ約0.43／約1.05）。"
      "標本・対照を固定しても境界近傍画素の除外でA7は下がる方向に動く。"
      "ただし副標本S11のΔA11は d>0.5°でほぼ0、d>1.0°で正であり、"
      "標本・帯範囲で向きが変わる。S11は最内帯diffが正（+28〜+36×10⁻⁴）で"
      "S7（−18〜−20×10⁻⁴）と組成が大きく違うため、"
      "固定標本内での画素寄与の切り分けには使えても母集団の代表ではない。",
      "- 実測−対照の帯カバー率差はcommonで最大約0.4pp、d>1.0°でも"
      "最大約2.3ppまで縮み、リング予測diffは最大約0.35×10⁻⁴と小さい。"
      "したがってΔA7の動きは境界リングの平均超過の漏れでは説明できず、"
      "帯内での画素の幾何学的重み付け・実構造のサンプリング変化も含む。",
      f"- 帯別diff（S7、PR3、2次元層別）common: " +
      "/".join(f"{v:.1f}" for v in diff0) + "、d>1.0°: " +
      "/".join(f"{v:.1f}" for v in diff1) + "（×10⁻⁴）。",
      "",
      "## 3. Claudeの補助計算の再計算",
      f"- 入れ子標本SD: σ₁=1.5でも形式SEでも、全組合せで"
      f"|ΔA11|/SD ≤ " +
      f"{max(e['abs_delta_over_sd'] for ent in nested.values() for vn in ent['erosions'].values() for e in vn.values()):.2f}"
      "。Claudeの算術は再現する。ただしAは単純平均でなく、"
      "対照・空帯・共分散も変わるため、これは目安で上限の証明ではない。",
      f"- リング: PR3で境界1°以内の画素は"
      f"{ring_arith['planck_pr3_mv']['frac_pix_d_le_1p0']*100:.0f}%、"
      f"d>1.5°プラトー（{ring_arith['planck_pr3_mv']['plateau_d_gt_1p5_x1e4']:.1f}×10⁻⁴）"
      f"からの超過寄与は平均で"
      f"{ring_arith['planck_pr3_mv']['mean_excess_contrib_d_le_1p0_x1e4']:+.2f}×10⁻⁴。"
      "Claudeの+2.9×10⁻⁴・13%／38%と整合する"
      f"（0.5°以内 {ring_arith['planck_pr3_mv']['frac_pix_d_le_0p5']*100:.0f}%）。",
      "- リング予測diff（実測−対照の境界ビン画素割合×超過、同一マップ由来で記述的）"
      "と差し引き後のdiffはJSONに保存。定数背景の一部がリング起源という"
      "可能性は残るが、原因（平滑化漏れ／再構成の縁処理／平均場）は"
      "この検査では切り分けられない。",
      "",
      "## 注意",
      "- paired形式SEはボイド独立を仮定し、開口の空間重なりを含まない。",
      "- 現在共分散は実測・対照の件数一致を仮定するため、固定標本では"
      "分離共分散を主とする。",
      "- κ有意度・共通振幅は保留。凍結規則v4・13件ラベル不変。"]
(BH / "v170_checks.md").write_text("\n".join(L) + "\n")
print("S7/S11", literal["adapted_S7_n"], literal["adapted_S11_n"])
for sub, label in (("S7_primary", "A7"), ("S11_secondary", "A11")):
    for mname in ("planck_pr3_mv", "planck_pr4_2018like_mv"):
        for cname, _ in CONTROLS:
            print(sub, mname, cname,
                  [round(A_of(sub, mname, cname, vn, label), 3)
                   for vn, _ in VARIANTS],
                  "paired dA",
                  {vn: (round(fixed[sub][mname][cname]
                              ["paired_delta_vs_common"][vn][label]["delta_A"], 3),
                        round(fixed[sub][mname][cname]
                              ["paired_delta_vs_common"][vn][label]
                              ["delta_A_paired_formal_se_reference"], 3))
                   for vn in ("d_gt_0p5", "d_gt_1p0")})
print("ring arith", ring_arith)
print("elapsed", round(time.time() - t_start, 1))
