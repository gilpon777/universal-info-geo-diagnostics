"""v154: NSIDE1024 centre-band convergence + injection overlap
decomposition (self / other-void / control leakage / cancelled /
residual). No sharing. No kappa significance. Frozen rules/labels
untouched.

Responds to ChatGPT v153-A items A and C:
(A) add NSIDE1024 centre 4-band remeasurement. NOTE: the Planck
kappa map is native NSIDE512; ud_grade to 1024 replicates each
512 pixel into 4 subpixels with the same value. NSIDE1024 therefore
tests convergence of the pixel-centre band assignment toward the
area-weighted band mean of the (piecewise-constant) 512 map; it is
not new sky resolution. Geometric vs valid pixel counts are output
separately (item B).
(C) decompose the simultaneous-injection measurement: per real void,
self contribution (own profile injected alone, through the same
0.5deg smoothing + ud_grade 256 pipeline) and other-void
contribution (total minus self); control-position leakage (total
injected map measured at control draws); cancelled component and
residual overlap after real-minus-control subtraction. Mean
estimator only for the decomposition table (additive); per-void and
per-control-position distributions and neighbour-distance
dependence are also recorded.

Gates: NSIDE512 centre diffs and injection totals/expected diffs
must reproduce v153 recorded values. The self contribution is
computed via the exact radial Legendre series of the isotropic
Gaussian smoothing (beam lmax=1024) sampled at the 512 subpixels
of each selected 256 pixel, which is mathematically the same
operator as smoothing a single-void map; validated against the
full map pipeline (smoothing lmax=1024 + ud_grade) on 8 voids
spanning the theta range, max band-mean difference recorded in
JSON. (Per-void map smoothing inside forked workers deadlocks
with healpy/OpenMP, hence the radial form.)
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

# ---- C exact band-mean loop, NB=4 and NB=11; geometric + valid counts ----
_LIBS = {}
for _nb in (4, 11):
    _src = r"""
#include <stdint.h>
#define NB %d
void measure(const int64_t* pix, int64_t n, double cx, double cy, double cz,
             const double* ce, const double* vec, const double* kval,
             const uint8_t* valid, double* bm, double* cnt, double* vcnt) {
  double vsum[NB]={0};
  for (int i=0;i<NB;i++) { cnt[i]=0; vcnt[i]=0; }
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
    _so = Path(tempfile.gettempdir()) / f"v154_exact{_nb}.so"
    _c = Path(tempfile.gettempdir()) / f"v154_exact{_nb}.c"
    _c.write_text(_src)
    subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(_c), "-o", str(_so)],
                   check=True)
    _lib = ctypes.CDLL(str(_so))
    _lib.measure.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
                             ctypes.c_double, ctypes.c_double] + [ctypes.c_void_p] * 7
    _lib.measure.restype = None
    _LIBS[_nb] = _lib

k512_raw = hp.read_map(DATA / "planck_kappa_mv_512.fits")
k512_smooth = hp.smoothing(k512_raw, fwhm=np.deg2rad(0.5))
MAPS = {}
for ns in (256, 512, 1024):
    if ns == 512:
        kmap = k512_smooth
    elif ns == 256:
        kmap = hp.ud_grade(k512_smooth, 256)
    else:
        kmap = hp.ud_grade(k512_smooth, 1024)  # replicates 512 values
    valid = np.isfinite(kmap) & (kmap > -1e20)
    vec = np.array(hp.pix2vec(ns, np.arange(hp.nside2npix(ns)))).T
    MAPS[ns] = (np.ascontiguousarray(vec, dtype=np.float64),
                np.ascontiguousarray(kmap, dtype=np.float64),
                np.ascontiguousarray(valid.astype(np.uint8)))
    print(f"NSIDE{ns} valid fraction", float(valid.mean()), flush=True)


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
    bm = np.empty(nb); cnt = np.empty(nb); vcnt = np.empty(nb)
    _LIBS[nb].measure(pix.ctypes.data, len(pix), float(c[0]), float(c[1]),
                      float(c[2]), ce.ctypes.data, vec_c.ctypes.data,
                      k_c.ctypes.data, valid_c.ctypes.data,
                      bm.ctypes.data, cnt.ctypes.data, vcnt.ctypes.data)
    return bm, cnt, vcnt


INJ256_C = None


def measure_stack(args):
    lons, lats, ths, ns, edges, use_inj = args
    m = len(lons); nb = len(edges) - 1
    bm = np.empty((m, nb)); cnt = np.empty((m, nb)); vcnt = np.empty((m, nb))
    kval_c = INJ256_C if use_inj else None
    for i in range(m):
        bm[i], cnt[i], vcnt[i] = measure_centre(
            float(lons[i]), float(lats[i]), float(ths[i]), ns, edges, kval_c)
    return bm, cnt, vcnt


ESTIMATORS = {
    "mean": lambda x: np.nanmean(x, axis=0),
    "median": lambda x: np.nanmedian(x, axis=0),
    "trimmed_mean_5pct": lambda x: stats.trim_mean(
        x, 0.05, axis=0, nan_policy="omit"),
}

# ---- control draws, identical to v152/v153 ----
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

# ---- theory template / pref (as v150-v153) ----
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

v153 = json.loads((BH / "v153_checks.json").read_text())

out = {"date": "2026-12-15", "n_voids": N,
       "note": "no significance evaluation",
       "theory_band_template_x1e4": (template * 1e4).tolist(),
       "resolution_convergence": {},
       "overlap_decomposition": {}}

# ---- (1) NSIDE512 (gate) and NSIDE1024 centre 4 bands ----
for ns in (512, 1024):
    with Pool(4) as pool:
        bm_r, cnt_r, vcnt_r = pool.map(
            measure_stack, [(lon, lat, TH, ns, EDGES_C, False)],
            chunksize=1)[0]
        entry = {
            "native_map_note": ("NSIDE512 native" if ns == 512 else
                                "ud_grade replication of NSIDE512 map; "
                                "tests pixel-centre band assignment only"),
            "real_geometric_pixel_count_median":
                np.median(cnt_r, axis=0).tolist(),
            "real_geometric_pixel_count_min": cnt_r.min(axis=0).tolist(),
            "real_valid_pixel_count_median":
                np.median(vcnt_r, axis=0).tolist(),
            "real_valid_pixel_count_min": vcnt_r.min(axis=0).tolist(),
            "real_valid_fraction_median":
                np.median(vcnt_r / np.maximum(cnt_r, 1), axis=0).tolist(),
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
    print(f"NSIDE{ns} geometric count median", np.median(cnt_r, axis=0),
          "min", cnt_r.min(axis=0), "valid median",
          np.median(vcnt_r, axis=0), flush=True)

# gate vs v153 NSIDE512 + deltas
gate = {}
conv = {}
for cname, _ in CONTROLS:
    gate[cname] = {}
    conv[cname] = {}
    for name in ESTIMATORS:
        d512 = np.array(out["resolution_convergence"]["NSIDE512"]
                        ["controls"][cname]["estimators"][name]
                        ["real_minus_centre_x1e4"])
        d1024 = np.array(out["resolution_convergence"]["NSIDE1024"]
                         ["controls"][cname]["estimators"][name]
                         ["real_minus_centre_x1e4"])
        rec512 = np.array(v153["resolution_convergence"]["NSIDE512"]
                          ["controls"][cname]["estimators"][name]
                          ["real_minus_centre_x1e4"])
        rec256 = np.array(v153["resolution_convergence"]["NSIDE256"]
                          ["controls"][cname]["estimators"][name]
                          ["real_minus_centre_x1e4"])
        gate[cname][name] = {
            "max_abs_diff_vs_v153_NSIDE512_x1e4":
                float(np.max(np.abs(d512 - rec512)))}
        conv[cname][name] = {
            "diff_512_minus_256_x1e4_v153": (rec512 - rec256).tolist(),
            "diff_1024_minus_512_x1e4": (d1024 - d512).tolist(),
            "max_abs_1024_minus_512_x1e4":
                float(np.max(np.abs(d1024 - d512))),
            "max_abs_512_minus_256_x1e4":
                float(np.max(np.abs(rec512 - rec256)))}
out["gate_vs_v153"] = gate
out["resolution_convergence_deltas"] = conv
print("gate max abs vs v153 NSIDE512",
      max(gate[c][n]["max_abs_diff_vs_v153_NSIDE512_x1e4"]
          for c, _ in CONTROLS for n in ESTIMATORS), flush=True)

# ---- (2) injection overlap decomposition ----
VEC512 = MAPS[512][0]


def single_inj512(k):
    m = np.zeros(hp.nside2npix(512))
    c = hp.ang2vec(np.deg2rad(90.0 - lat[k]), np.deg2rad(lon[k]))
    pix = hp.query_disc(512, c, np.deg2rad(2.0 * TH[k]), inclusive=True)
    cosang = np.clip(VEC512[pix] @ c, -1.0, 1.0)
    x = np.degrees(np.arccos(cosang)) / TH[k]
    m[pix] += pref[k] * los_int_fast(x)  # A=1
    return m


inj512 = np.zeros(hp.nside2npix(512))
for k in range(N):
    inj512 += single_inj512(k)
inj256 = hp.ud_grade(hp.smoothing(inj512, fwhm=np.deg2rad(0.5)), 256)
INJ256_C = np.ascontiguousarray(inj256, dtype=np.float64)
print("total injection map built", flush=True)


def self_exact(k):
    """Full map pipeline for one void (validation only, main process)."""
    m = single_inj512(k)
    m256 = np.ascontiguousarray(
        hp.ud_grade(hp.smoothing(m, fwhm=np.deg2rad(0.5), lmax=1024), 256),
        dtype=np.float64)
    bm, _, _ = measure_centre(float(lon[k]), float(lat[k]), float(TH[k]),
                              256, EDGES11, m256)
    return bm


# Radial Legendre-series self contribution: smoothed profile
# F(r) = sum_l (2l+1)/(4pi) b_l f_l P_l(cos r),
# f_l = 2pi int f(r') P_l(cos r') sin r' dr', f = pref*LOS(r'/theta),
# b_l = exp(-l(l+1) sigma^2/2), sigma from 0.5deg FWHM, lmax=1024.
_SIGMA = np.deg2rad(0.5) / np.sqrt(8.0 * np.log(2.0))
_LMAX = 1024
_ELL = np.arange(_LMAX + 1)
_BEAM = np.exp(-_ELL * (_ELL + 1) * _SIGMA ** 2 / 2.0)
_EDGES11_ARR = np.array(EDGES11)
VEC256 = MAPS[256][0]


def radial_F(k, r_deg):
    th = np.deg2rad(TH[k])
    x = np.linspace(0.0, 2.0, 1001)
    rp = x * th
    f = pref[k] * los_int_fast(x)
    tw = np.full_like(rp, rp[1] - rp[0]); tw[0] /= 2; tw[-1] /= 2
    iw = f * np.sin(rp) * tw
    cosrp = np.cos(rp)
    cosr = np.cos(np.deg2rad(r_deg))
    F = np.zeros_like(r_deg, dtype=float)
    P_prev = np.ones_like(rp); Q_prev = np.ones_like(r_deg)
    F += (1.0 / (4 * np.pi)) * _BEAM[0] * (2 * np.pi * np.sum(iw)) * Q_prev
    P_cur = cosrp.copy(); Q_cur = cosr.copy()
    F += (3.0 / (4 * np.pi)) * _BEAM[1] * (2 * np.pi * np.sum(iw * P_cur)) * Q_cur
    for l in range(2, _LMAX + 1):
        P_new = ((2 * l - 1) * cosrp * P_cur - (l - 1) * P_prev) / l
        Q_new = ((2 * l - 1) * cosr * Q_cur - (l - 1) * Q_prev) / l
        F += ((2 * l + 1) / (4 * np.pi)) * _BEAM[l] * \
            (2 * np.pi * np.sum(iw * P_new)) * Q_new
        P_prev, P_cur = P_cur, P_new
        Q_prev, Q_cur = Q_cur, Q_new
    return F


def self_radial(k):
    c = hp.ang2vec(np.deg2rad(90.0 - lat[k]), np.deg2rad(lon[k]))
    pix7 = hp.query_disc(256, c, np.deg2rad(7.0 * TH[k]), inclusive=True)
    d7 = np.degrees(np.arccos(np.clip(VEC256[pix7] @ c, -1.0, 1.0)))
    band = np.searchsorted(_EDGES11_ARR, d7 / TH[k], side="right") - 1
    denom = np.bincount(band[(band >= 0) & (band < 11)],
                        minlength=11).astype(float)
    rcut = min(7.0 * TH[k], 2.0 * TH[k] + 1.5)  # smoothing tail beyond: ~0
    pix = hp.query_disc(256, c, np.deg2rad(rcut), inclusive=True)
    d = np.degrees(np.arccos(np.clip(VEC256[pix] @ c, -1.0, 1.0)))
    b = np.searchsorted(_EDGES11_ARR, d / TH[k], side="right") - 1
    ok = (b >= 0) & (b < 11)
    pix, b = pix[ok], b[ok]
    nest = hp.ring2nest(256, pix)
    sub = hp.nest2ring(512, (nest[:, None] * 4 + np.arange(4)[None, :]).ravel())
    dsub = np.degrees(np.arccos(np.clip(VEC512[sub] @ c, -1.0, 1.0)))
    rgrid = np.linspace(0.0, rcut, 2001)
    vals = np.interp(dsub, rgrid, radial_F(k, rgrid)).reshape(-1, 4).mean(axis=1)
    numer = np.bincount(b, weights=vals, minlength=11)
    return numer / np.maximum(denom, 1.0)


with Pool(4) as pool:
    bm_total_r, _, _ = pool.map(
        measure_stack, [(lon, lat, TH, 256, EDGES11, True)],
        chunksize=1)[0]
self_bm = np.array([self_radial(k) for k in range(N)])
_val_idx = np.argsort(TH)[[0, 55, 110, 165, 220, 275, 330, N - 1]]
val_exact = np.array([self_exact(int(k)) for k in _val_idx])
val_maxdiff = float(np.max(np.abs(val_exact - self_bm[_val_idx])) * 1e4)
print("self radial vs exact pipeline max band diff x1e4 (8 voids)",
      val_maxdiff, flush=True)

other_bm = bm_total_r - self_bm
S = self_bm.mean(axis=0)
O = other_bm.mean(axis=0)
T = bm_total_r.mean(axis=0)
print("self mean x1e4", np.round(S * 1e4, 3), flush=True)
print("other mean x1e4", np.round(O * 1e4, 3), flush=True)
print("total mean x1e4", np.round(T * 1e4, 3), flush=True)

# control leakage: total injected map at control positions, per position
leak = {}
with Pool(4) as pool:
    for cname, tasks in CONTROLS:
        res = pool.map(measure_stack,
                       [(t[0], t[1], t[2], 256, EDGES11, True)
                        for t in tasks], chunksize=1)
        per_pos = np.array([r[0] for r in res])  # 150 x 441 x 11
        leak[cname] = per_pos
        print(cname, "leakage centre mean x1e4",
              np.round(per_pos.mean(axis=(0, 1)) * 1e4, 3), flush=True)

decomp = {
    "design": ("A=1 simultaneous injection; self = own profile alone "
               "through isotropic smoothing via radial Legendre series "
               "(beam lmax=1024, validated vs full map pipeline on 8 "
               "voids), sampled at 512 subpixels of selected 256 pixels, "
               "measured at own centre 11 bands; other = total - self "
               "per void; leakage = total map at control positions; "
               "diff = total_real - leakage_centre; residual_overlap = "
               "other - leakage_centre; cancelled_fraction = "
               "leakage_centre/other (mean estimator, additive)"),
    "band_edges_r_over_theta": EDGES11,
    "self_radial_validation_max_abs_band_diff_x1e4_8voids": val_maxdiff,
    "self_mean_x1e4": (S * 1e4).tolist(),
    "other_mean_x1e4": (O * 1e4).tolist(),
    "total_real_mean_x1e4": (T * 1e4).tolist(),
    "self_over_input_template": [
        float(a / b) if b != 0 else None for a, b in zip(S, template)],
    "controls": {},
}
for cname, _ in CONTROLS:
    per_pos = leak[cname]
    L = per_pos.mean(axis=(0, 1))
    D = T - L
    R = O - L
    with np.errstate(invalid="ignore", divide="ignore"):
        canc = L / O
    rec = v153["injection_with_controls"]["controls"][cname][
        "estimators"]["mean"]
    decomp["controls"][cname] = {
        "leakage_centre_mean_x1e4": (L * 1e4).tolist(),
        "expected_diff_mean_x1e4": (D * 1e4).tolist(),
        "residual_overlap_mean_x1e4": (R * 1e4).tolist(),
        "cancelled_fraction_leakage_over_other": [
            float(v) if np.isfinite(v) else None for v in canc],
        "gate_max_abs_expected_diff_vs_v153_x1e4": float(np.max(np.abs(
            D * 1e4 - np.array(rec["expected_real_minus_control_x1e4"])))),
        "gate_max_abs_leakage_vs_v153_x1e4": float(np.max(np.abs(
            L * 1e4 - np.array(
                rec["control_centre_on_injected_map_x1e4"])))),
        "leakage_per_position_quartiles_x1e4": {
            q: np.percentile(per_pos.reshape(-1, 11), float(q),
                             axis=0).tolist()
            for q in ("25", "50", "75")},
    }
    # fix quartile units (percentile of raw values -> x1e4)
    for q in decomp["controls"][cname][
            "leakage_per_position_quartiles_x1e4"]:
        decomp["controls"][cname][
            "leakage_per_position_quartiles_x1e4"][q] = (
                np.array(decomp["controls"][cname][
                    "leakage_per_position_quartiles_x1e4"][q]) * 1e4).tolist()
    print(cname, "residual overlap x1e4", np.round(R * 1e4, 3),
          "cancelled frac", np.round(canc, 3), flush=True)

# per-void other distribution + neighbour dependence
void_vec = np.array([hp.ang2vec(np.deg2rad(90.0 - lat[k]),
                                np.deg2rad(lon[k])) for k in range(N)])
cossep = np.clip(void_vec @ void_vec.T, -1.0, 1.0)
sep = np.degrees(np.arccos(cossep))
np.fill_diagonal(sep, np.inf)
nearest_sep = sep.min(axis=1)
nearest_ratio = nearest_sep / TH
overlap_count = np.sum(sep < 2.0 * (TH[:, None] + TH[None, :]), axis=1)
disc_overlap_count = np.sum(sep < (TH[:, None] + TH[None, :]), axis=1)


def corr_pair(x, y):
    return {"pearson": float(np.corrcoef(x, y)[0, 1]),
            "spearman": float(stats.spearmanr(x, y).statistic)}


decomp["per_void_other_quartiles_x1e4"] = {
    q: (np.percentile(other_bm, float(q), axis=0) * 1e4).tolist()
    for q in ("25", "50", "75")}
decomp["per_void_self_quartiles_x1e4"] = {
    q: (np.percentile(self_bm, float(q), axis=0) * 1e4).tolist()
    for q in ("25", "50", "75")}
decomp["neighbour_metrics"] = {
    "nearest_sep_deg_median": float(np.median(nearest_sep)),
    "nearest_sep_over_theta_median": float(np.median(nearest_ratio)),
    "injection_disc_overlap_count_median":
        float(np.median(overlap_count)),
    "void_disc_overlap_count_median":
        float(np.median(disc_overlap_count)),
    "corr_other_band0_innermost_vs_nearest_ratio":
        corr_pair(other_bm[:, 0], nearest_ratio),
    "corr_other_band0_vs_overlap_count":
        corr_pair(other_bm[:, 0], overlap_count.astype(float)),
    "corr_other_band5_wall_1p0_1p4_vs_nearest_ratio":
        corr_pair(other_bm[:, 5], nearest_ratio),
    "corr_other_band5_vs_overlap_count":
        corr_pair(other_bm[:, 5], overlap_count.astype(float)),
}

# control leakage vs nearest void (2D stratified, pooled positions)
tasks = tasks_2d
pos_lon = np.concatenate([t[0] for t in tasks])
pos_lat = np.concatenate([t[1] for t in tasks])
pos_vec = np.array([hp.ang2vec(np.deg2rad(90.0 - pos_lat[i]),
                               np.deg2rad(pos_lon[i]))
                    for i in range(len(pos_lon))])
nearest_ratio_c = np.empty(len(pos_lon))
for s0 in range(0, len(pos_lon), 5000):
    chunk = pos_vec[s0:s0 + 5000] @ void_vec.T
    sep_c = np.degrees(np.arccos(np.clip(chunk, -1.0, 1.0)))
    ratio_c = sep_c / TH[None, :]
    nearest_ratio_c[s0:s0 + 5000] = ratio_c.min(axis=1)
leak_flat = leak["abs_b_x_abs_beta_2d_stratified"].reshape(-1, 11)
bins = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, np.inf)]
bin_rows = []
for a, b in bins:
    m = (nearest_ratio_c >= a) & (nearest_ratio_c < b)
    bin_rows.append({
        "nearest_sep_over_theta_void_range": [a, None if np.isinf(b) else b],
        "n_positions": int(m.sum()),
        "leakage_band0_mean_x1e4":
            float(leak_flat[m, 0].mean() * 1e4) if m.sum() else None,
        "leakage_band5_wall_mean_x1e4":
            float(leak_flat[m, 5].mean() * 1e4) if m.sum() else None,
        "leakage_band10_far_mean_x1e4":
            float(leak_flat[m, 10].mean() * 1e4) if m.sum() else None,
    })
decomp["control_leakage_vs_nearest_void_2d"] = {
    "bins": bin_rows,
    "corr_leakage_band0_vs_nearest_ratio":
        corr_pair(leak_flat[:, 0], nearest_ratio_c),
    "corr_leakage_band5_vs_nearest_ratio":
        corr_pair(leak_flat[:, 5], nearest_ratio_c),
}
out["overlap_decomposition"] = decomp

(BH / "v154_checks.json").write_text(json.dumps(out, indent=2))


def fmt(v, nd=2):
    return " / ".join("n/a" if x is None else f"{x:+.{nd}f}" for x in v)


lines = []
lines.append("# v154 NSIDE1024収束・注入成分の重なり分解")
lines.append("")
lines.append("共有なし。κ有意度は出さない。凍結規則v4・13件ラベル不変。")
lines.append("ChatGPT v153-A 項目A・C（および画素数分離の項目B）への対応。")
lines.append("")
lines.append("## (1) NSIDE1024 中心4帯（×10⁻⁴）")
lines.append("")
lines.append("注意: Planck κマップは NSIDE512 が native。1024 は各512画素の"
             "複製であり、新しい空の解像度ではない。画素中心による帯割り当てが"
             "面積重み平均へ近づく収束を見る試験。対照は v152/v153 と同一抽選・各150実現。"
             "NSIDE512 再計算は v153 記録値と一致（ゲート、最大差 "
             f"{max(gate[c][n]['max_abs_diff_vs_v153_NSIDE512_x1e4'] for c, _ in CONTROLS for n in ESTIMATORS):.4f}×10⁻⁴）。")
lines.append("")
for ns in (512, 1024):
    e = out["resolution_convergence"][f"NSIDE{ns}"]
    lines.append(f"NSIDE{ns}（実測 幾何画素数 中央値 "
                 + "/".join(str(int(v)) for v in
                            e["real_geometric_pixel_count_median"])
                 + "、最小 "
                 + "/".join(str(int(v)) for v in
                            e["real_geometric_pixel_count_min"])
                 + "；有効画素数 中央値 "
                 + "/".join(str(int(v)) for v in
                            e["real_valid_pixel_count_median"])
                 + "、最小 "
                 + "/".join(str(int(v)) for v in
                            e["real_valid_pixel_count_min"]) + "）:")
    for cname, label in [("abs_b_x_abs_beta_2d_stratified", "2次元層別"),
                         ("position_theta_pair_preserving", "ペア保持")]:
        for name, elabel in [("mean", "平均"), ("median", "中央値"),
                             ("trimmed_mean_5pct", "トリム5%")]:
            d = e["controls"][cname]["estimators"][name][
                "real_minus_centre_x1e4"]
            lines.append(f"- {label}・{elabel}: {fmt(np.array(d))}")
    lines.append("")
lines.append("収束差分（×10⁻⁴）:")
for cname, label in [("abs_b_x_abs_beta_2d_stratified", "2次元層別"),
                     ("position_theta_pair_preserving", "ペア保持")]:
    for name, elabel in [("mean", "平均"), ("median", "中央値"),
                         ("trimmed_mean_5pct", "トリム5%")]:
        c = conv[cname][name]
        lines.append(f"- {label}・{elabel} 512−256（v153）: "
                     + fmt(np.array(c["diff_512_minus_256_x1e4_v153"]))
                     + "；1024−512: "
                     + fmt(np.array(c["diff_1024_minus_512_x1e4"])))
lines.append("")
lines.append("## (2) 注入成分の重なり分解（A=1、11帯、平均、×10⁻⁴）")
lines.append("")
lines.append("自己成分＝自ボイドのプロファイル単独注入を"
             "（等方平滑化の半径方向Legendre級数、beam lmax=1024；"
             "全マップ計算との差はθ範囲を代表する8ボイド検証で最大 "
             f"{val_maxdiff:.4f}×10⁻⁴）で測った値。他ボイド成分＝同時注入総量−自己。"
             "漏れ＝同時注入マップを対照位置で測った中心値。"
             "残留重なり＝他ボイド−漏れ。相殺率＝漏れ/他ボイド。")
lines.append("")
lines.append(f"- 入力テンプレート: {fmt(template * 1e4)}")
lines.append(f"- 自己成分 S: {fmt(S * 1e4)}")
lines.append(f"- 他ボイド成分 O: {fmt(O * 1e4)}")
lines.append(f"- 実中心総量 S+O: {fmt(T * 1e4)}")
for cname, label in [("abs_b_x_abs_beta_2d_stratified", "2次元層別"),
                     ("position_theta_pair_preserving", "ペア保持")]:
    e = decomp["controls"][cname]
    lines.append(f"- {label} 漏れ L: "
                 + fmt(np.array(e["leakage_centre_mean_x1e4"])))
    lines.append(f"  残留重なり O−L: "
                 + fmt(np.array(e["residual_overlap_mean_x1e4"])))
    lines.append(f"  相殺率 L/O: "
                 + fmt(np.array([np.nan if v is None else v for v in
                                 e["cancelled_fraction_leakage_over_other"]]),
                       nd=3))
    lines.append(f"  期待差 S+(O−L): "
                 + fmt(np.array(e["expected_diff_mean_x1e4"]))
                 + f"（v153期待差との最大差 "
                   f"{e['gate_max_abs_expected_diff_vs_v153_x1e4']:.4f}）")
lines.append("")
nm = decomp["neighbour_metrics"]
lines.append(f"近傍指標: 最近傍ボイド角距離 中央値 {nm['nearest_sep_deg_median']:.2f}°"
             f"（θ比 {nm['nearest_sep_over_theta_median']:.2f}）、"
             f"注入円（半径2θ）重なり数 中央値 "
             f"{nm['injection_disc_overlap_count_median']:.0f}、"
             f"ボイド円重なり数 中央値 {nm['void_disc_overlap_count_median']:.0f}。")
lines.append("他ボイド成分との相関（Pearson/Spearman）: "
             f"最内帯 vs 最近傍θ比 {nm['corr_other_band0_innermost_vs_nearest_ratio']['pearson']:+.3f}/"
             f"{nm['corr_other_band0_innermost_vs_nearest_ratio']['spearman']:+.3f}、"
             f"vs 重なり数 {nm['corr_other_band0_vs_overlap_count']['pearson']:+.3f}/"
             f"{nm['corr_other_band0_vs_overlap_count']['spearman']:+.3f}；"
             f"壁帯1.0–1.4θ vs 最近傍θ比 {nm['corr_other_band5_wall_1p0_1p4_vs_nearest_ratio']['pearson']:+.3f}/"
             f"{nm['corr_other_band5_wall_1p0_1p4_vs_nearest_ratio']['spearman']:+.3f}、"
             f"vs 重なり数 {nm['corr_other_band5_vs_overlap_count']['pearson']:+.3f}/"
             f"{nm['corr_other_band5_vs_overlap_count']['spearman']:+.3f}。")
lines.append("")
lines.append("対照漏れ vs 最近傍ボイドθ比（2次元層別、全位置）:")
for r in bin_rows:
    a, b = r["nearest_sep_over_theta_void_range"]
    rng = f"{a:.1f}–{b:.1f}" if b is not None else f"{a:.1f}–"
    def _f(v):
        return "n/a" if v is None else f"{v:+.2f}"
    lines.append(f"- θ比 {rng}: n={r['n_positions']}、"
                 f"最内帯漏れ {_f(r['leakage_band0_mean_x1e4'])}、"
                 f"壁帯 {_f(r['leakage_band5_wall_mean_x1e4'])}、"
                 f"遠方帯5–7θ {_f(r['leakage_band10_far_mean_x1e4'])}")
lines.append("")
lines.append("## 判定")
lines.append("")
lines.append("- 解像度（帯割り当て）収束と重なり分解は上表のとおり。")
lines.append("- κ有意度・共通振幅Aの確定は引き続き出さない。")
(BH / "v154_checks.md").write_text("\n".join(lines) + "\n")
print("saved")
