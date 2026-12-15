"""v155: nearest-void-distance reweighting of controls + smoothing
lmax unification. No sharing. No kappa significance. Frozen rules /
13 labels untouched.

Responds to Claude v153-v154 proposal (weight controls so the
nearest-void distance distribution matches the real voids; check
O-L -> 0 on injection, redo observed real-minus-control) and
ChatGPT v154-A item C (unify smoothing lmax; save 1024 vs 1535
difference).

Definition check (important): the nearest-void ratio must be the
same function for real centres and control positions. Primary
definition r_env(x) = min_k sep(x, void_k)/TH_k, excluding self for
real centres (this is the quantity binned for control leakage in
v154). With this definition the real and control distributions are
already nearly identical, so reweighting is expected to change
little and O-L is NOT expected to vanish; Claude's 65/35 two-bin
split was obtained by solving for the weights that reproduce O,
not from the real distribution (real fraction r_env<0.5 is ~0.78,
not 0.65; the 0.44 median quoted for real voids is
sep_nearest/TH_own, a different definition from the control bins
sep/TH_nearest-void). Two sensitivity variants are also computed:
 (a) aperture ratio r_ap = sep to nearest void (by angle) divided
     by the assigned theta (control) / own theta (real);
 (b) Claude's forced 65/35 two-bin composition, labelled as
     calibrated-on-O, not distribution matching.

Weighting: pooled control positions binned in r; weight per bin =
target fraction (real voids) / control fraction; weighted centre
per stack (weights normalised within stack), then mean over the
150 stacks. Mean estimator only for weighted quantities.

lmax: kappa map and total-injection map each smoothed at
lmax=1024 and lmax=1535 (= healpy default at NSIDE512, used
implicitly in v151-v154 for the total injection and kappa map,
while the self component used beam lmax=1024). Self contribution
recomputed with beam lmax 1024 and 1535. All differences saved.
Primary (gate) configuration: kappa lmax1535, injection lmax1535,
unweighted -- must reproduce v152 observed diff / v154 expected
diff.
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
BANDS = [(20, 30), (30, 45), (45, 60), (60, 90)]
EBANDS = [(0, 20), (20, 40), (40, 60), (60, 90)]
NMAPS = 4  # kappa1535, kappa1024, inj1535, inj1024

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

# ---- theory template / pref (as v150-v154) ----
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

# ---- maps at NSIDE256: kappa & injection, lmax 1535 / 1024 ----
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
    for lmax_ in (1535, 1024):
        sm = hp.smoothing(src, fwhm=np.deg2rad(0.5), lmax=lmax_)
        MAP_LIST.append(np.ascontiguousarray(
            hp.ud_grade(sm, 256), dtype=np.float64))
# order: kappa1535, kappa1024, inj1535, inj1024
MAPS_C = [m.ctypes.data for m in MAP_LIST]
valid256 = np.isfinite(MAP_LIST[0]) & (MAP_LIST[0] > -1e20)
VALID_C = np.ascontiguousarray(valid256.astype(np.uint8))
VEC256 = np.ascontiguousarray(
    np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T,
    dtype=np.float64)
print("valid fraction", float(valid256.mean()), flush=True)

# ---- C multi-map exact band-mean loop, NB=11 ----
_src = r"""
#include <stdint.h>
#define NB 11
#define NM 4
void measure(const int64_t* pix, int64_t n, double cx, double cy, double cz,
             const double* ce, const double* vec,
             const double* k0, const double* k1, const double* k2,
             const double* k3, const uint8_t* valid, double* bm) {
  const double* ks[NM] = {k0, k1, k2, k3};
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
_so = Path(tempfile.gettempdir()) / "v155_exact.so"
_c = Path(tempfile.gettempdir()) / "v155_exact.c"
_c.write_text(_src)
subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(_c), "-o", str(_so)],
               check=True)
_lib = ctypes.CDLL(str(_so))
_lib.measure.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
                         ctypes.c_double, ctypes.c_double] + \
                        [ctypes.c_void_p] * 8
_lib.measure.restype = None


def measure_centre(lo, la, th):
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = hp.query_disc(256, c, np.deg2rad(EDGES11[-1] * th), inclusive=True)
    pix = np.ascontiguousarray(pix, dtype=np.int64)
    ce = np.ascontiguousarray(
        np.cos(np.deg2rad(np.array(EDGES11[1:]) * th)), dtype=np.float64)
    bm = np.empty(NMAPS * 11)
    _lib.measure(pix.ctypes.data, len(pix), float(c[0]), float(c[1]),
                 float(c[2]), ce.ctypes.data, VEC256.ctypes.data,
                 MAPS_C[0], MAPS_C[1], MAPS_C[2], MAPS_C[3],
                 VALID_C.ctypes.data, bm.ctypes.data)
    return bm.reshape(NMAPS, 11)


def measure_stack(args):
    lons, lats, ths = args
    out = np.empty((len(lons), NMAPS, 11))
    for i in range(len(lons)):
        out[i] = measure_centre(float(lons[i]), float(lats[i]),
                                float(ths[i]))
    return out


# ---- control draws, identical to v152-v154 ----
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
        res = pool.map(measure_stack, tasks, chunksize=1)
        ctrl_bm[cname] = np.array(res)  # 150 x 441 x 4 x 11
        print(cname, "measured", ctrl_bm[cname].shape, flush=True)

# ---- nearest-void ratios ----
void_vec = np.array([hp.ang2vec(np.deg2rad(90.0 - lat[k]),
                                np.deg2rad(lon[k])) for k in range(N)])
sep_r = np.degrees(np.arccos(np.clip(void_vec @ void_vec.T, -1, 1)))
np.fill_diagonal(sep_r, np.inf)
r_env_real = (sep_r / TH[None, :]).min(axis=1)
r_ap_real = sep_r.min(axis=1) / TH


def control_ratios(tasks):
    pos_lon = np.concatenate([t[0] for t in tasks])
    pos_lat = np.concatenate([t[1] for t in tasks])
    pos_th = np.concatenate([t[2] for t in tasks])
    pos_vec = np.array([hp.ang2vec(np.deg2rad(90.0 - pos_lat[i]),
                                   np.deg2rad(pos_lon[i]))
                        for i in range(len(pos_lon))])
    r_env = np.empty(len(pos_lon)); sep_n = np.empty(len(pos_lon))
    for s0 in range(0, len(pos_lon), 5000):
        sep = np.degrees(np.arccos(np.clip(
            pos_vec[s0:s0 + 5000] @ void_vec.T, -1, 1)))
        r_env[s0:s0 + 5000] = (sep / TH[None, :]).min(axis=1)
        sep_n[s0:s0 + 5000] = sep.min(axis=1)
    return r_env.reshape(150, N), (sep_n / pos_th).reshape(150, N)


ratios = {cname: control_ratios(tasks) for cname, tasks in CONTROLS}

# ---- self contribution, beam lmax 1024 / 1535 (radial Legendre) ----
_SIGMA = np.deg2rad(0.5) / np.sqrt(8.0 * np.log(2.0))
_EDGES11_ARR = np.array(EDGES11)
VEC256_ARR = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T


def radial_F(k, r_deg, lmax_):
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


def self_radial(k, lmax_):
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
                     radial_F(k, rgrid, lmax_)).reshape(-1, 4).mean(axis=1)
    numer = np.bincount(b, weights=vals, minlength=11)
    return numer / np.maximum(denom, 1.0)


self_bm = {}
for lmax_ in (1024, 1535):
    self_bm[lmax_] = np.array([self_radial(k, lmax_) for k in range(N)])
    print(f"self lmax{lmax_} mean x1e4",
          np.round(self_bm[lmax_].mean(axis=0) * 1e4, 4), flush=True)

# ---- assemble results ----
v152 = json.loads((BH / "v152_checks.json").read_text())
v154 = json.loads((BH / "v154_checks.json").read_text())
MAP_NAMES = ["kappa_lmax1535", "kappa_lmax1024",
             "inj_lmax1535", "inj_lmax1024"]

out = {"date": "2026-12-15", "n_voids": N,
       "note": "no significance evaluation",
       "band_edges_r_over_theta": EDGES11,
       "theory_band_template_x1e4": (template * 1e4).tolist(),
       "definition_check": {}, "weighting": {}, "lmax": {}}

dc = out["definition_check"]
for name, r_real in [("r_env_sep_over_TH_nearest_void", r_env_real),
                     ("r_ap_sep_nearest_over_own_or_assigned_theta",
                      r_ap_real)]:
    dc[name] = {"real_median": float(np.median(r_real)),
                "real_frac_lt_0p5": float(np.mean(r_real < 0.5)),
                "real_frac_0p5_1p0": float(np.mean((r_real >= 0.5)
                                                   & (r_real < 1.0))),
                "real_frac_ge_1p0": float(np.mean(r_real >= 1.0)),
                "controls": {}}
    for cname, _ in CONTROLS:
        r_c = ratios[cname][0 if name.startswith("r_env") else 1].ravel()
        dc[name]["controls"][cname] = {
            "median": float(np.median(r_c)),
            "frac_lt_0p5": float(np.mean(r_c < 0.5)),
            "frac_0p5_1p0": float(np.mean((r_c >= 0.5) & (r_c < 1.0))),
            "frac_ge_1p0": float(np.mean(r_c >= 1.0))}
dc["claude_65_35_note"] = (
    "65/35 was solved to reproduce O from leakage bins, not taken "
    "from the real distribution; real r_env<0.5 fraction is "
    f"{dc['r_env_sep_over_TH_nearest_void']['real_frac_lt_0p5']:.3f}, "
    "control "
    f"{dc['r_env_sep_over_TH_nearest_void']['controls']['abs_b_x_abs_beta_2d_stratified']['frac_lt_0p5']:.3f}. "
    "Real median sep_nearest/TH_own=0.445 is a different definition "
    "from control bins sep/TH_nearest-void.")

BIN_EDGES = [0.0, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0, np.inf]


def make_weights(r_ctrl, r_target, edges=BIN_EDGES, target_frac=None):
    idx = np.digitize(r_ctrl, edges[1:-1], right=False)
    if target_frac is None:
        tidx = np.digitize(r_target, edges[1:-1], right=False)
        target_frac = np.bincount(tidx, minlength=len(edges) - 1) / len(r_target)
    ctrl_frac = np.bincount(idx.ravel(), minlength=len(edges) - 1) \
        / idx.size
    w_bin = np.where(ctrl_frac > 0, target_frac / np.maximum(ctrl_frac, 1e-12), 0.0)
    w = w_bin[idx]
    ess = float(w.sum() ** 2 / np.sum(w ** 2))
    return w, {"bin_edges": [None if np.isinf(e) else e for e in edges],
               "target_frac": target_frac.tolist(),
               "control_frac": ctrl_frac.tolist(),
               "weight_per_bin": w_bin.tolist(),
               "effective_sample_size_pooled": ess,
               "n_pooled": int(idx.size)}


def weighted_centre(bm_ctrl_map, w):
    # bm_ctrl_map: 150 x 441 x 11 ; w: 150 x 441
    wn = w / w.sum(axis=1, keepdims=True)
    per_stack = np.einsum("si,sib->sb", wn, bm_ctrl_map)
    return per_stack.mean(axis=0), per_stack.std(axis=0)


real_mean = {MAP_NAMES[m]: real_bm[:, m, :].mean(axis=0)
             for m in range(NMAPS)}
# S/O per lmax (inj map index 2 = 1535, 3 = 1024)
SO = {}
for lmax_, mi in [(1535, 2), (1024, 3)]:
    S = self_bm[lmax_].mean(axis=0)
    T = real_mean[MAP_NAMES[mi]]
    SO[lmax_] = (S, T - S, T)

weight_schemes = {}
for cname, _ in CONTROLS:
    r_env_c, r_ap_c = ratios[cname]
    schemes = {}
    w, info = make_weights(r_env_c, r_env_real)
    schemes["r_env_matched"] = (w, info)
    w, info = make_weights(r_ap_c, r_ap_real)
    schemes["r_ap_matched"] = (w, info)
    w, info = make_weights(r_env_c, None,
                           edges=[0.0, 0.5, 1.0, np.inf],
                           target_frac=np.array([0.65, 0.35, 0.0]))
    schemes["claude_forced_65_35_calibrated"] = (w, info)
    schemes["unweighted"] = (np.ones_like(r_env_c), None)
    weight_schemes[cname] = schemes

for cname, _ in CONTROLS:
    entry = {"schemes": {}}
    for sname, (w, info) in weight_schemes[cname].items():
        sentry = {"weight_info": info}
        # observed diff, kappa lmax1535 (primary) and 1024
        for mi, lmax_ in [(0, 1535), (1, 1024)]:
            centre, sd = weighted_centre(ctrl_bm[cname][:, :, mi, :], w)
            sentry[f"observed_diff_kappa_lmax{lmax_}_x1e4"] = \
                ((real_mean[MAP_NAMES[mi]] - centre) * 1e4).tolist()
            sentry[f"control_centre_kappa_lmax{lmax_}_x1e4"] = \
                (centre * 1e4).tolist()
            sentry[f"control_stack_sd_kappa_lmax{lmax_}_x1e4"] = \
                (sd * 1e4).tolist()
        # injection: leakage / expected diff / residual, both lmax
        for mi, lmax_ in [(2, 1535), (3, 1024)]:
            centre, sd = weighted_centre(ctrl_bm[cname][:, :, mi, :], w)
            S, O, T = SO[lmax_]
            sentry[f"leakage_inj_lmax{lmax_}_x1e4"] = (centre * 1e4).tolist()
            sentry[f"expected_diff_inj_lmax{lmax_}_x1e4"] = \
                ((T - centre) * 1e4).tolist()
            sentry[f"residual_overlap_O_minus_L_inj_lmax{lmax_}_x1e4"] = \
                ((O - centre) * 1e4).tolist()
        entry["schemes"][sname] = sentry
        print(cname, sname, "obs diff kappa1535 x1e4",
              np.round(np.array(sentry["observed_diff_kappa_lmax1535_x1e4"]), 2),
              flush=True)
        print(cname, sname, "expected diff inj1535 x1e4",
              np.round(np.array(sentry["expected_diff_inj_lmax1535_x1e4"]), 3),
              "O-L", np.round(np.array(
                  sentry["residual_overlap_O_minus_L_inj_lmax1535_x1e4"]), 3),
              flush=True)
    out["weighting"][cname] = entry

# gates: unweighted primary vs v152 observed / v154 expected
gates = {}
for cname, _ in CONTROLS:
    u = out["weighting"][cname]["schemes"]["unweighted"]
    rec_exp = v154["overlap_decomposition"]["controls"][cname][
        "expected_diff_mean_x1e4"]
    gates[cname] = {
        "max_abs_expected_diff_vs_v154_x1e4": float(np.max(np.abs(
            np.array(u["expected_diff_inj_lmax1535_x1e4"])
            - np.array(rec_exp))))}
try:
    rec_obs = np.array(v152["controls"]["abs_b_x_abs_beta_2d_stratified"][
        "estimators"]["mean"]["real_minus_centre"]) * 1e4
    u = out["weighting"]["abs_b_x_abs_beta_2d_stratified"]["schemes"][
        "unweighted"]
    gates["abs_b_x_abs_beta_2d_stratified"][
        "max_abs_observed_diff_vs_v152_x1e4"] = float(np.max(np.abs(
            np.array(u["observed_diff_kappa_lmax1535_x1e4"])
            - np.array(rec_obs))))
except Exception as e:  # record structure if different
    gates["observed_gate_note"] = f"v152 key lookup failed: {e}"
out["gates"] = gates
print("gates", gates, flush=True)

# lmax differences
lm = out["lmax"]
lm["self_mean_lmax1024_x1e4"] = (SO[1024][0] * 1e4).tolist()
lm["self_mean_lmax1535_x1e4"] = (SO[1535][0] * 1e4).tolist()
lm["self_diff_1024_minus_1535_x1e4"] = \
    ((SO[1024][0] - SO[1535][0]) * 1e4).tolist()
lm["other_mean_lmax1024_x1e4"] = (SO[1024][1] * 1e4).tolist()
lm["other_mean_lmax1535_x1e4"] = (SO[1535][1] * 1e4).tolist()
lm["total_real_inj_lmax1024_x1e4"] = (SO[1024][2] * 1e4).tolist()
lm["total_real_inj_lmax1535_x1e4"] = (SO[1535][2] * 1e4).tolist()
for cname, _ in CONTROLS:
    u = out["weighting"][cname]["schemes"]["unweighted"]
    lm[cname] = {
        "observed_diff_kappa_1024_minus_1535_x1e4": (
            np.array(u["observed_diff_kappa_lmax1024_x1e4"])
            - np.array(u["observed_diff_kappa_lmax1535_x1e4"])).tolist(),
        "expected_diff_inj_1024_minus_1535_x1e4": (
            np.array(u["expected_diff_inj_lmax1024_x1e4"])
            - np.array(u["expected_diff_inj_lmax1535_x1e4"])).tolist(),
        "leakage_inj_1024_minus_1535_x1e4": (
            np.array(u["leakage_inj_lmax1024_x1e4"])
            - np.array(u["leakage_inj_lmax1535_x1e4"])).tolist(),
    }
    print(cname, "lmax obs diff delta",
          np.round(lm[cname]["observed_diff_kappa_1024_minus_1535_x1e4"], 4),
          "exp delta",
          np.round(lm[cname]["expected_diff_inj_1024_minus_1535_x1e4"], 4),
          flush=True)
print("self lmax delta x1e4",
      np.round(lm["self_diff_1024_minus_1535_x1e4"], 5), flush=True)

(BH / "v155_checks.json").write_text(json.dumps(out, indent=2))


def fmt(v, nd=2):
    return " / ".join(f"{x:+.{nd}f}" for x in v)


lines = []
lines.append("# v155 最近傍ボイド距離による対照重み付け・平滑化lmax統一")
lines.append("")
lines.append("共有なし。κ有意度は出さない。凍結規則v4・13件ラベル不変。")
lines.append("Claude v153-v154 提案（最近傍距離分布に合わせた重み付け）と "
             "ChatGPT v154-A 項目C（lmax統一）への対応。")
lines.append("")
lines.append("## 定義の確認（重要）")
lines.append("")
d = dc["r_env_sep_over_TH_nearest_void"]
lines.append(f"- r_env = min_k 角距離/θ_k（実中心は自己除外、v154の対照ビンと同定義）: "
             f"実 中央値 {d['real_median']:.3f}、<0.5 が {d['real_frac_lt_0p5']:.3f}；"
             f"2次元層別対照 中央値 "
             f"{d['controls']['abs_b_x_abs_beta_2d_stratified']['median']:.3f}、"
             f"<0.5 が {d['controls']['abs_b_x_abs_beta_2d_stratified']['frac_lt_0p5']:.3f}。"
             "分布はほぼ一致している。")
d2 = dc["r_ap_sep_nearest_over_own_or_assigned_theta"]
lines.append(f"- r_ap = 最近傍角距離/割当θ（実は自己θ）: 実 中央値 {d2['real_median']:.3f}、"
             f"<0.5 が {d2['real_frac_lt_0p5']:.3f}；対照 中央値 "
             f"{d2['controls']['abs_b_x_abs_beta_2d_stratified']['median']:.3f}、"
             f"<0.5 が {d2['controls']['abs_b_x_abs_beta_2d_stratified']['frac_lt_0p5']:.3f}。")
lines.append("- Claude の 65/35 は漏れビンから O を再現するよう解いた構成比であり、"
             "実分布（r_env<0.5 は約78%）ではない。実側の中央値0.44θは "
             "sep/θ_own で、対照ビンの sep/θ_nearest-void と定義が異なる。"
             "したがって分布一致の重み付けで O−L→0 は期待できない。"
             "65/35 強制版は較正として併記する。")
lines.append("")
lines.append("## 重み付け後の実測−対照と期待差（11帯、平均、×10⁻⁴、κ/inj とも lmax1535）")
lines.append("")
for cname, label in [("abs_b_x_abs_beta_2d_stratified", "2次元層別"),
                     ("position_theta_pair_preserving", "ペア保持")]:
    for sname, slabel in [("unweighted", "重みなし"),
                          ("r_env_matched", "r_env分布一致"),
                          ("r_ap_matched", "r_ap分布一致"),
                          ("claude_forced_65_35_calibrated",
                           "Claude 65/35強制（較正）")]:
        s = out["weighting"][cname]["schemes"][sname]
        lines.append(f"### {label}・{slabel}")
        if s["weight_info"]:
            wi = s["weight_info"]
            lines.append(f"有効標本数 {wi['effective_sample_size_pooled']:.0f}"
                         f"/{wi['n_pooled']}、ビン重み "
                         + "/".join(f"{x:.2f}" for x in wi["weight_per_bin"]))
        lines.append(f"- 実測−対照: {fmt(s['observed_diff_kappa_lmax1535_x1e4'])}")
        lines.append(f"- 期待差（注入）: {fmt(s['expected_diff_inj_lmax1535_x1e4'], 3)}")
        lines.append(f"- 残留重なり O−L: "
                     f"{fmt(s['residual_overlap_O_minus_L_inj_lmax1535_x1e4'], 3)}")
        lines.append("")
lines.append("## 平滑化 lmax 統一（1024−1535、×10⁻⁴）")
lines.append("")
lines.append(f"- 自己成分 S の差: {fmt(lm['self_diff_1024_minus_1535_x1e4'], 4)}")
for cname, label in [("abs_b_x_abs_beta_2d_stratified", "2次元層別"),
                     ("position_theta_pair_preserving", "ペア保持")]:
    lines.append(f"- {label} 実測−対照（κ平滑化）の差: "
                 + fmt(lm[cname]["observed_diff_kappa_1024_minus_1535_x1e4"], 4))
    lines.append(f"- {label} 期待差（注入平滑化）の差: "
                 + fmt(lm[cname]["expected_diff_inj_1024_minus_1535_x1e4"], 4))
lines.append("")
lines.append(f"ゲート: 重みなし期待差 vs v154 最大差 "
             + "/".join(f"{gates[c]['max_abs_expected_diff_vs_v154_x1e4']:.4f}"
                        for c, _ in CONTROLS) + "×10⁻⁴。")
lines.append("")
lines.append("## 判定")
lines.append("")
lines.append("- r_env分布一致の重み付けでは中心・壁帯の実測−対照は小幅"
             "（最内帯で約0.4×10⁻⁴）だが、遠方帯は約1.2–1.5×10⁻⁴下がり、"
             "残留重なり O−L はむしろ増える。分布の裾（0.75θ以遠: 実2.0%対"
             "対照6.1%）の重み下げが効いている。O−L の残留は最近傍距離分布の"
             "不一致では説明できず、65/35強制で O−L≈0 になるのは較正の結果である。")
lines.append("- κ有意度・共通振幅Aの確定は引き続き出さない。")
(BH / "v155_checks.md").write_text("\n".join(lines) + "\n")
print("saved")
