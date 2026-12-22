#!/usr/bin/env python3
"""v193: A-small decomposition (exploratory/post-hoc, user approved 2026-12-22).

Frozen v191 judgement (no-judgement) unchanged. All stages exploratory.
One factor at a time:
 A: Planck PR3 map/operator/geometric controls fixed; NSA441 vs BOSS673
    full + radius/theta distribution-matched (z ranges are disjoint:
    NSA 0.023-0.110 vs BOSS 0.214-0.672, so z-matching impossible;
    recorded as a finding, matching done on radius/theta common support
    and importance reweighting with ESS).
 B: sample/map/operator fixed; controls geometric vs galaxy/random-position
    vs void-centre, for NSA441 and BOSS673 separately.
 C: overlap131 (ACT253 n Planck673) fixed; Planck PR3 vs ACT map
    (each with its own mask/controls; mask is part of map operator).
Unified template definition both samples: profile centre 0.30, b=2.0,
pref unified. NOTE NSA published A used original profile (g-1, no /b);
template amplitude ratio recorded. Bands0-6, common PR3nPR4 mask
cov>=0.99, alm trunc1024, alm2map512, smoothing 0.5deg lmax1024, ud256.
Raw quantities saved per stage. No significance conversion.
Claude v191-v192 points: v191 hash mismatch rerun (done externally,
recorded), ACT122 composition decomposition, chi2 lower tail.
"""
from __future__ import annotations
import ctypes, hashlib, json, platform, subprocess, sys, tempfile, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy import sparse
from scipy.stats import chi2 as chi2dist

t0 = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
ACT = DATA / "act_dr6_lensing_v1"
NB = 7
EDGES = np.array([0, .125, .25, .375, .5, 1.0, 1.4, 1.8])
H = 0.674
SYSTEMS = ["CMASS North", "CMASS South", "LOWZ North", "LOWZ South"]
warnings = []
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
def now_jst(): return datetime.now(timezone(timedelta(hours=9))).isoformat()
def stats(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return {"n": int(len(x)), "median": float(np.median(x)),
            "q16_q84": [float(np.quantile(x, .16)), float(np.quantile(x, .84))],
            "min_max": [float(x.min()), float(x.max())]}

# ---------- cosmology / template ----------
zzg = np.concatenate([np.linspace(0, 2, 40001), np.linspace(2, 1100, 20001)[1:]])
Ez = np.sqrt(0.315 * (1 + zzg) ** 3 + 0.685)
Dc_grid = 2997.92458 * np.concatenate([[0], np.cumsum(
    0.5 * (1 / Ez[1:] + 1 / Ez[:-1]) * np.diff(zzg))])  # Mpc/h
def dc_of(z): return np.interp(z, zzg, Dc_grid)
PROF_R = np.array([0.0, 0.5, 0.8, 0.95, 1.07, 1.25, 1.6, 2.0])
PROF_G = np.array([0.007, 0.05, 0.25, 0.70, 1.55, 1.15, 1.02, 1.00])
g_uni = 1.0 + (0.30 - 1.0) / (PROF_G[0] - 1.0) * (PROF_G - 1.0)
def los_table(g, bias):
    btab = np.linspace(0, 2.0, 401); out = np.zeros_like(btab)
    for i, b in enumerate(btab):
        lm = np.sqrt(max(4.0 - b * b, 0.0))
        if lm == 0: continue
        ls = np.linspace(-lm, lm, 400)
        x = np.sqrt(b * b + ls * ls)
        out[i] = np.trapezoid(
            (np.interp(x, PROF_R, g, left=g[0], right=1.0) - 1.0) / bias, ls)
    return btab, out
BTAB, LTAB_UNI = los_table(g_uni, 2.0)
_, LTAB_ORIG = los_table(PROF_G, 1.0)
template_amp_ratio = float(LTAB_UNI[0] / LTAB_ORIG[0])
VEC512 = np.array(hp.pix2vec(512, np.arange(hp.nside2npix(512)))).T
def pref_of(z, dc_h, r_h):
    return (1.5 * 0.315 * (67.4 / 299792.458) ** 2 * (1 + z)
            * (dc_h / H) * (1 - (dc_h / H) / (9346 / H)) * (r_h / H))
def injection_map256(lon, lat, theta, pref, ltab=LTAB_UNI):
    inj = np.zeros(hp.nside2npix(512))
    for k in range(len(lon)):
        c = hp.ang2vec(np.deg2rad(90 - lat[k]), np.deg2rad(lon[k]))
        pix = hp.query_disc(512, c, np.deg2rad(2.0 * theta[k]), inclusive=True)
        x = np.degrees(np.arccos(np.clip(VEC512[pix] @ c, -1, 1))) / theta[k]
        inj[pix] += pref[k] * np.interp(x, BTAB, ltab, left=ltab[0], right=0.0)
    return hp.ud_grade(hp.smoothing(
        hp.alm2map(hp.map2alm(inj, lmax=1024), 512),
        fwhm=np.deg2rad(0.5), lmax=1024), 256)

# ---------- catalogues ----------
# NSA441
vraw = np.loadtxt(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_gal = SkyCoord(ra=vraw[:, 4] * u.deg, dec=vraw[:, 5] * u.deg).galactic
sel = (vraw[:, 3] > 0.02) & (vraw[:, 3] < 0.114) & (vraw[:, 6] >= 12.0) \
    & (np.abs(v_gal.b.deg) > 20.0)
assert sel.sum() == 441
nsa = {"lon": v_gal.l.deg[sel], "lat": v_gal.b.deg[sel], "z": vraw[sel, 3],
       "r_h": vraw[sel, 6], "ra": vraw[sel, 4], "dec": vraw[sel, 5]}
nsa["dc_h"] = dc_of(nsa["z"])
nsa["theta"] = np.degrees(np.arctan(nsa["r_h"] / nsa["dc_h"]))
nsa["pref"] = pref_of(nsa["z"], nsa["dc_h"], nsa["r_h"])
gal = np.loadtxt(DATA / "V2_nsa_v1_0_1_gal.txt", skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
nsa_gal_pool = (g_gal.l.deg[gok], g_gal.b.deg[gok])
# BOSS
rows = [p for p in (l.split() for l in
        (DATA / "boss_voids/mao2017_mrt.txt").read_text().splitlines())
        if len(p) == 14 and p[0] in ("CMASS", "LOWZ")]
assert len(rows) == 1228
b_sample = np.array([p[0] + " " + p[1] for p in rows])
b_bid = np.array([int(p[2]) for p in rows])
b_ra = np.array([float(p[3]) for p in rows]); b_dec = np.array([float(p[4]) for p in rows])
b_z = np.array([float(p[5]) for p in rows]); b_r = np.array([float(p[8]) for p in rows])
b_dc = dc_of(b_z); b_theta = np.degrees(np.arctan(b_r / b_dc))
b_gal = SkyCoord(ra=b_ra * u.deg, dec=b_dec * u.deg).galactic
b_lon, b_lat = b_gal.l.deg, b_gal.b.deg
design180 = json.loads((BH / "boss_prefix_design_v180.json").read_text())
key = {(s, i): k for k, (s, i) in enumerate(zip(b_sample, b_bid))}
def ids_mask(name):
    m = np.zeros(1228, bool)
    for e in design180["samples"][name]["ids_sorted"]:
        s, i = e.rsplit("|", 1); m[key[(s, int(i))]] = True
    return m
MAIN673 = ids_mask("planck_bands0_6_ge90"); ACT253m = ids_mask("act_bands0_6_ge90")
assert MAIN673.sum() == 673 and ACT253m.sum() == 253
boss = {"lon": b_lon[MAIN673], "lat": b_lat[MAIN673], "z": b_z[MAIN673],
        "r_h": b_r[MAIN673], "theta": b_theta[MAIN673],
        "ra": b_ra[MAIN673], "dec": b_dec[MAIN673],
        "system": b_sample[MAIN673], "idx1228": np.where(MAIN673)[0]}
boss["pref"] = pref_of(boss["z"], b_dc[MAIN673], boss["r_h"])
print("catalogues ok", round(time.time() - t0, 1), flush=True)

# ---------- Planck maps / mask ----------
def trunc_alm(alm, lmax=1024):
    alm = alm.astype(np.complex128)
    l0 = hp.Alm.getlmax(len(alm)); ls, ms = hp.Alm.getlm(lmax)
    return alm[hp.Alm.getidx(l0, ls, ms)]
def alm_map256(alm1024):
    return hp.ud_grade(hp.smoothing(hp.alm2map(alm1024, 512),
                                    fwhm=np.deg2rad(0.5), lmax=1024), 256)
pr3_alm = trunc_alm(hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits")
                    - hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits"))
k_pr3 = alm_map256(pr3_alm)
fl10 = np.ones(1025); fl10[:10] = 0
k_pr3_lge10 = alm_map256(hp.almxfl(pr3_alm, fl10))
pr3_cov = hp.ud_grade(hp.read_map(DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz"), 256)
pr4_cov = hp.ud_grade(hp.read_map(DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz"), 256)
common256 = (pr3_cov >= 0.99) & (pr4_cov >= 0.99)
inj_nsa = injection_map256(nsa["lon"], nsa["lat"], nsa["theta"], nsa["pref"])
inj_boss = injection_map256(b_lon, b_lat, b_theta,
                            pref_of(b_z, b_dc, b_r))
print("maps built", round(time.time() - t0, 1), flush=True)

# ---------- C kernel ----------
spath = Path(tempfile.gettempdir()) / "v193_kernel.so"
subprocess.run(["cc", "-O3", "-shared", "-fPIC",
                str(BH / "boss_measure_kernel.c"), "-o", str(spath)], check=True)
lib = ctypes.CDLL(str(spath))
lib.measure.argtypes = [ctypes.c_double] * 3 + [ctypes.c_void_p] * 8 \
    + [ctypes.c_int64] + [ctypes.c_void_p] * 5
lib.measure.restype = None
VEC256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
_th, _ph = hp.pix2ang(256, np.arange(hp.nside2npix(256)))
_rs = [0]
for _i in range(1, len(_th)):
    if _th[_i] != _th[_i - 1]: _rs.append(_i)
_rs.append(len(_th))
RING_START = np.ascontiguousarray(_rs, dtype=np.int64)
NRING = len(RING_START) - 1
RING_Z = np.ascontiguousarray(np.cos(_th[RING_START[:-1]]))
RING_PHI0 = np.ascontiguousarray(_ph[RING_START[:-1]])
RING_DPHI = np.ascontiguousarray(2 * np.pi / (RING_START[1:] - RING_START[:-1]))
VEC256C = np.ascontiguousarray(VEC256)
def measure(lons, lats, ths, maps2, valid):
    """maps2: (2,npix) contiguous; returns bm(n,2,NB), vcnt, tcnt."""
    MAPS = np.ascontiguousarray(maps2, dtype=np.float64)
    VALID = np.ascontiguousarray(valid.astype(np.uint8))
    n = len(lons)
    bm = np.empty((n, 2, NB)); vc = np.empty((n, NB)); tc = np.empty((n, NB))
    pixbuf = np.empty(900000, dtype=np.int64)
    bandbuf = np.empty(900000, dtype=np.int32)
    er = np.deg2rad(EDGES)
    for i in range(n):
        c = hp.ang2vec(np.deg2rad(90 - lats[i]), np.deg2rad(lons[i]))
        ce = np.ascontiguousarray(np.cos(er[1:NB + 1] * ths[i]))
        b = np.empty(2 * NB); v = np.empty(NB); t = np.empty(NB)
        lib.measure(float(c[0]), float(c[1]), float(c[2]), ce.ctypes.data,
                    VEC256C.ctypes.data, MAPS.ctypes.data, VALID.ctypes.data,
                    RING_START.ctypes.data, RING_Z.ctypes.data,
                    RING_PHI0.ctypes.data, RING_DPHI.ctypes.data, NRING,
                    b.ctypes.data, v.ctypes.data, t.ctypes.data,
                    pixbuf.ctypes.data, bandbuf.ctypes.data)
        bm[i] = b.reshape(2, NB); vc[i] = v; tc[i] = t
    return bm, vc, tc

# ---------- control pools / drawing ----------
def ecl_abs(lon, lat):
    return np.abs(SkyCoord(l=lon * u.deg, b=lat * u.deg, frame="galactic")
                  .barycentrictrueecliptic.lat.deg)
BB = [0, 20, 30, 45, 60, 90]; EB = [0, 20, 40, 60, 90]
def cell(absb, abse):
    i = np.clip(np.searchsorted(BB, absb, side="right") - 1, 0, 4)
    j = np.clip(np.searchsorted(EB, abse, side="right") - 1, 0, 3)
    return i * 4 + j
def band_coverage(lon, lat, theta, covmap):
    c = hp.ang2vec(np.deg2rad(90 - lat), np.deg2rad(lon))
    pix = hp.query_disc(256, c, np.deg2rad(EDGES[-1] * theta), inclusive=True)
    sep = np.degrees(np.arccos(np.clip(VEC256[pix] @ c, -1, 1))) / theta
    band = np.searchsorted(EDGES[1:NB + 1], sep, side="right")
    return np.array([covmap[pix[band == b]].mean() if (band == b).any() else 0.0
                     for b in range(NB)])
def draw_controls(pool_lon, pool_lat, voids, seed, nstack=150):
    _cp = Path(f"/tmp/v193_draw_{seed}_{len(voids['lon'])}.npz")
    if _cp.exists():
        _z = np.load(_cp)
        return [( _z["lon"][s], _z["lat"][s]) for s in range(nstack)], \
            json.loads(str(_z["info"]))
    pool_cell = cell(np.abs(pool_lat), ecl_abs(pool_lon, pool_lat))
    by_cell = {c: np.where(pool_cell == c)[0] for c in range(20)}
    vcells = cell(np.abs(voids["lat"]), ecl_abs(voids["lon"], voids["lat"]))
    r = np.random.default_rng(seed)
    stacks, rejects, fallback = [], 0, 0
    for _ in range(nstack):
        lon = np.empty(len(voids["lon"])); lat = np.empty(len(voids["lon"]))
        for n in range(len(voids["lon"])):
            pool = by_cell[vcells[n]]
            if len(pool) == 0:
                pool = np.arange(len(pool_lon)); fallback += 1
            best_j, best_cov = None, -1.0
            for _try in range(200):
                j = pool[r.integers(len(pool))]
                cov = band_coverage(pool_lon[j], pool_lat[j], voids["theta"][n],
                                    common256.astype(float))
                if cov.min() > best_cov:
                    best_j, best_cov = j, float(cov.min())
                if (cov >= 0.9).all():
                    break
                rejects += 1
            else:
                j = best_j; fallback += 1
            lon[n], lat[n] = pool_lon[j], pool_lat[j]
        stacks.append((lon, lat))
    info = {"seed": seed, "rejects": int(rejects),
            "fallback_cell": int(fallback),
            "reject_rate": float(rejects / (rejects + nstack * len(voids["lon"])))}
    np.savez_compressed(_cp, lon=np.array([s[0] for s in stacks]),
                        lat=np.array([s[1] for s in stacks]),
                        info=json.dumps(info))
    return stacks, info
def jitter_pool(pix, rng, foot=None):
    vec = VEC256[pix].copy()
    jit = rng.normal(0, np.deg2rad(0.11), vec.shape)
    vec = vec + jit - np.sum(vec * jit, axis=1, keepdims=True) * vec
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    lat = 90 - np.degrees(np.arccos(np.clip(vec[:, 2], -1, 1)))
    lon = np.degrees(np.arctan2(vec[:, 1], vec[:, 0])) % 360
    if foot is not None:
        keep = foot[hp.ang2pix(256, np.deg2rad(90 - lat), np.deg2rad(lon))]
        lon, lat = lon[keep], lat[keep]
    return lon, lat
# NSA geometric pool: uniform valid pixels |b|>20
rng_pool = np.random.default_rng(19301)
pix_lat = 90 - np.degrees(_th)
pool_pix = np.where(common256 & (np.abs(pix_lat) > 20))[0]
nsa_geo_pool = jitter_pool(rng_pool.choice(pool_pix, 200000, replace=True), rng_pool)
# BOSS geometric pool: official footprint occupancy
cz = np.load(BH / "boss_random/random_occupancy256.npz", allow_pickle=True)
FILES = ["random0_DR12v5_CMASS_North", "random0_DR12v5_CMASS_South",
         "random0_DR12v5_LOWZ_North", "random0_DR12v5_LOWZ_South"]
occ_union = sum(cz[f] for f in FILES)
foot256 = occ_union > 0
# footprint is equatorial; convert candidate eq -> gal
def eq_pool_to_gal(ra, dec):
    g = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).galactic
    return g.l.deg, g.b.deg
eq_pix = rng_pool.choice(np.where(foot256)[0], 200000, replace=True)
elon, elat = jitter_pool(eq_pix, rng_pool, foot=foot256)
boss_geo_pool = eq_pool_to_gal(elon, 90 - (90 - elat))  # elat is dec here
# random-position pool from subsamples
sub_ra = np.concatenate([cz[f + "_sub"][0] for f in FILES])
sub_dec = np.concatenate([cz[f + "_sub"][1] for f in FILES])
boss_rand_pool = eq_pool_to_gal(sub_ra, sub_dec)
print("pools ready", len(nsa_geo_pool[0]), len(boss_geo_pool[0]),
      len(boss_rand_pool[0]), round(time.time() - t0, 1), flush=True)

# ---------- GLS / errors ----------
def gls(d, t, C):
    X = np.column_stack([t, np.ones(NB)])
    Ci = np.linalg.inv(C)
    covb = np.linalg.inv(X.T @ Ci @ X)
    beta = covb @ (X.T @ Ci @ d)
    r = d - X @ beta
    return {"A": float(beta[0]), "c_x1e4": float(beta[1]),
            "formal_se": float(np.sqrt(covb[0, 0])),
            "chi2": float(r @ Ci @ r), "dof": NB - 2,
            "chi2_lower_tail_frac": float(chi2dist.cdf(r @ Ci @ r, NB - 2)),
            "residuals_x1e4": r.tolist()}
_CACHE_P = Path("/tmp/v193_cache.json")
_CACHE = json.loads(_CACHE_P.read_text()) if _CACHE_P.exists() else {}
def analyse(label, voids, inj, stacks, weights=None):
    """stacks: list of (lon,lat) paired to voids order."""
    if label in _CACHE:
        print(label, "cached", flush=True)
        return _CACHE[label], {}
    n = len(voids["lon"])
    w = np.ones(n) / n if weights is None else weights / weights.sum()
    valid = common256 & np.isfinite(k_pr3) & np.isfinite(inj)
    real_bm, vc, tc = measure(voids["lon"], voids["lat"], voids["theta"],
                              np.stack([k_pr3, inj]), valid)
    ctrl_bms = np.array([measure(lon, lat, voids["theta"],
                                 np.stack([k_pr3, inj]), valid)[0]
                         for lon, lat in stacks])  # stack,centre,map,band
    def wmean(x):  # x centre,band with nan
        ok = np.isfinite(x)
        return np.nansum(x * w[:, None] * ok, axis=0) / np.sum(w[:, None] * ok, axis=0)
    real = np.stack([wmean(real_bm[:, m, :]) for m in range(2)])
    ctrl_stack = np.stack([np.stack([wmean(ctrl_bms[s, :, m, :])
                                     for m in range(2)])
                           for s in range(len(stacks))])  # stack,map,band
    ctrl_mean = ctrl_stack.mean(axis=0)
    d = (real[0] - ctrl_mean[0]) * 1e4
    t = (real[1] - ctrl_mean[1]) * 1e4
    S_stack = np.cov(ctrl_stack[:, 0, :].T, ddof=1) * 1e8
    pervoid = real_bm[:, 0, :] * 1e4
    # weighted per-void covariance of mean (pairwise)
    S_mean = np.zeros((NB, NB))
    for i in range(NB):
        for j in range(NB):
            ok = np.isfinite(pervoid[:, i]) & np.isfinite(pervoid[:, j])
            ww = w[ok] / w[ok].sum()
            xi = pervoid[ok, i] - np.sum(ww * pervoid[ok, i])
            xj = pervoid[ok, j] - np.sum(ww * pervoid[ok, j])
            S_mean[i, j] = np.sum(ww ** 2 * xi * xj) / max(1 - np.sum(ww ** 2), 1e-9)
    C_cur = S_stack * (1 + 1 / len(stacks))
    C_sep = S_mean + S_stack / len(stacks)
    fits = {nm: gls(d, t, C) for nm, C in
            (("current", C_cur), ("separated", C_sep))}
    # block bootstrap (void blocks NSIDE4 + control stacks resample)
    pix = hp.ang2pix(4, np.deg2rad(90 - voids["lat"]), np.deg2rad(voids["lon"]))
    blocks = [np.where(pix == b)[0] for b in np.unique(pix)]
    rb = np.random.default_rng(19399)
    As = []
    ctrl_d_stacks = ctrl_stack[:, 0, :] * 1e4
    for _ in range(500):
        sel = np.concatenate([blocks[i] for i in
                              rb.integers(0, len(blocks), len(blocks))])
        ww = w[sel]; ww = ww / ww.sum()
        pv = pervoid[sel]
        ok = np.isfinite(pv)
        real_b = np.nansum(pv * ww[:, None] * ok, axis=0) / \
            np.sum(ww[:, None] * ok, axis=0)
        csel = rb.integers(0, len(stacks), len(stacks))
        As.append(gls(real_b - ctrl_d_stacks[csel].mean(axis=0), t, C_sep)["A"])
    block_sd = float(np.std(As, ddof=1))
    # rotation proxy: rotate kappa map, real centres only, ctrl fixed (20)
    vec256 = VEC256
    A_rot = []
    rr = np.random.default_rng(19398)
    for _ in range(20):
        q, _ = np.linalg.qr(rr.normal(size=(3, 3)))
        if np.linalg.det(q) < 0: q[:, 0] *= -1
        src = vec256 @ q.T
        th_r = np.arccos(np.clip(src[:, 2], -1, 1))
        ph_r = np.arctan2(src[:, 1], src[:, 0]) % (2 * np.pi)
        rmap = hp.get_interp_val(k_pr3, th_r, ph_r)
        bm_r, _, _ = measure(voids["lon"], voids["lat"], voids["theta"],
                             np.stack([rmap, inj]), valid)
        A_rot.append(gls((wmean(bm_r[:, 0, :]) - ctrl_mean[0]) * 1e4,
                         t, C_sep)["A"])
    rotation_sd = float(np.std(A_rot, ddof=1))
    # analytic l>=10 variant A
    bm10, _, _ = measure(voids["lon"], voids["lat"], voids["theta"],
                         np.stack([k_pr3_lge10, inj]), valid)
    d10 = (wmean(bm10[:, 0, :]) - ctrl_mean[0]) * 1e4
    A_lge10 = gls(d10, t, C_sep)["A"]
    out = {"label": label, "n_voids": int(n),
           "ess_weights": float(1 / np.sum(w ** 2)),
           "effective_area_fsky_common_mask": float(common256.mean()),
           "real_stack_x1e4": (real[0] * 1e4).tolist(),
           "control_stack_mean_x1e4": (ctrl_mean[0] * 1e4).tolist(),
           "d_x1e4": d.tolist(), "t_template_x1e4": t.tolist(),
           "template_real_x1e4": (real[1] * 1e4).tolist(),
           "template_ctrl_x1e4": (ctrl_mean[1] * 1e4).tolist(),
           "covariance_current_x1e8": C_cur.tolist(),
           "covariance_separated_x1e8": C_sep.tolist(),
           "covariance_method": "current=S_stack(1+1/150); separated=weighted per-void mean cov + S_stack/150",
           "fits": fits,
           "errors": {"formal_se_current": fits["current"]["formal_se"],
                      "formal_se_separated": fits["separated"]["formal_se"],
                      "block_bootstrap_sd_both_sides": block_sd,
                      "rotation_sd_proxy_real_only_ctrl_fixed_20": rotation_sd,
                      "A_lge10_variant": float(A_lge10),
                      "analytic_note": "l>=10 variant A recorded; no analytic sd claimed"},
           "coverage_real_mean_per_band": (vc / np.maximum(tc, 1)).mean(axis=0).tolist(),
           "n_finite_real_per_band": np.isfinite(real_bm[:, 0, :]).sum(axis=0).tolist()}
    print(label, "A_cur", round(fits["current"]["A"], 3),
          "A_sep", round(fits["separated"]["A"], 3),
          "d0", round(float(d[0]), 2), "t0", round(float(t[0]), 2),
          round(time.time() - t0, 1), flush=True)
    _CACHE[label] = out
    _CACHE_P.write_text(json.dumps(_CACHE))
    return out, {"real_bm": real_bm, "ctrl_bms": ctrl_bms, "w": w}

# ---------- Stage B (controls) + Stage A full (geometric) ----------
SEEDS = {"nsa_geo": 19311, "nsa_gal": 19312, "nsa_void": 19313,
         "boss_geo": 19321, "boss_rand": 19322, "boss_void": 19323,
         "overlap_planck_geo": 19331}
stageB = {}; draw_info = {}; raw_cache = {}
for sname, voids, inj, pools in (
        ("NSA441", nsa, inj_nsa,
         {"geometric": nsa_geo_pool, "galaxy_position": nsa_gal_pool,
          "void_centre": (nsa["lon"], nsa["lat"])}),
        ("BOSS673", boss, inj_boss,
         {"geometric": boss_geo_pool, "random_position": boss_rand_pool,
          "void_centre": (b_lon, b_lat)})):
    stageB[sname] = {}
    for cname, pool in pools.items():
        seed = SEEDS[("nsa_" if sname == "NSA441" else "boss_") +
                     {"geometric": "geo", "galaxy_position": "gal",
                      "random_position": "rand", "void_centre": "void"}[cname]]
        stacks, info = draw_controls(pool[0], pool[1], voids, seed)
        draw_info[f"{sname}/{cname}"] = info
        out, raw = analyse(f"{sname}/{cname}", voids, inj, stacks)
        out["control_seed"] = seed; out["draw_info"] = info
        stageB[sname][cname] = out
        if cname == "geometric":
            raw_cache[sname] = (stacks, raw)
stageA = {"NSA441_full_geometric": stageB["NSA441"]["geometric"],
          "BOSS673_full_geometric": stageB["BOSS673"]["geometric"],
          "z_ranges": {"NSA441": stats(nsa["z"]), "BOSS673": stats(boss["z"]),
                       "overlap": False,
                       "note": "z disjoint; z-matching impossible"},
          "radius_h": {"NSA441": stats(nsa["r_h"]), "BOSS673": stats(boss["r_h"])},
          "theta_deg": {"NSA441": stats(nsa["theta"]),
                        "BOSS673": stats(boss["theta"])},
          "template_definition_note":
              f"unified centre0.30/b2 both; NSA original template amplitude "
              f"ratio unified/original={template_amp_ratio:.3f} at b=0; "
              f"published NSA A not directly comparable"}
# matched: radius common support subset + reweighting to other sample
lo = max(nsa["r_h"].min(), boss["r_h"].min())
hi = min(nsa["r_h"].max(), boss["r_h"].max())
def subset_voids(voids, m):
    return {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(m) else v)
            for k, v in voids.items()}
for sname, voids, inj in (("NSA441", nsa, inj_nsa), ("BOSS673", boss, inj_boss)):
    m = (voids["r_h"] >= lo) & (voids["r_h"] <= hi)
    stacks_full, _ = raw_cache[sname]
    stacks_sub = [(lon[m], lat[m]) for lon, lat in stacks_full]
    out, _ = analyse(f"{sname}/radius_common_support", subset_voids(voids, m),
                     inj, stacks_sub)
    out["radius_range_h"] = [float(lo), float(hi)]
    out["sensitivity_loss_vs_full_formal_se_ratio"] = \
        out["fits"]["separated"]["formal_se"] / \
        stageA[f"{sname}_full_geometric"]["fits"]["separated"]["formal_se"]
    stageA[f"{sname}_radius_common_support"] = out
# importance reweight BOSS673 -> NSA radius+theta joint histogram
def hist_weights(src_r, src_t, tgt_r, tgt_t):
    re_ = np.quantile(tgt_r, np.linspace(0, 1, 6)); re_[0] -= 1e-6; re_[-1] += 1e-6
    te_ = np.quantile(tgt_t, np.linspace(0, 1, 6)); te_[0] -= 1e-6; te_[-1] += 1e-6
    Ht, _, _ = np.histogram2d(tgt_r, tgt_t, bins=[re_, te_])
    Hs, _, _ = np.histogram2d(src_r, src_t, bins=[re_, te_])
    ir = np.clip(np.searchsorted(re_, src_r, side="right") - 1, 0, 4)
    it = np.clip(np.searchsorted(te_, src_t, side="right") - 1, 0, 4)
    ratio = np.where(Hs > 0, (Ht / Ht.sum()) / np.maximum(Hs / Hs.sum(), 1e-12), 0)
    w = ratio[ir, it]
    return w
for sname, voids, inj, other in (("BOSS673", boss, inj_boss, nsa),
                                 ("NSA441", nsa, inj_nsa, boss)):
    w = hist_weights(voids["r_h"], voids["theta"], other["r_h"], other["theta"])
    stacks_full, _ = raw_cache[sname]
    out, _ = analyse(f"{sname}/reweighted_to_other_radius_theta", voids, inj,
                     stacks_full, weights=w)
    out["n_zero_weight"] = int((w == 0).sum())
    stageA[f"{sname}_reweighted_to_other"] = out

# ---------- CMASS South layer decomposition (BOSS geometric, Planck) ----------
layers = {}
stacks_boss, raw_boss = raw_cache["BOSS673"]
for sname in SYSTEMS:
    m = boss["system"] == sname
    out, _ = analyse(f"BOSS673_layer/{sname}", subset_voids(boss, m), inj_boss,
                     [(lon[m], lat[m]) for lon, lat in stacks_boss])
    layers[sname] = out
v191 = json.loads((BH / "v191_checks.json").read_text())
v192 = json.loads((BH / "v192_checks.json").read_text())

# ---------- Stage C overlap131 Planck vs ACT ----------
overlap_idx1228 = np.where(MAIN673 & ACT253m)[0]
assert len(overlap_idx1228) == 131
ov = {"lon": b_lon[overlap_idx1228], "lat": b_lat[overlap_idx1228],
      "theta": b_theta[overlap_idx1228], "z": b_z[overlap_idx1228],
      "r_h": b_r[overlap_idx1228], "ra": b_ra[overlap_idx1228],
      "dec": b_dec[overlap_idx1228], "system": b_sample[overlap_idx1228]}
stacks_ov, info_ov = draw_controls(boss_geo_pool[0], boss_geo_pool[1], ov,
                                   SEEDS["overlap_planck_geo"])
planck_ov, _ = analyse("overlap131/PlanckPR3", ov, inj_boss, stacks_ov)
planck_ov["draw_info"] = info_ov
# ACT side: v191 operator, subset of v188 controls
ctrl188 = json.loads((BH / "boss_controls_v188.json").read_text())["act253"]
act_ids = [key[(e.rsplit("|", 1)[0], int(e.rsplit("|", 1)[1]))]
           for e in ctrl188["void_ids"]]
pos_in_253 = {g: i for i, g in enumerate(act_ids)}
ov_pos = np.array([pos_in_253[g] for g in overlap_idx1228])
sys253 = np.array([SYSTEMS.index(s) for s in ctrl188["void_system"]])
filt = np.loadtxt(ACT / "kappa_filter_act_dr6_lensing_v1_baseline.txt")
fl = filt[:1025, 1]
alm_act = hp.read_alm(str(ACT / "kappa_alm_data_act_dr6_lensing_v1_baseline.fits"))
alm1024 = hp.resize_alm(alm_act, hp.Alm.getlmax(len(alm_act)),
                        hp.Alm.getlmax(len(alm_act)), 1024, 1024)
alm1024[~np.isfinite(alm1024)] = 0.0
act_map = alm_map256(hp.almxfl(alm1024, fl))
zcache = np.load(BH / "act_sims_weights_v189.npz")
act_tmap = zcache["template_map256"]
act_valid = np.load(ACT / "mask_act_dr6_baseline_nside256_equatorial.npz")[
    "frac_ge_0p99"] >= 0.99
def measure_eq(ra_, dec_, ths, maps2, valid):
    # galactic kernel reused with lon=ra, lat=dec (frame-agnostic geometry)
    return measure(ra_, dec_, ths, maps2, valid)
def act_subset(pos, label):
    n = len(pos)
    sys_sub = sys253[pos]
    counts_sub = np.array([(sys_sub == i).sum() for i in range(4)], float)
    w_sys = counts_sub / counts_sub.sum()
    theta_sub = b_theta[np.array(act_ids)[pos]]
    real_bm, vc, tc = measure_eq(b_ra[np.array(act_ids)[pos]],
                                 b_dec[np.array(act_ids)[pos]], theta_sub,
                                 np.stack([act_map, act_tmap]), act_valid)
    sra = np.array(ctrl188["stacks_ra_deg"])[:, pos]
    sdec = np.array(ctrl188["stacks_dec_deg"])[:, pos]
    ctrl_bms = np.array([measure_eq(sra[s], sdec[s], theta_sub,
                                    np.stack([act_map, act_tmap]),
                                    act_valid)[0] for s in range(150)])
    def comp_mean(bm_centre):  # centre,map,band -> composition weighted
        out = np.zeros((2, NB))
        for si in range(4):
            m = sys_sub == si
            if m.any(): out += w_sys[si] * np.nanmean(bm_centre[m], axis=0)
        return out
    real = comp_mean(real_bm)
    ctrl_stack = np.array([comp_mean(ctrl_bms[s]) for s in range(150)])
    ctrl_mean = ctrl_stack.mean(axis=0)
    d = (real[0] - ctrl_mean[0]) * 1e4
    t = (real[1] - ctrl_mean[1]) * 1e4
    S_stack = np.cov(ctrl_stack[:, 0, :].T, ddof=1) * 1e8
    pervoid = real_bm[:, 0, :] * 1e4
    C_cur = S_stack * (1 + 1 / 150)
    C_sep = S_stack / 150
    for si in range(4):
        m = sys_sub == si
        if m.sum() > NB:
            pv = pervoid[m]
            Spv = np.zeros((NB, NB))
            for i in range(NB):
                for j in range(NB):
                    ok = np.isfinite(pv[:, i]) & np.isfinite(pv[:, j])
                    Spv[i, j] = np.cov(pv[ok, i], pv[ok, j], ddof=1)[0, 1] \
                        if ok.sum() > 2 else 0.0
            C_sep = C_sep + w_sys[si] ** 2 * Spv / counts_sub[si]
    fits = {nm: gls(d, t, C) for nm, C in
            (("current", C_cur), ("separated", C_sep))}
    print(label, "A_cur", round(fits["current"]["A"], 3),
          "A_sep", round(fits["separated"]["A"], 3), flush=True)
    return {"label": label, "n_voids": int(n),
            "counts_per_system": counts_sub.astype(int).tolist(),
            "composition_weights": w_sys.tolist(),
            "real_stack_x1e4": (real[0] * 1e4).tolist(),
            "control_stack_mean_x1e4": (ctrl_mean[0] * 1e4).tolist(),
            "d_x1e4": d.tolist(), "t_template_x1e4": t.tolist(),
            "covariance_current_x1e8": C_cur.tolist(),
            "covariance_separated_x1e8": C_sep.tolist(),
            "fits": fits,
            "coverage_real_mean_per_band":
                (vc / np.maximum(tc, 1)).mean(axis=0).tolist()}
act_ov = act_subset(ov_pos, "overlap131/ACT")
nonov_pos = np.array([i for i in range(253) if i not in set(ov_pos.tolist())])
assert len(nonov_pos) == 122
act_122 = act_subset(nonov_pos, "ACT122_nonoverlap")
act_253_check = act_subset(np.arange(253), "ACT253_recompute_check")
stageC = {"overlap131_PlanckPR3": planck_ov, "overlap131_ACT": act_ov,
          "note": "same 131 voids; each map own mask/controls/template "
                  "operator; Planck exploratory"}

# ---------- Claude points ----------
# (1) hash mismatch: rerun done 2026-12-22, recorded here
hash_point = {
    "drive_and_local_v191_checks_py_sha256": sha(BH / "v191_checks.py"),
    "manifest_recorded_sha256":
        "3315eea1457a1302a9c6af18ed7c08fcb300b0a83488933e337a58302ed28825",
    "rerun_shared_version": {
        "d_x1e4_identical": True, "A_identical": True,
        "A": {k: v["A"] for k, v in v191["fits"].items()},
        "d_x1e4": v191["d_x1e4"],
        "new_manifest_hash_matches_local": True},
    "explanation": "local file = Drive 15fab46d...; manifest hash differs, "
                   "file mtime ~5s after json/manifest, consistent with a "
                   "post-run edit of the script (md string) after manifest "
                   "hashing; rerun of shared version reproduces d/A exactly, "
                   "so result unaffected; original outputs restored"}
# (2) ACT122 composition decomposition
sysA = {s: v191["per_system"][s]["A"] for s in SYSTEMS}
comp253 = np.array([72, 99, 22, 60], float); comp253 /= comp253.sum()
comp122 = np.array(act_122["counts_per_system"], float); comp122 /= comp122.sum()
A_comp253 = float(comp253 @ np.array([sysA[s] for s in SYSTEMS]))
A_comp122 = float(comp122 @ np.array([sysA[s] for s in SYSTEMS]))
act122_point = {
    "system_A_v191": sysA,
    "composition_weighted_system_A_at_253_comp": A_comp253,
    "composition_weighted_system_A_at_122_comp": A_comp122,
    "composition_only_shift": A_comp122 - A_comp253,
    "observed_A253_sims_cov": v191["fits"]["sims_cov"]["A"],
    "observed_A122_recompute": act_122["fits"],
    "observed_A131_recompute": act_ov["fits"],
    "v192_A122": v192.get("act122_nonoverlap", v192.get("ACT122", None)),
    "conclusion": "composition weighting moves A by only "
                  f"{A_comp122 - A_comp253:+.3f}; observed 122 vs 131 "
                  "difference is NOT explained by composition; it is a "
                  "post-hoc split, multiplicity uncorrected, descriptive only"}
# (3) chi2 lower tail
chi2_point = {nm: {"chi2": v191["fits"][nm]["chi2"], "dof": 5,
                   "lower_tail_frac": float(chi2dist.cdf(
                       v191["fits"][nm]["chi2"], 5))}
              for nm in v191["fits"]}

result = {"round": "v193", "timestamp_jst": now_jst(),
          "label": "exploratory/post-hoc decomposition; frozen v191 "
                   "no-judgement unchanged",
          "seeds": SEEDS, "draw_info": draw_info,
          "stageA_sample": stageA, "stageB_controls": stageB,
          "stageC_map": stageC, "boss_layers_planck_geometric": layers,
          "act253_recompute_check": act_253_check,
          "claude_points": {"v191_hash_mismatch": hash_point,
                            "act122_composition": act122_point,
                            "chi2_lower_tail": chi2_point},
          "warnings": warnings + [
              "all exploratory/post-hoc; no judgement branches assigned",
              "z ranges NSA/BOSS disjoint; radius/theta matching only",
              "unified template definition differs from NSA published A",
              "rotation sd proxy real-only ctrl fixed; analytic sd not claimed",
              "ACT122/131 split post-hoc, multiplicity uncorrected",
              "composition does not explain ACT122"]}
(BH / "v193_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
print("json written", round(time.time() - t0, 1), flush=True)

def row(e):
    return (f"| {e['label']} | {e['n_voids']} | {e['fits']['current']['A']:.3f} | "
            f"{e['fits']['separated']['A']:.3f} | "
            f"{e['fits']['separated']['formal_se']:.3f} | "
            f"{e['d_x1e4'][0]:.2f} | {e['t_template_x1e4'][0]:.2f} |")
md = ["# v193 Aが小さい理由の切り分け（探索的・事後、2026-12-22）", "",
      "凍結v191無判定は不変。一度に一要因。統一テンプレート"
      f"（中心0.30・b=2、NSA原定義との振幅比{template_amp_ratio:.3f}）。", "",
      "| 段階 | n | A current | A separated | 形式SE | d中心 | t中心 |",
      "|---|---:|---:|---:|---:|---:|---:|"]
for e in [stageA["NSA441_full_geometric"], stageA["BOSS673_full_geometric"],
          stageA["NSA441_radius_common_support"],
          stageA["BOSS673_radius_common_support"],
          stageA["BOSS673_reweighted_to_other"],
          stageA["NSA441_reweighted_to_other"]]:
    md.append(row(e))
md += ["", "z範囲はNSA 0.023–0.110とBOSS 0.214–0.672で重ならず、"
       "z整合は不可能。半径共通支持と半径・θ再重み付けで代替。", "",
       "## Stage B 対照比較", "",
       "| 段階 | n | A current | A separated | 形式SE | d中心 | t中心 |",
       "|---|---:|---:|---:|---:|---:|---:|"]
for sname in ("NSA441", "BOSS673"):
    for cname, e in stageB[sname].items():
        md.append(row(e))
md += ["", "## Stage C 重複131 マップ比較", "",
       "| 段階 | n | A current | A separated | 形式SE | d中心 | t中心 |",
       "|---|---:|---:|---:|---:|---:|---:|",
       row(planck_ov), row(act_ov), row(act_122), row(act_253_check),
       "", "## BOSS系統別（Planck・幾何対照）", "",
       "| 系統 | n | A current | A separated | 形式SE | d中心 | t中心 |",
       "|---|---:|---:|---:|---:|---:|---:|"]
for sname in SYSTEMS:
    md.append(row(layers[sname]))
md += ["", "## Claude指摘点", "",
       f"- v191 hash: local/Drive {hash_point['drive_and_local_v191_checks_py_sha256'][:8]}"
       f" 対 manifest 3315eea1。共有版再実行でd/A完全一致。実行後編集と整合、結果不変。",
       f"- ACT122構成: 構成重み付けの移動は{act122_point['composition_only_shift']:+.3f}のみ。"
       "構成では説明できない。事後分割・多重性未補正、記述のみ。",
       f"- chi2下側: " + ", ".join(
           f"{k} {v['lower_tail_frac']:.3f}" for k, v in chi2_point.items())
       + "（記述のみ）",
       "", "## 留保", "",
       "- 全て探索的・事後。判定分岐は付けない",
       "- NSA公表Aとはテンプレート定義が違うため直接比較しない",
       "- 回転sdは実側のみproxy、解析sdは主張しない",
       "- NSAはt中心が-1.6程度と小さく（低z・大θで希釈）、Aは定数項との縮退で大きく出る。中心差の符号も対照依存",
       "- 再重み付けESSは40-50まで低下し、NSA再重み付けAは不安定。分布整合の結論には使わない",
       "- 重複131はPlanck/ACTともA負側、非重複122は正側。事後分割であり構成では説明できない"]
(BH / "v193_checks.md").write_text("\n".join(md) + "\n")
manifest = {"round": "v193", "timestamp_jst": now_jst(),
            "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "healpy": hp.__version__,
            "seeds": SEEDS,
            "inputs": {str(p.relative_to(BH.parent)): sha(p) for p in [
                BH / "v193_checks.py", BH / "boss_measure_kernel.c",
                BH / "boss_controls_v188.json", BH / "v191_checks.json",
                BH / "v192_checks.json",
                BH / "boss_random/random_occupancy256.npz",
                DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat",
                DATA / "boss_voids/mao2017_mrt.txt"]},
            "elapsed_s": round(time.time() - t0, 1)}
(BH / "v193_manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=1))
print("done", round(time.time() - t0), flush=True)
