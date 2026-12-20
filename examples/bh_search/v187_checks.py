#!/usr/bin/env python3
"""v187: ChatGPT+Claude v184-186 review verification.

Injection/geometry only for BOSS; NSA Planck maps already open (low-l
percentile, PR3/PR4 high-l correlation). ACT kappa NOT opened. No Planck
BOSS re-measurement (cross-covariance is a bound from v184 SEs).
No significance/p-value conversion. Frozen v4/13 labels unchanged.
"""
from __future__ import annotations
import ctypes, hashlib, json, platform, re, subprocess, sys, tempfile, time
from collections import Counter
from pathlib import Path
import numpy as np
import healpy as hp
import astropy, scipy
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.spatial import cKDTree

t0 = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
RAND = BH / "boss_random"
H = 0.674
EDGES = np.array([0, .125, .25, .375, .5, 1.0, 1.4, 1.8]); NB = 7
SEEDS = {"candidates_union": 20261243, "candidates_per_system": 20261260,
         "act_union": [20261241, 20261251, 20261252],
         "act_approx": [20261244, 20261253, 20261254],
         "act_separate": 20261261, "planck_union": 20261242,
         "planck_separate": 20261262, "act_mangle_reject": 20261241,
         "act_mangle_weighted": 20261263, "void_centre": 20261264,
         "phase_mc": 20261265}
warnings = []
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
def stats(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return {"n": int(len(x)), "median": float(np.median(x)),
            "q16_q84": [float(np.quantile(x, .16)), float(np.quantile(x, .84))],
            "mean": float(x.mean())}

# ---------- catalogue ----------
rows = []
for line in (DATA / "boss_voids/mao2017_mrt.txt").read_text().splitlines():
    p = line.split()
    if len(p) == 14 and p[0] in ("CMASS", "LOWZ"): rows.append(p)
assert len(rows) == 1228
sample = np.array([p[0] + " " + p[1] for p in rows])
bid = np.array([int(p[2]) for p in rows])
ra = np.array([float(p[3]) for p in rows]); dec = np.array([float(p[4]) for p in rows])
z_b = np.array([float(p[5]) for p in rows]); r_b = np.array([float(p[8]) for p in rows])
zzg = np.concatenate([np.linspace(0, 2, 40001), np.linspace(2, 1100, 20001)[1:]])
Ez = np.sqrt(0.315 * (1 + zzg) ** 3 + 0.685)
Dc_grid = 2997.92458 * np.concatenate([[0], np.cumsum(
    0.5 * (1 / Ez[1:] + 1 / Ez[:-1]) * np.diff(zzg))])
dc_b = np.interp(z_b, zzg, Dc_grid)
theta_b = np.degrees(np.arctan(r_b / dc_b))
gal = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).galactic
glon, glat = gal.l.deg, gal.b.deg
ecl = np.abs(SkyCoord(l=glon * u.deg, b=glat * u.deg, frame="galactic")
             .barycentrictrueecliptic.lat.deg)
design180 = json.loads((BH / "boss_prefix_design_v180.json").read_text())
key = {(s, i): k for k, (s, i) in enumerate(zip(sample, bid))}
def mask_from(name):
    m = np.zeros(1228, bool)
    for e in design180["samples"][name]["ids_sorted"]:
        s, i = e.rsplit("|", 1); m[key[(s, int(i))]] = True
    return m
ACT253 = mask_from("act_bands0_6_ge90"); MAIN673 = mask_from("planck_bands0_6_ge90")
SYSTEMS = ["CMASS North", "CMASS South", "LOWZ North", "LOWZ South"]
sys_id = np.array([SYSTEMS.index(s) for s in sample])
print("catalogue ok", Counter(sample.tolist()), flush=True)

# ---------- footprints / coverage ----------
FILES = ["random0_DR12v5_CMASS_North", "random0_DR12v5_CMASS_South",
         "random0_DR12v5_LOWZ_North", "random0_DR12v5_LOWZ_South"]
cz = np.load(RAND / "random_occupancy256.npz", allow_pickle=True)
occ = {f: cz[f] for f in FILES}
foot_sys = [occ["random0_DR12v5_" + s.replace(" ", "_")] > 0 for s in SYSTEMS]
foot_union = np.logical_or.reduce(foot_sys)
print("footprint fsky union", foot_union.mean(),
      "per system", [float(f.mean()) for f in foot_sys], flush=True)
act_npz = np.load(DATA / "act_dr6_lensing_v1/mask_act_dr6_baseline_nside256_equatorial.npz")
act_mask256 = None
for k in act_npz.keys():
    if act_npz[k].size == hp.nside2npix(256):
        act_mask256 = act_npz[k].astype(float).ravel(); break
m4096 = hp.read_map(DATA / "act_dr6_lensing_v1/mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits")
act_cov256 = hp.ud_grade((m4096 >= 0.99).astype(np.float32), 256).astype(float)
del m4096
pr3_m2048 = hp.read_map(DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz")
common256 = hp.ud_grade(pr3_m2048, 256) >= 0.99
pr4_m2048 = hp.read_map(DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz")
common256 &= hp.ud_grade(pr4_m2048, 256) >= 0.99
VEC256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
TREE256 = cKDTree(VEC256)
_basis = SkyCoord(l=[0, 90, 0] * u.deg, b=[0, 0, 90] * u.deg, frame="galactic").icrs
ROT_G2E = np.array([_basis.cartesian.x.value, _basis.cartesian.y.value,
                    _basis.cartesian.z.value])

# ---------- candidates ----------
def make_candidates(foot, ncand, rng):
    pool = np.where(foot)[0]
    pix = rng.choice(pool, ncand, replace=True)
    vec = VEC256[pix].copy()
    jit = rng.normal(0, np.deg2rad(0.11), (ncand, 3))
    vec = vec + jit - np.sum(vec * jit, axis=1, keepdims=True) * vec
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    cdec = 90 - np.degrees(np.arccos(np.clip(vec[:, 2], -1, 1)))
    cra = np.degrees(np.arctan2(vec[:, 1], vec[:, 0])) % 360
    pix2 = hp.ang2pix(256, np.deg2rad(90 - cdec), np.deg2rad(cra))
    keep = foot[pix2]
    return cra[keep], cdec[keep], float(keep.mean())
def eq2gal_ecl(cra, cdec):
    lo = np.empty(len(cra)); la = np.empty(len(cra)); ec = np.empty(len(cra))
    for i in range(0, len(cra), 25000):
        g = SkyCoord(ra=cra[i:i+25000] * u.deg, dec=cdec[i:i+25000] * u.deg).galactic
        lo[i:i+25000] = g.l.deg; la[i:i+25000] = g.b.deg
        ec[i:i+25000] = np.abs(g.barycentrictrueecliptic.lat.deg)
    return lo, la, ec
BB = [0, 20, 30, 45, 60, 90]; EB = [0, 20, 40, 60, 90]
def cell(absb, abse):
    i = np.clip(np.searchsorted(BB, absb, side="right") - 1, 0, 4)
    j = np.clip(np.searchsorted(EB, abse, side="right") - 1, 0, 3)
    return i * 4 + j

rng = np.random.default_rng(SEEDS["candidates_union"])
ura, udec, ukeep = make_candidates(foot_union, 200000, rng)
cand_union_eq = (ura.copy(), udec.copy())
ulo, ula, uec = eq2gal_ecl(ura, udec)
CAND_UNION = {"lon": ulo, "lat": ula, "cell": cell(np.abs(ula), uec),
              "sys": np.full(len(ulo), -1), "ra": ura, "dec": udec}
rng_ps = np.random.default_rng(SEEDS["candidates_per_system"])
parts = []
for si, s in enumerate(SYSTEMS):
    cra, cdec, kf = make_candidates(foot_sys[si], 70000, rng_ps)
    clo, cla, cec = eq2gal_ecl(cra, cdec)
    parts.append({"lon": clo, "lat": cla, "cell": cell(np.abs(cla), cec),
                  "sys": np.full(len(clo), si), "ra": cra, "dec": cdec})
    print("candidates", s, len(clo), "keep", round(kf, 4), flush=True)
CAND_SYS = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
# approximate footprint (v183)
th256, ph256 = hp.pix2ang(256, np.arange(hp.nside2npix(256)))
occ32 = np.zeros(hp.nside2npix(32), bool)
occ32[hp.ang2pix(32, np.deg2rad(90 - dec), np.deg2rad(ra))] = True
dil = occ32.copy()
for p in np.where(occ32)[0]:
    nb_ = hp.get_all_neighbours(32, p); dil[nb_[nb_ >= 0]] = True
fp_approx = dil[hp.ang2pix(32, th256, ph256)]
rng_a = np.random.default_rng(SEEDS["act_approx"][0])
ara, adec, akept = make_candidates(fp_approx & (act_mask256 >= 0.99), 100000, rng_a)
alo, ala, aec = eq2gal_ecl(ara, adec)
CAND_APPROX = {"lon": alo, "lat": ala, "cell": cell(np.abs(ala), aec),
               "sys": np.full(len(alo), -1), "ra": ara, "dec": adec}
print("candidates union/approx", len(ulo), len(alo), flush=True)

# ---------- control drawing (vectorised coverage) ----------
def coverage_batch(lons, lats, ths, covmap, cov_frame):
    _la, _lo = np.deg2rad(lats), np.deg2rad(lons)
    cg = np.stack([np.cos(_la) * np.cos(_lo), np.cos(_la) * np.sin(_lo),
                   np.sin(_la)], axis=1)
    c = cg @ ROT_G2E.T if cov_frame == "eq" else cg
    rad = np.deg2rad(EDGES[NB] * ths)
    lists = TREE256.query_ball_point(c, 2 * np.sin(rad / 2))
    counts = np.array([len(x) for x in lists])
    pair = np.repeat(np.arange(len(lons)), counts)
    pix = np.concatenate(lists).astype(int) if counts.sum() else np.empty(0, int)
    ca = np.sum(VEC256[pix] * c[pair], axis=1)
    sep = np.degrees(np.arccos(np.clip(ca, -1, 1))) / ths[pair]
    band = np.searchsorted(EDGES[1:NB + 1], sep, side="right")
    ok = band < NB
    idx = pair[ok] * NB + band[ok]
    ssum = np.bincount(idx, weights=covmap[pix[ok]], minlength=len(lons) * NB)
    scnt = np.bincount(idx, minlength=len(lons) * NB)
    cov = np.where(scnt > 0, ssum / np.maximum(scnt, 1), 0.0).reshape(len(lons), NB)
    return cov

def draw_controls(sel, cand, covmap, seed, nstack=150, separate=False,
                  cov_frame="eq", weights=None):
    idx = np.where(sel)[0]
    cells_real = cell(np.abs(glat[idx]), ecl[idx])
    pools = {}
    for c_ in range(20):
        for si in range(4):
            if separate:
                pools[(c_, si)] = np.where((cand["cell"] == c_) & (cand["sys"] == si))[0]
            else:
                pools[(c_, si)] = np.where(cand["cell"] == c_)[0]
    r = np.random.default_rng(seed)
    stacks, rejects, fallback, tries_by_sys, rej_by_sys = [], 0, 0, Counter(), Counter()
    for _ in range(nstack):
        chosen = np.empty(len(idx), int); done = np.zeros(len(idx), bool)
        for _round in range(500):
            todo = np.where(~done)[0]
            if len(todo) == 0: break
            pick = np.empty(len(todo), int)
            for j, n in enumerate(todo):
                pool = pools[(cells_real[n], sys_id[idx[n]])]
                if len(pool) == 0:
                    pool = np.arange(len(cand["lon"])); fallback += 1
                if weights is not None:
                    w = weights[pool]; w = w / w.sum()
                    pick[j] = pool[r.choice(len(pool), p=w)]
                else:
                    pick[j] = pool[r.integers(len(pool))]
            cov = coverage_batch(cand["lon"][pick], cand["lat"][pick],
                                 theta_b[idx[todo]], covmap, cov_frame)
            good = (cov >= 0.9).all(axis=1)
            for j, n in enumerate(todo):
                tries_by_sys[SYSTEMS[sys_id[idx[n]]]] += 1
                if not good[j]: rej_by_sys[SYSTEMS[sys_id[idx[n]]]] += 1
            chosen[todo[good]] = pick[good]; done[todo[good]] = True
            rejects += int((~good).sum())
        assert done.all(), "coverage rejection exhausted"
        stacks.append((cand["lon"][chosen].copy(), cand["lat"][chosen].copy(),
                       theta_b[idx].copy()))
    info = {"rejects": int(rejects), "fallback_cell": int(fallback),
            "reject_rate": float(rejects / (rejects + nstack * len(idx))),
            "tries_by_system": dict(tries_by_sys),
            "rejects_by_system": dict(rej_by_sys),
            "reject_rate_by_system": {s: float(rej_by_sys[s] / max(tries_by_sys[s], 1))
                                      for s in SYSTEMS}}
    return stacks, info

# ---------- injection map ----------
PROF_R = np.array([0.0, 0.5, 0.8, 0.95, 1.07, 1.25, 1.6, 2.0])
PROF_G = np.array([0.007, 0.05, 0.25, 0.70, 1.55, 1.15, 1.02, 1.00])
g_boss = 1.0 + (0.30 - 1.0) / (PROF_G[0] - 1.0) * (PROF_G - 1.0)
def los_table(bias=2.0):
    btab = np.linspace(0, 2.0, 401); out = np.zeros_like(btab)
    for i, b in enumerate(btab):
        lm = np.sqrt(max(4.0 - b * b, 0.0))
        if lm == 0: continue
        ls = np.linspace(-lm, lm, 400)
        x = np.sqrt(b * b + ls * ls)
        delta = (np.interp(x, PROF_R, g_boss, left=g_boss[0], right=1.0) - 1.0) / bias
        out[i] = np.trapezoid(delta, ls)
    return btab, out
btab, ltab = los_table()
pref = (1.5 * 0.315 * (67.4 / 299792.458) ** 2 * (1 + z_b)
        * (dc_b / H) * (1 - (dc_b / H) / (9346 / H)) * (r_b / H))
VEC512 = np.array(hp.pix2vec(512, np.arange(hp.nside2npix(512)))).T
inj = np.zeros(hp.nside2npix(512))
for k in range(1228):
    c = hp.ang2vec(np.deg2rad(90 - glat[k]), np.deg2rad(glon[k]))
    pix = hp.query_disc(512, c, np.deg2rad(2.0 * theta_b[k]), inclusive=True)
    x = np.degrees(np.arccos(np.clip(VEC512[pix] @ c, -1, 1))) / theta_b[k]
    inj[pix] += pref[k] * np.interp(x, btab, ltab, left=ltab[0], right=0.0)
inj256 = hp.ud_grade(hp.smoothing(hp.alm2map(hp.map2alm(inj, lmax=1024), 512),
                                  fwhm=np.deg2rad(0.5), lmax=1024), 256)
print("injection built", round(time.time() - t0, 1), flush=True)

# ---------- C kernel (as v184, NM=2 duplicated injection) ----------
SRC = Path(BH / "v184_checks.py").read_text().split('SRC = r"""')[1].split('"""')[0]
cpath = Path(tempfile.gettempdir()) / "v187_kernel.c"
spath = Path(tempfile.gettempdir()) / "v187_kernel.so"
cpath.write_text(SRC)
subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(cpath), "-o", str(spath)], check=True)
lib = ctypes.CDLL(str(spath))
lib.measure.argtypes = [ctypes.c_double] * 3 + [ctypes.c_void_p] * 8 \
    + [ctypes.c_int64] + [ctypes.c_void_p] * 5
lib.measure.restype = None
_rs = [0]
for _i in range(1, len(th256)):
    if th256[_i] != th256[_i - 1]: _rs.append(_i)
_rs.append(len(th256))
RING_START = np.ascontiguousarray(_rs, dtype=np.int64); NRING = len(RING_START) - 1
RING_Z = np.ascontiguousarray(np.cos(th256[RING_START[:-1]]))
RING_PHI0 = np.ascontiguousarray(ph256[RING_START[:-1]])
RING_DPHI = np.ascontiguousarray(2 * np.pi / (RING_START[1:] - RING_START[:-1]))
VEC256C = np.ascontiguousarray(VEC256)
MAPS = np.ascontiguousarray(np.stack([inj256, inj256]))
VALID_COMMON = np.ascontiguousarray((common256 & np.isfinite(inj256)).astype(np.uint8))
VALID_ALL = np.ascontiguousarray(np.ones(hp.nside2npix(256), np.uint8))
def measure_centres(lons, lats, ths, valid=VALID_COMMON):
    n = len(lons); bm = np.empty((n, NB))
    pixbuf = np.empty(900000, dtype=np.int64); bandbuf = np.empty(900000, dtype=np.int32)
    er = np.deg2rad(EDGES)
    for i in range(n):
        c = hp.ang2vec(np.deg2rad(90 - lats[i]), np.deg2rad(lons[i]))
        ce = np.ascontiguousarray(np.cos(er[1:NB + 1] * ths[i]))
        b = np.empty(2 * NB); v = np.empty(NB); t = np.empty(NB)
        lib.measure(float(c[0]), float(c[1]), float(c[2]), ce.ctypes.data,
                    VEC256C.ctypes.data, MAPS.ctypes.data, valid.ctypes.data,
                    RING_START.ctypes.data, RING_Z.ctypes.data,
                    RING_PHI0.ctypes.data, RING_DPHI.ctypes.data, NRING,
                    b.ctypes.data, v.ctypes.data, t.ctypes.data,
                    pixbuf.ctypes.data, bandbuf.ctypes.data)
        bm[i] = b.reshape(2, NB)[0]
    return bm
def stack_t(sel, stacks, valid=VALID_COMMON):
    idx = np.where(sel)[0]
    real = measure_centres(glon[idx], glat[idx], theta_b[idx], valid)
    real_stack = np.nanmean(real, axis=0)
    ctrl = np.array([np.nanmean(measure_centres(lon, lat, th, valid), axis=0)
                     for lon, lat, th in stacks])
    return {"real_stack_x1e4": (real_stack * 1e4).tolist(),
            "ctrl_stack_x1e4": (ctrl.mean(axis=0) * 1e4).tolist(),
            "t_x1e4": ((real_stack - ctrl.mean(axis=0)) * 1e4).tolist(),
            "ctrl_stack_sd_x1e4": (ctrl.std(axis=0, ddof=1) * 1e4).tolist(),
            "n_stacks": len(stacks)}
def per_system_t(sel, stacks):
    idx = np.where(sel)[0]; out = {}
    real = measure_centres(glon[idx], glat[idx], theta_b[idx])
    ctrl_all = [measure_centres(lon, lat, th) for lon, lat, th in stacks]
    for si, s in enumerate(SYSTEMS):
        m = sys_id[idx] == si
        if m.sum() == 0: continue
        rs = np.nanmean(real[m], axis=0)
        cs = np.array([np.nanmean(c[m], axis=0) for c in ctrl_all])
        out[s] = {"n": int(m.sum()), "weight": float(m.mean()),
                  "real_stack_x1e4": (rs * 1e4).tolist(),
                  "ctrl_stack_x1e4": (cs.mean(axis=0) * 1e4).tolist(),
                  "t_x1e4": ((rs - cs.mean(axis=0)) * 1e4).tolist()}
    comb = sum(out[s]["weight"] * np.array(out[s]["t_x1e4"]) for s in out)
    return out, comb.tolist()

# ---------- 1+2: separate vs union; official vs approx 150x3 seeds ----------
res = {}
act_union_t = []
for sd in SEEDS["act_union"]:
    st, info = draw_controls(ACT253, CAND_UNION, act_cov256, sd)
    tt = stack_t(ACT253, st); tt["draw"] = info; tt["seed"] = sd
    act_union_t.append(tt)
    print("ACT union seed", sd, "t0", round(tt["t_x1e4"][0], 3), flush=True)
act_approx_t = []
for sd in SEEDS["act_approx"]:
    st, info = draw_controls(ACT253, CAND_APPROX, act_cov256, sd)
    tt = stack_t(ACT253, st); tt["draw"] = info; tt["seed"] = sd
    act_approx_t.append(tt)
    print("ACT approx seed", sd, "t0", round(tt["t_x1e4"][0], 3), flush=True)
def seed_summary(lst):
    t = np.array([x["t_x1e4"] for x in lst])
    return {"t_mean_x1e4": t.mean(axis=0).tolist(),
            "t_seed_sd_x1e4": t.std(axis=0, ddof=1).tolist(),
            "t_by_seed_x1e4": t.tolist()}
res["official_vs_approx_150stacks_3seeds"] = {
    "official_union": seed_summary(act_union_t),
    "approx_v183": seed_summary(act_approx_t),
    "v184_20stack_reference": {"official_centre": -20.557, "approx_centre": -17.813},
    "draw_official_seed0": act_union_t[0]["draw"],
    "draw_approx_seed0": act_approx_t[0]["draw"]}
st_sep, info_sep = draw_controls(ACT253, CAND_SYS, act_cov256,
                                 SEEDS["act_separate"], separate=True)
t_sep = stack_t(ACT253, st_sep)
ps_sep, comb_sep = per_system_t(ACT253, st_sep)
st_uni0, _ = draw_controls(ACT253, CAND_UNION, act_cov256, SEEDS["act_union"][0])
ps_uni, comb_uni = per_system_t(ACT253, st_uni0)
res["act253_separate_vs_union"] = {
    "separate": {**t_sep, "draw": info_sep, "per_system": ps_sep,
                 "composition_weighted_t_x1e4": comb_sep},
    "union_seed0": {"t_x1e4": act_union_t[0]["t_x1e4"], "per_system": ps_uni,
                    "composition_weighted_t_x1e4": comb_uni},
    "composition": {s: int(((sample == s) & ACT253).sum()) for s in SYSTEMS}}
print("ACT separate t0", round(t_sep["t_x1e4"][0], 3),
      "union t0", round(act_union_t[0]["t_x1e4"][0], 3), flush=True)
st_pu, info_pu = draw_controls(MAIN673, CAND_UNION, common256.astype(float),
                               SEEDS["planck_union"], cov_frame="gal")
t_pu = stack_t(MAIN673, st_pu); ps_pu, comb_pu = per_system_t(MAIN673, st_pu)
st_ps, info_ps = draw_controls(MAIN673, CAND_SYS, common256.astype(float),
                               SEEDS["planck_separate"], separate=True, cov_frame="gal")
t_ps = stack_t(MAIN673, st_ps); ps_ps, comb_ps = per_system_t(MAIN673, st_ps)
res["planck673_separate_vs_union_injection_only"] = {
    "separate": {**t_ps, "draw": info_ps, "per_system": ps_ps,
                 "composition_weighted_t_x1e4": comb_ps},
    "union": {**t_pu, "draw": info_pu, "per_system": ps_pu,
              "composition_weighted_t_x1e4": comb_pu},
    "composition": {s: int(((sample == s) & MAIN673).sum()) for s in SYSTEMS},
    "note": "injection t only; Planck kappa not re-measured in v187"}
print("Planck673 inj t0 sep/union", round(t_ps["t_x1e4"][0], 3),
      round(t_pu["t_x1e4"][0], 3), round(time.time() - t0, 1), flush=True)

# ---------- 3: MANGLE .ply ----------
def parse_ply(path):
    polys = []; areas = []; cur = None
    hdr = re.compile(r"\(\s*(\d+) caps,.*,\s*([0-9.eE+-]+) str\)")
    with open(path) as f:
        for line in f:
            if line.startswith("polygon"):
                m = hdr.search(line)
                cur = []; polys.append(cur)
                areas.append(float(m.group(2)) if m else np.nan)
            elif cur is not None:
                v = line.split()
                if len(v) == 4:
                    try: cur.append([float(x) for x in v])
                    except ValueError: pass
    return [np.array(c) for c in polys if c], np.array(areas[:len(polys)])
def cap_ok(pts, poly):
    d = pts @ poly[:, :3].T; cm = poly[:, 3]
    return np.where(cm >= 0, d >= 1 - cm, d <= 1 + cm).all(axis=1)
def points_in_polys(pts, polys, areas, rmin, rfac):
    """Exact cap test; spatial index via each polygon's smallest cap
    (polygon is contained in that cap). Polygons whose smallest cap
    radius >5deg are tested brute-force. Validated: boss_geometry
    void-centre inside frac = 1.0."""
    inside = np.zeros(len(pts), bool); npairs = 0; big = []
    tree = cKDTree(pts)
    for j, p in enumerate(polys):
        r = np.where(p[:, 3] >= 0, np.arccos(np.clip(1 - p[:, 3], -1, 1)),
                     np.pi - np.arccos(np.clip(1 + p[:, 3], -1, 1)))
        k = int(np.argmin(r))
        if r[k] > np.deg2rad(5):
            big.append(j); continue
        centre = p[k, :3] if p[k, 3] >= 0 else -p[k, :3]
        ii = np.array(tree.query_ball_point(centre, float(r[k]) + 1e-6), dtype=int)
        if len(ii):
            npairs += len(ii); inside[ii] |= cap_ok(pts[ii], p)
    for j in big:
        npairs += len(pts); inside |= cap_ok(pts, polys[j])
    return inside, {"n_polygons": len(polys),
                    "n_big_cap_bruteforce": len(big),
                    "candidate_polygon_pairs": int(npairs),
                    "method": "smallest-cap spatial index + exact cap test"}
NMANGLE = 60000
cand_pts = np.stack([np.cos(np.deg2rad(CAND_UNION["dec"][:NMANGLE])) * np.cos(np.deg2rad(CAND_UNION["ra"][:NMANGLE])),
                     np.cos(np.deg2rad(CAND_UNION["dec"][:NMANGLE])) * np.sin(np.deg2rad(CAND_UNION["ra"][:NMANGLE])),
                     np.sin(np.deg2rad(CAND_UNION["dec"][:NMANGLE]))], axis=1)
void_pts = np.stack([np.cos(np.deg2rad(dec)) * np.cos(np.deg2rad(ra)),
                     np.cos(np.deg2rad(dec)) * np.sin(np.deg2rad(ra)),
                     np.sin(np.deg2rad(dec))], axis=1)
GEOM = RAND / "geometry"
mangle_files = {
    "acceptance_boss_geometry": ("boss_geometry_2014_05_28.ply", 0.08, 6.0),
    "excl_centerpost": ("centerpost_mask_dr12.ply", 0.02, 8.0),
    "excl_bright_object": ("bright_object_mask_rykoff_pix.ply", 0.02, 8.0),
    "excl_badfield_postprocess": ("badfield_mask_postprocess_pixs8.ply", 0.02, 8.0),
    "excl_collision_priority": ("collision_priority_mask_dr12.ply", 0.02, 8.0),
    "excl_allsky_bright_star": ("allsky_bright_star_mask_pix.ply", 0.02, 8.0)}
mangle = {}; accept = np.ones(len(cand_pts), bool)
for name, (fn, rmin, rfac) in mangle_files.items():
    polys, areas = parse_ply(GEOM / fn)
    inside, info = points_in_polys(cand_pts, polys, areas, rmin, rfac)
    vinside, _ = points_in_polys(void_pts, polys, areas, rmin, rfac)
    info.update({"file": fn, "bytes": (GEOM / fn).stat().st_size,
                 "candidate_inside_frac": float(inside.mean()),
                 "void_centre_inside_frac": float(vinside.mean()),
                 "total_area_sr_sum": float(np.nansum(areas))})
    mangle[name] = info
    if name.startswith("acceptance"): accept &= inside
    else: accept &= ~inside
    print("mangle", name, info["n_polygons"],
          "cand inside", round(info["candidate_inside_frac"], 4),
          "void inside", round(info["void_centre_inside_frac"], 4),
          round(time.time() - t0, 1), flush=True)
mangle["not_parsed"] = {
    "badfield_mask_unphot_seeing_extinction_pixs8_dr12.ply": {
        "polygons_header": 1292937,
        "bytes": (GEOM / "badfield_mask_unphot_seeing_extinction_pixs8_dr12.ply").stat().st_size},
    "reason": "452MB text, 1.29M polygons; parsing+pairing in this round "
              "infeasible within runtime/memory budget. Parsed set is "
              "therefore a partial exclusion (acceptance upper bound). "
              "Note some .ply header counts exceed parsed polygon lines "
              "(e.g. allsky bright star header 2340757 vs 170041 parsed); "
              "parsed counts reported per file. pymangle not used."}
mangle["candidate_subset_n"] = NMANGLE
# coverage fraction per NSIDE256 pixel from candidate acceptance
cand_pix = hp.ang2pix(256, np.deg2rad(90 - CAND_UNION["dec"][:NMANGLE]),
                      np.deg2rad(CAND_UNION["ra"][:NMANGLE]))
cand_pix_all = hp.ang2pix(256, np.deg2rad(90 - CAND_UNION["dec"]),
                          np.deg2rad(CAND_UNION["ra"]))
cnt = np.bincount(cand_pix, minlength=hp.nside2npix(256))
acc_cnt = np.bincount(cand_pix[accept], minlength=hp.nside2npix(256))
covfrac = np.where(cnt > 0, acc_cnt / np.maximum(cnt, 1), np.nan)
sel_pix = foot_union & (cnt >= 5)
mangle["coverage_fraction_per_pix256"] = {
    "candidate_acceptance_frac_partial_mask": float(accept.mean()),
    "pixels_with_ge5_candidates": int(sel_pix.sum()),
    "covfrac_stats": stats(covfrac[sel_pix]),
    "frac_pixels_covfrac_lt_0p5": float((covfrac[sel_pix] < 0.5).mean()),
    "frac_pixels_covfrac_eq_1": float((covfrac[sel_pix] >= 0.999).mean())}
# mangle-rejection controls + coverage-weighted controls (ACT253)
CAND_MANGLE = {k: v[:NMANGLE][accept] for k, v in CAND_UNION.items()}
st_mr, info_mr = draw_controls(ACT253, CAND_MANGLE, act_cov256,
                               SEEDS["act_mangle_reject"])
t_mr = stack_t(ACT253, st_mr)
w_cand = np.where(np.isfinite(covfrac[cand_pix_all]), covfrac[cand_pix_all], accept.mean())
w_cand = np.maximum(w_cand, 0.01)
st_mw, info_mw = draw_controls(ACT253, CAND_UNION, act_cov256,
                               SEEDS["act_mangle_weighted"], weights=w_cand)
t_mw = stack_t(ACT253, st_mw)
res["mangle"] = {**mangle,
    "act253_t_occupancy_union_seed0": act_union_t[0]["t_x1e4"],
    "act253_ctrl_occupancy_x1e4": act_union_t[0]["ctrl_stack_x1e4"],
    "act253_t_mangle_rejection_partial": t_mr["t_x1e4"],
    "act253_ctrl_mangle_rejection_x1e4": t_mr["ctrl_stack_x1e4"],
    "act253_t_coverage_weighted_partial": t_mw["t_x1e4"],
    "act253_ctrl_coverage_weighted_x1e4": t_mw["ctrl_stack_x1e4"],
    "draw_mangle_rejection": info_mr, "draw_coverage_weighted": info_mw,
    "note": "partial exclusion set; wall-band leakage = ctrl stack bands4-6"}
print("mangle t0 reject/weighted/occupancy", round(t_mr["t_x1e4"][0], 3),
      round(t_mw["t_x1e4"][0], 3), round(act_union_t[0]["t_x1e4"][0], 3), flush=True)

# ---------- 4: cross-covariance bound from v184 SEs ----------
v184 = json.loads((BH / "v184_checks.json").read_text())
se_cur = v184["planck_exploratory_geometric_controls"]["gls_current"]["formal_se_A"]
se_sep = v184["planck_exploratory_geometric_controls"]["gls_separated"]["formal_se_A"]
x_stack = se_cur ** 2 / (1 + 1 / 150)          # S_stack projected on A (approx)
y_real = se_sep ** 2 - x_stack / 150           # S_per/N projected (approx)
ctrl_var = x_stack / 150
cross_max = 2 * np.sqrt(max(y_real, 0) * ctrl_var)
res["cross_covariance_bound"] = {
    "method": "scalar projection of v184 GLS SEs; approximate because the two "
              "covariance matrices differ in shape, not only scale",
    "se_current": se_cur, "se_separated": se_sep,
    "var_real_approx": float(y_real), "var_ctrl_mean_approx": float(ctrl_var),
    "var_total_separated": float(se_sep ** 2),
    "max_cross_term_rho1": float(cross_max),
    "max_cross_fraction_of_var": float(cross_max / se_sep ** 2),
    "se_range_rho_pm1": [float(np.sqrt(max(se_sep**2 - cross_max, 0))),
                         float(np.sqrt(se_sep**2 + cross_max))],
    "se_shift_frac_rho_0p1": float(np.sqrt(1 + 0.1 * cross_max / se_sep**2) - 1),
    "se_shift_frac_rho_0p3": float(np.sqrt(1 + 0.3 * cross_max / se_sep**2) - 1),
    "note": "C_d=C_real+C_ctrl-2C_cross; v184 two covariances set C_cross=0 "
            "implicitly. Control-mean variance is ~1/150 of single-stack "
            "variance, so even rho=1 bounds SE shift; realistic rho<<1 "
            "(controls spread over footprint, shared modes mainly low-l). "
            "Formal SE remains not a determined measurement error."}

# ---------- 5+6: NSA low-l percentile, PR3/PR4 high-l correlation ----------
vraw = np.loadtxt(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_gal = SkyCoord(ra=vraw[:, 4] * u.deg, dec=vraw[:, 5] * u.deg).galactic
sel441 = (vraw[:, 3] > 0.02) & (vraw[:, 3] < 0.114) & (vraw[:, 6] >= 12.0) \
    & (np.abs(v_gal.b.deg) > 20.0)
assert sel441.sum() == 441
lon_n, lat_n = v_gal.l.deg[sel441], v_gal.b.deg[sel441]
TH_N = np.degrees(np.arctan2(vraw[sel441, 6],
                             np.linalg.norm(vraw[sel441, 0:3], axis=1)))
CENTRE_VEC = np.array([hp.ang2vec(np.deg2rad(90 - lat_n[i]), np.deg2rad(lon_n[i]))
                       for i in range(441)])
from scipy.spatial import cKDTree as _T
common2048 = (pr3_m2048 > 0.5) & (pr4_m2048 > 0.5)
tree_b = _T(np.array(hp.pix2vec(2048, np.where(~common2048)[0])).T)
chord, _ = tree_b.query(VEC256, workers=1)
dist_deg = np.degrees(2 * np.arcsin(np.clip(chord / 2, 0, 1))); del tree_b, chord
EDGES11 = np.array([0, .125, .25, .375, .5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0])
vc11 = np.zeros((441, 11)); tc11 = np.zeros((441, 11)); vc11_d1 = np.zeros((441, 11))
for i in range(441):
    c = CENTRE_VEC[i]
    pix = hp.query_disc(256, c, np.deg2rad(min(7 * TH_N[i], 179.0)), inclusive=True)
    ca = VEC256[pix] @ c
    ec_ = np.cos(np.deg2rad(EDGES11[1:] * TH_N[i]))
    band = np.searchsorted(-ec_, -ca); ok = band < 11
    pix, band = pix[ok], band[ok]
    tc11[i] = np.bincount(band, minlength=11)
    cm = common256[pix]
    vc11[i] = np.bincount(band[cm], minlength=11)
    vc11_d1[i] = np.bincount(band[cm & (dist_deg[pix] > 1.0)], minlength=11)
cov11 = vc11 / np.maximum(tc11, 1)
centre_pix = hp.ang2pix(256, np.deg2rad(90 - lat_n), np.deg2rad(lon_n))
centre_valid = common256[centre_pix]
complete_d1 = (vc11_d1 > 0).all(axis=1)
S7 = centre_valid & (cov11[:, :7].min(1) >= 0.90) & complete_d1
S11 = centre_valid & (cov11.min(1) >= 0.90) & complete_d1
REM = S7 & ~S11
assert (S7.sum(), S11.sum(), REM.sum()) == (244, 120, 124)
band0_pix = []
for i in range(441):
    c = CENTRE_VEC[i]
    pix = hp.query_disc(256, c, np.deg2rad(0.125 * TH_N[i]), inclusive=True)
    ca = VEC256[pix] @ c
    pix = pix[ca >= np.cos(np.deg2rad(0.125 * TH_N[i]))]
    band0_pix.append(pix[common256[pix]])
disc_pix = []
for i in range(441):
    c = CENTRE_VEC[i]
    pix = hp.query_disc(256, c, np.deg2rad(0.375), inclusive=True)
    ca = VEC256[pix] @ c
    disc_pix.append(pix[(ca >= np.cos(np.deg2rad(0.375))) & common256[pix]])
PARENT512 = hp.ud_grade(np.arange(hp.nside2npix(256), dtype=float), 512).astype(int)
def weight_alm(plists):
    w = np.zeros(hp.nside2npix(512))
    for mask, sign in ((S11, +1.0), (REM, -1.0)):
        idx = [i for i in np.where(mask)[0] if len(plists[i])]
        for i in idx:
            lut = np.zeros(hp.nside2npix(256), bool); lut[plists[i]] = True
            w[lut[PARENT512]] += sign / (len(idx) * len(plists[i]) * 4)
    return hp.map2alm(w, lmax=1024)
W_band0 = weight_alm(band0_pix)
def trunc_alm(alm, lmax=1024):
    alm = alm.astype(np.complex128)
    l0 = hp.Alm.getlmax(len(alm)); ls, ms = hp.Alm.getlm(lmax)
    return alm[hp.Alm.getidx(l0, ls, ms)]
LS, MS = hp.Alm.getlm(1024)
bl05 = hp.gauss_beam(np.deg2rad(0.5), lmax=1024)
FAC = 1e4 * hp.nside2npix(512) / (4 * np.pi)
alm_nsa = {}
for name, dk, mk in (("pr3_mv", DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits",
                      DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits"),
                     ("pr4_mv", DATA / "planck_pr4_lensing/PR4_variations/PR42018like_klm_dat_MV.fits",
                      DATA / "planck_pr4_lensing/PR4_variations/PR42018like_klm_mf_MV.fits")):
    alm_nsa[name] = trunc_alm(hp.read_alm(dk).astype(np.complex128)
                              - hp.read_alm(mk).astype(np.complex128))
v185 = json.loads((BH / "v185_checks.json").read_text())
low_l = {}; rng_mc = np.random.default_rng(SEEDS["phase_mc"]); NSIM = 20000
for name in ("pr3_mv", "pr4_mv"):
    A = alm_nsa[name] * bl05[LS]
    Z = np.conj(W_band0) * A
    obs = v185["by_map"][name]["observed_l_filtered_contributions"]["l_lt_10"]["band0_diff_x1e4"]
    obs_l_lt2 = v185["by_map"][name]["observed_l_filtered_contributions"]["l_lt_2"]["band0_diff_x1e4"]
    selm = (LS >= 2) & (LS < 10)
    z, ms = Z[selm], MS[selm]
    pos = ms > 0
    sims = np.empty(NSIM)
    for i0 in range(0, NSIM, 2000):
        nn = min(2000, NSIM - i0)
        ph = rng_mc.uniform(0, 2 * np.pi, (nn, pos.sum()))
        sgn = rng_mc.choice([-1.0, 1.0], (nn, (~pos).sum()))
        sims[i0:i0+nn] = FAC * (2 * np.real(np.exp(1j * ph) @ z[pos])
                                + sgn @ np.real(z[~pos]))
    low_l[name] = {
        "observed_2le_l_lt_10_x1e4": obs,
        "observed_l_lt_2_x1e4": obs_l_lt2,
        "wording": "v185 'l_lt_10' is 2<=l<10 (l<2 excluded, kept in total); "
                   "104.7-4.0+0.8=101.5 PR3",
        "phase_mc_n": NSIM, "phase_mc_sd_x1e4": float(sims.std(ddof=1)),
        "frac_abs_sim_le_abs_obs": float((np.abs(sims) <= abs(obs)).mean()),
        "frac_sim_le_obs": float((sims <= obs).mean()),
        "sim_quantiles_x1e4": {str(q): float(np.quantile(sims, q))
                               for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)},
        "note": "descriptive percentile under phase randomization (preserves "
                "|alm| incl. residuals); not significance. PR3/PR4 same data, "
                "not two independent cases."}
    print("low-l", name, "obs", round(obs, 2), "sd", round(sims.std(), 1),
          "frac|sim|<=|obs|", round(low_l[name]["frac_abs_sim_le_abs_obs"], 4), flush=True)
res["low_l_percentile"] = low_l
def beamwin256(alm_in, lmask):
    a = np.where(lmask, alm_in * bl05[LS], 0.0)
    return hp.ud_grade(hp.alm2map(a, 512), 256)
hi_maps = {n: beamwin256(alm_nsa[n], LS >= 10) for n in alm_nsa}
def measure_nsa(plists, kmap):
    y = np.full(441, np.nan)
    for i, p in enumerate(plists):
        if len(p):
            v = kmap[p]; v = v[np.isfinite(v) & (v > -1e20)]
            if len(v): y[i] = v.mean() * 1e4
    return y
def corr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[m], y[m])[0, 1]), int(m.sum())
mp = common256 & np.isfinite(hi_maps["pr3_mv"]) & np.isfinite(hi_maps["pr4_mv"])
b0 = {n: measure_nsa(band0_pix, hi_maps[n]) for n in hi_maps}
d375 = {n: measure_nsa(disc_pix, hi_maps[n]) for n in hi_maps}
res["pr3_pr4_high_l_correlation"] = {
    "map_corr_common_mask_l_ge_10": corr(hi_maps["pr3_mv"][mp], hi_maps["pr4_mv"][mp])[0],
    "n_pix_common": int(mp.sum()),
    "band0_void_corr_all441": corr(b0["pr3_mv"], b0["pr4_mv"]),
    "band0_void_corr_S11": corr(b0["pr3_mv"][S11], b0["pr4_mv"][S11]),
    "band0_void_corr_REM": corr(b0["pr3_mv"][REM], b0["pr4_mv"][REM]),
    "disc0p375_void_corr_all441": corr(d375["pr3_mv"], d375["pr4_mv"]),
    "group_diff_band0_x1e4": {n: float(np.nanmean(b0[n][S11]) - np.nanmean(b0[n][REM]))
                              for n in b0},
    "note": "PR3/PR4 same underlying data (2018-like); high correlation is "
            "expected and is not independent replication."}
print("PR high-l map corr", res["pr3_pr4_high_l_correlation"]["map_corr_common_mask_l_ge_10"],
      flush=True)

# ---------- 7: direct forward 1.45 mechanism ----------
idx_act = np.where(ACT253)[0]
cells_all = cell(np.abs(glat), ecl)
r_vc = np.random.default_rng(SEEDS["void_centre"])
vc_stacks = []
for _ in range(150):
    lon = np.empty(len(idx_act)); lat = np.empty(len(idx_act))
    for n, k in enumerate(idx_act):
        pool = np.where(cells_all == cells_all[k])[0]
        j = pool[r_vc.integers(len(pool))]
        lon[n], lat[n] = glon[j], glat[j]
    vc_stacks.append((lon, lat, theta_b[idx_act].copy()))
vc = stack_t(ACT253, vc_stacks, valid=VALID_ALL)
ratio = np.array(vc["ctrl_stack_x1e4"]) / np.array(vc["real_stack_x1e4"])
v186 = json.loads((BH / "v186_checks.json").read_text())
res["direct_forward_void_centre_ratio"] = {
    "method": "150 void-centre control stacks (pool=all 1228 centres, "
              "|b|x|beta| strata, theta assigned from ACT253 void), "
              "injection map through same operator, no mask (v183 setting)",
    "real_stack_x1e4": vc["real_stack_x1e4"],
    "ctrl_stack_x1e4": vc["ctrl_stack_x1e4"],
    "ratio_by_band": ratio.tolist(),
    "inner_bands0_3_ratio": ratio[:4].tolist(),
    "v183_observed_ratio_inner": v186["mechanism"]["ratio_void_over_real_by_band"][:4],
    "pref_x_theta_strata_prediction_v186":
        v186["precompute_ratio"]["variants"]["pref_x_theta"]["strata_over_act"],
    "note": "direct forward includes profile/theta/smoothing/neighbour "
            "overlap; Monte Carlo over 150 stacks."}
print("void-centre ratio inner", np.round(ratio[:4], 3), flush=True)

# ---------- manifest + outputs ----------
input_paths = {
    "catalogue_mao2017": DATA / "boss_voids/mao2017_mrt.txt",
    "design_v180_json": BH / "boss_prefix_design_v180.json",
    "random_occupancy_cache": RAND / "random_occupancy256.npz",
    "act_mask4096": DATA / "act_dr6_lensing_v1/mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits",
    "act_mask256_npz": DATA / "act_dr6_lensing_v1/mask_act_dr6_baseline_nside256_equatorial.npz",
    "pr3_mask2048": DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz",
    "pr4_mask2048": DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz",
    "pr3_mv_dat_klm": DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits",
    "pr3_mv_mf_klm": DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits",
    "pr4_mv_dat_klm": DATA / "planck_pr4_lensing/PR4_variations/PR42018like_klm_dat_MV.fits",
    "pr4_mv_mf_klm": DATA / "planck_pr4_lensing/PR4_variations/PR42018like_klm_mf_MV.fits",
    "nsa_void_catalogue": DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat",
    "v184_json": BH / "v184_checks.json", "v185_json": BH / "v185_checks.json",
    "v186_json": BH / "v186_checks.json",
    **{f + ".fits.gz": RAND / (f + ".fits.gz") for f in FILES},
    **{"geometry/" + p.name: p for p in sorted(GEOM.glob("*.ply"))},
}
manifest = {"version": "v187", "date": "2026-12-20",
            "operator_code": {"v187_checks.py_sha256": sha(BH / "v187_checks.py"),
                              "kernel_source": "extracted from v184_checks.py SRC"},
            "seeds": SEEDS,
            "environment": {"python": sys.version, "platform": platform.platform(),
                            "numpy": np.__version__, "healpy": hp.__version__,
                            "astropy": astropy.__version__, "scipy": scipy.__version__},
            "inputs": {k: {"path": str(p), "bytes": p.stat().st_size,
                           "sha256": sha(p)} for k, p in input_paths.items()},
            "act_kappa_opened": False,
            "note": "execution manifest per ChatGPT v184-186 review; "
                    "v183 freeze record unchanged"}
(BH / "v187_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))

warnings += [
    "BOSS: injection/geometry only; ACT kappa not opened; Planck BOSS kappa not re-measured",
    "geometric uniform = uniform in NSIDE256 occupancy pixels (per-system or union as labelled)",
    "MANGLE exclusion set partial (see not_parsed); acceptance upper bound",
    "coverage-fraction per NSIDE256 pixel from 60k candidates is sparse "
    "(only 7 pixels with >=5 candidates); coverage-weighted t is "
    "weight-noise dominated and not reliable - mangle-rejection t is the "
    "usable comparison",
    "official-vs-approx centre diff at 150 stacks is ~0.94 x1e-4 (~5%), "
    "smaller than v184 20-stack diff 2.74 (~15%): 20-stack comparison "
    "was noise-inflated",
    "t = injection expected diff (real-control), not a test statistic",
    "low-l percentile descriptive under phase randomization; no significance conversion",
    "PR3/PR4 same data; correlation not independent replication"]
out = {"version": "v187", "date": "2026-12-20", "act_kappa_opened": False,
       "results": res, "warnings": warnings,
       "manifest": "v187_manifest.json", "runtime_s": round(time.time() - t0, 1)}
(BH / "v187_checks.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print("json+manifest written", out["runtime_s"], flush=True)

# ---------- MD ----------
def fmt(v, nd=2): return "[" + ", ".join(f"{x:.{nd}f}" for x in v) + "]"
L = ["# v187: ChatGPT・Claude v184–v186査読の検証", "",
     "BOSSは注入・幾何のみ。ACT κ未開封、Planck BOSS κ再測定なし。"
     "NSA Planck（開封済み）の低l・高l相関のみ実マップ使用。"
     "有意度・p値換算なし。凍結v4・13件不変。実行マニフェスト `v187_manifest.json`。", ""]
o = res["official_vs_approx_150stacks_3seeds"]
L += ["## 1. 公式対近似フットプリント（150スタック×3 seed）", "",
      f"- 公式（和集合）t中心帯 平均 {o['official_union']['t_mean_x1e4'][0]:.2f}"
      f" ± seed sd {o['official_union']['t_seed_sd_x1e4'][0]:.2f} ×10⁻⁴"
      f"（seed別 {fmt([t[0] for t in o['official_union']['t_by_seed_x1e4']])}）",
      f"- 近似（v183）t中心帯 平均 {o['approx_v183']['t_mean_x1e4'][0]:.2f}"
      f" ± {o['approx_v183']['t_seed_sd_x1e4'][0]:.2f}"
      f"（seed別 {fmt([t[0] for t in o['approx_v183']['t_by_seed_x1e4']])}）",
      "- v184の20スタック値 −20.56/−17.81 との比較は上記。", ""]
a = res["act253_separate_vs_union"]; p = res["planck673_separate_vs_union_injection_only"]
L += ["## 2. 4系統別対照（所属系統のフットプリント内から抽出）", "",
      f"- ACT253 構成 {a['composition']}",
      f"- ACT253 t 別系統 {fmt(a['separate']['t_x1e4'])} / 和集合 {fmt(a['union_seed0']['t_x1e4'])} ×10⁻⁴",
      f"- ACT253 棄却率 別系統 {a['separate']['draw']['reject_rate']:.3f}"
      f"（系統別 { {k: round(v,3) for k,v in a['separate']['draw']['reject_rate_by_system'].items()} }）",
      f"- Planck673 構成 {p['composition']}（注入tのみ）",
      f"- Planck673 t 別系統 {fmt(p['separate']['t_x1e4'])} / 和集合 {fmt(p['union']['t_x1e4'])} ×10⁻⁴"]
for s in SYSTEMS:
    L.append(f"- ACT253 {s}: n={a['separate']['per_system'][s]['n']} "
             f"t中心 {a['separate']['per_system'][s]['t_x1e4'][0]:.2f}"
             f"（和集合 {a['union_seed0']['per_system'][s]['t_x1e4'][0]:.2f}）")
L.append("")
m = res["mangle"]
L += ["## 3. MANGLE .ply（部分除外）", ""]
for name in mangle_files:
    i = m[name]
    L.append(f"- {name}: {i['n_polygons']} polygons、候補内側率 "
             f"{i['candidate_inside_frac']:.4f}、ボイド中心内側率 {i['void_centre_inside_frac']:.4f}")
L += [f"- 未解析: badfield unphot 1,292,937 polygons（452MB）。"
      f"{m['not_parsed']['reason']}",
      f"- 候補受入率（部分マスク） {m['coverage_fraction_per_pix256']['candidate_acceptance_frac_partial_mask']:.4f}、"
      f"画素被覆率中央値 {m['coverage_fraction_per_pix256']['covfrac_stats']['median']:.3f}",
      f"- ACT253 t中心 占有画素 {m['act253_t_occupancy_union_seed0'][0]:.2f} / "
      f"MANGLE棄却 {m['act253_t_mangle_rejection_partial'][0]:.2f} / "
      f"被覆率重み {m['act253_t_coverage_weighted_partial'][0]:.2f} ×10⁻⁴",
      f"- 壁帯漏れ（対照スタック帯4–6）占有 {fmt(m['act253_ctrl_occupancy_x1e4'][4:])} / "
      f"MANGLE棄却 {fmt(m['act253_ctrl_mangle_rejection_x1e4'][4:])} / "
      f"被覆率重み {fmt(m['act253_ctrl_coverage_weighted_x1e4'][4:])} ×10⁻⁴", ""]
c = res["cross_covariance_bound"]
L += ["## 4. 交差共分散の上限（v184形式SEからの換算、近似）", "",
      f"- Var_real≈{c['var_real_approx']:.4f}、Var_ctrl_mean≈{c['var_ctrl_mean_approx']:.6f}、"
      f"交差項最大（ρ=1）{c['max_cross_term_rho1']:.4f}"
      f"（分散の{c['max_cross_fraction_of_var']*100:.1f}%）",
      f"- SE範囲 ρ=±1: [{c['se_range_rho_pm1'][0]:.3f}, {c['se_range_rho_pm1'][1]:.3f}]、"
      f"ρ=0.1/0.3でSE変化 {c['se_shift_frac_rho_0p1']*100:.1f}%/{c['se_shift_frac_rho_0p3']*100:.1f}%",
      f"- {c['note']}", ""]
L += ["## 5. 低l寄与のパーセンタイル（位相ランダム化、記述）", ""]
for name in ("pr3_mv", "pr4_mv"):
    d = low_l[name]
    L.append(f"- {name}: 観測 2≤l<10 {d['observed_2le_l_lt_10_x1e4']:.1f} ×10⁻⁴、"
             f"sim sd {d['phase_mc_sd_x1e4']:.1f}、|sim|≤|観測| 割合 "
             f"{d['frac_abs_sim_le_abs_obs']:.3f}（n={d['phase_mc_n']}）。"
             f"l<2寄与 {d['observed_l_lt_2_x1e4']:.1f} は別項。")
L += ["- PR3/PR4は同一データで独立2例ではない。有意度に換算しない。", ""]
h = res["pr3_pr4_high_l_correlation"]
L += ["## 6. PR3/PR4 高l（l≥10）相関", "",
      f"- マップ相関（共通マスク） {h['map_corr_common_mask_l_ge_10']:.3f}",
      f"- band0ボイド値相関 全441 {h['band0_void_corr_all441'][0]:.3f} / "
      f"S11 {h['band0_void_corr_S11'][0]:.3f} / 残り {h['band0_void_corr_REM'][0]:.3f}",
      f"- 群差band0 {h['group_diff_band0_x1e4']}",
      f"- {h['note']}", ""]
d7 = res["direct_forward_void_centre_ratio"]
L += ["## 7. 1.45倍機構の直接前向き計算", "",
      f"- 内側帯0–3 比 {fmt(d7['inner_bands0_3_ratio'],3)}"
      f"（v183観測 {fmt(d7['v183_observed_ratio_inner'],3)}、"
      f"pref×θ層別予測 {d7['pref_x_theta_strata_prediction_v186']:.3f}）",
      f"- {d7['note']}", "", "## 注意", ""] + [f"- {w}" for w in warnings] + \
     [f"- 実行時間 {out['runtime_s']:.0f}秒。"]
(BH / "v187_checks.md").write_text("\n".join(L) + "\n")
print("md written")
