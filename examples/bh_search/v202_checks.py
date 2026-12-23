#!/usr/bin/env python3
"""v202: fix v201 bootstrap real/control pairing (ChatGPT v201 review),
paired smoothing sensitivity, remaining-117 comparison, BOSS galaxy
catalogue availability. Exploratory/post-hoc, user approved
(2026-12-24 fix+execute). Design v202_design.md shared alone to Drive
before calculation. Frozen v191 unchanged. Descriptive only.
"""
from __future__ import annotations
import ctypes, hashlib, json, platform, subprocess, sys, tempfile, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u

t0 = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
SEED = 20261224
rng = np.random.default_rng(SEED)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def now_jst(): return datetime.now(timezone(timedelta(hours=9))).isoformat()
SCRIPT_SHA_AT_START = sha(Path(__file__).resolve())
DESIGN_SHA = sha(BH / "v202_design.md")
DESIGN_DRIVE_ID = "1LSZPvJ20jQvm457-X2GPFHg0j4akecfs"

# cosmology/template (v201 identical, injection map for kernel 2nd map)
H = 0.674
zzg = np.concatenate([np.linspace(0, 2, 40001), np.linspace(2, 1100, 20001)[1:]])
Ez = np.sqrt(0.315 * (1 + zzg) ** 3 + 0.685)
Dc_grid = 2997.92458 * np.concatenate([[0], np.cumsum(
    0.5 * (1 / Ez[1:] + 1 / Ez[:-1]) * np.diff(zzg))])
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
VEC512 = np.array(hp.pix2vec(512, np.arange(hp.nside2npix(512)))).T
def pref_of(z, dc_h, r_h):
    return (1.5 * 0.315 * (67.4 / 299792.458) ** 2 * (1 + z)
            * (dc_h / H) * (1 - (dc_h / H) / (9346 / H)) * (r_h / H))
def injection_map256(lon, lat, theta, pref):
    inj = np.zeros(hp.nside2npix(512))
    for k in range(len(lon)):
        c = hp.ang2vec(np.deg2rad(90 - lat[k]), np.deg2rad(lon[k]))
        pix = hp.query_disc(512, c, np.deg2rad(2.0 * theta[k]), inclusive=True)
        x = np.degrees(np.arccos(np.clip(VEC512[pix] @ c, -1, 1))) / theta[k]
        inj[pix] += pref[k] * np.interp(x, BTAB, LTAB_UNI, left=LTAB_UNI[0], right=0.0)
    return hp.ud_grade(hp.smoothing(
        hp.alm2map(hp.map2alm(inj, lmax=1024), 512),
        fwhm=np.deg2rad(0.5), lmax=1024), 256)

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
ctrl188 = json.loads((BH / "boss_controls_v188.json").read_text())

def trunc_alm(alm, lmax=1024):
    alm = alm.astype(np.complex128)
    l0 = hp.Alm.getlmax(len(alm)); ls, ms = hp.Alm.getlm(lmax)
    return alm[hp.Alm.getidx(l0, ls, ms)]
def alm_map256(alm1024, fwhm_deg=0.5):
    m = hp.alm2map(alm1024, 512)
    if fwhm_deg > 0:
        m = hp.smoothing(m, fwhm=np.deg2rad(fwhm_deg), lmax=1024)
    return hp.ud_grade(m, 256)
pr3_alm = trunc_alm(hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits")
                    - hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits"))
k_planck = alm_map256(pr3_alm)
pr3_cov = hp.ud_grade(hp.read_map(DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz"), 256)
pr4_cov = hp.ud_grade(hp.read_map(DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz"), 256)
planck_common256 = (pr3_cov >= 0.99) & (pr4_cov >= 0.99)
inj_boss = injection_map256(b_lon, b_lat, b_theta, pref_of(b_z, b_dc, b_r))
valid_p = planck_common256 & np.isfinite(k_planck) & np.isfinite(inj_boss)
print("maps", round(time.time()-t0,1), flush=True)

# C kernel (v201)
VEC256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
_th, _ph = hp.pix2ang(256, np.arange(hp.nside2npix(256)))
_rs = [0]
for _i in range(1, len(_th)):
    if _th[_i] != _th[_i-1]: _rs.append(_i)
_rs.append(len(_th))
RING_START = np.ascontiguousarray(_rs, dtype=np.int64)
NRING = len(RING_START) - 1
RING_Z = np.ascontiguousarray(np.cos(_th[RING_START[:-1]]))
RING_PHI0 = np.ascontiguousarray(_ph[RING_START[:-1]])
RING_DPHI = np.ascontiguousarray(2*np.pi/(RING_START[1:]-RING_START[:-1]))
VEC256C = np.ascontiguousarray(VEC256)
KERNEL_SRC = (BH / "boss_measure_kernel.c").read_text()
_libs = {}
def get_lib(nb):
    if nb not in _libs:
        src = KERNEL_SRC.replace("#define NB 7", f"#define NB {nb}")
        assert f"#define NB {nb}" in src
        cpath = Path(tempfile.gettempdir()) / f"v202_kernel_{nb}.c"
        spath = Path(tempfile.gettempdir()) / f"v202_kernel_{nb}.so"
        cpath.write_text(src)
        subprocess.run(["cc","-O3","-shared","-fPIC",str(cpath),"-o",str(spath)], check=True)
        lib = ctypes.CDLL(str(spath))
        lib.measure.argtypes = [ctypes.c_double]*3 + [ctypes.c_void_p]*8 \
            + [ctypes.c_int64] + [ctypes.c_void_p]*5
        lib.measure.restype = None
        _libs[nb] = lib
    return _libs[nb]
def measure_gen(lons, lats, ths, maps2, valid, edges):
    edges = np.asarray(edges, float); nb = len(edges)-1
    lib = get_lib(nb)
    MAPS = np.ascontiguousarray(maps2, dtype=np.float64)
    VALID = np.ascontiguousarray(valid.astype(np.uint8))
    n = len(lons)
    bm = np.empty((n,2,nb)); vc = np.empty((n,nb)); tc = np.empty((n,nb))
    pixbuf = np.empty(900000, dtype=np.int64); bandbuf = np.empty(900000, dtype=np.int32)
    er = np.deg2rad(edges)
    for i in range(n):
        c = hp.ang2vec(np.deg2rad(90-lats[i]), np.deg2rad(lons[i]))
        ce = np.ascontiguousarray(np.cos(er[1:]*ths[i]))
        b = np.empty(2*nb); v = np.empty(nb); t = np.empty(nb)
        lib.measure(float(c[0]),float(c[1]),float(c[2]),ce.ctypes.data,
                    VEC256C.ctypes.data,MAPS.ctypes.data,VALID.ctypes.data,
                    RING_START.ctypes.data,RING_Z.ctypes.data,
                    RING_PHI0.ctypes.data,RING_DPHI.ctypes.data,NRING,
                    b.ctypes.data,v.ctypes.data,t.ctypes.data,
                    pixbuf.ctypes.data,bandbuf.ctypes.data)
        bm[i] = b.reshape(2,nb); vc[i] = v; tc[i] = t
    return bm, vc, tc

p673 = np.array([key[(e.rsplit("|",1)[0], int(e.rsplit("|",1)[1]))]
                 for e in ctrl188["planck673_injection_reference"]["void_ids"]])
p_ctrl_lon = np.array(ctrl188["planck673_injection_reference"]["stacks_gal_lon_deg"])
p_ctrl_lat = np.array(ctrl188["planck673_injection_reference"]["stacks_gal_lat_deg"])
_ctrl_eq = SkyCoord(l=p_ctrl_lon*u.deg, b=p_ctrl_lat*u.deg, frame="galactic").icrs
p_ctrl_ra, p_ctrl_dec = _ctrl_eq.ra.deg, _ctrl_eq.dec.deg
sys673 = b_sample[p673]; inside = ACT253m[p673]
assert inside.sum() == 131
idx14 = np.where(inside & (sys673 == "LOWZ North"))[0]
idx131 = np.where(inside)[0]
idx117 = np.array([i for i in idx131 if i not in set(idx14.tolist())])
idx542 = np.where(~inside)[0]
assert len(idx14) == 14 and len(idx117) == 117
GROUPS = {"lowz_north_inside14": idx14, "inside_remaining117": idx117,
          "inside131": idx131, "outside542": idx542}
ids14 = [int(b_bid[p673[i]]) for i in idx14]
print("groups", {g: len(i) for g, i in GROUPS.items()}, flush=True)

def stack_d(real_bm, ctrl_bms, idx):
    real_k = np.nanmean(real_bm[idx,0,:],axis=0)*1e4
    with np.errstate(invalid="ignore"):
        ctrl_k = np.nanmean(np.nanmean(ctrl_bms[:,idx,0,:]*1e4,axis=1),axis=0)
    return real_k, ctrl_k, real_k-ctrl_k

# theta-band profiles (14/117/131/542)
THETA_EDGES = [0,.125,.25,.375,.5,1.0,1.4,1.8,2.5,3.5,5.0]
real_bm, vc, tc = measure_gen(b_lon[p673], b_lat[p673], b_theta[p673],
                              np.stack([k_planck, inj_boss]), valid_p, THETA_EDGES)
ctrl_bms = np.array([measure_gen(p_ctrl_lon[s], p_ctrl_lat[s], b_theta[p673],
                                 np.stack([k_planck, inj_boss]), valid_p, THETA_EDGES)[0]
                     for s in range(150)])
group_prof = {}
for g, idx in GROUPS.items():
    r_, c_, d_ = stack_d(real_bm, ctrl_bms, idx)
    group_prof[g] = {"real_x1e4": r_.tolist(), "control_x1e4": c_.tolist(), "d_x1e4": d_.tolist()}
print("theta profiles", round(time.time()-t0,1), flush=True)

# ---------- 2D grids, per-void real + per-void control (paired) ----------
kmap = np.where(valid_p, k_planck, np.nan)
def stack2d_vals(ra_c, dec_c, offs, km):
    dx, dy = np.meshgrid(offs, offs)
    ra_g = ra_c[:,None,None] + dx[None]/np.cos(np.deg2rad(dec_c))[:,None,None]
    dec_g = dec_c[:,None,None] + dy[None]
    gal = SkyCoord(ra=ra_g.ravel()*u.deg, dec=np.clip(dec_g.ravel(),-89,89)*u.deg).galactic
    pix = hp.ang2pix(256, np.deg2rad(90-gal.b.deg), np.deg2rad(gal.l.deg))
    return km[pix].reshape(len(ra_c), len(offs), len(offs))*1e4
def plane_fit(dmap, offs):
    dxg, dyg = np.meshgrid(offs, offs)
    sel = (np.abs(dxg)<=3)&(np.abs(dyg)<=3)&np.isfinite(dmap)
    X = np.column_stack([np.ones(sel.sum()), dxg[sel], dyg[sel]])
    coef,*_ = np.linalg.lstsq(X, dmap[sel], rcond=None)
    resid = dmap[sel] - X@coef
    return {"const_x1e4": float(coef[0]), "d_dra_per_deg": float(coef[1]),
            "d_ddec_per_deg": float(coef[2]), "n_grid_used": int(sel.sum()),
            "resid_rms_x1e4": float(np.sqrt(np.mean(resid**2)))}

def grids_for(idx, offs):
    """per-void real grids, per-void control grids (150-stack mean),
    per-stack control mean grids, v201-style control map."""
    vals = stack2d_vals(b_ra[p673[idx]], b_dec[p673[idx]], offs, kmap)
    stack_grids = []          # (150, n, G, G)
    for st in range(150):
        stack_grids.append(stack2d_vals(p_ctrl_ra[st][idx], p_ctrl_dec[st][idx], offs, kmap))
    stack_grids = np.array(stack_grids)
    with np.errstate(invalid="ignore"):
        ctrl_per_void = np.nanmean(stack_grids, axis=0)            # (n,G,G)
        stack_mean_grids = np.nanmean(stack_grids, axis=1)         # (150,G,G)
        ctrl_map_v201 = np.nanmean(stack_mean_grids, axis=0)
        real_map = np.nanmean(vals, axis=0)
        ctrl_map_paired = np.nanmean(ctrl_per_void, axis=0)
    return vals, ctrl_per_void, stack_mean_grids, real_map, ctrl_map_v201, ctrl_map_paired

offs1 = np.arange(-5,6,1.0)
plane = {}
cache1 = {}
for step, offs in ((0.5, np.arange(-5,5.01,0.5)), (1.0, offs1), (2.0, np.arange(-6,6.01,2.0))):
    entry = {"offs_deg": offs.tolist()}
    for g in ("lowz_north_inside14","inside_remaining117","inside131"):
        idx = GROUPS[g]
        vals, cpv, smg, real2, ctrl_v201, ctrl_paired = grids_for(idx, offs)
        if step == 1.0:
            cache1[g] = (vals, cpv, smg, real2, ctrl_v201, ctrl_paired)
        c = len(offs)//2
        d_paired = real2 - ctrl_paired
        d_v201 = real2 - ctrl_v201
        e = {"real_centre_x1e4": float(real2[c,c]),
             "control_centre_paired_x1e4": float(ctrl_paired[c,c]),
             "control_centre_v201style_x1e4": float(ctrl_v201[c,c]),
             "d_centre_paired_x1e4": float(d_paired[c,c]),
             "d_centre_v201style_x1e4": float(d_v201[c,c]),
             "plane_fit_d_paired": plane_fit(d_paired, offs),
             "plane_fit_d_v201style": plane_fit(d_v201, offs)}
        if step == 1.0:
            e["d_map_paired_x1e4"] = d_paired.tolist()
            e["real_map_x1e4"] = real2.tolist()
            e["control_map_paired_x1e4"] = ctrl_paired.tolist()
        entry[g] = e
    # outside542 real only
    vals = stack2d_vals(b_ra[p673[idx542]], b_dec[p673[idx542]], offs, kmap)
    with np.errstate(invalid="ignore"):
        real542 = np.nanmean(vals, axis=0)
    entry["outside542"] = {"real_centre_x1e4": float(real542[len(offs)//2,len(offs)//2]),
                           "plane_fit_real": plane_fit(real542, offs),
                           "note": "real-side only, not comparable to d"}
    plane[f"grid_step{step}deg"] = entry
    print("plane step", step,
          {g: round(entry[g]["plane_fit_d_paired"]["const_x1e4"],1)
           for g in ("lowz_north_inside14","inside_remaining117","inside131")}, flush=True)

# ---------- 1. paired vs old bootstrap / LOBO (14, 1deg grid) ----------
vals14, cpv14, smg14, real14, ctrl_v201_14, ctrl_paired_14 = cache1["lowz_north_inside14"]
# blocks: single-linkage <3deg (v201 identical)
def pair_dist_deg(ra, dec):
    v = np.array(hp.ang2vec(np.deg2rad(90-dec), np.deg2rad(ra)))
    return np.degrees(np.arccos(np.clip(v @ v.T, -1, 1)))
dist14 = pair_dist_deg(b_ra[p673[idx14]], b_dec[p673[idx14]])
def blocks_of(D, thresh):
    n = len(D); parent = list(range(n))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a in range(n):
        for b in range(a+1,n):
            if D[a,b] < thresh:
                ra_, rb_ = find(a), find(b)
                if ra_ != rb_: parent[ra_] = rb_
    groups = {}
    for i in range(n): groups.setdefault(find(i), []).append(i)
    return list(groups.values())
blocks3 = blocks_of(dist14, 3.0)
assert sorted([len(x) for x in blocks3], reverse=True) == [3,3,2,1,1,1,1,1,1]

def dmap_old(idxs_local):      # v201: control fixed
    with np.errstate(invalid="ignore"):
        return np.nanmean(vals14[np.array(idxs_local)],axis=0) - ctrl_v201_14
def dmap_paired(idxs_local):   # v202 fix: same idxs both sides
    ii = np.array(idxs_local)
    with np.errstate(invalid="ignore"):
        return np.nanmean(vals14[ii],axis=0) - np.nanmean(cpv14[ii],axis=0)

base_old = plane_fit(dmap_old(list(range(14))), offs1)
base_paired = plane_fit(dmap_paired(list(range(14))), offs1)
lobo = []
for bl in blocks3:
    keep = [i for i in range(14) if i not in bl]
    lobo.append({"dropped_block_ids": [ids14[i] for i in bl],
                 "old_control_fixed": plane_fit(dmap_old(keep), offs1),
                 "paired": plane_fit(dmap_paired(keep), offs1)})

def summ(a):
    a = np.array(a); return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)),
        "p5": float(np.percentile(a,5)), "p50": float(np.percentile(a,50)),
        "p95": float(np.percentile(a,95)), "min": float(a.min()), "max": float(a.max())}

# same seed/order as v201: block bootstrap 1000, then void bootstrap 1000.
# old and paired evaluated on identical draws.
boot = {"block_old": [], "block_paired": [], "block_paired_dra": [], "block_paired_ddec": []}
for _ in range(1000):
    pick = rng.integers(0, len(blocks3), size=len(blocks3))
    idxs = [i for p in pick for i in blocks3[p]]
    boot["block_old"].append(plane_fit(dmap_old(idxs), offs1)["const_x1e4"])
    f = plane_fit(dmap_paired(idxs), offs1)
    boot["block_paired"].append(f["const_x1e4"])
    boot["block_paired_dra"].append(f["d_dra_per_deg"])
    boot["block_paired_ddec"].append(f["d_ddec_per_deg"])
vboot = {"void_old": [], "void_paired": []}
for _ in range(1000):
    idxs = rng.integers(0,14,size=14).tolist()
    vboot["void_old"].append(plane_fit(dmap_old(idxs), offs1)["const_x1e4"])
    vboot["void_paired"].append(plane_fit(dmap_paired(idxs), offs1)["const_x1e4"])

# control-stack uncertainty separated (real fixed at 14)
stack_consts = [plane_fit(real14 - smg14[st], offs1)["const_x1e4"] for st in range(150)]
stack_consts = np.array(stack_consts)
# control-stack bootstrap: resample 150 stacks, real fixed
rng_ctrl = np.random.default_rng(SEED + 1)
ctrl_boot = []
for _ in range(1000):
    pick = rng_ctrl.integers(0, 150, size=150)
    with np.errstate(invalid="ignore"):
        cm = np.nanmean(smg14[pick], axis=0)
    ctrl_boot.append(plane_fit(real14 - cm, offs1)["const_x1e4"])
# joint: block resample (paired) + control-stack resample
joint = []
for _ in range(1000):
    pick_b = rng_ctrl.integers(0, len(blocks3), size=len(blocks3))
    idxs = np.array([i for p in pick_b for i in blocks3[p]])
    pick_s = rng_ctrl.integers(0, 150, size=150)
    # per-void control from resampled stacks: need stack_grids; use smg approx?
    # exact: recompute below via stored per-stack per-void grids is memory-heavy;
    # joint uses paired cpv14 (150-mean) plus stack-mean fluctuation added:
    with np.errstate(invalid="ignore"):
        fluct = np.nanmean(smg14[pick_s], axis=0) - ctrl_v201_14
        dmap = np.nanmean(vals14[idxs],axis=0) - np.nanmean(cpv14[idxs],axis=0) - fluct
    joint.append(plane_fit(dmap, offs1)["const_x1e4"])

resampling = {
  "base_plane_fit_old_control_fixed": base_old,
  "base_plane_fit_paired": base_paired,
  "leave_one_block_out": lobo,
  "block_bootstrap_1000_const_x1e4": {
      "old_control_fixed_v201method": summ(boot["block_old"]),
      "paired_v202fix": summ(boot["block_paired"]),
      "paired_d_dra_per_deg": summ(boot["block_paired_dra"]),
      "paired_d_ddec_per_deg": summ(boot["block_paired_ddec"]),
      "same_draws_both_methods": True, "seed": SEED},
  "void_bootstrap_1000_const_x1e4": {
      "old_control_fixed_v201method": summ(vboot["void_old"]),
      "paired_v202fix": summ(vboot["void_paired"])},
  "control_stack_uncertainty_real_fixed": {
      "per_stack_const_x1e4": summ(stack_consts),
      "sd_of_stack_mean_approx": float(stack_consts.std(ddof=1)/np.sqrt(150)),
      "control_stack_bootstrap_1000_const_x1e4": summ(ctrl_boot),
      "note": "150 stacks treated as independent draws; sd/sqrt150 is stack-mean scale"},
  "joint_block_paired_plus_control_stack_bootstrap_1000_const_x1e4": summ(joint),
  "v201_reported_block_bootstrap_sd": 26.5,
  "v201_reported_void_bootstrap_sd": 21.7}
print("bootstrap old/paired block sd",
      round(resampling["block_bootstrap_1000_const_x1e4"]["old_control_fixed_v201method"]["sd"],2),
      round(resampling["block_bootstrap_1000_const_x1e4"]["paired_v202fix"]["sd"],2), flush=True)

# ---------- 2. paired smoothing sensitivity ----------
FIXED_EDGES = [0,.25,.5,1,1.5,2,3,5,8]
smooth = {}
for fwhm in (0.0, 0.25, 0.5, 1.0):
    km_raw = alm_map256(pr3_alm, fwhm)
    km = np.where(valid_p, km_raw, np.nan)
    row = {}
    # centre pixel, paired
    for g in ("lowz_north_inside14","inside_remaining117","inside131"):
        idx = GROUPS[g]
        pix = hp.ang2pix(256, np.deg2rad(90-b_lat[p673[idx]]), np.deg2rad(b_lon[p673[idx]]))
        centre_real = km[pix]*1e4
        cpix = hp.ang2pix(256, np.deg2rad(90-p_ctrl_lat[:,idx]), np.deg2rad(p_ctrl_lon[:,idx]))
        centre_ctrl_stack = km[cpix]*1e4            # (150,n)
        with np.errstate(invalid="ignore"):
            stack_means = np.nanmean(centre_ctrl_stack, axis=1)
            ctrl_mean = float(np.nanmean(stack_means))
            real_mean = float(np.nanmean(centre_real))
        row[g] = {"centre_pixel_real_mean_x1e4": real_mean,
                  "centre_pixel_control_mean_x1e4": ctrl_mean,
                  "centre_pixel_d_x1e4": real_mean - ctrl_mean,
                  "centre_pixel_control_stack_sd_x1e4": float(np.nanstd(stack_means, ddof=1)),
                  "centre_pixel_control_stack_mean_sd_approx_x1e4":
                      float(np.nanstd(stack_means, ddof=1)/np.sqrt(150))}
    # aperture d for 131 subset (14/117/131 derived), same operator/mask
    real_f,_,_ = measure_gen(b_lon[p673[idx131]], b_lat[p673[idx131]], np.ones(131),
                             np.stack([km_raw, inj_boss]), valid_p, FIXED_EDGES)
    ctrl_f = np.array([measure_gen(p_ctrl_lon[s][idx131], p_ctrl_lat[s][idx131], np.ones(131),
                                   np.stack([km_raw, inj_boss]), valid_p, FIXED_EDGES)[0]
                       for s in range(150)])
    pos = {int(v): i for i, v in enumerate(idx131)}
    for g in ("lowz_north_inside14","inside_remaining117","inside131"):
        local = np.array([pos[int(v)] for v in GROUPS[g]])
        r_, c_, d_ = stack_d(real_f, ctrl_f, local)
        row[g]["aperture_real_x1e4"] = r_.tolist()
        row[g]["aperture_control_x1e4"] = c_.tolist()
        row[g]["aperture_d_x1e4"] = d_.tolist()
    row["fixed_edges_deg"] = FIXED_EDGES
    smooth[f"fwhm{fwhm}deg"] = row
    print("smooth", fwhm, {g: round(row[g]["centre_pixel_d_x1e4"],1)
          for g in ("lowz_north_inside14","inside_remaining117","inside131")},
          round(time.time()-t0,1), flush=True)

# ---------- 4. galaxy catalogue availability ----------
gal_files = [{"path": str(p.relative_to(BH.parent)), "bytes": p.stat().st_size}
             for p in sorted(DATA.glob("*gal*"))]
boss_random = sorted((BH/"boss_random").glob("random0_*.fits.gz"))
galaxy_availability = {
  "local_galaxy_files": gal_files,
  "boss_galaxy_catalogue_local": False,
  "boss_randoms_local": [str(p.relative_to(BH.parent)) for p in boss_random],
  "remote_check_2026-12-24": {
    "url": "https://portal.nersc.gov/project/cosmo/data/sdss/dr12/boss/lss/",
    "http": 200,
    "galaxy_files_listed": ["galaxy_DR12v5_CMASSLOWZE2_North.fits.gz",
      "galaxy_DR12v5_CMASSLOWZE3_North.fits.gz",
      "galaxy_DR12v5_CMASSLOWZTOT_North.fits.gz",
      "galaxy_DR12v5_CMASSLOWZTOT_South.fits.gz",
      "galaxy_DR12v5_CMASSLOWZ_North.fits.gz",
      "galaxy_DR12v5_CMASSLOWZ_South.fits.gz",
      "galaxy_DR12v5_CMASS_North.fits.gz", "galaxy_DR12v5_CMASS_South.fits.gz",
      "galaxy_DR12v5_LOWZ_North.fits.gz", "galaxy_DR12v5_LOWZ_South.fits.gz"],
    "downloaded": False,
    "note": "same NERSC mirror used for randoms in v184; listing reachable, no download in v202"},
  "note": ("BOSS galaxy catalogue not on disk; randoms + Mao voids only; NSA low-z. "
           "Remote galaxy_DR12v5 files listed at NERSC mirror (checked 2026-12-24, "
           "not downloaded). z-split design fixed in v202_design.md; not executed.")}

result = {"round": "v202", "timestamp_jst": now_jst(),
  "label": "exploratory/post-hoc; frozen v191 no-judgement unchanged; descriptive only",
  "design_file": "v202_design.md", "design_sha256": DESIGN_SHA, "design_drive_id": DESIGN_DRIVE_ID,
  "seed": SEED,
  "fix_summary": ("v201 dmap_of resampled real side only with control map fixed; "
                  "v202 paired resampling uses identical idxs for per-void real "
                  "and per-void control (150-stack mean) grids"),
  "theta_edges": THETA_EDGES, "group_profiles_theta": group_prof,
  "plane_fit": plane, "plane_fit_resampling14": resampling,
  "smoothing_sensitivity_paired": smooth,
  "galaxy_catalogue_availability": galaxy_availability,
  "cache": {"used": False},
  "warnings": ["exploratory/post-hoc; 14-void subset selected after seeing results",
               "117 is remainder of same 131, not independent pre-registered validation",
               "descriptive only; no significance conversion",
               "plane fit resid RMS large; const is not a confirmed uniform component",
               "block definition (single-linkage <3deg) is descriptive",
               "control stacks treated as independent for stack-uncertainty scale",
               "galaxy z-split not executed; availability only, nothing downloaded"]}
(BH/"v202_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))

# ---------- md ----------
bb = resampling["block_bootstrap_1000_const_x1e4"]
vb = resampling["void_bootstrap_1000_const_x1e4"]
cs = resampling["control_stack_uncertainty_real_fixed"]
md = ["# v202 v201ブートストラップ対応修正・平滑化ペア比較・残り117件（探索的・事後、2026-12-24）","",
 "凍結v191無判定は不変。記述のみ、有意度に換算しない。単位 ×10⁻⁴。",
 f"設計 `v202_design.md` sha256 `{DESIGN_SHA}` を計算前に単独先行共有（Drive id {DESIGN_DRIVE_ID}）。","",
 "## 修正点",
 "v201は実測側のみ再標本化し対照マップ固定。v202はボイド別対照グリッド（150スタック平均）を"
 "実測と同一idxsで再集計するペア方式。旧方式も同一seed・同一抽選で併記。","",
 "## 平面fit const とブートストラップ（14件、1°格子）","",
 f"- base const: 旧方式 {base_old['const_x1e4']:.1f} / ペア {base_paired['const_x1e4']:.1f}"
 f"（残差RMS ペア {base_paired['resid_rms_x1e4']:.0f}）",
 f"- ブロック・ブートストラップ sd: 旧 {bb['old_control_fixed_v201method']['sd']:.1f}"
 f" (p5–p95 {bb['old_control_fixed_v201method']['p5']:.0f}–{bb['old_control_fixed_v201method']['p95']:.0f})"
 f" → ペア {bb['paired_v202fix']['sd']:.1f}"
 f" (p5–p95 {bb['paired_v202fix']['p5']:.0f}–{bb['paired_v202fix']['p95']:.0f})",
 f"- ボイド・ブートストラップ sd: 旧 {vb['old_control_fixed_v201method']['sd']:.1f}"
 f" → ペア {vb['paired_v202fix']['sd']:.1f}",
 "- leave-one-block-out const（旧→ペア）: " + ", ".join(
     f"{x['old_control_fixed']['const_x1e4']:.0f}→{x['paired']['const_x1e4']:.0f}" for x in lobo),
 f"- 対照スタック不確かさ（実測固定）: スタック別const sd {cs['per_stack_const_x1e4']['sd']:.1f}、"
 f"平均の尺度 sd/√150 {cs['sd_of_stack_mean_approx']:.2f}、"
 f"対照スタック・ブートストラップ sd {cs['control_stack_bootstrap_1000_const_x1e4']['sd']:.2f}",
 f"- joint（ブロックペア＋対照スタック）sd "
 f"{resampling['joint_block_paired_plus_control_stack_bootstrap_1000_const_x1e4']['sd']:.1f}",
 "", "## 14 / 残り117 / 131 比較（同一演算子）","",
 "| 標本 | 中心ピクセルd | 平面fit const(1°) | θ中心帯d |",
 "|---|---:|---:|---:|"]
for g, lab in (("lowz_north_inside14","14"),("inside_remaining117","残り117"),("inside131","131")):
    e = plane["grid_step1.0deg"][g]
    md.append(f"| {lab} | {e['d_centre_paired_x1e4']:.1f} | "
              f"{e['plane_fit_d_paired']['const_x1e4']:.1f} | {group_prof[g]['d_x1e4'][0]:.1f} |")
md += ["", "格子間隔別 const（ペア）: " + "; ".join(
    f"{s}: 14件{plane[s]['lowz_north_inside14']['plane_fit_d_paired']['const_x1e4']:.1f}/"
    f"117件{plane[s]['inside_remaining117']['plane_fit_d_paired']['const_x1e4']:.1f}/"
    f"131件{plane[s]['inside131']['plane_fit_d_paired']['const_x1e4']:.1f}"
    for s in ("grid_step0.5deg","grid_step1.0deg","grid_step2.0deg")),
 "", "## 平滑化感度（ペア、中心ピクセル）","",
 "| FWHM | 14実測 | 14対照 | 14差 | 14対照スタックsd | 117差 | 131差 | 14アパーチャ0–0.25°d |",
 "|---|---:|---:|---:|---:|---:|---:|---:|"]
for fwhm in (0.0,0.25,0.5,1.0):
    r = smooth[f"fwhm{fwhm}deg"]; a = r["lowz_north_inside14"]
    md.append(f"| {fwhm}° | {a['centre_pixel_real_mean_x1e4']:.0f} | "
              f"{a['centre_pixel_control_mean_x1e4']:.0f} | {a['centre_pixel_d_x1e4']:.0f} | "
              f"{a['centre_pixel_control_stack_sd_x1e4']:.0f} | "
              f"{r['inside_remaining117']['centre_pixel_d_x1e4']:.0f} | "
              f"{r['inside131']['centre_pixel_d_x1e4']:.0f} | {a['aperture_d_x1e4'][0]:.0f} |")
md += ["", "## 銀河カタログ可用性","",
 "手元にBOSS銀河カタログなし（ランダムのみ）。2026-12-24確認: NERSCミラー "
 "`portal.nersc.gov/project/cosmo/data/sdss/dr12/boss/lss/` に "
 "galaxy_DR12v5_LOWZ_North.fits.gz 等10件が一覧に存在（HTTP200、未ダウンロード）。"
 "z分割は未実行。", "", "## 留保",""] + [f"- {w}" for w in result["warnings"]]
(BH/"v202_checks.md").write_text("\n".join(md)+"\n")

inputs = [BH/"v202_checks.py", BH/"v202_design.md", BH/"v201_checks.json",
          BH/"boss_measure_kernel.c", BH/"boss_controls_v188.json",
          BH/"boss_prefix_design_v180.json",
          DATA/"boss_voids/mao2017_mrt.txt",
          DATA/"lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits",
          DATA/"lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits",
          DATA/"lensing/COM_Lensing_4096_R3.00/mask.fits.gz",
          DATA/"planck_pr4_lensing/PR4_variations/mask.fits.gz"]
manifest = {"round": "v202", "timestamp_jst": now_jst(),
  "script_sha256_at_start": SCRIPT_SHA_AT_START,
  "design_file": "v202_design.md", "design_sha256": DESIGN_SHA,
  "design_shared_alone_before_calculation": f"Drive AI共有 (id {DESIGN_DRIVE_ID})",
  "python": sys.version, "platform": platform.platform(),
  "numpy": np.__version__, "healpy": hp.__version__, "cache_used": False, "seed": SEED,
  "inputs": {str(p.relative_to(BH.parent)): sha(p) for p in inputs},
  "sample_id_sha256_planck673": sha_bytes(",".join(
      f"{sys673[i]}|{b_bid[p673[i]]}" for i in range(673)).encode()),
  "elapsed_s": round(time.time()-t0,1)}
(BH/"v202_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
print("done", round(time.time()-t0), flush=True)
