#!/usr/bin/env python3
"""v201: spatial independence of LOWZ14, 2D plane-fit stability,
centre-pixel vs aperture, same analysis 131/542, galaxy z-split
availability only. Exploratory/post-hoc, user approved, ChatGPT v200
review response. Design v201_design.md shared alone to Drive before
calculation. Frozen v191 unchanged. Descriptive only.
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
DESIGN_SHA = sha(BH / "v201_design.md")
DESIGN_DRIVE_ID = "1WmgHkO0Bf84ypawdlNfiMtzUa1X2yBAl"

# cosmology/template (v200 identical, needed for injection map t)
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

# catalogue / samples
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

# C kernel (v200)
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
        cpath = Path(tempfile.gettempdir()) / f"v201_kernel_{nb}.c"
        spath = Path(tempfile.gettempdir()) / f"v201_kernel_{nb}.so"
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
GROUPS = {"lowz_north_inside14": np.where(inside & (sys673=="LOWZ North"))[0],
          "inside131": np.where(inside)[0],
          "outside542": np.where(~inside)[0]}
assert len(GROUPS["lowz_north_inside14"]) == 14
idx14 = GROUPS["lowz_north_inside14"]

def stack_d(real_bm, ctrl_bms, idx):
    real_k = np.nanmean(real_bm[idx,0,:],axis=0)*1e4
    with np.errstate(invalid="ignore"):
        ctrl_k = np.nanmean(np.nanmean(ctrl_bms[:,idx,0,:]*1e4,axis=1),axis=0)
    return real_k, ctrl_k, real_k-ctrl_k

# ---------- 1. spatial independence ----------
def pair_dist_deg(ra, dec):
    v = np.array(hp.ang2vec(np.deg2rad(90-dec), np.deg2rad(ra)))
    return np.degrees(np.arccos(np.clip(v @ v.T, -1, 1)))
def independence(idx):
    ra, dec = b_ra[p673[idx]], b_dec[p673[idx]]
    D = pair_dist_deg(ra, dec); n = len(idx)
    iu = np.triu_indices(n, 1)
    nn = np.sort(D + np.eye(n)*1e9, axis=1)[:,0]
    out = {"n": n,
           "pair_dist_deg": {"min": float(D[iu].min()), "median": float(np.median(D[iu])),
                             "mean": float(D[iu].mean()), "max": float(D[iu].max())},
           "pairs_below_deg": {str(r): int((D[iu] < r).sum()) for r in (0.5,1,2,3,5)},
           "n_pairs": int(len(D[iu])),
           "nearest_neighbour_deg": {"min": float(nn.min()), "median": float(np.median(nn)),
                                     "max": float(nn.max())},
           "unique_centre_pixels": {}}
    for ns in (256, 64, 32, 16):
        pix = hp.ang2pix(ns, np.deg2rad(90-b_lat[p673[idx]]), np.deg2rad(b_lon[p673[idx]]))
        out["unique_centre_pixels"][f"nside{ns}"] = {
            "unique": int(len(np.unique(pix))), "n": n,
            "pixel_size_deg_approx": float(np.degrees(np.sqrt(4*np.pi/hp.nside2npix(ns))))}
    # effective independent regions under Gaussian smoothing kernel
    sigma = 0.5/2.354820045
    rho = np.exp(-D**2/(4*sigma**2)); np.fill_diagonal(rho, 1.0)
    out["n_eff_smoothing_kernel"] = {
        "definition": "N^2/sum_ij exp(-d_ij^2/(4 sigma^2)), sigma=FWHM/2.355, FWHM=0.5deg; centre-value correlation proxy only",
        "n_eff": float(n*n/rho.sum()), "mean_offdiag_rho": float((rho.sum()-n)/(n*(n-1)))}
    # also with broader correlation lengths as sensitivity
    for scale in (1.0, 2.0, 3.0):
        r2 = np.exp(-D**2/(2*scale**2)); np.fill_diagonal(r2, 1.0)
        out["n_eff_smoothing_kernel"][f"n_eff_gauss_scale{scale}deg"] = float(n*n/r2.sum())
    return out, D
indep = {}; dist14 = None
for g, idx in GROUPS.items():
    indep[g], D = independence(idx)
    if g == "lowz_north_inside14": dist14 = D
    print(g, indep[g]["unique_centre_pixels"], "Neff", round(indep[g]["n_eff_smoothing_kernel"]["n_eff"],2), flush=True)
ids14 = [int(b_bid[p673[i]]) for i in idx14]
indep["lowz14_ids"] = ids14
indep["lowz14_pairwise_dist_deg"] = [[round(float(x),3) for x in row] for row in dist14]
close_pairs = []
for a in range(14):
    for b in range(a+1,14):
        if dist14[a,b] < 3.0:
            close_pairs.append({"ids": [ids14[a], ids14[b]], "dist_deg": float(dist14[a,b])})
indep["lowz14_pairs_below_3deg"] = sorted(close_pairs, key=lambda x: x["dist_deg"])

# spatial blocks: single-linkage <3deg (also report <2, <5 counts)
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
block_info = {}
for th in (2.0, 3.0, 5.0):
    bl = blocks_of(dist14, th)
    block_info[f"thresh{th}deg"] = {"n_blocks": len(bl),
        "block_sizes": sorted([len(x) for x in bl], reverse=True),
        "blocks_ids": [[ids14[i] for i in x] for x in bl]}
blocks3 = blocks_of(dist14, 3.0)
print("blocks3", [len(x) for x in blocks3], flush=True)

# per-void theta-band d for 14 (for block profiles) + group profiles
THETA_EDGES = [0,.125,.25,.375,.5,1.0,1.4,1.8,2.5,3.5,5.0]
real_bm, vc, tc = measure_gen(b_lon[p673], b_lat[p673], b_theta[p673],
                              np.stack([k_planck, inj_boss]), valid_p, THETA_EDGES)
ctrl_bms = np.array([measure_gen(p_ctrl_lon[s], p_ctrl_lat[s], b_theta[p673],
                                 np.stack([k_planck, inj_boss]), valid_p, THETA_EDGES)[0]
                     for s in range(150)])
print("theta profile measured", round(time.time()-t0,1), flush=True)
# per-void d: real - mean over stacks of assigned control
with np.errstate(invalid="ignore"):
    ctrl_per_void = np.nanmean(ctrl_bms[:,:,0,:], axis=0)*1e4   # (673, nb)
d_per_void = real_bm[:,0,:]*1e4 - ctrl_per_void
block_profiles = []
for bl in blocks3:
    gi = idx14[np.array(bl)]
    block_profiles.append({"ids": [ids14[i] for i in bl], "n": len(bl),
        "d_theta_bands_x1e4": np.nanmean(d_per_void[gi],axis=0).tolist(),
        "ra_range_deg": [float(b_ra[p673[gi]].min()), float(b_ra[p673[gi]].max())],
        "dec_range_deg": [float(b_dec[p673[gi]].min()), float(b_dec[p673[gi]].max())]})
void_weighted = np.nanmean(d_per_void[idx14],axis=0)
block_weighted = np.nanmean([bp["d_theta_bands_x1e4"] for bp in block_profiles],axis=0)
group_prof = {}
for g, idx in GROUPS.items():
    r_, c_, d_ = stack_d(real_bm, ctrl_bms, idx)
    group_prof[g] = {"real_x1e4": r_.tolist(), "control_x1e4": c_.tolist(), "d_x1e4": d_.tolist()}

# ---------- 2. 2D stack + plane fit stability ----------
def stack2d_vals(ra_c, dec_c, offs, kmap):
    dx, dy = np.meshgrid(offs, offs)
    ra_g = ra_c[:,None,None] + dx[None]/np.cos(np.deg2rad(dec_c))[:,None,None]
    dec_g = dec_c[:,None,None] + dy[None]
    gal = SkyCoord(ra=ra_g.ravel()*u.deg, dec=np.clip(dec_g.ravel(),-89,89)*u.deg).galactic
    pix = hp.ang2pix(256, np.deg2rad(90-gal.b.deg), np.deg2rad(gal.l.deg))
    return kmap[pix].reshape(len(ra_c), len(offs), len(offs))*1e4  # per-void grids
kmap = np.where(valid_p, k_planck, np.nan)
def plane_fit(dmap, offs, exclude_centre=False, exclude_radius=None):
    dxg, dyg = np.meshgrid(offs, offs)
    sel = (np.abs(dxg)<=3)&(np.abs(dyg)<=3)&np.isfinite(dmap)
    if exclude_centre: sel &= ~((dxg==0)&(dyg==0))
    if exclude_radius is not None: sel &= (np.hypot(dxg,dyg) > exclude_radius)
    X = np.column_stack([np.ones(sel.sum()), dxg[sel], dyg[sel]])
    coef,*_ = np.linalg.lstsq(X, dmap[sel], rcond=None)
    resid = dmap[sel] - X@coef
    return {"const_x1e4": float(coef[0]), "d_dra_per_deg": float(coef[1]),
            "d_ddec_per_deg": float(coef[2]), "n_grid_used": int(sel.sum()),
            "resid_rms_x1e4": float(np.sqrt(np.mean(resid**2)))}

plane = {}
for step, offs in ((1.0, np.arange(-5,6,1.0)), (0.5, np.arange(-5,5.01,0.5)),
                   (2.0, np.arange(-6,6.01,2.0))):
    entry = {"offs_deg": offs.tolist()}
    for g, idx in GROUPS.items():
        vals = stack2d_vals(b_ra[p673[idx]], b_dec[p673[idx]], offs, kmap)
        with np.errstate(invalid="ignore"):
            real2 = np.nanmean(vals, axis=0)
        e = {"real_centre_x1e4": float(real2[len(offs)//2, len(offs)//2]),
             "plane_fit_real": plane_fit(real2, offs)}
        if g in ("lowz_north_inside14","inside131"):
            stack_means = []
            for st in range(150):
                cv = stack2d_vals(p_ctrl_ra[st][idx], p_ctrl_dec[st][idx], offs, kmap)
                with np.errstate(invalid="ignore"):
                    stack_means.append(np.nanmean(cv,axis=0))
            ctrl2 = np.nanmean(np.array(stack_means),axis=0)
            d2 = real2 - ctrl2
            e["control_centre_x1e4"] = float(ctrl2[len(offs)//2,len(offs)//2])
            e["d_centre_x1e4"] = float(d2[len(offs)//2,len(offs)//2])
            e["plane_fit_d"] = plane_fit(d2, offs)
            if step == 1.0:
                e["d_map_x1e4"] = d2.tolist(); e["real_map_x1e4"] = real2.tolist()
                e["control_map_x1e4"] = ctrl2.tolist()
                e["plane_fit_d_exclude_centre_pixel"] = plane_fit(d2, offs, exclude_centre=True)
                e["plane_fit_d_exclude_r_le_1deg"] = plane_fit(d2, offs, exclude_radius=1.0)
        entry[g] = e
    plane[f"grid_step{step}deg"] = entry
    print("plane step", step, entry["lowz_north_inside14"].get("plane_fit_d"), flush=True)

# block resampling of 14 plane fit (1deg grid): per-void grids minus control mean grid
offs1 = np.arange(-5,6,1.0)
vals14 = stack2d_vals(b_ra[p673[idx14]], b_dec[p673[idx14]], offs1, kmap)
ctrl2_14 = np.array(plane["grid_step1.0deg"]["lowz_north_inside14"]["control_map_x1e4"])
def dmap_of(idxs_local):
    with np.errstate(invalid="ignore"):
        return np.nanmean(vals14[np.array(idxs_local)],axis=0) - ctrl2_14
base_fit = plane_fit(dmap_of(list(range(14))), offs1)
lobo = []
for bi, bl in enumerate(blocks3):
    keep = [i for i in range(14) if i not in bl]
    f = plane_fit(dmap_of(keep), offs1)
    lobo.append({"dropped_block_ids": [ids14[i] for i in bl], **f})
# block bootstrap: resample blocks with replacement (voids repeated)
boot_const, boot_ra, boot_dec = [], [], []
for _ in range(1000):
    pick = rng.integers(0, len(blocks3), size=len(blocks3))
    idxs = [i for p in pick for i in blocks3[p]]
    f = plane_fit(dmap_of(idxs), offs1)
    boot_const.append(f["const_x1e4"]); boot_ra.append(f["d_dra_per_deg"]); boot_dec.append(f["d_ddec_per_deg"])
# void bootstrap for comparison
vboot = []
for _ in range(1000):
    idxs = rng.integers(0,14,size=14).tolist()
    vboot.append(plane_fit(dmap_of(idxs), offs1)["const_x1e4"])
def summ(a):
    a = np.array(a); return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)),
        "p5": float(np.percentile(a,5)), "p50": float(np.percentile(a,50)),
        "p95": float(np.percentile(a,95)), "min": float(a.min()), "max": float(a.max())}
resampling = {"base_plane_fit_d14": base_fit, "leave_one_block_out": lobo,
    "block_bootstrap_1000": {"const_x1e4": summ(boot_const), "d_dra": summ(boot_ra), "d_ddec": summ(boot_dec),
                             "note": "blocks resampled; control grid fixed (control uncertainty not included)"},
    "void_bootstrap_1000_const_x1e4": summ(vboot)}

# ---------- 3. centre pixel vs aperture / smoothing sensitivity ----------
FIXED_EDGES = [0,.25,.5,1,1.5,2,3,5,8]
real_f,_,_ = measure_gen(b_lon[p673], b_lat[p673], np.ones(673),
                         np.stack([k_planck, inj_boss]), valid_p, FIXED_EDGES)
ctrl_f = np.array([measure_gen(p_ctrl_lon[s], p_ctrl_lat[s], np.ones(673),
                               np.stack([k_planck, inj_boss]), valid_p, FIXED_EDGES)[0]
                   for s in range(150)])
centre_vs_ap = {}
for g, idx in GROUPS.items():
    r_, c_, d_ = stack_d(real_f, ctrl_f, idx)
    # centre pixel values per void
    pix = hp.ang2pix(256, np.deg2rad(90-b_lat[p673[idx]]), np.deg2rad(b_lon[p673[idx]]))
    centre_real = kmap[pix]*1e4
    centre_vs_ap[g] = {
        "centre_pixel_real_mean_x1e4": float(np.nanmean(centre_real)),
        "centre_pixel_real_median_x1e4": float(np.nanmedian(centre_real)),
        "aperture_d_x1e4": d_.tolist(), "aperture_real_x1e4": r_.tolist(),
        "aperture_control_x1e4": c_.tolist(), "fixed_edges_deg": FIXED_EDGES}
centre_vs_ap["lowz_north_inside14"]["centre_pixel_d_x1e4"] = \
    plane["grid_step1.0deg"]["lowz_north_inside14"]["d_centre_x1e4"]
centre_vs_ap["inside131"]["centre_pixel_d_x1e4"] = \
    plane["grid_step1.0deg"]["inside131"]["d_centre_x1e4"]
# smoothing sensitivity of centre pixel (14/131 real mean)
smooth_sens = {}
for fwhm in (0.0, 0.25, 0.5, 1.0):
    km = np.where(valid_p, alm_map256(pr3_alm, fwhm), np.nan)
    row = {}
    for g, idx in GROUPS.items():
        pix = hp.ang2pix(256, np.deg2rad(90-b_lat[p673[idx]]), np.deg2rad(b_lon[p673[idx]]))
        row[g] = float(np.nanmean(km[pix]*1e4))
    smooth_sens[f"fwhm{fwhm}deg_centre_pixel_real_mean_x1e4"] = row
print("centre vs aperture done", round(time.time()-t0,1), flush=True)

# ---------- 4. galaxy z-split availability (no calculation) ----------
gal_files = []
for p in sorted(DATA.glob("*gal*")):
    gal_files.append({"path": str(p.relative_to(BH.parent)), "bytes": p.stat().st_size})
boss_random = sorted((BH.parent/"bh_search/boss_random").glob("random0_*.fits.gz"))
galaxy_availability = {
    "local_galaxy_files": gal_files,
    "boss_galaxy_catalogue_local": False,
    "boss_randoms_local": [str(p.relative_to(BH.parent)) for p in boss_random],
    "note": ("BOSS galaxy catalogue (DR12 combined, with z) not on disk; only randoms "
             "(position+z of random points, for selection function) and Mao void catalogue. "
             "NSA galaxy file is low-z (z~0.02-0.11), not BOSS sightlines. "
             "z-split design: fetch BOSS DR12 galaxy sample (e.g. SDSS SAS / NERSC mirror as v184), "
             "split galaxies along each void sightline into foreground (z < z_void-0.05), "
             "same-z (|dz|<=0.05), background (z > z_void+0.05) within fixed angular radius, "
             "density vs randoms, correlate with per-void d centre; fix bins/radius/weights "
             "before measuring; unobserved z ranges left unobserved, no interpolation. "
             "Not executed in v201 (availability + design only, per design).")}

result = {"round": "v201", "timestamp_jst": now_jst(),
  "label": "exploratory/post-hoc; frozen v191 no-judgement unchanged; descriptive only",
  "design_file": "v201_design.md", "design_sha256": DESIGN_SHA, "design_drive_id": DESIGN_DRIVE_ID,
  "seed": SEED,
  "spatial_independence": indep, "spatial_blocks": block_info,
  "block_profiles_theta": block_profiles,
  "lowz14_void_weighted_d_theta_x1e4": void_weighted.tolist(),
  "lowz14_block_weighted_d_theta_x1e4": block_weighted.tolist(),
  "theta_edges": THETA_EDGES, "group_profiles_theta": group_prof,
  "plane_fit_stability": plane, "plane_fit_resampling14": resampling,
  "centre_pixel_vs_aperture": centre_vs_ap, "smoothing_sensitivity": smooth_sens,
  "galaxy_zsplit_availability": galaxy_availability,
  "cache": {"used": False},
  "warnings": ["exploratory/post-hoc; 14-void subset selected after seeing results",
               "descriptive only; no significance conversion",
               "N_eff is a smoothing-kernel proxy, not a formal error",
               "block definition (single-linkage <3deg) is descriptive",
               "bootstrap holds control grid fixed; control uncertainty excluded",
               "542 plane fit is real-side only (no control d)",
               "galaxy z-split not executed; availability/design only",
               "v201 opens index band v201-v250"]}
(BH/"v201_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))

# ---------- md ----------
i14 = indep["lowz_north_inside14"]; i131 = indep["inside131"]; i542 = indep["outside542"]
md = ["# v201 LOWZ14空間独立性・2D平面fit安定性（探索的・事後、2026-12-23）","",
 "凍結v191無判定は不変。記述のみ、有意度に換算しない。単位 ×10⁻⁴。",
 f"設計 `v201_design.md` sha256 `{DESIGN_SHA}` を計算前に単独先行共有（Drive id {DESIGN_DRIVE_ID}）。","",
 "## 空間独立性","",
 "| 標本 | n | 中心ピクセルunique (256/64/32/16) | 最近接中央値° | 対<3° | N_eff(0.5°核) |",
 "|---|---:|---|---:|---:|---:|"]
for g, ii in (("14",i14),("131",i131),("542",i542)):
    u = ii["unique_centre_pixels"]
    md.append(f"| {g} | {ii['n']} | {u['nside256']['unique']}/{u['nside64']['unique']}/"
              f"{u['nside32']['unique']}/{u['nside16']['unique']} | "
              f"{ii['nearest_neighbour_deg']['median']:.2f} | {ii['pairs_below_deg']['3']} | "
              f"{ii['n_eff_smoothing_kernel']['n_eff']:.2f} |")
md += ["", f"14件: 対距離 min {i14['pair_dist_deg']['min']:.2f}° median {i14['pair_dist_deg']['median']:.1f}°、"
       f"<1°対 {i14['pairs_below_deg']['1']}、<2°対 {i14['pairs_below_deg']['2']}、"
       f"<5°対 {i14['pairs_below_deg']['5']}（全{i14['n_pairs']}対）。",
       f"N_eff感度（ガウス尺度1/2/3°）: " + "/".join(
           f"{i14['n_eff_smoothing_kernel'][f'n_eff_gauss_scale{s}deg']:.2f}" for s in (1.0,2.0,3.0)),
       "", "## 空間ブロック（single-linkage）",""]
for th, bi in block_info.items():
    md.append(f"- {th}: {bi['n_blocks']}ブロック、サイズ {bi['block_sizes']}")
md += ["", "ブロック別 d中心帯（0–0.125θ）: " + ", ".join(
        f"n={bp['n']}:{bp['d_theta_bands_x1e4'][0]:.0f}" for bp in block_profiles),
       f"14件 d中心 ボイド等重み {void_weighted[0]:.1f} / ブロック等重み {block_weighted[0]:.1f}。",
       "", "## 2D平面fit安定性（dマップ）",""]
for step in ("grid_step0.5deg","grid_step1.0deg","grid_step2.0deg"):
    e = plane[step]["lowz_north_inside14"]["plane_fit_d"]
    e131 = plane[step]["inside131"]["plane_fit_d"]
    md.append(f"- 格子{step}: 14件 const {e['const_x1e4']:.1f} 勾配RA {e['d_dra_per_deg']:+.1f}/° "
              f"Dec {e['d_ddec_per_deg']:+.1f}/° / 131件 const {e131['const_x1e4']:.1f}")
e1 = plane["grid_step1.0deg"]["lowz_north_inside14"]
md += [f"- 中心ピクセル除外: const {e1['plane_fit_d_exclude_centre_pixel']['const_x1e4']:.1f}",
       f"- r≤1°除外: const {e1['plane_fit_d_exclude_r_le_1deg']['const_x1e4']:.1f}",
       "- leave-one-block-out const: " + ", ".join(
           f"{x['const_x1e4']:.0f}" for x in lobo),
       f"- ブロック・ブートストラップ const sd {resampling['block_bootstrap_1000']['const_x1e4']['sd']:.1f} "
       f"(p5–p95 {resampling['block_bootstrap_1000']['const_x1e4']['p5']:.0f}–"
       f"{resampling['block_bootstrap_1000']['const_x1e4']['p95']:.0f}); "
       f"ボイド・ブートストラップ sd {resampling['void_bootstrap_1000_const_x1e4']['sd']:.1f}",
       f"- 542件（realのみ）平面fit const {plane['grid_step1.0deg']['outside542']['plane_fit_real']['const_x1e4']:.1f}",
       "", "## 中心ピクセル vs 円形アパーチャ",""]
for g in GROUPS:
    c = centre_vs_ap[g]
    md.append(f"- {g}: 中心ピクセルreal平均 {c['centre_pixel_real_mean_x1e4']:.1f}"
              + (f"、中心ピクセルd {c['centre_pixel_d_x1e4']:.1f}" if "centre_pixel_d_x1e4" in c else "")
              + f"、0–0.25°d {c['aperture_d_x1e4'][0]:.1f}、0.25–0.5°d {c['aperture_d_x1e4'][1]:.1f}")
md += ["", "平滑化感度（中心ピクセルreal平均、14件）: " + ", ".join(
        f"FWHM{f}°:{smooth_sens[f'fwhm{f}deg_centre_pixel_real_mean_x1e4']['lowz_north_inside14']:.0f}"
        for f in (0.0,0.25,0.5,1.0)),
       "", "## 銀河z分割（可用性のみ）","",
       galaxy_availability["note"],
       "", "## 留保",""] + [f"- {w}" for w in result["warnings"]]
(BH/"v201_checks.md").write_text("\n".join(md)+"\n")

inputs = [BH/"v201_checks.py", BH/"v201_design.md", BH/"v200_checks.json",
          BH/"boss_measure_kernel.c", BH/"boss_controls_v188.json",
          BH/"boss_prefix_design_v180.json",
          DATA/"boss_voids/mao2017_mrt.txt",
          DATA/"lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits",
          DATA/"lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits",
          DATA/"lensing/COM_Lensing_4096_R3.00/mask.fits.gz",
          DATA/"planck_pr4_lensing/PR4_variations/mask.fits.gz"]
manifest = {"round": "v201", "timestamp_jst": now_jst(),
  "script_sha256_at_start": SCRIPT_SHA_AT_START,
  "design_file": "v201_design.md", "design_sha256": DESIGN_SHA,
  "design_shared_alone_before_calculation": f"Drive AI共有 (id {DESIGN_DRIVE_ID})",
  "python": sys.version, "platform": platform.platform(),
  "numpy": np.__version__, "healpy": hp.__version__, "cache_used": False, "seed": SEED,
  "inputs": {str(p.relative_to(BH.parent)): sha(p) for p in inputs},
  "sample_id_sha256_planck673": sha_bytes(",".join(
      f"{sys673[i]}|{b_bid[p673[i]]}" for i in range(673)).encode()),
  "elapsed_s": round(time.time()-t0,1)}
(BH/"v201_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
print("done", round(time.time()-t0), flush=True)
