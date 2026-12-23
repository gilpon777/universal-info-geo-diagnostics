#!/usr/bin/env python3
"""v200: extended radial profile, centre shifts, low-l split for
LOWZ14/inside131/outside542. Exploratory/post-hoc, user approved,
Muse own design. Design v200_design.md shared alone to Drive before
calculation; sha in manifest. Frozen v191 unchanged. Descriptive only.
"""
from __future__ import annotations
import ctypes, hashlib, json, platform, subprocess, sys, tempfile, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.stats import chi2 as chi2dist

t0 = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
ACT = DATA / "act_dr6_lensing_v1"
NB = 7
EDGES = np.array([0, .125, .25, .375, .5, 1.0, 1.4, 1.8])
H = 0.674
SYSTEMS = ["CMASS North", "CMASS South", "LOWZ North", "LOWZ South"]
CACHE_KEY_FIELDS = ["script_sha256", "input_file_sha256s", "sample_id_sha256",
                    "control_seed", "operator_template_id"]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def now_jst(): return datetime.now(timezone(timedelta(hours=9))).isoformat()
SCRIPT_SHA_AT_START = sha(Path(__file__).resolve())

# ---------- cosmology / template (as v193) ----------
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

# ---------- BOSS catalogue / samples ----------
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
overlap1228 = np.where(MAIN673 & ACT253m)[0]
assert len(overlap1228) == 131
ctrl188 = json.loads((BH / "boss_controls_v188.json").read_text())
print("catalogue ok", round(time.time() - t0, 1), flush=True)


# ---------- maps / masks (Planck only) ----------
def trunc_alm(alm, lmax=1024):
    alm = alm.astype(np.complex128)
    l0 = hp.Alm.getlmax(len(alm)); ls, ms = hp.Alm.getlm(lmax)
    return alm[hp.Alm.getidx(l0, ls, ms)]
def alm_map256(alm1024):
    return hp.ud_grade(hp.smoothing(hp.alm2map(alm1024, 512),
                                    fwhm=np.deg2rad(0.5), lmax=1024), 256)
pr3_alm = trunc_alm(hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits")
                    - hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits"))
k_planck = alm_map256(pr3_alm)
pr3_cov = hp.ud_grade(hp.read_map(DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz"), 256)
pr4_cov = hp.ud_grade(hp.read_map(DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz"), 256)
planck_common256 = (pr3_cov >= 0.99) & (pr4_cov >= 0.99)
inj_boss = injection_map256(b_lon, b_lat, b_theta, pref_of(b_z, b_dc, b_r))
print("maps built; fsky planck_common", round(float(planck_common256.mean()), 4),
      round(time.time() - t0, 1), flush=True)


# ---------- C kernel, band-count variants ----------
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
KERNEL_SRC = (BH / "boss_measure_kernel.c").read_text()
_libs = {}
def get_lib(nb):
    if nb not in _libs:
        src = KERNEL_SRC.replace("#define NB 7", f"#define NB {nb}")
        assert f"#define NB {nb}" in src
        cpath = Path(tempfile.gettempdir()) / f"v200_kernel_{nb}.c"
        spath = Path(tempfile.gettempdir()) / f"v200_kernel_{nb}.so"
        cpath.write_text(src)
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(cpath), "-o", str(spath)], check=True)
        lib = ctypes.CDLL(str(spath))
        lib.measure.argtypes = [ctypes.c_double] * 3 + [ctypes.c_void_p] * 8 \
            + [ctypes.c_int64] + [ctypes.c_void_p] * 5
        lib.measure.restype = None
        _libs[nb] = lib
    return _libs[nb]

def measure_gen(lons, lats, ths, maps2, valid, edges):
    """edges: band edges in units of ths (deg if ths=1). Returns bm(n,2,nb),vc,tc."""
    edges = np.asarray(edges, float); nb = len(edges) - 1
    lib = get_lib(nb)
    MAPS = np.ascontiguousarray(maps2, dtype=np.float64)
    VALID = np.ascontiguousarray(valid.astype(np.uint8))
    n = len(lons)
    bm = np.empty((n, 2, nb)); vc = np.empty((n, nb)); tc = np.empty((n, nb))
    pixbuf = np.empty(900000, dtype=np.int64)
    bandbuf = np.empty(900000, dtype=np.int32)
    er = np.deg2rad(edges)
    for i in range(n):
        c = hp.ang2vec(np.deg2rad(90 - lats[i]), np.deg2rad(lons[i]))
        ce = np.ascontiguousarray(np.cos(er[1:] * ths[i]))
        b = np.empty(2 * nb); v = np.empty(nb); t = np.empty(nb)
        lib.measure(float(c[0]), float(c[1]), float(c[2]), ce.ctypes.data,
                    VEC256C.ctypes.data, MAPS.ctypes.data, VALID.ctypes.data,
                    RING_START.ctypes.data, RING_Z.ctypes.data,
                    RING_PHI0.ctypes.data, RING_DPHI.ctypes.data, NRING,
                    b.ctypes.data, v.ctypes.data, t.ctypes.data,
                    pixbuf.ctypes.data, bandbuf.ctypes.data)
        bm[i] = b.reshape(2, nb); vc[i] = v; tc[i] = t
    return bm, vc, tc

# ---------- samples ----------
DESIGN_SHA = sha(BH / "v200_design.md")
DESIGN_DRIVE_ID = "1xzuuQt9qZ6AeJdd3j3wBnaFP4f4mNRU3"
p673 = np.array([key[(e.rsplit("|", 1)[0], int(e.rsplit("|", 1)[1]))]
                 for e in ctrl188["planck673_injection_reference"]["void_ids"]])
p_ctrl_lon = np.array(ctrl188["planck673_injection_reference"]["stacks_gal_lon_deg"])
p_ctrl_lat = np.array(ctrl188["planck673_injection_reference"]["stacks_gal_lat_deg"])
# control equatorial coords (for shifts): convert galactic->equatorial once
_ctrl_gal = SkyCoord(l=p_ctrl_lon * u.deg, b=p_ctrl_lat * u.deg, frame="galactic")
_ctrl_eq = _ctrl_gal.icrs
p_ctrl_ra, p_ctrl_dec = _ctrl_eq.ra.deg, _ctrl_eq.dec.deg
valid_p = planck_common256 & np.isfinite(k_planck) & np.isfinite(inj_boss)
sys673 = b_sample[p673]; inside = ACT253m[p673]
assert inside.sum() == 131
GROUPS = {"lowz_north_inside14": np.where(inside & (sys673 == "LOWZ North"))[0],
          "inside131": np.where(inside)[0],
          "outside542": np.where(~inside)[0],
          "lowz_north_outside174": np.where(~inside & (sys673 == "LOWZ North"))[0]}
assert len(GROUPS["lowz_north_inside14"]) == 14
print("groups", {k: len(v) for k, v in GROUPS.items()}, round(time.time()-t0,1), flush=True)

def stack_stats(real_bm, ctrl_bms, vc, tc, idx):
    """NaN-safe: per-stack nanmean over idx, then mean over stacks."""
    real_k = np.nanmean(real_bm[idx, 0, :], axis=0) * 1e4
    real_i = np.nanmean(real_bm[idx, 1, :], axis=0) * 1e4
    ck = ctrl_bms[:, idx, 0, :] * 1e4; ci = ctrl_bms[:, idx, 1, :] * 1e4
    with np.errstate(invalid="ignore"):
        ctrl_k = np.nanmean(np.nanmean(ck, axis=1), axis=0)
        ctrl_i = np.nanmean(np.nanmean(ci, axis=1), axis=0)
        ctrl_k_stack_sd = np.nanstd(np.nanmean(ck, axis=1), axis=0, ddof=1)
    cov = np.where(tc[idx] > 0, vc[idx] / np.maximum(tc[idx], 1), np.nan)
    return {"n": int(len(idx)),
            "real_x1e4": real_k.tolist(), "control_x1e4": ctrl_k.tolist(),
            "d_x1e4": (real_k - ctrl_k).tolist(),
            "t_x1e4": (real_i - ctrl_i).tolist(),
            "control_stack_sd_x1e4": ctrl_k_stack_sd.tolist(),
            "coverage_mean": np.nanmean(cov, axis=0).tolist(),
            "n_finite_real_per_band": np.isfinite(real_bm[idx, 0, :]).sum(axis=0).tolist()}

def profile(edges, ths_real, maps2, valid, label):
    real_bm, vc, tc = measure_gen(b_lon[p673], b_lat[p673], ths_real, maps2, valid, edges)
    ctrl_bms = np.array([measure_gen(p_ctrl_lon[s], p_ctrl_lat[s], ths_real,
                                     maps2, valid, edges)[0] for s in range(150)])
    out = {g: stack_stats(real_bm, ctrl_bms, vc, tc, idx) for g, idx in GROUPS.items()}
    print(label, "d14", [round(x,1) for x in out["lowz_north_inside14"]["d_x1e4"]],
          round(time.time()-t0,1), flush=True)
    return out

THETA_EDGES = [0, .125, .25, .375, .5, 1.0, 1.4, 1.8, 2.5, 3.5, 5.0]
FIXED_EDGES = [0, .25, .5, 1, 1.5, 2, 3, 5, 8]
prof_theta = profile(THETA_EDGES, b_theta[p673], np.stack([k_planck, inj_boss]), valid_p, "theta")
prof_fixed = profile(FIXED_EDGES, np.ones(673), np.stack([k_planck, inj_boss]), valid_p, "fixed")

# validation vs v199 existing 7 bands
v199 = json.loads((BH / "v199_checks.json").read_text())
d14_v199 = np.nanmean([r["d_bands_x1e4"] for r in v199["per_void_lowz_north_inside14"]], axis=0)
validation = {"d14_first7_v200_x1e4": prof_theta["lowz_north_inside14"]["d_x1e4"][:7],
              "d14_v199_per_void_mean_x1e4": d14_v199.tolist(),
              "diff_x1e4": (np.array(prof_theta["lowz_north_inside14"]["d_x1e4"][:7]) - d14_v199).tolist(),
              "note": "stack basis vs per-void basis; identical absent control NaN"}

# ---------- centre shifts ----------
SHIFT_EDGES = [0, .5, 1, 2, 3, 5]
def shifted_lonlat(ra, dec, dra, ddec):
    g = SkyCoord(ra=(ra + dra) * u.deg, dec=np.clip(dec + ddec, -89, 89) * u.deg).galactic
    return g.l.deg, g.b.deg
shifts = {}
for name, dra, ddec in [("ra+2", 2, 0), ("ra-2", -2, 0), ("ra+5", 5, 0),
                        ("ra-5", -5, 0), ("dec+2", 0, 2), ("dec-2", 0, -2)]:
    lon_s, lat_s = shifted_lonlat(b_ra[p673], b_dec[p673], dra, ddec)
    real_bm, vc, tc = measure_gen(lon_s, lat_s, np.ones(673),
                                  np.stack([k_planck, inj_boss]), valid_p, SHIFT_EDGES)
    ctrl_bms = []
    for s in range(150):
        clon, clat = shifted_lonlat(p_ctrl_ra[s], p_ctrl_dec[s], dra, ddec)
        ctrl_bms.append(measure_gen(clon, clat, np.ones(673),
                                    np.stack([k_planck, inj_boss]), valid_p, SHIFT_EDGES)[0])
    ctrl_bms = np.array(ctrl_bms)
    shifts[name] = {g: stack_stats(real_bm, ctrl_bms, vc, tc, idx)
                    for g, idx in GROUPS.items() if g in ("lowz_north_inside14", "inside131")}
    print("shift", name, "real14", [round(x,1) for x in shifts[name]["lowz_north_inside14"]["real_x1e4"]],
          "d14", [round(x,1) for x in shifts[name]["lowz_north_inside14"]["d_x1e4"]],
          round(time.time()-t0,1), flush=True)
# unshifted reference on same edges
prof_shift_ref = profile(SHIFT_EDGES, np.ones(673), np.stack([k_planck, inj_boss]), valid_p, "shift-ref")

# ---------- low-l split ----------
def alm_band_map(alm, lmin, lmax_incl):
    a = alm.copy(); ls, _ = hp.Alm.getlm(1024)
    a[(ls < lmin) | (ls > lmax_incl)] = 0
    return alm_map256(a)
low_l = {}
for name, lmin, lmax in [("l_lt10", 0, 9), ("l_10_39", 10, 39), ("l_ge40", 40, 1024)]:
    kcomp = alm_band_map(pr3_alm, lmin, lmax)
    valid_c = planck_common256 & np.isfinite(kcomp) & np.isfinite(inj_boss)
    low_l[name] = profile(THETA_EDGES, b_theta[p673], np.stack([kcomp, inj_boss]), valid_c, name)
# component-sum check (d, 14)
d_sum = np.sum([np.array(low_l[n]["lowz_north_inside14"]["d_x1e4"]) for n in low_l], axis=0)
low_l_check = {"d14_component_sum_x1e4": d_sum.tolist(),
               "d14_full_x1e4": prof_theta["lowz_north_inside14"]["d_x1e4"],
               "diff_x1e4": (d_sum - np.array(prof_theta["lowz_north_inside14"]["d_x1e4"])).tolist(),
               "note": "smoothing/mask identical; sum should match full up to alm truncation"}


# ---------- ChatGPT-design additions (adopted, Muse design primary) ----------
# (i) 2D stacked kappa map, fixed RA/Dec orientation, offsets -5..5 deg step 1
OFFS = np.arange(-5, 6, 1.0)
def stack2d(ra_c, dec_c):
    """Mean kappa (x1e4) on offset grid; nearest-pixel, mask-invalid excluded."""
    kmap = np.where(valid_p, k_planck, np.nan)
    dx, dy = np.meshgrid(OFFS, OFFS)  # dy rows
    ra_g = ra_c[:, None, None] + dx[None] / np.cos(np.deg2rad(dec_c))[:, None, None]
    dec_g = dec_c[:, None, None] + dy[None]
    gal = SkyCoord(ra=ra_g.ravel() * u.deg, dec=np.clip(dec_g.ravel(), -89, 89) * u.deg).galactic
    pix = hp.ang2pix(256, np.deg2rad(90 - gal.b.deg), np.deg2rad(gal.l.deg))
    vals = kmap[pix].reshape(len(ra_c), len(OFFS), len(OFFS)) * 1e4
    with np.errstate(invalid="ignore"):
        return np.nanmean(vals, axis=0), np.isfinite(vals).sum(axis=0)
stack2d_out = {}
for g in ("lowz_north_inside14", "inside131", "outside542"):
    idx = GROUPS[g]
    real2, nfin = stack2d(b_ra[p673[idx]], b_dec[p673[idx]])
    entry = {"real_x1e4": real2.tolist(), "n_finite": nfin.tolist(),
             "offsets_deg": OFFS.tolist(),
             "orientation": "rows Dec offset -5..+5, cols RA offset (cosDec-corrected) -5..+5"}
    if g in ("lowz_north_inside14", "inside131"):
        # control 2D: per-stack mean over idx, then mean over 150 stacks
        stack_means = []
        for st in range(150):
            m2, _ = stack2d(p_ctrl_ra[st][idx], p_ctrl_dec[st][idx])
            stack_means.append(m2)
        ctrl2 = np.nanmean(np.array(stack_means), axis=0)
        entry["control_x1e4"] = ctrl2.tolist()
        entry["d_x1e4"] = (real2 - ctrl2).tolist()
    stack2d_out[g] = entry
    print("stack2d", g, "centre real", round(float(real2[5,5]),1), flush=True)
# plane fit to 14 d-map within |offset|<=3 deg
d2 = np.array(stack2d_out["lowz_north_inside14"]["d_x1e4"])
dxg, dyg = np.meshgrid(OFFS, OFFS)
sel = (np.abs(dxg) <= 3) & (np.abs(dyg) <= 3) & np.isfinite(d2)
X = np.column_stack([np.ones(sel.sum()), dxg[sel], dyg[sel]])
coef, *_ = np.linalg.lstsq(X, d2[sel], rcond=None)
# radial gradient from fixed-angle profile (14)
fc = np.array([0.125, 0.375, 0.75, 1.25, 1.75, 2.5, 4.0, 6.5])
fd = np.array(prof_fixed["lowz_north_inside14"]["d_x1e4"])
gradient = {"plane_fit_d14_within3deg": {"const_x1e4": float(coef[0]),
            "d_dra_x1e4_per_deg": float(coef[1]), "d_ddec_x1e4_per_deg": float(coef[2])},
            "radial_gradient_fixed14_x1e4_per_deg":
                (np.diff(fd) / np.diff(fc)).tolist(),
            "radial_band_centres_deg": fc.tolist()}
# (ii) azimuth centre-shifts: 8 directions, radius 2 deg
AZ_EDGES = [0, .5, 1, 2]
azimuth = {}
for k in range(8):
    ang = np.deg2rad(45 * k)
    dra, ddec = 2 * np.cos(ang), 2 * np.sin(ang)
    lon_s, lat_s = shifted_lonlat(b_ra[p673], b_dec[p673], dra, ddec)
    real_bm, vc, tc = measure_gen(lon_s, lat_s, np.ones(673),
                                  np.stack([k_planck, inj_boss]), valid_p, AZ_EDGES)
    ctrl_bms = []
    for st in range(150):
        clon, clat = shifted_lonlat(p_ctrl_ra[st], p_ctrl_dec[st], dra, ddec)
        ctrl_bms.append(measure_gen(clon, clat, np.ones(673),
                                    np.stack([k_planck, inj_boss]), valid_p, AZ_EDGES)[0])
    ctrl_bms = np.array(ctrl_bms)
    azimuth[f"az{45*k}deg"] = {g: stack_stats(real_bm, ctrl_bms, vc, tc, GROUPS[g])
                               for g in ("lowz_north_inside14", "inside131")}
    print("azimuth", 45*k, "d14", [round(x,1) for x in azimuth[f"az{45*k}deg"]["lowz_north_inside14"]["d_x1e4"]], flush=True)
chatgpt_additions = {
  "adopted": ["2D stacked kappa map (14/131/542 real; 14/131 control+d)",
              "radial gradient + 2D plane fit",
              "azimuth centre-shifts 8 directions radius 2deg",
              "l-split on full-sky alm before mask (already Muse design: alm filtered, then common mask applied in measurement)"],
  "stack2d": stack2d_out, "gradient": gradient,
  "azimuth_shifts_radius2deg": azimuth, "azimuth_edges_deg": AZ_EDGES}

result = {"round": "v200", "timestamp_jst": now_jst(),
    "label": "exploratory/post-hoc; frozen v191 no-judgement unchanged; descriptive only",
    "design_file": "v200_design.md", "design_sha256": DESIGN_SHA,
    "design_drive_id": DESIGN_DRIVE_ID,
    "theta_edges": THETA_EDGES, "fixed_edges_deg": FIXED_EDGES,
    "shift_edges_deg": SHIFT_EDGES,
    "profile_theta": prof_theta, "profile_fixed_deg": prof_fixed,
    "validation_vs_v199": validation,
    "centre_shifts": shifts, "shift_reference_unshifted": prof_shift_ref,
    "low_l_split": low_l, "low_l_component_sum_check": low_l_check,
    "chatgpt_design_additions": chatgpt_additions,
    "cache": {"used": False},
    "warnings": ["exploratory/post-hoc; 14-void subset selected after seeing results",
                 "descriptive only; no significance conversion",
                 "RA shifts are plain RA offsets (no cosDec correction), Dec clipped",
                 "'real side' includes local kappa at void positions",
                 "far bands overlap neighbouring voids/structures; not independent",
                 "v200 closes index band v151-v200"]}
(BH / "v200_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))

def tbl(prof, edges, unit):
    lines = [f"| 帯 ({unit}) | d14 | d131 | d542 | real14 | ctrl14 | t14 | 被覆14 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for i in range(len(edges) - 1):
        a, b, c = (prof[g] for g in ("lowz_north_inside14", "inside131", "outside542"))
        lines.append(f"| {edges[i]}–{edges[i+1]} | {a['d_x1e4'][i]:.1f} | {b['d_x1e4'][i]:.1f} | "
                     f"{c['d_x1e4'][i]:.1f} | {a['real_x1e4'][i]:.1f} | {a['control_x1e4'][i]:.1f} | "
                     f"{a['t_x1e4'][i]:.1f} | {a['coverage_mean'][i]:.3f} |")
    return lines
md = ["# v200 周辺κの広がり・中心ずらし・低l分離（探索的・事後、2026-12-23）", "",
      "凍結v191無判定は不変。記述のみ、有意度に換算しない。単位 ×10⁻⁴。",
      f"設計 `v200_design.md` sha256 `{DESIGN_SHA}` を計算前に単独先行共有（Drive id {DESIGN_DRIVE_ID}）。",
      f"v199照合: 14件d帯0–6の差 max {max(abs(x) for x in validation['diff_x1e4']):.3f}。", "",
      "## 拡張プロファイル（θ倍率）", ""] + tbl(prof_theta, THETA_EDGES, "θ") + \
     ["", "## 固定角度プロファイル", ""] + tbl(prof_fixed, FIXED_EDGES, "°") + \
     ["", "## 中心ずらし（14件、固定角度帯 d / real）", "",
      "| ずらし | " + " | ".join(f"{SHIFT_EDGES[i]}–{SHIFT_EDGES[i+1]}°" for i in range(len(SHIFT_EDGES)-1)) + " |",
      "|---|" + "---:|" * (len(SHIFT_EDGES)-1)]
ref = prof_shift_ref["lowz_north_inside14"]
md.append("| なし d | " + " | ".join(f"{x:.1f}" for x in ref["d_x1e4"]) + " |")
md.append("| なし real | " + " | ".join(f"{x:.1f}" for x in ref["real_x1e4"]) + " |")
for name, sh in shifts.items():
    a = sh["lowz_north_inside14"]
    md.append(f"| {name} d | " + " | ".join(f"{x:.1f}" for x in a["d_x1e4"]) + " |")
    md.append(f"| {name} real | " + " | ".join(f"{x:.1f}" for x in a["real_x1e4"]) + " |")
md += ["", "## 低l分離（14件 d、θ帯）", "",
       "| 成分 | " + " | ".join(f"{THETA_EDGES[i]}–{THETA_EDGES[i+1]}" for i in range(len(THETA_EDGES)-1)) + " |",
       "|---|" + "---:|" * (len(THETA_EDGES)-1)]
for name, prof in low_l.items():
    md.append(f"| {name} | " + " | ".join(f"{x:.1f}" for x in prof["lowz_north_inside14"]["d_x1e4"]) + " |")
md.append("| 全体 | " + " | ".join(f"{x:.1f}" for x in prof_theta["lowz_north_inside14"]["d_x1e4"]) + " |")

md += ["", "## ChatGPT設計の追加採用分（Muse設計が主）", "",
       "採用: 2Dスタックκマップ（14/131/542 real、14/131 control・d）、放射勾配＋2D平面fit、"
       "方位中心ずらし8方向（半径2°）、l分離は全天almで分割してからマスク適用（Muse設計どおり）。",
       f"2D d14中心 {d2[5,5]:.1f}、平面fit（|offset|≤3°）const {coef[0]:.1f}、"
       f"勾配 RA {coef[1]:+.1f}/°、Dec {coef[2]:+.1f}/° ×10⁻⁴。",
       "方位ずらし d14（0–0.5°帯）: " + ", ".join(
           f"{k} {v['lowz_north_inside14']['d_x1e4'][0]:.0f}" for k, v in azimuth.items()) + "。"]
md += ["", "## 留保", ""] + [f"- {w}" for w in result["warnings"]]
(BH / "v200_checks.md").write_text("\n".join(md) + "\n")

manifest = {"round": "v200", "timestamp_jst": now_jst(),
    "script_sha256_at_start": SCRIPT_SHA_AT_START,
    "design_file": "v200_design.md", "design_sha256": DESIGN_SHA,
    "design_shared_alone_before_calculation": f"Drive AI共有 (id {DESIGN_DRIVE_ID})",
    "python": sys.version, "platform": platform.platform(),
    "numpy": np.__version__, "healpy": hp.__version__, "cache_used": False,
    "inputs": {str(p.relative_to(BH.parent)): sha(p) for p in [
        BH / "v200_checks.py", BH / "v200_design.md", BH / "v199_checks.json",
        BH / "boss_measure_kernel.c", BH / "boss_controls_v188.json",
        BH / "boss_prefix_design_v180.json",
        DATA / "boss_voids/mao2017_mrt.txt",
        DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits",
        DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits",
        DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz",
        DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz"]},
    "sample_id_sha256_planck673": sha_bytes(",".join(
        f"{sys673[i]}|{b_bid[p673[i]]}" for i in range(673)).encode()),
    "elapsed_s": round(time.time() - t0, 1)}
(BH / "v200_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
print("done", round(time.time() - t0), flush=True)
