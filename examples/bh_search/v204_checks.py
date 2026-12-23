#!/usr/bin/env python3
"""v204: galaxy z-split (foreground/same/background) vs kappa centre d.
Exploratory/post-hoc, user approved 2026-12-24. Design v204_design.md
shared alone to Drive before calculation. Frozen v191 unchanged.
Descriptive only; no significance conversion.
Weight: WEIGHT_SYSTOT*(WEIGHT_CP+WEIGHT_NOZ-1), no FKP; random weight 1.
Standard z ranges first: LOWZ 0.15-0.43, CMASS >0.43-0.70.
"""
from __future__ import annotations
import ctypes, hashlib, json, platform, subprocess, sys, tempfile, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.io import fits

t0 = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
SEED = 20261224
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 23), b""): h.update(c)
    return h.hexdigest()
def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def now_jst(): return datetime.now(timezone(timedelta(hours=9))).isoformat()
SCRIPT_SHA_AT_START = sha(Path(__file__).resolve())
DESIGN_SHA = sha(BH / "v204_design.md")
DESIGN_DRIVE_ID = "1Uixf95srX4T3C79PF3Wjud7MMir6w3ab"
print("start", now_jst(), "design", DESIGN_SHA[:12], flush=True)

# ---- cosmology / theta (v202 identical) ----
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
print("maps", round(time.time()-t0, 1), flush=True)

# ---- C kernel (v202 identical) ----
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
        cpath = Path(tempfile.gettempdir()) / f"v204_kernel_{nb}.c"
        spath = Path(tempfile.gettempdir()) / f"v204_kernel_{nb}.so"
        cpath.write_text(src)
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(cpath), "-o", str(spath)], check=True)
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
    bm = np.empty((n, 2, nb)); vc = np.empty((n, nb)); tc = np.empty((n, nb))
    pixbuf = np.empty(900000, dtype=np.int64); bandbuf = np.empty(900000, dtype=np.int32)
    er = np.deg2rad(edges)
    for i in range(n):
        c = hp.ang2vec(np.deg2rad(90-lats[i]), np.deg2rad(lons[i]))
        ce = np.ascontiguousarray(np.cos(er[1:]*ths[i]))
        b = np.empty(2*nb); v = np.empty(nb); t = np.empty(nb)
        lib.measure(float(c[0]), float(c[1]), float(c[2]), ce.ctypes.data,
                    VEC256C.ctypes.data, MAPS.ctypes.data, VALID.ctypes.data,
                    RING_START.ctypes.data, RING_Z.ctypes.data,
                    RING_PHI0.ctypes.data, RING_DPHI.ctypes.data, NRING,
                    b.ctypes.data, v.ctypes.data, t.ctypes.data,
                    pixbuf.ctypes.data, bandbuf.ctypes.data)
        bm[i] = b.reshape(2, nb); vc[i] = v; tc[i] = t
    return bm, vc, tc

p673 = np.array([key[(e.rsplit("|", 1)[0], int(e.rsplit("|", 1)[1]))]
                 for e in ctrl188["planck673_injection_reference"]["void_ids"]])
p_ctrl_lon = np.array(ctrl188["planck673_injection_reference"]["stacks_gal_lon_deg"])
p_ctrl_lat = np.array(ctrl188["planck673_injection_reference"]["stacks_gal_lat_deg"])
sys673 = b_sample[p673]; inside = ACT253m[p673]
assert inside.sum() == 131
idx14 = np.where(inside & (sys673 == "LOWZ North"))[0]
idx131 = np.where(inside)[0]
idx117 = np.array([i for i in idx131 if i not in set(idx14.tolist())])
idx542 = np.where(~inside)[0]
assert len(idx14) == 14 and len(idx117) == 117
GROUPS = {"lowz_north_inside14": idx14, "inside_remaining117": idx117,
          "inside131": idx131, "outside542": idx542}
print("groups", {g: len(i) for g, i in GROUPS.items()}, flush=True)

THETA_EDGES = [0, .125, .25, .375, .5, 1.0, 1.4, 1.8]
real_bm, vc, tc = measure_gen(b_lon[p673], b_lat[p673], b_theta[p673],
                              np.stack([k_planck, inj_boss]), valid_p, THETA_EDGES)
ctrl_bms = np.array([measure_gen(p_ctrl_lon[s], p_ctrl_lat[s], b_theta[p673],
                                 np.stack([k_planck, inj_boss]), valid_p, THETA_EDGES)[0]
                     for s in range(150)])
real0 = real_bm[:, 0, 0] * 1e4
with np.errstate(invalid="ignore"):
    ctrl0_per_void = np.nanmean(ctrl_bms[:, :, 0, 0] * 1e4, axis=0)
d0 = real0 - ctrl0_per_void
def stack_d_v202style(idx):
    r_ = np.nanmean(real_bm[idx, 0, :], axis=0) * 1e4
    with np.errstate(invalid="ignore"):
        c_ = np.nanmean(np.nanmean(ctrl_bms[:, idx, 0, :] * 1e4, axis=1), axis=0)
    return r_ - c_
kappa_check = {}
for g, idx in GROUPS.items():
    kappa_check[g] = {
        "d0_mean_pervoid_x1e4": float(np.nanmean(d0[idx])),
        "d0_mean_v202style_band0_x1e4": float(stack_d_v202style(idx)[0]),
        "real0_mean_x1e4": float(np.nanmean(real0[idx])),
        "ctrl0_mean_x1e4": float(np.nanmean(ctrl0_per_void[idx])),
        "n_finite_d0": int(np.isfinite(d0[idx]).sum())}
print("kappa", kappa_check, round(time.time()-t0, 1), flush=True)

# ---- galaxy / random catalogues ----
SYSTEMS = ["LOWZ North", "LOWZ South", "CMASS North", "CMASS South"]
ZRANGE = {"LOWZ": (0.15, 0.43, True), "CMASS": (0.43, 0.70, False)}  # lo inclusive?
def z_in_range(z, kind):
    lo, hi, lo_inc = ZRANGE[kind]
    return ((z >= lo) if lo_inc else (z > lo)) & (z <= hi)

def load_cat(path, kind, is_galaxy):
    # Streaming FITS binary-table reader (gzip): avoids loading whole
    # 32M-row random catalogue (OOM in astropy whole-table load).
    import gzip as _gz, re as _re
    fmt_map = {"D": ">f8", "E": ">f4", "J": ">i4", "K": ">i8",
               "I": ">i2", "B": "u1", "A": "S1", "L": "u1"}
    with _gz.open(path, "rb") as fh:
        def read_header():
            cards = {}
            while True:
                blk = fh.read(2880)
                assert len(blk) == 2880
                done = False
                for i in range(0, 2880, 80):
                    c = blk[i:i+80].decode("ascii", "replace")
                    if c.startswith("END"):
                        done = True
                    elif c[8:10] == "= ":
                        cards[c[:8].strip()] = c[10:].split("/")[0].strip().strip("'").strip()
                if done:
                    return cards
        hdr0 = read_header()
        # primary data size
        bitpix = int(hdr0.get("BITPIX", 8)); naxis = int(hdr0.get("NAXIS", 0))
        size = abs(bitpix)//8
        for i in range(1, naxis+1):
            size *= int(hdr0.get(f"NAXIS{i}", 0))
        if naxis == 0:
            size = 0
        if size:
            fh.seek(((size+2879)//2880)*2880, 1)
        hdr = read_header()
        rowbytes = int(hdr["NAXIS1"]); nrows = int(hdr["NAXIS2"])
        tfields = int(hdr["TFIELDS"])
        names, formats, offsets = [], [], []
        off = 0
        for i in range(1, tfields+1):
            name = hdr[f"TTYPE{i}"]; form = hdr[f"TFORM{i}"]
            m = _re.match(r"(\d*)([DEJKIBAL])", form)
            repeat = int(m.group(1) or 1); code = m.group(2)
            dt = np.dtype(fmt_map[code])
            names.append(name); formats.append((dt, (repeat,)) if repeat > 1 else dt)
            offsets.append(off); off += dt.itemsize*repeat
        assert off == rowbytes, (off, rowbytes)
        dtype = np.dtype({"names": names, "formats": formats,
                          "offsets": offsets, "itemsize": rowbytes})
        need_w = is_galaxy
        ra_l, dec_l, z_l, w_l = [], [], [], []
        n_total = 0
        remaining = nrows
        while remaining > 0:
            take = min(remaining, 1000000)
            buf = fh.read(take*rowbytes)
            assert len(buf) == take*rowbytes
            arr = np.frombuffer(buf, dtype=dtype)
            n_total += take; remaining -= take
            z = np.asarray(arr["Z"], dtype=np.float64)
            m = z_in_range(z, kind)
            if not m.any():
                continue
            ra_l.append(np.asarray(arr["RA"][m], dtype=np.float64))
            dec_l.append(np.asarray(arr["DEC"][m], dtype=np.float64))
            z_l.append(z[m])
            if need_w:
                w_l.append(np.asarray(arr["WEIGHT_SYSTOT"][m], dtype=np.float64)
                           * (np.asarray(arr["WEIGHT_CP"][m], dtype=np.float64)
                              + np.asarray(arr["WEIGHT_NOZ"][m], dtype=np.float64) - 1.0))
    ra = np.concatenate(ra_l); dec = np.concatenate(dec_l); z = np.concatenate(z_l)
    w = np.concatenate(w_l) if need_w else np.ones_like(z)
    m = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(w)
    ra, dec, z, w = ra[m], dec[m], z[m], w[m]
    order = np.argsort(dec)
    ra, dec, z, w = ra[order], dec[order], z[order], w[order]
    rar, decr = np.deg2rad(ra), np.deg2rad(dec)
    vec = np.stack([np.cos(decr)*np.cos(rar), np.cos(decr)*np.sin(rar),
                    np.sin(decr)], axis=1).astype(np.float32)
    return {"ra": ra, "dec": dec, "z": z.astype(np.float32), "w": w,
            "vec": vec, "n_std": int(len(z)), "n_total": int(n_total),
            "sum_w_std": float(w.sum())}

cats = {}  # metadata only; arrays loaded/counted/freed per system (memory)
for system in SYSTEMS:
    kind, hemi = system.split()
    gp = BH / f"boss_galaxy/galaxy_DR12v5_{kind}_{hemi}.fits.gz"
    rp = BH / f"boss_random/random0_DR12v5_{kind}_{hemi}.fits.gz"
    cats[system] = {"gal_path": gp, "rnd_path": rp}

RADII = ["r_0p5theta", "r_1theta", "r_1deg"]
BINS = ["foreground", "same_z", "background"]
# per void accumulators: [radius][bin] -> gal_w, gal_w2, rnd_n, expected(alpha*rnd)
nv = 673
acc = {r: {b: {"gal_w": np.zeros(nv), "gal_w2": np.zeros(nv),
               "rnd_n": np.zeros(nv), "expected": np.zeros(nv)}
           for b in BINS} for r in RADII}
# own-system only, main radius
acc_own = {b: {"gal_w": np.zeros(nv), "rnd_n": np.zeros(nv),
               "expected": np.zeros(nv)} for b in BINS}

void_ra, void_dec, void_z, void_th = b_ra[p673], b_dec[p673], b_z[p673], b_theta[p673]
void_vec = np.stack([np.cos(np.deg2rad(void_dec))*np.cos(np.deg2rad(void_ra)),
                     np.cos(np.deg2rad(void_dec))*np.sin(np.deg2rad(void_ra)),
                     np.sin(np.deg2rad(void_dec))], axis=1)

def count_in_cat(cat, is_galaxy, alpha, hemi_void_idx, own_system_of_void):
    dec_sorted = cat["dec"]; z = cat["z"]; w = cat["w"]; vec = cat["vec"]
    for vi in hemi_void_idx:
        radii_deg = np.array([0.5*void_th[vi], 1.0*void_th[vi], 1.0])
        rmax = radii_deg.max()
        lo = np.searchsorted(dec_sorted, void_dec[vi]-rmax)
        hi = np.searchsorted(dec_sorted, void_dec[vi]+rmax, side="right")
        if hi <= lo:
            continue
        dots = vec[lo:hi] @ void_vec[vi].astype(np.float32)
        zsl = z[lo:hi]; wsl = w[lo:hi]
        zlo, zhi = void_z[vi]-0.05, void_z[vi]+0.05
        bin_id = np.where(zsl < zlo, 0, np.where(zsl <= zhi, 1, 2))
        for ri, rdeg in enumerate(radii_deg):
            sel = dots >= np.cos(np.deg2rad(rdeg))
            if not sel.any():
                continue
            bs = bin_id[sel]; ws = wsl[sel]
            for bi, bname in enumerate(BINS):
                mm = bs == bi
                if not mm.any():
                    continue
                a = acc[RADII[ri]][bname]
                if is_galaxy:
                    a["gal_w"][vi] += ws[mm].sum()
                    a["gal_w2"][vi] += (ws[mm]**2).sum()
                else:
                    nsel = float(mm.sum())
                    a["rnd_n"][vi] += nsel
                    a["expected"][vi] += alpha * nsel
                if ri == 1 and own_system_of_void[vi]:
                    ao = acc_own[bname]
                    if is_galaxy:
                        ao["gal_w"][vi] += ws[mm].sum()
                    else:
                        ao["rnd_n"][vi] += float(mm.sum())
                        ao["expected"][vi] += alpha * float(mm.sum())

import gc
for system in SYSTEMS:
    kind, hemi = system.split()
    hemi_idx = np.where(np.array([s.split()[1] for s in sys673]) == hemi)[0]
    own = (sys673 == system)
    gal = load_cat(cats[system]["gal_path"], kind, True)
    rnd = load_cat(cats[system]["rnd_path"], kind, False)
    alpha = gal["sum_w_std"] / rnd["n_std"]
    cats[system].update({"alpha": alpha,
        "gal_meta": {k: gal[k] for k in ("n_std", "n_total", "sum_w_std")},
        "rnd_meta": {k: rnd[k] for k in ("n_std", "n_total", "sum_w_std")}})
    print(system, "gal_std", gal["n_std"], "rnd_std", rnd["n_std"],
          "alpha", alpha, round(time.time()-t0, 1), flush=True)
    count_in_cat(gal, True, alpha, hemi_idx, own)
    print(system, "gal counted", round(time.time()-t0, 1), flush=True)
    del gal; gc.collect()
    count_in_cat(rnd, False, alpha, hemi_idx, own)
    print(system, "rnd counted", round(time.time()-t0, 1), flush=True)
    del rnd; gc.collect()

def delta_of(a):
    exp = a["expected"]
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(exp > 0, (a["gal_w"]-exp)/np.where(exp > 0, exp, 1.0), np.nan)
    return d

deltas = {r: {b: delta_of(acc[r][b]) for b in BINS} for r in RADII}
deltas_own = {b: delta_of(acc_own[b]) for b in BINS}

def summ(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"n": 0}
    return {"n": int(len(a)), "mean": float(a.mean()),
            "median": float(np.median(a)),
            "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max())}

def corr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return {"n": int(m.sum())}
    xx, yy = x[m], y[m]
    pear = float(np.corrcoef(xx, yy)[0, 1])
    rx = np.argsort(np.argsort(xx)).astype(float)
    ry = np.argsort(np.argsort(yy)).astype(float)
    spear = float(np.corrcoef(rx, ry)[0, 1])
    # descriptive slope of d0 per unit delta
    slope = float(np.polyfit(yy, xx, 1)[0]) if np.std(yy) > 0 else float("nan")
    return {"n": int(m.sum()), "pearson_r": pear, "spearman_r": spear,
            "slope_d0_per_delta_x1e4": slope}

group_stats = {}
for r in RADII:
    group_stats[r] = {}
    for b in BINS:
        group_stats[r][b] = {}
        for g, idx in GROUPS.items():
            a = acc[r][b]
            eff = np.where(a["gal_w2"][idx] > 0,
                           a["gal_w"][idx]**2/np.where(a["gal_w2"][idx] > 0,
                                                        a["gal_w2"][idx], 1.0), 0.0)
            group_stats[r][b][g] = {
                "delta": summ(deltas[r][b][idx]),
                "gal_w_mean": float(a["gal_w"][idx].mean()),
                "expected_mean": float(a["expected"][idx].mean()),
                "rnd_n_mean": float(a["rnd_n"][idx].mean()),
                "effective_gal_n_mean": float(eff.mean()),
                "n_delta_undefined": int((~np.isfinite(deltas[r][b][idx])).sum())}
own_stats = {b: {g: {"delta": summ(deltas_own[b][idx]),
                     "expected_mean": float(acc_own[b]["expected"][idx].mean())}
                 for g, idx in GROUPS.items()} for b in BINS}

correlations = {}
for r in RADII:
    correlations[r] = {}
    for b in BINS:
        correlations[r][b] = {
            "all673": corr(d0, deltas[r][b]),
            "inside131": corr(d0[idx131], deltas[r][b][idx131]),
            "outside542": corr(d0[idx542], deltas[r][b][idx542]),
            "lowz14": corr(d0[idx14], deltas[r][b][idx14])}
correlations["own_system_r1theta"] = {
    b: {"all673": corr(d0, deltas_own[b]),
        "inside131": corr(d0[idx131], deltas_own[b][idx131]),
        "outside542": corr(d0[idx542], deltas_own[b][idx542])} for b in BINS}

def obs_width(zv, bname):
    lo_all, hi_all = 0.15, 0.70
    if bname == "foreground":
        lo, hi = lo_all, min(zv-0.05, hi_all)
    elif bname == "same_z":
        lo, hi = max(zv-0.05, lo_all), min(zv+0.05, hi_all)
    else:
        lo, hi = max(zv+0.05, lo_all), hi_all
    return max(0.0, hi-lo)

per_void = []
for i in range(nv):
    rec = {"system": str(sys673[i]), "void_id": int(b_bid[p673[i]]),
           "ra_deg": float(void_ra[i]), "dec_deg": float(void_dec[i]),
           "z_void": float(void_z[i]), "radius_mpc_h": float(b_r[p673[i]]),
           "theta_deg": float(void_th[i]),
           "inside_act131": bool(inside[i]),
           "lowz_north_inside14": bool(i in set(idx14.tolist())),
           "real0_x1e4": float(real0[i]), "ctrl0_x1e4": float(ctrl0_per_void[i]),
           "d0_x1e4": float(d0[i]) if np.isfinite(d0[i]) else None}
    for b in BINS:
        rec[f"obs_z_width_{b}"] = obs_width(void_z[i], b)
        for r in RADII:
            a = acc[r][b]
            rec[f"{r}_{b}"] = {
                "delta": float(deltas[r][b][i]) if np.isfinite(deltas[r][b][i]) else None,
                "gal_w": float(a["gal_w"][i]), "expected": float(a["expected"][i]),
                "rnd_n": float(a["rnd_n"][i])}
        rec[f"own_r1theta_{b}_delta"] = (float(deltas_own[b][i])
                                         if np.isfinite(deltas_own[b][i]) else None)
    per_void.append(rec)

cat_info = {s: {"gal_n_total": cats[s]["gal_meta"]["n_total"],
                "gal_n_std_range": cats[s]["gal_meta"]["n_std"],
                "gal_sum_w_std": cats[s]["gal_meta"]["sum_w_std"],
                "rnd_n_total": cats[s]["rnd_meta"]["n_total"],
                "rnd_n_std_range": cats[s]["rnd_meta"]["n_std"],
                "alpha": cats[s]["alpha"]} for s in SYSTEMS}

result = {
    "round": "v204", "timestamp_jst": now_jst(),
    "label": "exploratory/post-hoc; frozen v191 unchanged; descriptive only",
    "design_file": "v204_design.md", "design_sha256": DESIGN_SHA,
    "design_drive_id": DESIGN_DRIVE_ID, "seed": SEED,
    "definitions": {
        "z_bins": "foreground z<z_void-0.05; same |dz|<=0.05; background z>z_void+0.05",
        "standard_z_ranges_first": "LOWZ 0.15<=z<=0.43; CMASS 0.43<z<=0.70",
        "galaxy_weight": "WEIGHT_SYSTOT*(WEIGHT_CP+WEIGHT_NOZ-1); no FKP",
        "random_weight": 1,
        "hemisphere_separation": "North voids use LOWZ+CMASS North; South use South",
        "delta": "(sum w_gal - sum_system alpha_system*rnd_n)/sum_system alpha_system*rnd_n",
        "alpha": "per system: sum w_gal std range / rnd count std range",
        "radii": "main 1theta; sensitivity 0.5theta and fixed 1deg",
        "d0": "Planck PR3 kappa theta band0 real minus nanmean of 150 control stacks, x1e4",
        "unobserved_z": "outside 0.15-0.70 not interpolated"},
    "catalogues": cat_info,
    "kappa_group_check_vs_v202": kappa_check,
    "group_delta_stats": group_stats,
    "own_system_r1theta_stats": own_stats,
    "correlations_d0_vs_delta": correlations,
    "per_void": per_void,
    "cache": "not used",
    "warnings": [
        "exploratory/post-hoc; 14-void subset selected after seeing results; 117 is remainder, not independent validation",
        "descriptive only; correlations not converted to significance/p",
        "galaxy density is biased tracer, not matter density",
        "z<0.15 and z>0.70 projection unobserved, not interpolated",
        "random0 only; selection function approximation",
        "kappa d0 is Planck map value, distinct from frozen ACT v191 judgement",
        "large-theta voids: 1theta aperture can be very large; see per-void theta"]}
(BH / "v204_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
print("json written", round(time.time()-t0, 1), flush=True)

# ---- markdown ----
def fmt(x, nd=3):
    return "nan" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"
md = ["# v204 銀河z分割（前景/同z/背景）とκ中心差分（探索的・事後、2026-12-24）", "",
      "凍結v191無判定は不変。記述のみ、有意度・p値に換算しない。κ単位 ×10⁻⁴。",
      f"設計 `v204_design.md` sha256 `{DESIGN_SHA}` を計算前に単独先行共有（Drive id {DESIGN_DRIVE_ID}）。", "",
      "## 定義（固定）",
      "- 標準z範囲を先に適用: LOWZ 0.15–0.43 / CMASS 0.43超–0.70。範囲外は未観測として補間しない。",
      "- 重み w=WEIGHT_SYSTOT×(WEIGHT_CP+WEIGHT_NOZ−1)、FKPなし。ランダム重み1。",
      "- North/South分離（NorthボイドはLOWZ+CMASS North、SouthはSouth）。",
      "- 前景 z<z_void−0.05 / 同z |Δz|≤0.05 / 背景 z>z_void+0.05。主半径1θ、感度0.5θ・固定1°。",
      "- δ=(Σw_gal−Σα·rnd_n)/Σα·rnd_n、αは系統別（標準範囲内 Σw_gal/ランダム件数）。", "",
      "## カタログ（標準範囲内）", "",
      "| 系統 | 銀河件数 | Σw | ランダム件数 | α |", "|---|---:|---:|---:|---:|"]
for s in SYSTEMS:
    c = cat_info[s]
    md.append(f"| {s} | {c['gal_n_std_range']:,} | {c['gal_sum_w_std']:.1f} | "
              f"{c['rnd_n_std_range']:,} | {c['alpha']:.5f} |")
md += ["", "## κ中心差分 d0 群平均（v202照合）", "",
       "| 群 | ボイド別平均 | v202方式帯0 |", "|---|---:|---:|"]
for g in GROUPS:
    k = kappa_check[g]
    md.append(f"| {g} | {k['d0_mean_pervoid_x1e4']:.1f} | {k['d0_mean_v202style_band0_x1e4']:.1f} |")
for r, rlab in [("r_1theta", "主半径 1θ"), ("r_0p5theta", "感度 0.5θ"), ("r_1deg", "感度 固定1°")]:
    md += ["", f"## δ 群平均・中央値（{rlab}）", "",
           "| ビン | 14件 平均/中央値 | 残り117件 | 内側131件 | 外側542件 | 14件期待値平均 | 117件期待値平均 |",
           "|---|---|---|---|---|---:|---:|"]
    for b in BINS:
        cells = []
        for g in GROUPS:
            s = group_stats[r][b][g]["delta"]
            cells.append(f"{fmt(s.get('mean'))}/{fmt(s.get('median'))}")
        md.append(f"| {b} | " + " | ".join(cells) +
                  f" | {group_stats[r][b]['lowz_north_inside14']['expected_mean']:.1f} "
                  f"| {group_stats[r][b]['inside_remaining117']['expected_mean']:.1f} |")
    md += ["", f"### d0 と δ の相関（{rlab}、Pearson/Spearman）", "",
           "| ビン | 全673 | 内側131 | 外側542 | 14件内 |", "|---|---|---|---|---|"]
    for b in BINS:
        cells = []
        for scope in ["all673", "inside131", "outside542", "lowz14"]:
            c = correlations[r][b][scope]
            cells.append(f"{fmt(c.get('pearson_r'),2)}/{fmt(c.get('spearman_r'),2)} (n={c.get('n')})")
        md.append(f"| {b} | " + " | ".join(cells) + " |")
md += ["", "## 自系統のみ（1θ、感度）δ平均/中央値", "",
       "| ビン | 14件 | 残り117件 | 内側131件 | 外側542件 |", "|---|---|---|---|---|"]
for b in BINS:
    cells = [f"{fmt(own_stats[b][g]['delta'].get('mean'))}/{fmt(own_stats[b][g]['delta'].get('median'))}"
             for g in GROUPS]
    md.append(f"| {b} | " + " | ".join(cells) + " |")
md += ["", "## 留保", ""] + [f"- {w}" for w in result["warnings"]]
(BH / "v204_checks.md").write_text("\n".join(md) + "\n")

inputs = [BH / "v204_checks.py", BH / "v204_design.md",
          BH / "boss_measure_kernel.c", BH / "boss_controls_v188.json",
          BH / "boss_prefix_design_v180.json",
          DATA / "boss_voids/mao2017_mrt.txt",
          DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits",
          DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits",
          DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz",
          DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz"]
for s in SYSTEMS:
    inputs += [cats[s]["gal_path"], cats[s]["rnd_path"]]
manifest = {"round": "v204", "timestamp_jst": now_jst(),
            "script_sha256_at_start": SCRIPT_SHA_AT_START,
            "design_file": "v204_design.md", "design_sha256": DESIGN_SHA,
            "design_shared_alone_before_calculation": f"Drive AI共有 (id {DESIGN_DRIVE_ID})",
            "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "healpy": hp.__version__,
            "cache_used": False, "seed": SEED,
            "inputs": {str(p.relative_to(BH.parent)): sha(p) for p in inputs},
            "sample_id_sha256_planck673": sha_bytes(",".join(
                f"{sys673[i]}|{b_bid[p673[i]]}" for i in range(673)).encode()),
            "elapsed_s": round(time.time()-t0, 1)}
(BH / "v204_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
print("done", round(time.time()-t0), flush=True)
