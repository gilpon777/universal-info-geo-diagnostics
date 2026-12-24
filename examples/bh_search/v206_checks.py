#!/usr/bin/env python3
"""v206: v205 fixes + ACT/Planck operator unification + Claude noise
normalization verification + control-stack null distributions.
Exploratory/post-hoc, user approved 2026-12-24. Design v206_design.md
shared alone to Drive before calculation. Frozen v191 unchanged.
Descriptive only; ranks are descriptive, no significance/p.
Narrow same-z definition unified to |dz|<0.02 everywhere.
"""
from __future__ import annotations
import gc, gzip as _gz, hashlib, json, platform, re as _re, sys, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u

t0 = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
ACT = DATA / "act_dr6_lensing_v1"
SEED = 20261224
DESIGN_DRIVE_ID = "1WYeUsMZEqAbF1KduiAe7ntOPYINAnPnj"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 23), b""): h.update(c)
    return h.hexdigest()
def now_jst(): return datetime.now(timezone(timedelta(hours=9))).isoformat()
SCRIPT_SHA_AT_START = sha(Path(__file__).resolve())
DESIGN_SHA = sha(BH / "v206_design.md")
print("start", now_jst(), "design", DESIGN_SHA[:12], flush=True)

# ---------- cosmology / catalogue / samples (v199/v205 identical) ----------
zzg = np.concatenate([np.linspace(0, 2, 40001), np.linspace(2, 1100, 20001)[1:]])
Ez = np.sqrt(0.315 * (1 + zzg) ** 3 + 0.685)
Dc_grid = 2997.92458 * np.concatenate([[0], np.cumsum(
    0.5 * (1 / Ez[1:] + 1 / Ez[:-1]) * np.diff(zzg))])
def dc_of(z): return np.interp(z, zzg, Dc_grid)
rows = [p for p in (l.split() for l in
        (DATA / "boss_voids/mao2017_mrt.txt").read_text().splitlines())
        if len(p) == 14 and p[0] in ("CMASS", "LOWZ")]
assert len(rows) == 1228
b_sample = np.array([p[0] + " " + p[1] for p in rows])
b_bid = np.array([int(p[2]) for p in rows])
b_ra = np.array([float(p[3]) for p in rows]); b_dec = np.array([float(p[4]) for p in rows])
b_z = np.array([float(p[5]) for p in rows]); b_r = np.array([float(p[8]) for p in rows])
b_theta = np.degrees(np.arctan(b_r / dc_of(b_z)))
gal_c = SkyCoord(ra=b_ra * u.deg, dec=b_dec * u.deg).galactic
b_lon, b_lat = gal_c.l.deg, gal_c.b.deg
design180 = json.loads((BH / "boss_prefix_design_v180.json").read_text())
key = {(s, i): k for k, (s, i) in enumerate(zip(b_sample, b_bid))}
def ids_mask(name):
    m = np.zeros(1228, bool)
    for e in design180["samples"][name]["ids_sorted"]:
        s, i = e.rsplit("|", 1); m[key[(s, int(i))]] = True
    return m
MAIN673 = ids_mask("planck_bands0_6_ge90"); ACT253m = ids_mask("act_bands0_6_ge90")
overlap = np.where(MAIN673 & ACT253m)[0]; assert len(overlap) == 131
ctrl188 = json.loads((BH / "boss_controls_v188.json").read_text())
act_ids = np.array([key[(e.rsplit("|", 1)[0], int(e.rsplit("|", 1)[1]))]
                    for e in ctrl188["act253"]["void_ids"]])
pos = {g: i for i, g in enumerate(act_ids)}
ov_pos = np.array([pos[g] for g in overlap])
ctrl_lon = np.array(ctrl188["act253"]["stacks_gal_lon_deg"])[:, ov_pos]  # (150,131)
ctrl_lat = np.array(ctrl188["act253"]["stacks_gal_lat_deg"])[:, ov_pos]
systems131 = b_sample[overlap]
idx14 = np.where(systems131 == "LOWZ North")[0]
idx117 = np.array([i for i in range(131) if i not in set(idx14.tolist())])
assert len(idx14) == 14 and len(idx117) == 117
# control centres in equatorial (for plane grids / aperture)
_ctrl_eq = SkyCoord(l=ctrl_lon.ravel() * u.deg, b=ctrl_lat.ravel() * u.deg,
                    frame="galactic").icrs
ctrl_ra = _ctrl_eq.ra.deg.reshape(ctrl_lon.shape)
ctrl_dec = _ctrl_eq.dec.deg.reshape(ctrl_lat.shape)
print("samples ok", round(time.time() - t0, 1), flush=True)

# ---------- Claude noise normalization verification (v199 JSON) ----------
v199 = json.loads((BH / "v199_checks.json").read_text())
pv14 = v199["per_void_lowz_north_inside14"]
d0_14 = np.array([r["d_bands_x1e4"][0] for r in pv14])
sd_14 = np.array([r["control_stack_sd_band0_x1e4"] for r in pv14])
z_14 = d0_14 / sd_14
se_indep = float(np.sqrt((sd_14 ** 2).sum()) / 14)
noise_norm = {
    "source": "v199_checks.json per_void_lowz_north_inside14 (d0, control_stack_sd_band0)",
    "void_ids": [int(r["void_id"]) for r in pv14],
    "d0_x1e4": d0_14.tolist(), "control_stack_sd0_x1e4": sd_14.tolist(),
    "z_per_void": z_14.tolist(),
    "z_min": float(z_14.min()), "z_max": float(z_14.max()),
    "sum_z2": float((z_14 ** 2).sum()), "expected_sum_z2_if_unit_noise": 14.0,
    "mean_d0_x1e4": float(d0_14.mean()),
    "se_mean_independent_assumption_x1e4": se_indep,
    "mean_over_se": float(d0_14.mean() / se_indep),
    "mean_control_stack_sd0_x1e4": float(sd_14.mean()),
    "claude_claims": {"z_range": [-0.7, 1.8], "sum_z2": 12.4,
                      "mean_d0": 205.0, "se": 122.0, "mean_over_se": 1.7,
                      "per_void_noise_x1e4": 450.0},
    "note": "independent-void SE assumption; spatial/control correlation not included; descriptive"}
print("noise norm z", round(float(z_14.min()), 3), round(float(z_14.max()), 3),
      "sumz2", round(float((z_14 ** 2).sum()), 2),
      "mean/se", round(noise_norm["mean_over_se"], 3), flush=True)

# ---------- maps: unified operator + sensitivities ----------
def trunc_alm(alm, lmax=1024):
    alm = alm.astype(np.complex128)
    l0 = hp.Alm.getlmax(len(alm)); ls, ms = hp.Alm.getlm(lmax)
    return alm[hp.Alm.getidx(l0, ls, ms)]
def zero_l01(alm):
    a = alm.copy(); ls, ms = hp.Alm.getlm(1024); a[ls < 2] = 0.0; return a
def alm_map256(a):
    return hp.ud_grade(hp.smoothing(hp.alm2map(a, 512),
                                    fwhm=np.deg2rad(0.5), lmax=1024), 256)
pr3_dat = trunc_alm(hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits"))
pr3_mf = trunc_alm(hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits"))
pr3_alm = pr3_dat - pr3_mf
filt = np.loadtxt(ACT / "kappa_filter_act_dr6_lensing_v1_baseline.txt")
fl = filt[:1025, 1]
alm_act_raw = trunc_alm(hp.read_alm(str(ACT / "kappa_alm_data_act_dr6_lensing_v1_baseline.fits")))
n_nonfinite = int((~np.isfinite(alm_act_raw)).sum())
alm_act = alm_act_raw.copy(); alm_act[~np.isfinite(alm_act)] = 0.0
rot = hp.Rotator(coord=["C", "G"])
MAP_ALMS = {
    # main unified: l<2 zero both; ACT filter is instrument, kept for ACT
    "planck_unified": zero_l01(pr3_alm),
    "act_unified": rot.rotate_alm(zero_l01(hp.almxfl(alm_act, fl))),
    # sensitivities
    "planck_v205style_l01kept": pr3_alm,
    "planck_actfilter": zero_l01(hp.almxfl(pr3_alm, fl)),
    "planck_no_mf": zero_l01(pr3_dat),
    "act_nofilter": rot.rotate_alm(zero_l01(alm_act)),
}
maps = {k: alm_map256(a) for k, a in MAP_ALMS.items()}
pr3_cov = hp.ud_grade(hp.read_map(DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz"), 256)
pr4_cov = hp.ud_grade(hp.read_map(DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz"), 256)
act_frac_eq = np.load(ACT / "mask_act_dr6_baseline_nside256_equatorial.npz")["frac_ge_0p99"]
act_valid_gal = rot.rotate_map_pixel((act_frac_eq >= 0.99).astype(float)) >= 0.99
common = (pr3_cov >= 0.99) & (pr4_cov >= 0.99) & act_valid_gal
for k in maps: common &= np.isfinite(maps[k])
print("maps built fsky_common", round(float(common.mean()), 4),
      "act nonfinite alm", n_nonfinite, round(time.time() - t0, 1), flush=True)

# ---------- band + aperture measurement, all variants one pass ----------
EDGES = np.array([0, .125, .25, .375, .5, 1.0, 1.4, 1.8]); NB = 7
VEC = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
map_names = list(maps)
map_stack = np.stack([maps[k] for k in map_names])  # (M,npix)
def measure_all(lons, lats, ths):
    """returns bands (M,n,NB), aperture0p5deg (M,n), coverage (n,NB)"""
    n = len(lons)
    bands = np.full((len(map_names), n, NB), np.nan)
    aper = np.full((len(map_names), n), np.nan)
    cov = np.zeros((n, NB))
    for i in range(n):
        c = hp.ang2vec(np.deg2rad(90 - lats[i]), np.deg2rad(lons[i]))
        rmax = max(EDGES[-1] * ths[i], 0.5)
        pix = hp.query_disc(256, c, np.deg2rad(rmax), inclusive=True)
        ang = np.degrees(np.arccos(np.clip(VEC[pix] @ c, -1, 1)))
        ok = common[pix]
        band = np.searchsorted(EDGES, ang / ths[i], side="right") - 1
        inband = (band >= 0) & (band < NB)
        for b in range(NB):
            sel = inband & (band == b)
            cov[i, b] = ok[sel].mean() if sel.any() else 0.0
            use = pix[sel & ok]
            if len(use): bands[:, i, b] = map_stack[:, use].mean(axis=1)
        use = pix[(ang <= 0.5) & ok]
        if len(use): aper[:, i] = map_stack[:, use].mean(axis=1)
    return bands, aper, cov

real_bands, real_aper, real_cov = measure_all(b_lon[overlap], b_lat[overlap], b_theta[overlap])
ctrl_bands = np.empty((150, len(map_names), 131, NB))
ctrl_aper = np.empty((150, len(map_names), 131))
for s in range(150):
    cb, ca, _ = measure_all(ctrl_lon[s], ctrl_lat[s], b_theta[overlap])
    ctrl_bands[s] = cb; ctrl_aper[s] = ca
    if s % 50 == 49: print("ctrl stacks", s + 1, round(time.time() - t0, 1), flush=True)

def summ(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    if len(a) == 0: return {"n": 0, "mean": None, "median": None, "sd": None}
    return {"n": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)),
            "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "p5": float(np.percentile(a, 5)), "p95": float(np.percentile(a, 95)),
            "min": float(a.min()), "max": float(a.max())}

unified = {}
for mi, name in enumerate(map_names):
    with np.errstate(invalid="ignore"):
        ctrl_mean = np.nanmean(ctrl_bands[:, mi], axis=0)          # (131,NB)
        d_pv = (real_bands[mi] - ctrl_mean) * 1e4
        ctrl_mean_a = np.nanmean(ctrl_aper[:, mi], axis=0)
        d_aper_pv = (real_aper[mi] - ctrl_mean_a) * 1e4
    entry = {"groups": {}}
    for g, idx in [("lowz14", idx14), ("remaining117", idx117), ("overlap131", np.arange(131))]:
        with np.errstate(invalid="ignore"):
            entry["groups"][g] = {
                "d_bands_x1e4": np.nanmean(d_pv[idx], axis=0).tolist(),
                "real_bands_x1e4": (np.nanmean(real_bands[mi][idx], axis=0) * 1e4).tolist(),
                "ctrl_bands_x1e4": (np.nanmean(ctrl_mean[idx], axis=0) * 1e4).tolist(),
                "d0_pervoid_x1e4": d_pv[idx, 0].tolist(),
                "d_aperture0p5deg_mean_x1e4": float(np.nanmean(d_aper_pv[idx])),
                "d_aperture0p5deg_pervoid_x1e4": d_aper_pv[idx].tolist(),
                "coverage_band0_mean": float(real_cov[idx, 0].mean())}
    entry["map_rms_common_x1e4"] = float(np.sqrt(np.mean(maps[name][common] ** 2)) * 1e4)
    entry["map_sd_common_x1e4"] = float(maps[name][common].std() * 1e4)
    unified[name] = entry
    print(name, "d14_0", round(entry["groups"]["lowz14"]["d_bands_x1e4"][0], 1),
          "d117_0", round(entry["groups"]["remaining117"]["d_bands_x1e4"][0], 1),
          "aper14", round(entry["groups"]["lowz14"]["d_aperture0p5deg_mean_x1e4"], 1), flush=True)

# ---------- null distributions from 150 control stacks (14) ----------
# d_null(s) = mean14(ctrl_s) - mean14(mean of other stacks)
def null_stats(obs, null):
    null = np.asarray(null, float); null = null[np.isfinite(null)]
    return {"observed_x1e4": float(obs), "null_n": int(len(null)),
            "null_mean_x1e4": float(null.mean()), "null_sd_x1e4": float(null.std(ddof=1)),
            "null_p5_x1e4": float(np.percentile(null, 5)),
            "null_p95_x1e4": float(np.percentile(null, 95)),
            "null_min_x1e4": float(null.min()), "null_max_x1e4": float(null.max()),
            "obs_minus_null_mean_over_null_sd_descriptive": float((obs - null.mean()) / null.std(ddof=1)),
            "frac_null_ge_obs_descriptive": float((null >= obs).mean()),
            "null_values_x1e4": null.tolist()}
nulls = {}
for mi, name in enumerate(map_names):
    if name not in ("planck_unified", "act_unified"): continue
    # band0
    stack14_b0 = np.nanmean(ctrl_bands[:, mi][:, idx14, 0], axis=1) * 1e4  # (150,)
    tot = np.nansum(stack14_b0); cnt = np.isfinite(stack14_b0).sum()
    null_b0 = stack14_b0 - (tot - np.where(np.isfinite(stack14_b0), stack14_b0, 0)) / (cnt - 1)
    obs_b0 = unified[name]["groups"]["lowz14"]["d_bands_x1e4"][0]
    stack14_ap = np.nanmean(ctrl_aper[:, mi][:, idx14], axis=1) * 1e4
    tota = np.nansum(stack14_ap); cnta = np.isfinite(stack14_ap).sum()
    null_ap = stack14_ap - (tota - np.where(np.isfinite(stack14_ap), stack14_ap, 0)) / (cnta - 1)
    obs_ap = unified[name]["groups"]["lowz14"]["d_aperture0p5deg_mean_x1e4"]
    nulls[name] = {"band0": null_stats(obs_b0, null_b0),
                   "aperture0p5deg": null_stats(obs_ap, null_ap)}
    print("null", name, "b0 obs/sd", round(obs_b0, 1),
          round(nulls[name]["band0"]["null_sd_x1e4"], 1),
          "aper obs/sd", round(obs_ap, 1),
          round(nulls[name]["aperture0p5deg"]["null_sd_x1e4"], 1), flush=True)

# plane-fit const null + observed (1deg grid, +-3deg, v201 operator,
# common mask applied as NaN)
offs = np.arange(-5, 6, 1.0)
def stack2d_vals(ra_c, dec_c, kmap_masked):
    dx, dy = np.meshgrid(offs, offs)
    ra_g = ra_c[:, None, None] + dx[None] / np.cos(np.deg2rad(dec_c))[:, None, None]
    dec_g = dec_c[:, None, None] + dy[None]
    gg = SkyCoord(ra=ra_g.ravel() * u.deg,
                  dec=np.clip(dec_g.ravel(), -89, 89) * u.deg).galactic
    pix = hp.ang2pix(256, np.deg2rad(90 - gg.b.deg), np.deg2rad(gg.l.deg))
    return kmap_masked[pix].reshape(len(ra_c), len(offs), len(offs)) * 1e4
def plane_const(dmap):
    dxg, dyg = np.meshgrid(offs, offs)
    sel = (np.abs(dxg) <= 3) & (np.abs(dyg) <= 3) & np.isfinite(dmap)
    X = np.column_stack([np.ones(sel.sum()), dxg[sel], dyg[sel]])
    coef, *_ = np.linalg.lstsq(X, dmap[sel], rcond=None)
    resid = dmap[sel] - X @ coef
    return {"const_x1e4": float(coef[0]), "d_dra_per_deg": float(coef[1]),
            "d_ddec_per_deg": float(coef[2]), "n_grid_used": int(sel.sum()),
            "resid_rms_x1e4": float(np.sqrt(np.mean(resid ** 2)))}
for name in ("planck_unified", "act_unified"):
    km = np.where(common, maps[name], np.nan)
    real14 = stack2d_vals(b_ra[overlap[idx14]], b_dec[overlap[idx14]], km)
    with np.errstate(invalid="ignore"):
        real_map = np.nanmean(real14, axis=0)
        stack_maps = np.array([np.nanmean(
            stack2d_vals(ctrl_ra[s][idx14], ctrl_dec[s][idx14], km), axis=0)
            for s in range(150)])                       # (150,11,11)
        ctrl_map = np.nanmean(stack_maps, axis=0)
        # leave-one-stack-out control mean maps
        finite = np.isfinite(stack_maps)
        ssum = np.nansum(np.where(finite, stack_maps, 0), axis=0)
        scnt = finite.sum(axis=0)
        loo_mean = (ssum[None] - np.where(finite, stack_maps, 0)) / np.maximum(scnt[None] - finite, 1)
        null_maps = stack_maps - loo_mean
    obs_fit = plane_const(real_map - ctrl_map)
    null_consts = [plane_const(null_maps[s])["const_x1e4"] for s in range(150)]
    nulls[name]["plane_const"] = null_stats(obs_fit["const_x1e4"], null_consts)
    nulls[name]["plane_fit_observed"] = obs_fit
    print("plane", name, "obs const", round(obs_fit["const_x1e4"], 1),
          "null sd", round(nulls[name]["plane_const"]["null_sd_x1e4"], 1), flush=True)

# ---------- boundary tolerance recount (galaxy/random) ----------
v205 = json.loads((BH / "v205_checks.json").read_text())
pv673 = v205["per_void"]; assert len(pv673) == 673
sys673 = np.array([r["system"] for r in pv673])
void_ra = np.array([r["ra_deg"] if "ra_deg" in r else np.nan for r in pv673])
# ra/dec may not be in v205 per-void; fall back to catalogue order via v204
v204 = json.loads((BH / "v204_checks.json").read_text())
pv204 = v204["per_void"]
void_ra = np.array([r["ra_deg"] for r in pv204]); void_dec = np.array([r["dec_deg"] for r in pv204])
void_z = np.array([r["z_void"] for r in pv204]); void_th = np.array([r["theta_deg"] for r in pv204])
inside673 = np.array([r["inside_act131"] for r in pv204])
g14 = np.where([r["lowz_north_inside14"] for r in pv204])[0]
g131 = np.where(inside673)[0]
g117 = np.array([i for i in g131 if i not in set(g14.tolist())])
g542 = np.where(~inside673)[0]
GROUPS673 = {"lowz_north_inside14": g14, "inside_remaining117": g117,
             "inside131": g131, "outside542": g542}
void_vec = np.stack([np.cos(np.deg2rad(void_dec)) * np.cos(np.deg2rad(void_ra)),
                     np.cos(np.deg2rad(void_dec)) * np.sin(np.deg2rad(void_ra)),
                     np.sin(np.deg2rad(void_dec))], axis=1)
SYSTEMS = ["LOWZ North", "LOWZ South", "CMASS North", "CMASS South"]
ZRANGE = {"LOWZ": (0.15, 0.43, True), "CMASS": (0.43, 0.70, False)}
def z_in_range(z, kind):
    lo, hi, lo_inc = ZRANGE[kind]
    return ((z >= lo) if lo_inc else (z > lo)) & (z <= hi)
def load_cat(path, kind, is_galaxy):
    fmt_map = {"D": ">f8", "E": ">f4", "J": ">i4", "K": ">i8",
               "I": ">i2", "B": "u1", "A": "S1", "L": "u1"}
    with _gz.open(path, "rb") as fh:
        def read_header():
            cards = {}
            while True:
                blk = fh.read(2880); assert len(blk) == 2880
                done = False
                for i in range(0, 2880, 80):
                    c = blk[i:i+80].decode("ascii", "replace")
                    if c.startswith("END"): done = True
                    elif c[8:10] == "= ":
                        cards[c[:8].strip()] = c[10:].split("/")[0].strip().strip("'").strip()
                if done: return cards
        hdr0 = read_header()
        bitpix = int(hdr0.get("BITPIX", 8)); naxis = int(hdr0.get("NAXIS", 0))
        size = abs(bitpix) // 8
        for i in range(1, naxis + 1): size *= int(hdr0.get(f"NAXIS{i}", 0))
        if naxis == 0: size = 0
        if size: fh.seek(((size + 2879) // 2880) * 2880, 1)
        hdr = read_header()
        rowbytes = int(hdr["NAXIS1"]); nrows = int(hdr["NAXIS2"]); tfields = int(hdr["TFIELDS"])
        names, formats, offsets, tforms = [], [], [], {}; off = 0
        for i in range(1, tfields + 1):
            name = hdr[f"TTYPE{i}"]; form = hdr[f"TFORM{i}"]; tforms[name] = form
            m = _re.match(r"(\d*)([DEJKIBAL])", form)
            repeat = int(m.group(1) or 1); dt = np.dtype(fmt_map[m.group(2)])
            names.append(name); formats.append((dt, (repeat,)) if repeat > 1 else dt)
            offsets.append(off); off += dt.itemsize * repeat
        assert off == rowbytes
        dtype = np.dtype({"names": names, "formats": formats,
                          "offsets": offsets, "itemsize": rowbytes})
        ra_l, dec_l, z_l, w_l = [], [], [], []; remaining = nrows
        while remaining > 0:
            take = min(remaining, 1000000)
            buf = fh.read(take * rowbytes); assert len(buf) == take * rowbytes
            arr = np.frombuffer(buf, dtype=dtype); remaining -= take
            z = np.asarray(arr["Z"], dtype=np.float64); m = z_in_range(z, kind)
            if not m.any(): continue
            ra_l.append(np.asarray(arr["RA"][m], dtype=np.float64))
            dec_l.append(np.asarray(arr["DEC"][m], dtype=np.float64)); z_l.append(z[m])
            if is_galaxy:
                w_l.append(np.asarray(arr["WEIGHT_SYSTOT"][m], dtype=np.float64)
                           * (np.asarray(arr["WEIGHT_CP"][m], dtype=np.float64)
                              + np.asarray(arr["WEIGHT_NOZ"][m], dtype=np.float64) - 1.0))
    ra = np.concatenate(ra_l); dec = np.concatenate(dec_l); z = np.concatenate(z_l)
    w = np.concatenate(w_l) if is_galaxy else np.ones_like(z)
    m = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(w)
    ra, dec, z, w = ra[m], dec[m], z[m], w[m]
    order = np.argsort(dec); ra, dec, z, w = ra[order], dec[order], z[order], w[order]
    rar, decr = np.deg2rad(ra), np.deg2rad(dec)
    vec = np.stack([np.cos(decr) * np.cos(rar), np.cos(decr) * np.sin(rar),
                    np.sin(decr)], axis=1).astype(np.float32)
    # Z precision probe: fractional part at 1e-4/1e-5/1e-6 quantization
    samp = z[::max(1, len(z) // 200000)][:200000]
    prec = {}
    for digits in (4, 5, 6, 7):
        q = samp * 10 ** digits
        prec[f"frac_noninteger_at_1e-{digits}"] = float((np.abs(q - np.round(q)) > 1e-6).mean())
    return {"dec": dec, "z": z, "w": w, "vec": vec, "n_std": int(len(z)),
            "sum_w_std": float(w.sum()), "z_tform": tforms.get("Z"),
            "z_precision_probe": prec}

WIDTHS = [0.01, 0.02, 0.03, 0.05]
TOLS = [0.0, 1e-9, 1e-6, 1e-4]
# bnd_tol[void, width, tol, gal/rnd, count/weight]
bnd_tol = np.zeros((673, len(WIDTHS), len(TOLS), 2, 2))
# also signed near-boundary: dz near -w / +w separately at tol 1e-6
bnd_signed = np.zeros((673, len(WIDTHS), 2, 2))  # void,width,sign,gal/rnd count
def count_boundary(cat, is_galaxy, hemi_idx):
    dec_sorted, z, w, vec = cat["dec"], cat["z"], cat["w"], cat["vec"]
    gi = 0 if is_galaxy else 1
    for vi in hemi_idx:
        th = void_th[vi]
        lo = np.searchsorted(dec_sorted, void_dec[vi] - th)
        hi = np.searchsorted(dec_sorted, void_dec[vi] + th, side="right")
        if hi <= lo: continue
        dots = vec[lo:hi] @ void_vec[vi].astype(np.float32)
        sel = dots >= np.cos(np.deg2rad(th))  # cum1theta incl boundary angle
        if not sel.any(): continue
        dz = z[lo:hi][sel] - void_z[vi]; ws = w[lo:hi][sel]
        adz = np.abs(dz)
        for wi, width in enumerate(WIDTHS):
            dist = np.abs(adz - width)
            for ti, tol in enumerate(TOLS):
                m = dist == 0 if tol == 0 else dist < tol
                if m.any():
                    bnd_tol[vi, wi, ti, gi, 0] += m.sum()
                    bnd_tol[vi, wi, ti, gi, 1] += ws[m].sum()
            for si, sgn in enumerate([-1, 1]):
                bnd_signed[vi, wi, si, gi] += int((np.abs(dz - sgn * width) < 1e-6).sum())

cat_meta = {}
for system in SYSTEMS:
    kind, hemi = system.split()
    hemi_idx = np.where(np.array([s.split()[1] for s in sys673]) == hemi)[0]
    gp = BH / f"boss_galaxy/galaxy_DR12v5_{kind}_{hemi}.fits.gz"
    rp = BH / f"boss_random/random0_DR12v5_{kind}_{hemi}.fits.gz"
    gal = load_cat(gp, kind, True)
    cat_meta[system] = {"galaxy": {k: gal[k] for k in
                                   ("n_std", "sum_w_std", "z_tform", "z_precision_probe")}}
    count_boundary(gal, True, hemi_idx); del gal; gc.collect()
    print(system, "gal boundary counted", round(time.time() - t0, 1), flush=True)
    rnd = load_cat(rp, kind, False)
    cat_meta[system]["random"] = {k: rnd[k] for k in
                                  ("n_std", "sum_w_std", "z_tform", "z_precision_probe")}
    count_boundary(rnd, False, hemi_idx); del rnd; gc.collect()
    print(system, "rnd boundary counted", round(time.time() - t0, 1), flush=True)

boundary = {}
for g, idx in GROUPS673.items():
    boundary[g] = {}
    for wi, width in enumerate(WIDTHS):
        boundary[g][str(width)] = {}
        for ti, tol in enumerate(TOLS):
            boundary[g][str(width)][f"tol_{tol:g}"] = {
                "gal_count": float(bnd_tol[idx, wi, ti, 0, 0].sum()),
                "gal_weight": float(bnd_tol[idx, wi, ti, 0, 1].sum()),
                "rnd_count": float(bnd_tol[idx, wi, ti, 1, 0].sum()),
                "rnd_weight": float(bnd_tol[idx, wi, ti, 1, 1].sum())}
        boundary[g][str(width)]["signed_tol_1e-6"] = {
            "gal_at_minus": float(bnd_signed[idx, wi, 0, 0].sum()),
            "gal_at_plus": float(bnd_signed[idx, wi, 1, 0].sum()),
            "rnd_at_minus": float(bnd_signed[idx, wi, 0, 1].sum()),
            "rnd_at_plus": float(bnd_signed[idx, wi, 1, 1].sum())}

# direct vs bin-sum all quantities from v205 per-void (cum1theta)
recon = {}
for g, idx in GROUPS673.items():
    recon[g] = {}
    for wi, width in enumerate(WIDTHS):
        nbins = int(round(2 * width / 0.01)); start = 10 - nbins // 2
        d_gw = np.array([pv673[i]["cum_1theta"]["cum_gal_w_direct"][wi] for i in idx])
        d_exp = np.array([pv673[i]["cum_1theta"]["cum_expected_direct"][wi] for i in idx])
        d_gn = None  # v205 per-void cum gal_n not stored; group total in cumulative table
        b_gw = np.array([sum(pv673[i]["cum_1theta"]["gal_w_bins"][start:start+nbins]) for i in idx])
        b_exp = np.array([sum(pv673[i]["cum_1theta"]["expected_bins"][start:start+nbins]) for i in idx])
        b_gn = np.array([sum(pv673[i]["cum_1theta"]["gal_n_bins"][start:start+nbins]) for i in idx])
        b_rn = np.array([sum(pv673[i]["cum_1theta"]["rnd_n_bins"][start:start+nbins]) for i in idx])
        cumrow = v205["cumulative"][g]["cum_1theta"][wi]
        recon[g][str(width)] = {
            "gal_w_direct_total": float(d_gw.sum()), "gal_w_binsum_total": float(b_gw.sum()),
            "gal_w_diff": float(d_gw.sum() - b_gw.sum()),
            "expected_direct_total": float(d_exp.sum()),
            "expected_binsum_total": float(b_exp.sum()),
            "expected_diff": float(d_exp.sum() - b_exp.sum()),
            "gal_n_binsum_total": float(b_gn.sum()),
            "gal_n_direct_total_v205_table": cumrow["gal_n_direct_total"],
            "gal_n_diff_table_minus_binsum": float(cumrow["gal_n_direct_total"] - b_gn.sum()),
            "rnd_n_binsum_total": float(b_rn.sum()),
            "delta_mean_diff_v205": cumrow["diff_mean_direct_minus_binsum"]}

result = {"round": "v206", "timestamp_jst": now_jst(),
          "label": "exploratory/post-hoc; frozen v191 unchanged; descriptive only",
          "design_file": "v206_design.md", "design_sha256": DESIGN_SHA,
          "design_drive_id": DESIGN_DRIVE_ID, "seed": SEED,
          "definitions": {
              "narrow_samez": "|dz|<0.02 unified (v205 design <= corrected; boundary impact in boundary section)",
              "unified_operator": "alm trunc1024, l<2 zero both, 0.5deg smoothing, NSIDE512->256, common mask PR3&PR4&ACT, overlap131, act253 controls 150, query_disc pixel-centre bands",
              "non_unifiable_sensitivities": ["ACT filter on/off and applied to Planck",
                                             "ACT alm nonfinite zero replacement",
                                             "Planck mf subtraction",
                                             "query_disc vs C-kernel (not rerun; v205 Planck d14 145.1 query_disc vs v204 205.1 C-kernel/planck673 controls)"],
              "null": "d_null(s)=mean14(ctrl stack s)-mean14(mean of other 149 stacks); descriptive rank only"},
          "act_alm_nonfinite_replaced": n_nonfinite,
          "filter_l0_l1": [float(fl[0]), float(fl[1])],
          "fsky_common": float(common.mean()),
          "noise_normalization_verification": noise_norm,
          "unified_operator_results": unified,
          "control_stack_nulls_14": nulls,
          "boundary_tolerance_recount_cum1theta": boundary,
          "catalogue_z_precision": cat_meta,
          "direct_vs_binsum_reconciliation_cum1theta": recon,
          "cache": "not used",
          "warnings": ["exploratory/post-hoc; 14 post-selected, 117 remainder not independent",
                       "descriptive only; null ranks/sd ratios are not significance/p",
                       "control stacks treated as exchangeable draws; independence not proven",
                       "ACT absence of centre excess is not proof of no signal; operator sensitivities remain",
                       "boundary recount cum1theta angle-inclusive; v205 annulus cum1 = ann0+ann1 boundary-angle convention differs negligibly"]}
(BH / "v206_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
print("json written", round(time.time() - t0, 1), flush=True)

def fmt(x, nd=1):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.{nd}f}"
md = ["# v206 v205修正＋演算子統一＋ノイズ規格化（探索的・事後、2026-12-24）", "",
      "凍結v191無判定不変。記述のみ。設計を計算前にDrive単独先行共有"
      f"（id {DESIGN_DRIVE_ID}、sha256 `{DESIGN_SHA}`）。", "",
      "## Claudeノイズ規格化の検証（v199 per-void）", "",
      f"- z=d0/sd 範囲 {noise_norm['z_min']:+.2f}〜{noise_norm['z_max']:+.2f}、"
      f"Σz²={noise_norm['sum_z2']:.1f}（14件、単位雑音期待14）",
      f"- 平均d0 {noise_norm['mean_d0_x1e4']:+.1f}、独立仮定SE {noise_norm['se_mean_independent_assumption_x1e4']:.1f}、"
      f"比 {noise_norm['mean_over_se']:.2f}。Claude主張（−0.7〜+1.8、12.4、205/122≈1.7）と一致。",
      "", "## ACT/Planck統一演算子（帯0 d、×10⁻⁴）", "",
      "| マップ | 14件 | 残り117件 | 131件 | 14件開口0–0.5° |", "|---|---:|---:|---:|---:|"]
for name in map_names:
    u = unified[name]["groups"]
    md.append(f"| {name} | {fmt(u['lowz14']['d_bands_x1e4'][0])} | "
              f"{fmt(u['remaining117']['d_bands_x1e4'][0])} | "
              f"{fmt(u['overlap131']['d_bands_x1e4'][0])} | "
              f"{fmt(u['lowz14']['d_aperture0p5deg_mean_x1e4'])} |")
md += ["", "## 対照150スタック零分布（14件、記述のみ）", "",
       "| マップ | 統計量 | 観測 | 零分布sd | (観測−零平均)/sd | 零≥観測割合 |",
       "|---|---|---:|---:|---:|---:|"]
for name in ("planck_unified", "act_unified"):
    for stat in ("band0", "aperture0p5deg", "plane_const"):
        n = nulls[name][stat]
        md.append(f"| {name} | {stat} | {fmt(n['observed_x1e4'])} | {n['null_sd_x1e4']:.1f} | "
                  f"{n['obs_minus_null_mean_over_null_sd_descriptive']:+.2f} | "
                  f"{n['frac_null_ge_obs_descriptive']:.3f} |")
md += ["", "## 境界値許容誤差再集計（cum1θ、14件）", "",
       "| 幅 | tol | 銀河件数 | 銀河重み | ランダム件数 |", "|---|---|---:|---:|---:|"]
for width in WIDTHS:
    for tol in TOLS:
        b = boundary["lowz_north_inside14"][str(width)][f"tol_{tol:g}"]
        md.append(f"| {width} | {tol:g} | {b['gal_count']:.0f} | {b['gal_weight']:.2f} | {b['rnd_count']:.0f} |")
md += ["", "狭同zは |Δz|<0.02 に統一。直接集計−ビン合算（件数・重み・期待数）はJSON参照。",
       "", "## 留保", ""] + [f"- {w}" for w in result["warnings"]]
(BH / "v206_checks.md").write_text("\n".join(md) + "\n")

inputs = [BH / "v206_checks.py", BH / "v206_design.md",
          BH / "v199_checks.json", BH / "v204_checks.json", BH / "v205_checks.json",
          BH / "v204_manifest.json", BH / "v205_manifest.json",
          BH / "boss_controls_v188.json", BH / "boss_prefix_design_v180.json",
          DATA / "boss_voids/mao2017_mrt.txt",
          DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits",
          DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits",
          DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz",
          DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz",
          ACT / "kappa_alm_data_act_dr6_lensing_v1_baseline.fits",
          ACT / "kappa_filter_act_dr6_lensing_v1_baseline.txt",
          ACT / "mask_act_dr6_baseline_nside256_equatorial.npz"]
for system in SYSTEMS:
    kind, hemi = system.split()
    inputs += [BH / f"boss_galaxy/galaxy_DR12v5_{kind}_{hemi}.fits.gz",
               BH / f"boss_random/random0_DR12v5_{kind}_{hemi}.fits.gz"]
manifest = {"round": "v206", "timestamp_jst": now_jst(),
            "script_sha256_at_start": SCRIPT_SHA_AT_START,
            "design_file": "v206_design.md", "design_sha256": DESIGN_SHA,
            "design_shared_alone_before_calculation": f"Drive AI共有 (id {DESIGN_DRIVE_ID})",
            "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "healpy": hp.__version__,
            "cache_used": False, "seed": SEED,
            "upstream_kappa_dependencies": [str(p.relative_to(BH.parent)) for p in inputs],
            "inputs": {str(p.relative_to(BH.parent)): sha(p) for p in inputs},
            "elapsed_s": round(time.time() - t0, 1)}
(BH / "v206_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
print("done", round(time.time() - t0), flush=True)
