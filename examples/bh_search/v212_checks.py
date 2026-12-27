#!/usr/bin/env python3
"""v212: canonical centre-first (B) aggregation recalculation.

Spec: v212_design_memo.md section 3. User approved 2026-12-27
("canonical order B recalculation"). Existing local maps/controls only;
no fetch, no simulations. Exploratory/post-hoc; frozen v191 unchanged.
Descriptive only: exceedance fractions and sd ratios are not
significance/p/sigma. Main condition B; A/flat/sensitivities are
reported alongside and must not replace B after seeing results.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import astropy.units as u
import healpy as hp
import numpy as np
from astropy.coordinates import SkyCoord

t0 = time.time()
BH = Path(__file__).resolve().parent
WORKSPACE = BH.parent
DATA = WORKSPACE / "info_geo_diag/void_validation/data"
ACT = DATA / "act_dr6_lensing_v1"
EDGES = np.array([0, .125, .25, .375, .5, 1.0, 1.4, 1.8])
NB = 7
MAP_NAMES = ["planck_unified", "act_unified"]
TOL_OBS_NULL_X1E4 = 0.01
TOL_CONST_X1E4 = 0.05


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 23), b""):
            h.update(c)
    return h.hexdigest()


def now_jst() -> str:
    return datetime.now(timezone(timedelta(hours=9))).isoformat()


def rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(WORKSPACE.resolve()))
    except ValueError:
        return str(p)


SCRIPT_SHA_AT_START = sha(Path(__file__).resolve())
DESIGN_PATH = BH / "v212_design_memo.md"
DESIGN_SHA = sha(DESIGN_PATH)
print("start", now_jst(), "design", DESIGN_SHA[:12], flush=True)

# ---------- catalogue / samples / controls (v206 identical) ----------
zzg = np.concatenate([np.linspace(0, 2, 40001), np.linspace(2, 1100, 20001)[1:]])
Ez = np.sqrt(0.315 * (1 + zzg) ** 3 + 0.685)
Dc_grid = 2997.92458 * np.concatenate(
    [[0], np.cumsum(0.5 * (1 / Ez[1:] + 1 / Ez[:-1]) * np.diff(zzg))])


def dc_of(z):
    return np.interp(z, zzg, Dc_grid)


rows = [p for p in (line.split() for line in
        (DATA / "boss_voids/mao2017_mrt.txt").read_text().splitlines())
        if len(p) == 14 and p[0] in ("CMASS", "LOWZ")]
assert len(rows) == 1228
b_sample = np.array([p[0] + " " + p[1] for p in rows])
b_bid = np.array([int(p[2]) for p in rows])
b_ra = np.array([float(p[3]) for p in rows])
b_dec = np.array([float(p[4]) for p in rows])
b_z = np.array([float(p[5]) for p in rows])
b_r = np.array([float(p[8]) for p in rows])
b_theta = np.degrees(np.arctan(b_r / dc_of(b_z)))
gal_c = SkyCoord(ra=b_ra * u.deg, dec=b_dec * u.deg).galactic
b_lon, b_lat = gal_c.l.deg, gal_c.b.deg

design180 = json.loads((BH / "boss_prefix_design_v180.json").read_text())
key = {(s, i): k for k, (s, i) in enumerate(zip(b_sample, b_bid))}


def ids_mask(name):
    m = np.zeros(1228, bool)
    for e in design180["samples"][name]["ids_sorted"]:
        s, i = e.rsplit("|", 1)
        m[key[(s, int(i))]] = True
    return m


MAIN673 = ids_mask("planck_bands0_6_ge90")
ACT253m = ids_mask("act_bands0_6_ge90")
overlap = np.where(MAIN673 & ACT253m)[0]
assert len(overlap) == 131
ctrl188 = json.loads((BH / "boss_controls_v188.json").read_text())
act_ids = np.array([key[(e.rsplit("|", 1)[0], int(e.rsplit("|", 1)[1]))]
                    for e in ctrl188["act253"]["void_ids"]])
pos = {g: i for i, g in enumerate(act_ids)}
ov_pos = np.array([pos[g] for g in overlap])
ctrl_lon = np.array(ctrl188["act253"]["stacks_gal_lon_deg"])[:, ov_pos]
ctrl_lat = np.array(ctrl188["act253"]["stacks_gal_lat_deg"])[:, ov_pos]
assert ctrl_lon.shape == (150, 131) and ctrl_lat.shape == (150, 131)
systems131 = b_sample[overlap]
idx14 = np.where(systems131 == "LOWZ North")[0]
idx117 = np.array([i for i in range(131) if i not in set(idx14.tolist())])
assert len(idx14) == 14 and len(idx117) == 117
_ctrl_eq = SkyCoord(l=ctrl_lon.ravel() * u.deg, b=ctrl_lat.ravel() * u.deg,
                    frame="galactic").icrs
ctrl_ra = _ctrl_eq.ra.deg.reshape(ctrl_lon.shape)
ctrl_dec = _ctrl_eq.dec.deg.reshape(ctrl_lat.shape)
print("samples ok", round(time.time() - t0, 1), flush=True)

# ---------- maps: v206 unified downstream conditions, 2 maps ----------
def trunc_alm(alm, lmax=1024):
    alm = alm.astype(np.complex128)
    l0 = hp.Alm.getlmax(len(alm))
    ls, ms = hp.Alm.getlm(lmax)
    return alm[hp.Alm.getidx(l0, ls, ms)]


def zero_l01(alm):
    a = alm.copy()
    ls, _ms = hp.Alm.getlm(1024)
    a[ls < 2] = 0.0
    return a


def alm_map256(a):
    return hp.ud_grade(hp.smoothing(hp.alm2map(a, 512),
                                    fwhm=np.deg2rad(0.5), lmax=1024), 256)


pr3_dat = trunc_alm(hp.read_alm(
    DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits"))
pr3_mf = trunc_alm(hp.read_alm(
    DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits"))
pr3_alm = pr3_dat - pr3_mf
filt = np.loadtxt(ACT / "kappa_filter_act_dr6_lensing_v1_baseline.txt")
fl = filt[:1025, 1]
assert np.isfinite(fl).all()
alm_act_raw = trunc_alm(hp.read_alm(
    str(ACT / "kappa_alm_data_act_dr6_lensing_v1_baseline.fits")))
n_nonfinite = int((~np.isfinite(alm_act_raw)).sum())
alm_act = alm_act_raw.copy()
alm_act[~np.isfinite(alm_act)] = 0.0
assert np.isfinite(pr3_alm).all() and np.isfinite(alm_act).all()
rot = hp.Rotator(coord=["C", "G"])
MAP_ALMS = {
    "planck_unified": zero_l01(pr3_alm),
    "act_unified": rot.rotate_alm(zero_l01(hp.almxfl(alm_act, fl))),
}
maps = {k: alm_map256(a) for k, a in MAP_ALMS.items()}
for k, m in maps.items():
    assert np.isfinite(m).all(), f"nonfinite pixels in {k}"
pr3_cov = hp.ud_grade(hp.read_map(
    DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz"), 256)
pr4_cov = hp.ud_grade(hp.read_map(
    DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz"), 256)
act_frac_eq = np.load(
    ACT / "mask_act_dr6_baseline_nside256_equatorial.npz")["frac_ge_0p99"]
act_valid_gal = rot.rotate_map_pixel(
    (act_frac_eq >= 0.99).astype(float)) >= 0.99
common = (pr3_cov >= 0.99) & (pr4_cov >= 0.99) & act_valid_gal
for k in maps:
    common &= np.isfinite(maps[k])
print("maps built fsky_common", round(float(common.mean()), 6),
      "act nonfinite alm replaced", n_nonfinite,
      round(time.time() - t0, 1), flush=True)

# ---------- measurement (v206 query_disc operator + coverage) ----------
VEC = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
map_stack = np.stack([maps[k] for k in MAP_NAMES])


def measure_all(lons, lats, ths):
    """bands (M,n,NB), aper (M,n), cov (n,NB), cov_aper (n,),
    npix_band (n,NB), nvalid_band (n,NB), npix/nvalid aper."""
    n = len(lons)
    bands = np.full((len(MAP_NAMES), n, NB), np.nan)
    aper = np.full((len(MAP_NAMES), n), np.nan)
    cov = np.zeros((n, NB))
    cov_aper = np.zeros(n)
    npix_band = np.zeros((n, NB), dtype=int)
    nvalid_band = np.zeros((n, NB), dtype=int)
    npix_aper = np.zeros(n, dtype=int)
    nvalid_aper = np.zeros(n, dtype=int)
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
            npix_band[i, b] = int(sel.sum())
            nvalid_band[i, b] = int((sel & ok).sum())
            cov[i, b] = ok[sel].mean() if sel.any() else 0.0
            use = pix[sel & ok]
            if len(use):
                bands[:, i, b] = map_stack[:, use].mean(axis=1)
        sel_a = ang <= 0.5
        npix_aper[i] = int(sel_a.sum())
        nvalid_aper[i] = int((sel_a & ok).sum())
        cov_aper[i] = ok[sel_a].mean() if sel_a.any() else 0.0
        use = pix[sel_a & ok]
        if len(use):
            aper[:, i] = map_stack[:, use].mean(axis=1)
    return (bands, aper, cov, cov_aper, npix_band, nvalid_band,
            npix_aper, nvalid_aper)


# Mask sentinel: extreme values outside common mask must not move result.
_s_bands, _s_aper, *_ = measure_all(
    b_lon[overlap[idx14[:1]]], b_lat[overlap[idx14[:1]]],
    b_theta[overlap[idx14[:1]]])
_saved_outside = map_stack[:, ~common].copy()
map_stack[:, ~common] = 1e9
_s2_bands, _s2_aper, *_ = measure_all(
    b_lon[overlap[idx14[:1]]], b_lat[overlap[idx14[:1]]],
    b_theta[overlap[idx14[:1]]])
map_stack[:, ~common] = _saved_outside
del _saved_outside
sentinel_max_abs_diff = float(max(
    np.nanmax(np.abs(_s_bands - _s2_bands)),
    np.nanmax(np.abs(_s_aper - _s2_aper))))
assert sentinel_max_abs_diff == 0.0
print("mask sentinel max diff", sentinel_max_abs_diff, flush=True)

(real_bands, real_aper, real_cov, real_cov_aper, real_npix_band,
 real_nvalid_band, real_npix_aper, real_nvalid_aper) = measure_all(
    b_lon[overlap], b_lat[overlap], b_theta[overlap])
ctrl_bands = np.empty((150, len(MAP_NAMES), 131, NB))
ctrl_aper = np.empty((150, len(MAP_NAMES), 131))
ctrl_cov = np.empty((150, 131, NB))
ctrl_cov_aper = np.empty((150, 131))
ctrl_npix_band = np.empty((150, 131, NB), dtype=int)
ctrl_nvalid_band = np.empty((150, 131, NB), dtype=int)
ctrl_npix_aper = np.empty((150, 131), dtype=int)
ctrl_nvalid_aper = np.empty((150, 131), dtype=int)
for s in range(150):
    cb, ca, cc, cca, cnp, cnv, cnpa, cnva = measure_all(
        ctrl_lon[s], ctrl_lat[s], b_theta[overlap])
    ctrl_bands[s] = cb
    ctrl_aper[s] = ca
    ctrl_cov[s] = cc
    ctrl_cov_aper[s] = cca
    ctrl_npix_band[s] = cnp
    ctrl_nvalid_band[s] = cnv
    ctrl_npix_aper[s] = cnpa
    ctrl_nvalid_aper[s] = cnva
    if s % 50 == 49:
        print("ctrl stacks", s + 1, round(time.time() - t0, 1), flush=True)

# ---------- aggregation definitions (spec 3.3) ----------
def _nanmean(a, axis=None):
    a = np.asarray(a, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanmean(a, axis=axis)


def aggregate(y, x):
    """y: (n,) real, x: (S,n) controls, both x1e4. Returns dict with
    B/A/flat observed, B/A null arrays and finite-slot counts."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    S, n = x.shape
    ctrl_mean_slot = _nanmean(x, axis=0)              # (n,)
    pair_ok = np.isfinite(y) & np.isfinite(ctrl_mean_slot)
    d_b = float(np.mean(y[pair_ok] - ctrl_mean_slot[pair_ok])) \
        if pair_ok.any() else float("nan")
    stack_means = _nanmean(x, axis=1)                 # (S,)
    d_a = float(_nanmean(y) - _nanmean(stack_means))
    d_flat = float(_nanmean(y) - _nanmean(x))
    # B null: per-slot LOO mean over other stacks
    finite = np.isfinite(x)
    slot_sum = np.where(finite, x, 0.0).sum(axis=0)
    slot_cnt = finite.sum(axis=0)
    loo_cnt = slot_cnt[None, :] - finite
    with np.errstate(invalid="ignore", divide="ignore"):
        loo_mean = np.where(
            loo_cnt > 0,
            (slot_sum[None, :] - np.where(finite, x, 0.0)) /
            np.maximum(loo_cnt, 1), np.nan)
    diff_b = np.where(finite & (loo_cnt > 0), x - loo_mean, np.nan)
    null_b = _nanmean(diff_b, axis=1)
    null_b_slots = np.isfinite(diff_b).sum(axis=1)
    # A null: stack mean minus mean of other stack means
    sm_finite = np.isfinite(stack_means)
    sm_sum = np.where(sm_finite, stack_means, 0.0).sum()
    sm_cnt = int(sm_finite.sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        loo_sm = np.where(
            sm_finite & (sm_cnt > 1),
            (sm_sum - np.where(sm_finite, stack_means, 0.0)) /
            max(sm_cnt - 1, 1), np.nan)
    null_a = stack_means - loo_sm
    null_a_slots = finite.sum(axis=1)
    return {
        "d_B_x1e4": d_b, "d_A_x1e4": d_a, "d_flat_x1e4": d_flat,
        "n_slots": int(n), "n_pair_slots_B": int(pair_ok.sum()),
        "n_stacks": int(S),
        "null_B": null_b, "null_A": null_a,
        "null_B_finite_slots": null_b_slots,
        "null_A_finite_slots": null_a_slots,
        "ctrl_mean_slot_x1e4": ctrl_mean_slot,
        "stack_means_x1e4": stack_means,
    }


def dist_summary(obs, null):
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if len(null) == 0:
        return {"n": 0}
    sd = float(null.std(ddof=1)) if len(null) > 1 else 0.0
    return {
        "n": int(len(null)),
        "mean_x1e4": float(null.mean()),
        "sd_ddof1_x1e4": sd,
        "p5_x1e4": float(np.percentile(null, 5)),
        "p25_x1e4": float(np.percentile(null, 25)),
        "p50_x1e4": float(np.percentile(null, 50)),
        "p75_x1e4": float(np.percentile(null, 75)),
        "p95_x1e4": float(np.percentile(null, 95)),
        "min_x1e4": float(null.min()), "max_x1e4": float(null.max()),
        "frac_null_ge_obs_descriptive": float((null >= obs).mean()),
        "count_null_ge_obs_descriptive": int((null >= obs).sum()),
        "obs_minus_null_mean_over_null_sd_descriptive":
            float((obs - null.mean()) / sd) if sd > 0 else None,
    }


def agg_entry(y, x, include_null_values=False):
    r = aggregate(y, x)
    e = {
        "d_B_x1e4": r["d_B_x1e4"], "d_A_x1e4": r["d_A_x1e4"],
        "d_flat_x1e4": r["d_flat_x1e4"],
        "d_A_minus_d_B_x1e4": r["d_A_x1e4"] - r["d_B_x1e4"],
        "d_flat_minus_d_B_x1e4": r["d_flat_x1e4"] - r["d_B_x1e4"],
        "n_slots": r["n_slots"], "n_pair_slots_B": r["n_pair_slots_B"],
        "n_stacks": r["n_stacks"],
        "null_B_summary": dist_summary(r["d_B_x1e4"], r["null_B"]),
        "null_A_summary": dist_summary(r["d_A_x1e4"], r["null_A"]),
        "null_B_minus_null_A_summary": dist_summary(
            0.0, r["null_B"] - r["null_A"]),
        "null_B_finite_slots_min": int(r["null_B_finite_slots"].min()),
        "null_B_finite_slots_median":
            float(np.median(r["null_B_finite_slots"])),
        "null_A_finite_slots_min": int(r["null_A_finite_slots"].min()),
        "missing_ctrl_cells": int((~np.isfinite(x)).sum()),
        "missing_real_cells": int((~np.isfinite(y)).sum()),
    }
    if include_null_values:
        e["null_B_values_x1e4"] = [
            None if not np.isfinite(v) else float(v) for v in r["null_B"]]
        e["null_A_values_x1e4"] = [
            None if not np.isfinite(v) else float(v) for v in r["null_A"]]
        e["null_B_finite_slots"] = r["null_B_finite_slots"].tolist()
        e["null_A_finite_slots"] = r["null_A_finite_slots"].tolist()
    return e


def sensitivities(y, x):
    """Spec 3.6: complete stacks only; missing-slot exclusion."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    complete = np.isfinite(x).all(axis=1)
    out = {}
    if complete.sum() >= 2:
        e = agg_entry(y, x[complete])
        e["n_complete_stacks"] = int(complete.sum())
        out["complete_stacks_only"] = e
    else:
        out["complete_stacks_only"] = {
            "n_complete_stacks": int(complete.sum()), "defined": False}
    keep_slot = np.isfinite(x).all(axis=0)
    if keep_slot.sum() >= 1:
        e = agg_entry(y[keep_slot], x[:, keep_slot])
        e["n_kept_slots"] = int(keep_slot.sum())
        e["kept_slot_positions_in_subset"] = np.where(keep_slot)[0].tolist()
        out["missing_slot_exclusion_B"] = e
    else:
        out["missing_slot_exclusion_B"] = {
            "n_kept_slots": 0, "defined": False}
    return out


SUBSETS = {"lowz14": idx14, "remaining117": idx117,
           "overlap131": np.arange(131)}
results = {}
for mi, name in enumerate(MAP_NAMES):
    results[name] = {}
    for g, idx in SUBSETS.items():
        stats = {}
        # bands 0-6
        for b in range(NB):
            y = real_bands[mi][idx, b] * 1e4
            x = ctrl_bands[:, mi][:, idx, b] * 1e4
            e = agg_entry(y, x, include_null_values=(g == "lowz14"))
            e["sensitivities"] = sensitivities(y, x)
            stats[f"band{b}"] = e
        # aperture
        y = real_aper[mi][idx] * 1e4
        x = ctrl_aper[:, mi][:, idx] * 1e4
        e = agg_entry(y, x, include_null_values=(g == "lowz14"))
        e["sensitivities"] = sensitivities(y, x)
        stats["aperture0p5deg"] = e
        # band0-band2, per-centre difference before aggregation
        y = (real_bands[mi][idx, 0] - real_bands[mi][idx, 2]) * 1e4
        x = (ctrl_bands[:, mi][:, idx, 0] -
             ctrl_bands[:, mi][:, idx, 2]) * 1e4
        e = agg_entry(y, x, include_null_values=(g == "lowz14"))
        e["sensitivities"] = sensitivities(y, x)
        stats["band0_minus_band2"] = e
        results[name][g] = stats
    r14 = results[name]["lowz14"]
    print(name, "band0 B/A", round(r14["band0"]["d_B_x1e4"], 3),
          round(r14["band0"]["d_A_x1e4"], 3),
          "nullB sd", round(r14["band0"]["null_B_summary"]["sd_ddof1_x1e4"], 2),
          "nullA sd", round(r14["band0"]["null_A_summary"]["sd_ddof1_x1e4"], 2),
          "aper B/A", round(r14["aperture0p5deg"]["d_B_x1e4"], 3),
          round(r14["aperture0p5deg"]["d_A_x1e4"], 3), flush=True)

# ---------- plane const (spec 3.5, frozen v206 operator) ----------
offs = np.arange(-5, 6, 1.0)


def centre_grids(ra_c, dec_c, kmap_masked):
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
    return {"const_x1e4": float(coef[0]),
            "d_dra_per_deg_x1e4": float(coef[1]),
            "d_ddec_per_deg_x1e4": float(coef[2]),
            "gradient_magnitude_per_deg_x1e4":
                float(np.hypot(coef[1], coef[2])),
            "n_grid_used": int(sel.sum()),
            "resid_rms_x1e4": float(np.sqrt(np.mean(resid ** 2)))}


plane = {}
plane_grids = {}
for name in MAP_NAMES:
    km = np.where(common, maps[name], np.nan)
    real14_grids = centre_grids(
        b_ra[overlap[idx14]], b_dec[overlap[idx14]], km)      # (14,11,11)
    ctrl_slot_grids = np.array([
        centre_grids(ctrl_ra[s][idx14], ctrl_dec[s][idx14], km)
        for s in range(150)])                                  # (150,14,11,11)
    with np.errstate(invalid="ignore"):
        real_map = np.nanmean(real14_grids, axis=0)
        stack_maps = np.nanmean(ctrl_slot_grids, axis=1)       # (150,11,11)
        ctrl_map = np.nanmean(stack_maps, axis=0)
        finite = np.isfinite(stack_maps)
        ssum = np.nansum(np.where(finite, stack_maps, 0), axis=0)
        scnt = finite.sum(axis=0)
        loo_mean = (ssum[None] - np.where(finite, stack_maps, 0)) / \
            np.maximum(scnt[None] - finite, 1)
        null_maps = stack_maps - loo_mean
        # slot-corresponding sensitivity: slotwise 150-mean, then 14-mean
        slot_ctrl_map = np.nanmean(np.nanmean(ctrl_slot_grids, axis=0), axis=0)
    obs_fit = plane_const(real_map - ctrl_map)
    slot_fit = plane_const(real_map - slot_ctrl_map)
    null_fits = [plane_const(null_maps[s]) for s in range(150)]
    null_consts = np.array([f["const_x1e4"] for f in null_fits])
    plane[name] = {
        "observed_fit": obs_fit,
        "null_summary": dist_summary(obs_fit["const_x1e4"], null_consts),
        "null_values_x1e4": null_consts.tolist(),
        "slot_corresponding_sensitivity_observed_fit": slot_fit,
        "slot_minus_frozen_const_x1e4":
            slot_fit["const_x1e4"] - obs_fit["const_x1e4"],
        "note": "frozen v206 operator; B/A aggregation order not applied; "
                "slot version is sensitivity only, no null defined for it",
    }
    plane_grids[name] = {
        "real14_centre_grids": real14_grids,
        "ctrl_slot_grids": ctrl_slot_grids,
        "ctrl_stack_grids": stack_maps,
    }
    print("plane", name, "obs", round(obs_fit["const_x1e4"], 3),
          "slot sens", round(slot_fit["const_x1e4"], 3),
          "null sd", round(plane[name]["null_summary"]["sd_ddof1_x1e4"], 2),
          flush=True)

# ---------- G2a old-value reproduction ----------
v206 = json.loads((BH / "v206_checks.json").read_text())
g2a = {"tolerance_obs_null_x1e4": TOL_OBS_NULL_X1E4,
       "tolerance_const_x1e4": TOL_CONST_X1E4, "checks": {}}
all_pass = True
for name in MAP_NAMES:
    old = v206["control_stack_nulls_14"][name]
    new14 = results[name]["lowz14"]
    pairs = [
        ("band0_observed_B", new14["band0"]["d_B_x1e4"],
         old["band0"]["observed_x1e4"], TOL_OBS_NULL_X1E4),
        ("aperture_observed_B", new14["aperture0p5deg"]["d_B_x1e4"],
         old["aperture0p5deg"]["observed_x1e4"], TOL_OBS_NULL_X1E4),
        ("plane_const_observed", plane[name]["observed_fit"]["const_x1e4"],
         old["plane_const"]["observed_x1e4"], TOL_CONST_X1E4),
    ]
    entry = {}
    for label, new_v, old_v, tol in pairs:
        diff = float(new_v - old_v)
        ok = abs(diff) <= tol
        all_pass &= ok
        entry[label] = {"new_x1e4": float(new_v), "old_v206_x1e4": float(old_v),
                        "diff_new_minus_old_x1e4": diff,
                        "tolerance_x1e4": tol, "pass": bool(ok)}
    for stat, new_null, tol in [
            ("band0_null_A", new14["band0"]["null_A_values_x1e4"],
             TOL_OBS_NULL_X1E4),
            ("aperture_null_A", new14["aperture0p5deg"]["null_A_values_x1e4"],
             TOL_OBS_NULL_X1E4),
            ("plane_const_null", plane[name]["null_values_x1e4"],
             TOL_CONST_X1E4)]:
        old_key = {"band0_null_A": "band0",
                   "aperture_null_A": "aperture0p5deg",
                   "plane_const_null": "plane_const"}[stat]
        old_null = np.array(old[old_key]["null_values_x1e4"], float)
        new_arr = np.array([np.nan if v is None else v for v in new_null],
                           float)
        assert len(new_arr) == len(old_null) == 150
        diffs = new_arr - old_null
        max_abs = float(np.nanmax(np.abs(diffs)))
        ok = max_abs <= tol
        all_pass &= ok
        entry[stat] = {"n": 150, "max_abs_diff_x1e4": max_abs,
                       "mean_diff_x1e4": float(np.nanmean(diffs)),
                       "tolerance_x1e4": tol, "pass": bool(ok)}
    g2a["checks"][name] = entry
g2a["all_pass"] = bool(all_pass)
print("G2a all_pass", all_pass, flush=True)

# ---------- missing / coverage description (spec 3.2, 3.6-3) ----------
def cov_summary(cov_arr):
    c = np.asarray(cov_arr, float).ravel()
    return {"n_cells": int(len(c)), "n_zero_coverage": int((c == 0).sum()),
            "frac_zero_coverage": float((c == 0).mean()),
            "mean": float(c.mean()), "median": float(np.median(c)),
            "min": float(c.min()),
            "frac_partial_0_lt_cov_lt_1": float(((c > 0) & (c < 1)).mean()),
            "frac_full_cov_eq_1": float((c == 1).mean())}


missing_desc = {}
for g, idx in SUBSETS.items():
    missing_desc[g] = {
        "ctrl_missing_cells_per_band": [
            int((~np.isfinite(ctrl_bands[:, 0][:, idx, b])).sum())
            for b in range(NB)],
        "ctrl_missing_cells_aperture":
            int((~np.isfinite(ctrl_aper[:, 0][:, idx])).sum()),
        "ctrl_cells_total_per_band": int(150 * len(idx)),
        "real_missing_cells_per_band": [
            int((~np.isfinite(real_bands[0][idx, b])).sum())
            for b in range(NB)],
        "real_missing_cells_aperture":
            int((~np.isfinite(real_aper[0][idx])).sum()),
        "ctrl_coverage_band0": cov_summary(ctrl_cov[:, idx, 0]),
        "ctrl_coverage_aperture": cov_summary(ctrl_cov_aper[:, idx]),
        "real_coverage_band0": cov_summary(real_cov[idx, 0]),
        "real_coverage_aperture": cov_summary(real_cov_aper[idx]),
        "complete_stacks_band0":
            int(np.isfinite(ctrl_bands[:, 0][:, idx, 0]).all(axis=1).sum()),
        "complete_stacks_aperture":
            int(np.isfinite(ctrl_aper[:, 0][:, idx]).all(axis=1).sum()),
        "slots_with_any_missing_band0":
            int((~np.isfinite(ctrl_bands[:, 0][:, idx, 0])).any(axis=0).sum()),
        "slots_with_any_missing_aperture":
            int((~np.isfinite(ctrl_aper[:, 0][:, idx])).any(axis=0).sum()),
    }
# missing positions, 14 subset, band0/aperture (stack, slot-in-131)
missing_positions = {}
for stat, arr in [("band0", ctrl_bands[:, 0][:, :, 0]),
                  ("aperture0p5deg", ctrl_aper[:, 0])]:
    pos_list = []
    sub = arr[:, idx14]
    ss, ii = np.where(~np.isfinite(sub))
    for s, i in zip(ss.tolist(), ii.tolist()):
        pos_list.append({"stack_id": int(s),
                         "slot_index_in_131": int(idx14[i]),
                         "slot_position_in_14": int(i),
                         "coverage": float(
                             ctrl_cov[s, idx14[i], 0] if stat == "band0"
                             else ctrl_cov_aper[s, idx14[i]])})
    missing_positions[stat] = pos_list

slot_metadata = []
for j, gidx in enumerate(overlap):
    slot_metadata.append({
        "slot_index_in_131": int(j), "catalogue_index": int(gidx),
        "system": str(b_sample[gidx]), "void_id": int(b_bid[gidx]),
        "ra_deg": float(b_ra[gidx]), "dec_deg": float(b_dec[gidx]),
        "gal_lon_deg": float(b_lon[gidx]), "gal_lat_deg": float(b_lat[gidx]),
        "z": float(b_z[gidx]), "radius_mpc_h": float(b_r[gidx]),
        "theta_deg": float(b_theta[gidx]),
        "group": "lowz14" if j in set(idx14.tolist()) else "remaining117",
    })

result = {
    "round": "v212",
    "timestamp_jst": now_jst(),
    "label": "exploratory/post-hoc; frozen v191 unchanged; descriptive only; "
             "canonical B main, A/flat/sensitivities alongside",
    "spec_file": "v212_design_memo.md", "spec_sha256": DESIGN_SHA,
    "spec_section": "3 (recalculation specification)",
    "definitions": {
        "d_B": "mean_i[y_i - nanmean_s(x_{s,i})], y-missing slot excluded "
               "with its control term",
        "null_B": "nanmean_i[x_{s,i} - nanmean_{t!=s}(x_{t,i})]; "
                  "missing x_{s,i} slot drops from that null value",
        "d_A": "mean_i(y_i) - mean_s[nanmean_i(x_{s,i})]",
        "null_A": "nanmean_i(x_{s,i}) - mean_{t!=s}[nanmean_i(x_{t,i})] "
                  "(old v206 null definition)",
        "d_flat": "mean_i(y_i) - mean over finite (s,i) of x_{s,i}; "
                  "observed only, no null",
        "band0_minus_band2": "per-centre difference before aggregation",
        "plane_const": "frozen v206 operator (spec 3.5); B/A not applied",
        "units": "x1e4 (kappa x 10^4) unless stated",
        "operator": "common downstream conditions: alm trunc lmax1024, "
                    "l<2 zero both maps, ACT baseline filter kept for ACT, "
                    "ACT nonfinite alm replaced by 0, 0.5deg smoothing, "
                    "NSIDE512->256, common mask PR3&PR4&ACT (>=0.99), "
                    "query_disc pixel-centre bands; upstream transfer "
                    "functions are not identical",
        "controls": "v188 act253 150 stacks, no redraw; slot theta is the "
                    "paired real void theta",
        "table_A_note": "null distributions here are Table A (real map, "
                        "position direction); not to be combined with "
                        "future Table B simulation distributions",
        "loo_note": "null values are pseudo-target stack minus LOO mean; "
                    "without missing cells this is 150/149 x deviation "
                    "from the grand mean; not divided back in main results",
    },
    "fsky_common": float(common.mean()),
    "act_alm_nonfinite_replaced": n_nonfinite,
    "mask_sentinel_max_abs_diff": sentinel_max_abs_diff,
    "band_edges_theta": EDGES.tolist(),
    "G2a_old_reproduction": g2a,
    "results": results,
    "plane_const_14": plane,
    "missing_and_coverage": missing_desc,
    "missing_positions_lowz14": missing_positions,
    "slot_metadata_131": slot_metadata,
    "matrices_file": "v212_matrices.npz",
    "cache": "not used",
    "warnings": [
        "exploratory/post-hoc; 14 post-selected, 117 remainder not independent",
        "descriptive only; exceedance fractions/sd ratios are not "
        "significance/p/sigma; common amplitude withheld",
        "control stacks are not independent (centre reuse, pixel overlap "
        "v207/v208); null width is descriptive under dependence",
        "partial-coverage cells enter with equal weight when coverage>0; "
        "missing (coverage 0) is the extreme case of that weighting",
        "B null slot composition varies by stack when cells are missing; "
        "finite-slot counts saved per null value; complete-stack and "
        "missing-slot sensitivities alongside, not replacements",
        "common downstream conditions comparison; Planck/ACT upstream "
        "transfer functions differ",
        "main condition B fixed in advance; do not switch to A/flat/"
        "sensitivity after seeing values",
    ],
}
(BH / "v212_checks.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=1))
print("json written", round(time.time() - t0, 1), flush=True)

# ---------- matrices npz (spec 3.2) ----------
npz = {}
for mi, name in enumerate(MAP_NAMES):
    npz[f"{name}_ctrl_bands"] = ctrl_bands[:, mi]          # (150,131,7)
    npz[f"{name}_ctrl_aper"] = ctrl_aper[:, mi]            # (150,131)
    npz[f"{name}_real_bands"] = real_bands[mi]             # (131,7)
    npz[f"{name}_real_aper"] = real_aper[mi]               # (131,)
    npz[f"{name}_plane_real14_centre_grids_x1e4"] = \
        plane_grids[name]["real14_centre_grids"]
    npz[f"{name}_plane_ctrl_slot_grids_x1e4"] = \
        plane_grids[name]["ctrl_slot_grids"]               # (150,14,11,11)
    npz[f"{name}_plane_ctrl_stack_grids_x1e4"] = \
        plane_grids[name]["ctrl_stack_grids"]              # (150,11,11)
npz.update({
    "ctrl_coverage_bands": ctrl_cov,                       # (150,131,7)
    "ctrl_coverage_aper": ctrl_cov_aper,
    "real_coverage_bands": real_cov,
    "real_coverage_aper": real_cov_aper,
    "ctrl_npix_bands": ctrl_npix_band,
    "ctrl_nvalid_bands": ctrl_nvalid_band,
    "ctrl_npix_aper": ctrl_npix_aper,
    "ctrl_nvalid_aper": ctrl_nvalid_aper,
    "real_npix_bands": real_npix_band,
    "real_nvalid_bands": real_nvalid_band,
    "real_npix_aper": real_npix_aper,
    "real_nvalid_aper": real_nvalid_aper,
    "ctrl_gal_lon_deg": ctrl_lon, "ctrl_gal_lat_deg": ctrl_lat,
    "ctrl_ra_deg": ctrl_ra, "ctrl_dec_deg": ctrl_dec,
    "slot_index_in_131": np.arange(131),
    "slot_catalogue_index": overlap,
    "slot_theta_deg": b_theta[overlap],
    "slot_is_lowz14": np.isin(np.arange(131), idx14),
    "idx14": idx14, "idx117": idx117,
    "band_edges_theta": EDGES,
    "plane_grid_offsets_deg": offs,
    "common_mask_nside256_galactic": common,
})
np.savez_compressed(BH / "v212_matrices.npz", **npz)
print("npz written", round(time.time() - t0, 1), flush=True)

# ---------- markdown report ----------
def fmt(x, nd=1):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:+.{nd}f}"


md = ["# v212 正準順序B再計算（探索的・事後、2026-12-27）", "",
      "凍結v191無判定不変。記述のみ（超過割合・sd比を有意度・p値・σへ"
      "変換しない）。主条件はB（中心先行）、A・平坦平均・感度は併記で"
      "置き換えに使わない。既存ローカル地図・対照のみ、取得・simなし。"
      f"仕様 `v212_design_memo.md` §3（sha256 `{DESIGN_SHA}`）。", "",
      f"G2a旧値再現: **{'合格' if all_pass else '不合格（要原因報告）'}**"
      f"（許容差 観測/null {TOL_OBS_NULL_X1E4}、const {TOL_CONST_X1E4}、"
      "単位×10⁻⁴）。", "",
      "| マップ | 対象 | 新値 | 旧v206値 | 差 |",
      "|---|---|---:|---:|---:|"]
for name in MAP_NAMES:
    for label, e in g2a["checks"][name].items():
        if "new_x1e4" in e:
            md.append(f"| {name} | {label} | {fmt(e['new_x1e4'], 3)} | "
                      f"{fmt(e['old_v206_x1e4'], 3)} | "
                      f"{fmt(e['diff_new_minus_old_x1e4'], 4)} |")
        else:
            md.append(f"| {name} | {label} (150件) | max|差| "
                      f"{e['max_abs_diff_x1e4']:.4f} | — | "
                      f"平均差 {fmt(e['mean_diff_x1e4'], 4)} |")
md += ["", "## 14件 主表（×10⁻⁴）", "",
       "| マップ | 統計量 | d_B（主） | d_A | d_flat | null_B sd | "
       "null_B≥d_B | null_A sd | null_A≥d_A | 欠損セル |",
       "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for name in MAP_NAMES:
    for stat in ["band0", "aperture0p5deg", "band0_minus_band2",
                 "band1", "band2", "band3", "band4", "band5", "band6"]:
        e = results[name]["lowz14"][stat]
        md.append(
            f"| {name} | {stat} | {fmt(e['d_B_x1e4'])} | {fmt(e['d_A_x1e4'])} "
            f"| {fmt(e['d_flat_x1e4'])} | "
            f"{e['null_B_summary']['sd_ddof1_x1e4']:.1f} | "
            f"{e['null_B_summary']['count_null_ge_obs_descriptive']}/150 | "
            f"{e['null_A_summary']['sd_ddof1_x1e4']:.1f} | "
            f"{e['null_A_summary']['count_null_ge_obs_descriptive']}/150 | "
            f"{e['missing_ctrl_cells']} |")
    p = plane[name]
    md.append(
        f"| {name} | plane_const（凍結演算子） | "
        f"{fmt(p['observed_fit']['const_x1e4'])} | — | — | "
        f"{p['null_summary']['sd_ddof1_x1e4']:.1f} | "
        f"{p['null_summary']['count_null_ge_obs_descriptive']}/150 | — | — | — |")
md += ["", "## 14件 欠損感度（帯0・開口、×10⁻⁴、記述限定）", "",
       "| マップ | 統計量 | 感度 | 使用数 | d_B | null_B sd | null_B≥d_B |",
       "|---|---|---|---:|---:|---:|---:|"]
for name in MAP_NAMES:
    for stat in ["band0", "aperture0p5deg"]:
        sens = results[name]["lowz14"][stat]["sensitivities"]
        cs = sens["complete_stacks_only"]
        if "d_B_x1e4" in cs:
            md.append(f"| {name} | {stat} | 完全スタックのみ | "
                      f"{cs['n_complete_stacks']} stacks | {fmt(cs['d_B_x1e4'])} "
                      f"| {cs['null_B_summary']['sd_ddof1_x1e4']:.1f} | "
                      f"{cs['null_B_summary']['count_null_ge_obs_descriptive']}"
                      f"/{cs['null_B_summary']['n']} |")
        ms = sens["missing_slot_exclusion_B"]
        if "d_B_x1e4" in ms:
            md.append(f"| {name} | {stat} | 欠損スロット全除外 | "
                      f"{ms['n_kept_slots']} slots | {fmt(ms['d_B_x1e4'])} "
                      f"| {ms['null_B_summary']['sd_ddof1_x1e4']:.1f} | "
                      f"{ms['null_B_summary']['count_null_ge_obs_descriptive']}"
                      f"/{ms['null_B_summary']['n']} |")
md += ["", "## 117件・131件（帯0・開口、d_B、×10⁻⁴）", "",
       "| マップ | 部分集合 | 帯0 d_B | 帯0 null_B sd | 開口 d_B | "
       "開口 null_B sd |", "|---|---|---:|---:|---:|---:|"]
for name in MAP_NAMES:
    for g in ["remaining117", "overlap131"]:
        b0 = results[name][g]["band0"]
        ap = results[name][g]["aperture0p5deg"]
        md.append(f"| {name} | {g} | {fmt(b0['d_B_x1e4'])} | "
                  f"{b0['null_B_summary']['sd_ddof1_x1e4']:.1f} | "
                  f"{fmt(ap['d_B_x1e4'])} | "
                  f"{ap['null_B_summary']['sd_ddof1_x1e4']:.1f} |")
m14 = missing_desc["lowz14"]
md += ["", "## 欠損・被覆（14件）", "",
       f"- 対照欠損セル: 帯0 {m14['ctrl_missing_cells_per_band'][0]}"
       f"/{m14['ctrl_cells_total_per_band']}、開口 "
       f"{m14['ctrl_missing_cells_aperture']}/{m14['ctrl_cells_total_per_band']}"
       f"、実14件欠損 帯0 {m14['real_missing_cells_per_band'][0]}・開口 "
       f"{m14['real_missing_cells_aperture']}。",
       f"- 完全スタック: 帯0 {m14['complete_stacks_band0']}、開口 "
       f"{m14['complete_stacks_aperture']}（/150）。欠損のあるスロット: "
       f"帯0 {m14['slots_with_any_missing_band0']}、開口 "
       f"{m14['slots_with_any_missing_aperture']}（/14）。",
       f"- 対照被覆（帯0）平均 {m14['ctrl_coverage_band0']['mean']:.3f}、"
       f"部分被覆割合 {m14['ctrl_coverage_band0']['frac_partial_0_lt_cov_lt_1']:.3f}。"
       "部分被覆セルは被覆率によらず等重み（主条件）。",
       "", "## 読み方と留保", "",
       "- 主記述はB。旧観測値はもともとBであり、作り直したのはnull側。"
       "A・感度との差は順序・欠損処理への依存の記述であり、結果を見て"
       "主条件を切り替えない。",
       "- 表A（実地図・位置方向）の分布であり、将来の表B（sim方向）と"
       "合算しない。対照150スタックは独立標本ではない（v207/v208）。",
       "- 共通の後段測定条件での比較であり、Planck/ACTの伝達関数は"
       "同一ではない。"] + [f"- {w}" for w in result["warnings"]]
(BH / "v212_checks.md").write_text("\n".join(md) + "\n")

# ---------- manifest ----------
inputs = [
    Path(__file__).resolve(), DESIGN_PATH,
    BH / "v206_checks.json", BH / "boss_controls_v188.json",
    BH / "boss_prefix_design_v180.json",
    DATA / "boss_voids/mao2017_mrt.txt",
    DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits",
    DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits",
    DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz",
    DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz",
    ACT / "kappa_alm_data_act_dr6_lensing_v1_baseline.fits",
    ACT / "kappa_filter_act_dr6_lensing_v1_baseline.txt",
    ACT / "mask_act_dr6_baseline_nside256_equatorial.npz",
]
outputs = [BH / "v212_checks.json", BH / "v212_checks.md",
           BH / "v212_matrices.npz"]
manifest = {
    "round": "v212", "timestamp_jst": now_jst(),
    "script": "v212_checks.py",
    "script_sha256_at_start": SCRIPT_SHA_AT_START,
    "script_sha256_at_manifest": sha(Path(__file__).resolve()),
    "spec_file": "v212_design_memo.md", "spec_sha256": DESIGN_SHA,
    "python": sys.version, "platform": platform.platform(),
    "numpy": np.__version__, "healpy": hp.__version__,
    "cache_used": False, "fetch_or_sim": "none; existing local inputs only",
    "inputs": {rel(p): sha(p) for p in inputs},
    "outputs": {rel(p): sha(p) for p in outputs},
    "generated_files": [rel(p) for p in outputs] +
                       ["bh_search/v212_manifest.json"],
    "G2a_all_pass": bool(all_pass),
    "elapsed_s": round(time.time() - t0, 1),
}
(BH / "v212_manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=1))
print("done", round(time.time() - t0), "G2a", all_pass, flush=True)
