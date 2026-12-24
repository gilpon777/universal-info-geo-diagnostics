#!/usr/bin/env python3
"""v208: pairwise Pearson fix for control-stack correlation.
Exploratory/post-hoc, user approved 2026-12-24. Design v208_design.md
shared alone to Drive before calculation. Frozen v191 unchanged.
Descriptive only; no significance/p. ACT/Planck wording: common
post-measurement conditions, not identical map operator.
v207 zero-filled metric retained only as a separate reference metric,
not called Pearson.
"""
from __future__ import annotations
import hashlib, json, platform, sys, time
from collections import Counter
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
DESIGN_DRIVE_ID = "1jba8PDnidZ8VZwfgiVljlr1Ht2LH0zWc"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 23), b""): h.update(c)
    return h.hexdigest()
def now_jst(): return datetime.now(timezone(timedelta(hours=9))).isoformat()
SCRIPT_SHA_AT_START = sha(Path(__file__).resolve())
DESIGN_SHA = sha(BH / "v208_design.md")
print("start", now_jst(), "design", DESIGN_SHA[:12], flush=True)

def summ(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    if len(a) == 0: return {"n": 0}
    return {"n": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)),
            "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "p5": float(np.percentile(a, 5)), "p95": float(np.percentile(a, 95)),
            "min": float(a.min()), "max": float(a.max())}
def ang_deg(v1, v2):
    return np.degrees(np.arccos(np.clip(np.sum(v1 * v2, axis=-1), -1, 1)))
def vec_of(lon_deg, lat_deg):
    lo, la = np.deg2rad(lon_deg), np.deg2rad(lat_deg)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo),
                     np.sin(la)], axis=-1)

# ---------- samples / controls (v206/v207 identical) ----------
zzg = np.concatenate([np.linspace(0, 2, 40001), np.linspace(2, 1100, 20001)[1:]])
Ez = np.sqrt(0.315 * (1 + zzg) ** 3 + 0.685)
Dc_grid = 2997.92458 * np.concatenate([[0], np.cumsum(
    0.5 * (1 / Ez[1:] + 1 / Ez[:-1]) * np.diff(zzg))])
def dc_of(z): return np.interp(z, zzg, Dc_grid)
void_lines = (DATA / "boss_voids/mao2017_mrt.txt").read_text().splitlines()
rows = [p for p in (l.split() for l in void_lines)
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
assert len(idx14) == 14
theta14 = b_theta[overlap[idx14]]
iu150 = np.triu_indices(150, 1)
print("samples ok; ctrl method:", ctrl188["method"][:80], flush=True)

# ---------- duplicate wording counts (14 centres) ----------
ctrl_vec14 = vec_of(ctrl_lon[:, idx14], ctrl_lat[:, idx14])              # (150,14,3)
all_vec = ctrl_vec14.reshape(2100, 3)
gram = np.clip(all_vec @ all_vec.T, -1, 1)
all_dist = np.degrees(np.arccos(gram)).reshape(150, 14, 150, 14)
# centre pairs across stack pairs: (stackpair, slot_a, slot_b)
cp = all_dist.transpose(0, 2, 1, 3)[iu150]                              # (11175,14,14)
min_any = cp.reshape(len(cp), -1).min(axis=1)
same_slot = np.stack([cp[:, j, j] for j in range(14)], axis=1)           # (11175,14)
duplicates = {
    "n_stack_pairs": int(len(iu150[0])),
    "exact_centre_pairs_lt1e-6deg": int((cp < 1e-6).sum()),
    "stack_pairs_with_at_least_one_exact_centre_lt1e-6deg": int((min_any < 1e-6).sum()),
    "frac_stack_pairs_with_exact_centre": float((min_any < 1e-6).mean()),
    "centre_pairs_lt0p01deg": int((cp < 0.01).sum()),
    "stack_pairs_with_centre_lt0p01deg": int((min_any < 0.01).sum()),
    "centre_pairs_lt0p1deg": int((cp < 0.1).sum()),
    "same_slot_exact_pairs_lt1e-6deg": int((same_slot < 1e-6).sum()),
    "exact_centre_pairs_per_affected_stack_pair": summ((cp < 1e-6).sum(axis=(1, 2))[min_any < 1e-6]),
    "note": ("v207 '597' is stack pairs containing >=1 exact centre match, "
             "not the number of exact centre pairs; the two counts are "
             "reported separately here."),
}
print("duplicates", duplicates["exact_centre_pairs_lt1e-6deg"],
      duplicates["stack_pairs_with_at_least_one_exact_centre_lt1e-6deg"],
      duplicates["centre_pairs_lt0p01deg"], flush=True)
del all_dist, cp, gram; 

# ---------- maps: v206 unified post-measurement conditions ----------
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
filt = np.loadtxt(ACT / "kappa_filter_act_dr6_lensing_v1_baseline.txt")
fl = filt[:1025, 1]
alm_act_raw = trunc_alm(hp.read_alm(str(ACT / "kappa_alm_data_act_dr6_lensing_v1_baseline.fits")))
alm_act = alm_act_raw.copy(); alm_act[~np.isfinite(alm_act)] = 0.0
rot = hp.Rotator(coord=["C", "G"])
maps = {"planck_unified": alm_map256(zero_l01(pr3_dat - pr3_mf)),
        "act_unified": alm_map256(rot.rotate_alm(zero_l01(hp.almxfl(alm_act, fl))))}
pr3_cov = hp.ud_grade(hp.read_map(DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz"), 256)
pr4_cov = hp.ud_grade(hp.read_map(DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz"), 256)
act_frac_eq = np.load(ACT / "mask_act_dr6_baseline_nside256_equatorial.npz")["frac_ge_0p99"]
act_valid_gal = rot.rotate_map_pixel((act_frac_eq >= 0.99).astype(float)) >= 0.99
common = (pr3_cov >= 0.99) & (pr4_cov >= 0.99) & act_valid_gal
for k in maps: common &= np.isfinite(maps[k])
print("maps built fsky_common", round(float(common.mean()), 4),
      round(time.time() - t0, 1), flush=True)

# ---------- measure real + controls (band0, aperture, coverage) ----------
EDGES = np.array([0, .125, .25, .375, .5, 1.0, 1.4, 1.8]); NB = 7
VEC = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
map_names = list(maps)
map_stack = np.stack([maps[k] for k in map_names])
def measure_all(lons, lats, ths):
    n = len(lons)
    bands = np.full((len(map_names), n, NB), np.nan)
    aper = np.full((len(map_names), n), np.nan)
    cov = np.zeros((n, NB)); cov_ap = np.zeros(n)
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
        sel = ang <= 0.5
        cov_ap[i] = ok[sel].mean() if sel.any() else 0.0
        use = pix[sel & ok]
        if len(use): aper[:, i] = map_stack[:, use].mean(axis=1)
    return bands, aper, cov, cov_ap

real_bands, real_aper, real_cov, real_cov_ap = measure_all(
    b_lon[overlap], b_lat[overlap], b_theta[overlap])
ctrl_bands = np.empty((150, len(map_names), 131, NB))
ctrl_aper = np.empty((150, len(map_names), 131))
ctrl_cov = np.empty((150, 131, NB)); ctrl_cov_ap = np.empty((150, 131))
for s in range(150):
    cb, ca, cc, cca = measure_all(ctrl_lon[s], ctrl_lat[s], b_theta[overlap])
    ctrl_bands[s] = cb; ctrl_aper[s] = ca; ctrl_cov[s] = cc; ctrl_cov_ap[s] = cca
    if s % 50 == 49: print("ctrl stacks", s + 1, round(time.time() - t0, 1), flush=True)

repro = {}
for mi, name in enumerate(map_names):
    with np.errstate(invalid="ignore"):
        d14 = float(np.nanmean((real_bands[mi][idx14, 0]
                                - np.nanmean(ctrl_bands[:, mi][:, idx14, 0], axis=0))) * 1e4)
    repro[name] = d14
print("v206 repro d14 band0", {k: round(v, 1) for k, v in repro.items()},
      "(v206: planck +144.8, act -11.8)", flush=True)

# ---------- correlation metrics ----------
def pairwise_pearson(X):
    """X (nstack, nslot). Pearson per pair on common finite slots only,
    means/variances recomputed on that common subset. Returns (C, Ncommon)."""
    M = np.isfinite(X).astype(float)
    X0 = np.where(np.isfinite(X), X, 0.0)
    N = M @ M.T
    Sx = X0 @ M.T            # [i,j] sum of x_i over slots finite in both
    Sxx = (X0 ** 2) @ M.T
    Sxy = X0 @ X0.T
    with np.errstate(invalid="ignore", divide="ignore"):
        num = Sxy - Sx * Sx.T / N
        vx = Sxx - Sx ** 2 / N
        vy = vx.T
        C = num / np.sqrt(np.maximum(vx * vy, 0.0))
    C[N < 3] = np.nan
    C[vx <= 0] = np.nan; C[vy <= 0] = np.nan
    np.fill_diagonal(C, 1.0)
    return C, N.astype(int)

def zero_filled_metric(X):
    """v207 metric: centre each row by its finite mean, zero-fill missing,
    normalised inner product. NOT pairwise Pearson."""
    X = X.copy()
    mu = np.nanmean(X, axis=1, keepdims=True)
    Xc = np.where(np.isfinite(X), X - mu, 0.0)
    norm = np.sqrt((Xc ** 2).sum(axis=1))
    return (Xc @ Xc.T) / np.maximum(np.outer(norm, norm), 1e-300)

# direct-loop validation of pairwise formula on a few pairs
rng = np.random.default_rng(SEED)
Xtest = ctrl_bands[:, 0, :, 0] * 1e4
Ctest, Ntest = pairwise_pearson(Xtest)
max_err = 0.0
for _ in range(200):
    i, j = rng.integers(0, 150, 2)
    if i == j: continue
    m = np.isfinite(Xtest[i]) & np.isfinite(Xtest[j])
    assert int(m.sum()) == int(Ntest[i, j])
    if m.sum() >= 3:
        r = np.corrcoef(Xtest[i, m], Xtest[j, m])[0, 1]
        max_err = max(max_err, abs(r - Ctest[i, j]))
print("pairwise formula validation max_err vs direct corrcoef", max_err, flush=True)
assert max_err < 1e-10

v207 = json.loads((BH / "v207_checks.json").read_text())
corr_out = {}
for mi, name in enumerate(map_names):
    corr_out[name] = {}
    for stat, X131, cov131 in [
            ("band0", ctrl_bands[:, mi, :, 0] * 1e4, ctrl_cov[:, :, 0]),
            ("aperture0p5deg", ctrl_aper[:, mi] * 1e4, ctrl_cov_ap)]:
        entry = {}
        for scope, cols in [("across131", np.arange(131)), ("across14", idx14)]:
            X = X131[:, cols]
            C, Ncom = pairwise_pearson(X)
            Z = zero_filled_metric(X)
            off, offz, noff = C[iu150], Z[iu150], Ncom[iu150]
            diff = off - offz
            lam = np.linalg.eigvalsh((C + C.T) / 2)
            nslot = len(cols)
            low_thr = [100, 65] if nslot == 131 else [12, 10, 7]
            e = {
                "n_slots": int(nslot),
                "pairwise_pearson_offdiag": summ(off),
                "frac_offdiag_gt0p3": float((off > 0.3).mean()),
                "frac_offdiag_gt0p5": float((off > 0.5).mean()),
                "zero_filled_metric_offdiag_not_pearson": summ(offz),
                "v207_zero_filled_mean_median": {
                    "mean": v207["inter_stack_correlation"][name][stat][scope]["offdiag_corr"]["mean"],
                    "median": v207["inter_stack_correlation"][name][stat][scope]["offdiag_corr"]["median"]},
                "diff_pairwise_minus_zero_filled": summ(diff),
                "max_abs_diff": float(np.nanmax(np.abs(diff))),
                "corr_between_metrics_offdiag": float(np.corrcoef(off, offz)[0, 1]),
                "common_finite_slots_per_pair": summ(noff.astype(float)),
                "common_slots_value_counts": {str(int(k)): int(v) for k, v in
                                              sorted(Counter(noff.tolist()).items())},
                "pairs_below_common_thresholds": {f"lt{thr}": int((noff < thr).sum())
                                                  for thr in low_thr},
                "corr_of_common_count_with_pairwise": float(np.corrcoef(noff, off)[0, 1]),
                "corr_of_common_count_with_abs_diff": float(
                    np.corrcoef(noff, np.abs(diff))[0, 1]),
                "pairwise_matrix_eigen": {
                    "min": float(lam.min()), "max": float(lam.max()),
                    "participation_neff": float(lam.sum() ** 2 / (lam ** 2).sum()),
                    "note": ("pairwise-complete matrix need not be PSD; "
                             "participation is descriptive, not an independent-stack count")},
                "finite_fraction_of_entries": float(np.isfinite(X).mean()),
                "finite_slots_per_stack": summ(np.isfinite(X).sum(axis=1).astype(float)),
                "finite_stacks_per_slot": summ(np.isfinite(X).sum(axis=0).astype(float)),
            }
            # mean pairwise corr grouped by common count (descriptive)
            by_n = {}
            for nv in sorted(set(noff.tolist())):
                sel = noff == nv
                if sel.sum() >= 20:
                    by_n[str(int(nv))] = {"n_pairs": int(sel.sum()),
                                          "mean_pairwise": float(off[sel].mean()),
                                          "mean_zero_filled": float(offz[sel].mean()),
                                          "mean_abs_diff": float(np.abs(diff[sel]).mean())}
            e["by_common_count_ge20pairs"] = by_n
            # complete-case slots (finite in all 150 stacks)
            cc_cols = np.where(np.isfinite(X).all(axis=0))[0]
            if len(cc_cols) >= 3:
                Ccc, _ = pairwise_pearson(X[:, cc_cols])
                e["complete_case_slots"] = {
                    "n_slots": int(len(cc_cols)),
                    "offdiag": summ(Ccc[iu150])}
            else:
                e["complete_case_slots"] = {"n_slots": int(len(cc_cols))}
            # high-coverage stack subset sensitivity
            cov_scope = cov131[:, cols]
            for thr in (0.90, 0.99):
                keep = np.where(cov_scope.mean(axis=1) >= thr)[0]
                key_ = f"stacks_mean_coverage_ge{thr}"
                if len(keep) >= 10:
                    Ck, Nk = pairwise_pearson(X[keep])
                    iu_k = np.triu_indices(len(keep), 1)
                    e[key_] = {"n_stacks": int(len(keep)),
                               "offdiag_pairwise": summ(Ck[iu_k]),
                               "common_slots": summ(Nk[iu_k].astype(float))}
                else:
                    e[key_] = {"n_stacks": int(len(keep))}
            entry[scope] = e
        x = np.nanmean(X131[:, idx14], axis=1)
        xc = x - x.mean()
        entry["stack14_mean_series"] = {
            "mean_x1e4": float(x.mean()), "sd_x1e4": float(x.std(ddof=1)),
            "finite_slots_per_stack14": summ(np.isfinite(X131[:, idx14]).sum(axis=1).astype(float)),
            "lag_autocorr_1_to_10": [float((xc[:-k] @ xc[k:]) / (xc @ xc))
                                     for k in range(1, 11)],
            "note": "lag autocorrelation does not prove spatial independence"}
        corr_out[name][stat] = entry
        for scope in ("across131", "across14"):
            e = entry[scope]
            print("corr", name, stat, scope,
                  "pairwise mean/med", round(e["pairwise_pearson_offdiag"]["mean"], 4),
                  round(e["pairwise_pearson_offdiag"]["median"], 4),
                  "zero-filled mean", round(e["zero_filled_metric_offdiag_not_pearson"]["mean"], 4),
                  "diff mean", round(e["diff_pairwise_minus_zero_filled"]["mean"], 4),
                  "maxabsdiff", round(e["max_abs_diff"], 4),
                  "common median/min", e["common_finite_slots_per_pair"]["median"],
                  e["common_finite_slots_per_pair"]["min"], flush=True)

# ---------- coverage ----------
def cov_block(cov):
    cov = np.asarray(cov, float).ravel()
    return {"summary": summ(cov), "frac_eq0": float((cov == 0).mean()),
            "frac_lt0p5": float((cov < 0.5).mean()),
            "frac_lt0p9": float((cov < 0.9).mean()),
            "frac_eq1": float((cov >= 1.0).mean())}
coverage = {
    "real14_band0": cov_block(real_cov[idx14, 0]),
    "real131_band0": cov_block(real_cov[:, 0]),
    "ctrl14_band0": cov_block(ctrl_cov[:, idx14, 0]),
    "ctrl131_band0": cov_block(ctrl_cov[:, :, 0]),
    "real14_aperture0p5": cov_block(real_cov_ap[idx14]),
    "ctrl14_aperture0p5": cov_block(ctrl_cov_ap[:, idx14]),
    "ctrl131_aperture0p5": cov_block(ctrl_cov_ap),
    "ctrl14_band0_per_stack_mean": summ(ctrl_cov[:, idx14, 0].mean(axis=1)),
    "ctrl131_band0_per_stack_mean": summ(ctrl_cov[:, :, 0].mean(axis=1)),
    "selection_unit_note": (
        "v188 controls are drawn per centre (per system, geometric footprint "
        "draw with MANGLE acceptance/exclusion rejection, |b|x|beta| strata, "
        "theta pair-assigned per slot, bands0-6 coverage>=90% rejection at "
        "generation, post-jitter recheck; draw_act253 rejects="
        f"{ctrl188['draw_act253']['rejects']}, reject_rate="
        f"{ctrl188['draw_act253']['reject_rate']:.3f}). Selection/rejection "
        "acts on individual centres, not whole stacks. The generation-time "
        "bands0-6 >=90% condition is not the v206/v207/v208 common-mask "
        "(PR3 cap PR4 cap ACT) band0/aperture coverage reported here, so "
        "common-mask coverage below 0.9, including 0, can occur. Real14 are "
        "LOWZ North voids inside ACT coverage, post-selected; exchangeability "
        "with control centres is not established."),
    "control_method": ctrl188["method"],
    "draw_act253": ctrl188["draw_act253"],
}
print("coverage ctrl14 band0 mean/min", round(coverage["ctrl14_band0"]["summary"]["mean"], 3),
      coverage["ctrl14_band0"]["summary"]["min"],
      "frac0", round(coverage["ctrl14_band0"]["frac_eq0"], 4), flush=True)

# ---------- void z representation ----------
def decimals(s):
    return len(s.split(".")[1]) if "." in s else 0
z_strs = [p[5] for p in rows]
void_z = {
    "decimal_places_all1228": {str(k): v for k, v in sorted(Counter(
        decimals(s) for s in z_strs).items())},
    "representation_half_width_if_nearest_rounding": 0.0005,
    "note": ("+-0.0005 is the representation width implied by 3-decimal text "
             "under nearest rounding; it is not the physical redshift "
             "measurement error of the void. Galaxy/random spacing values are "
             "from v207 (not recomputed here). v206 tol=1e-4 counts are "
             "boundary-neighbourhood counts, not boundary-equality counts."),
}

result = {"round": "v208", "timestamp_jst": now_jst(),
          "label": "exploratory/post-hoc; frozen v191 unchanged; descriptive only",
          "design_file": "v208_design.md", "design_sha256": DESIGN_SHA,
          "design_drive_id": DESIGN_DRIVE_ID, "seed": SEED,
          "wording": "ACT/Planck: common post-measurement conditions, not identical map operator",
          "v206_reproduction_d14_band0_x1e4": repro,
          "pairwise_formula_validation_max_err_vs_direct": max_err,
          "duplicates_14centres": duplicates,
          "inter_stack_correlation": corr_out,
          "coverage": coverage,
          "void_z_representation": void_z,
          "null_construction_note": ("d_null(s)=X_s-mean_{s'!=s}X_s' induces "
                                     "corr=-1/149 by construction even if X_s independent"),
          "cache": "not used",
          "warnings": ["exploratory/post-hoc; 14 post-selected, 117 remainder not independent",
                       "descriptive only; correlations are not significance/p",
                       "zero-filled metric is not Pearson; pairwise Pearson is the v208 main metric",
                       "control independence/exchangeability not proven by this round",
                       "ACT absence of centre excess is not proof of no signal",
                       "void z +-0.0005 is representation width, not physical measurement error",
                       "tol=1e-4 counts are boundary-neighbourhood, not boundary-equality"]}
(BH / "v208_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
print("json written", round(time.time() - t0, 1), flush=True)

md = ["# v208 対照間相関 pairwise Pearson 修正（探索的・事後、2026-12-24）", "",
      "凍結v191無判定不変。記述のみ。設計を計算前にDrive単独先行共有"
      f"（id {DESIGN_DRIVE_ID}、sha256 `{DESIGN_SHA}`）。",
      "ACT/Planckは「共通の後段測定条件での比較」であり、同一マップ演算子ではない。",
      f"v206再現 d14帯0: Planck {repro['planck_unified']:+.1f} / ACT {repro['act_unified']:+.1f} ×10⁻⁴。",
      f"pairwise式の直接計算との最大差: {max_err:.2e}。",
      "", "## pairwise Pearson vs ゼロ埋め指標（v207、Pearsonではない）", "",
      "| マップ | 統計量 | 範囲 | pairwise平均/中央値 | ゼロ埋め平均/中央値 | 差平均 | 最大|差| | 共通スロット中央値/最小 |",
      "|---|---|---|---:|---:|---:|---:|---:|"]
for name in map_names:
    for stat in ("band0", "aperture0p5deg"):
        for scope in ("across131", "across14"):
            e = corr_out[name][stat][scope]
            p, z = e["pairwise_pearson_offdiag"], e["zero_filled_metric_offdiag_not_pearson"]
            md.append(f"| {name} | {stat} | {scope} | {p['mean']:+.4f}/{p['median']:+.4f} | "
                      f"{z['mean']:+.4f}/{z['median']:+.4f} | "
                      f"{e['diff_pairwise_minus_zero_filled']['mean']:+.4f} | "
                      f"{e['max_abs_diff']:.4f} | "
                      f"{e['common_finite_slots_per_pair']['median']:.0f}/"
                      f"{e['common_finite_slots_per_pair']['min']:.0f} |")
md += ["", "## 重複数の区別（14件分）", "",
       f"- 完全一致した中心座標ペア数: {duplicates['exact_centre_pairs_lt1e-6deg']}",
       f"- 完全一致を1件以上含むスタックペア数: "
       f"{duplicates['stack_pairs_with_at_least_one_exact_centre_lt1e-6deg']}"
       f" / {duplicates['n_stack_pairs']}（v207の597はこれ）",
       f"- 0.01°未満の中心座標ペア数: {duplicates['centre_pairs_lt0p01deg']}、"
       f"0.1°未満: {duplicates['centre_pairs_lt0p1deg']}、"
       f"同スロット完全一致: {duplicates['same_slot_exact_pairs_lt1e-6deg']}",
       "", "## 被覆率", "",
       f"- 帯0被覆率平均/最小: 実14件 {coverage['real14_band0']['summary']['mean']:.3f}/"
       f"{coverage['real14_band0']['summary']['min']:.3f}、対照14件分 "
       f"{coverage['ctrl14_band0']['summary']['mean']:.3f}/"
       f"{coverage['ctrl14_band0']['summary']['min']:.3f}"
       f"（被覆0の割合 {coverage['ctrl14_band0']['frac_eq0']:.4f}）",
       f"- {coverage['selection_unit_note']}",
       "", "## ボイドz精度の表現", "",
       f"- {void_z['note']}",
       "", "## 留保", ""] + [f"- {w}" for w in result["warnings"]]
(BH / "v208_checks.md").write_text("\n".join(md) + "\n")

inputs = [BH / "v208_checks.py", BH / "v208_design.md",
          BH / "v207_checks.json", BH / "v207_manifest.json",
          BH / "boss_controls_v188.json", BH / "boss_prefix_design_v180.json",
          DATA / "boss_voids/mao2017_mrt.txt",
          DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits",
          DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits",
          DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz",
          DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz",
          ACT / "kappa_alm_data_act_dr6_lensing_v1_baseline.fits",
          ACT / "kappa_filter_act_dr6_lensing_v1_baseline.txt",
          ACT / "mask_act_dr6_baseline_nside256_equatorial.npz"]
manifest = {"round": "v208", "timestamp_jst": now_jst(),
            "script_sha256_at_start": SCRIPT_SHA_AT_START,
            "design_file": "v208_design.md", "design_sha256": DESIGN_SHA,
            "design_shared_alone_before_calculation": f"Drive AI共有 (id {DESIGN_DRIVE_ID})",
            "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "healpy": hp.__version__,
            "cache_used": False, "seed": SEED,
            "inputs": {str(p.relative_to(BH.parent)): sha(p) for p in inputs},
            "elapsed_s": round(time.time() - t0, 1)}
(BH / "v208_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
print("done", round(time.time() - t0), flush=True)
