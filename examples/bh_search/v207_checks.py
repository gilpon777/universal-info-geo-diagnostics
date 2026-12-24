#!/usr/bin/env python3
"""v207: control-stack dependence + Z precision (np.spacing).
Exploratory/post-hoc, user approved 2026-12-24. Design v207_design.md
shared alone to Drive before calculation. Frozen v191 unchanged.
Descriptive only; no significance/p. ACT/Planck wording: common
post-measurement conditions, not identical map operator.
"""
from __future__ import annotations
import gc, gzip as _gz, hashlib, json, platform, re as _re, sys, time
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
DESIGN_DRIVE_ID = "1vKyMMLIJBTJ-cK-ZtTAoJ7v06lC5-RmN"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 23), b""): h.update(c)
    return h.hexdigest()
def now_jst(): return datetime.now(timezone(timedelta(hours=9))).isoformat()
SCRIPT_SHA_AT_START = sha(Path(__file__).resolve())
DESIGN_SHA = sha(BH / "v207_design.md")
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

# ---------- samples / controls (v206 identical) ----------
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
ctrl_ra_all = np.array(ctrl188["act253"]["stacks_ra_deg"])[:, ov_pos]
ctrl_dec_all = np.array(ctrl188["act253"]["stacks_dec_deg"])[:, ov_pos]
systems131 = b_sample[overlap]
idx14 = np.where(systems131 == "LOWZ North")[0]
idx117 = np.array([i for i in range(131) if i not in set(idx14.tolist())])
assert len(idx14) == 14 and len(idx117) == 117
theta14 = b_theta[overlap[idx14]]
print("samples ok; ctrl method:", ctrl188["method"][:80], flush=True)

# ---------- 1. spatial overlap ----------
real_vec14 = vec_of(b_lon[overlap[idx14]], b_lat[overlap[idx14]])       # (14,3)
ctrl_vec14 = vec_of(ctrl_lon[:, idx14], ctrl_lat[:, idx14])              # (150,14,3)
iu = np.triu_indices(14, 1)
real_pair = ang_deg(real_vec14[iu[0]], real_vec14[iu[1]])
ctrl_pair = ang_deg(ctrl_vec14[:, iu[0]], ctrl_vec14[:, iu[1]])          # (150,91)
def nn_dist(vecs):
    d = ang_deg(vecs[:, None, :], vecs[None, :, :])
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1)
real_nn = nn_dist(real_vec14)
ctrl_nn = np.array([nn_dist(ctrl_vec14[s]) for s in range(150)])
within = {
    "real14_pair_deg": summ(real_pair),
    "ctrl_pair_deg_all_stacks": summ(ctrl_pair.ravel()),
    "ctrl_pair_median_per_stack_deg": summ(np.median(ctrl_pair, axis=1)),
    "real14_pairs_lt1deg": int((real_pair < 1).sum()),
    "real14_pairs_lt3deg": int((real_pair < 3).sum()),
    "ctrl_pairs_lt1deg_per_stack": summ((ctrl_pair < 1).sum(axis=1)),
    "ctrl_pairs_lt3deg_per_stack": summ((ctrl_pair < 3).sum(axis=1)),
    "real14_nn_deg": summ(real_nn),
    "ctrl_nn_deg_all": summ(ctrl_nn.ravel()),
    "ctrl_nn_median_per_stack_deg": summ(np.median(ctrl_nn, axis=1)),
}
# between stacks, same slot
slot_dist = []  # per slot upper-tri (11175,)
for j in range(14):
    d = ang_deg(ctrl_vec14[:, j][:, None, :], ctrl_vec14[:, j][None, :, :])
    slot_dist.append(d[np.triu_indices(150, 1)])
slot_dist = np.array(slot_dist)  # (14,11175)
# between stacks, any of 14x14: nearest centre
all_vec = ctrl_vec14.reshape(2100, 3)
gram = np.clip(all_vec @ all_vec.T, -1, 1)
all_dist = np.degrees(np.arccos(gram)).reshape(150, 14, 150, 14)
min_any = all_dist.min(axis=(1, 3))  # (150,150)
iu150 = np.triu_indices(150, 1)
between = {
    "n_stack_pairs": int(len(iu150[0])),
    "same_slot_dist_deg": summ(slot_dist.ravel()),
    "same_slot_frac_lt0p5deg": float((slot_dist < 0.5).mean()),
    "same_slot_frac_lt1deg": float((slot_dist < 1).mean()),
    "same_slot_frac_lt2deg": float((slot_dist < 2).mean()),
    "same_slot_frac_lt_theta": float((slot_dist < theta14[:, None]).mean()),
    "same_slot_frac_lt_2theta": float((slot_dist < 2 * theta14[:, None]).mean()),
    "per_stackpair_median_slot_dist_deg": summ(np.median(slot_dist, axis=0)),
    "per_stackpair_min_slot_dist_deg": summ(slot_dist.min(axis=0)),
    "nearest_any_centre_dist_deg": summ(min_any[iu150]),
    "exact_duplicate_centres_across_stacks_lt1e-6deg":
        int((min_any[iu150] < 1e-6).sum()),
    "centre_pairs_across_stacks_lt0p01deg":
        int((all_dist.transpose(0, 2, 1, 3)[iu150] < 0.01).sum()),
    "centre_pairs_across_stacks_lt0p1deg":
        int((all_dist.transpose(0, 2, 1, 3)[iu150] < 0.1).sum()),
}
print("within real pair median", round(float(np.median(real_pair)), 2),
      "ctrl", round(float(np.median(ctrl_pair)), 2),
      "| between slot frac<1deg", round(between["same_slot_frac_lt1deg"], 4),
      "nearest-any median", round(float(np.median(min_any[iu150])), 3), flush=True)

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

# v206 reproduction check (d14 band0)
repro = {}
for mi, name in enumerate(map_names):
    with np.errstate(invalid="ignore"):
        d14 = float(np.nanmean((real_bands[mi][idx14, 0]
                                - np.nanmean(ctrl_bands[:, mi][:, idx14, 0], axis=0))) * 1e4)
    repro[name] = d14
print("v206 repro d14 band0", {k: round(v, 1) for k, v in repro.items()},
      "(v206: planck +144.8, act -11.8)", flush=True)

# ---------- pixel overlap (aperture + band union, masked/unmasked) ----------
def union_incidence(radius_deg_per_centre):
    """(150, npix) bool union over 14 centres per stack."""
    npix = hp.nside2npix(256)
    inc = np.zeros((150, npix), dtype=bool)
    for s in range(150):
        for j in range(14):
            c = hp.ang2vec(np.deg2rad(90 - ctrl_lat[s, idx14[j]]),
                           np.deg2rad(ctrl_lon[s, idx14[j]]))
            pix = hp.query_disc(256, c, np.deg2rad(radius_deg_per_centre[j]),
                                inclusive=True)
            inc[s, pix] = True
    return inc
def jaccard_stats(inc):
    sizes = inc.sum(axis=1).astype(float)
    inter = np.zeros((150, 150))
    incf = inc.astype(np.float32)
    for lo in range(0, inc.shape[1], 100000):
        blk = incf[:, lo:lo + 100000]
        inter += (blk @ blk.T).astype(float)
    union = sizes[:, None] + sizes[None, :] - inter
    jac = inter / np.maximum(union, 1)
    frac_common = inter / np.maximum(np.minimum(sizes[:, None], sizes[None, :]), 1)
    return jac, {"union_pix_per_stack": summ(sizes),
                 "jaccard_between_stacks": summ(jac[iu150]),
                 "common_over_smaller_union": summ(frac_common[iu150])}
pixel_overlap = {}
jac_ap = None
for label, radii in [("aperture0p5deg", np.full(14, 0.5)),
                     ("bands_lt1p8theta", 1.8 * theta14)]:
    inc = union_incidence(radii)
    jac, st = jaccard_stats(inc)
    if label == "aperture0p5deg": jac_ap = jac
    jac_m, st_m = jaccard_stats(inc & common[None, :])
    pixel_overlap[label] = {"unmasked": st, "common_masked": st_m}
    print("pixel", label, "union median", st["union_pix_per_stack"]["median"],
          "jaccard median", round(st["jaccard_between_stacks"]["median"], 4),
          "masked jaccard median", round(st_m["jaccard_between_stacks"]["median"], 4),
          flush=True)
    del inc; gc.collect()

# ---------- 2. inter-stack correlation ----------
def corr_matrix(X):
    """X (150, nvoid) -> Pearson corr between rows, pairwise finite."""
    X = X.copy()
    mu = np.nanmean(X, axis=1, keepdims=True)
    Xc = np.where(np.isfinite(X), X - mu, 0.0)
    norm = np.sqrt((Xc ** 2).sum(axis=1))
    return (Xc @ Xc.T) / np.maximum(np.outer(norm, norm), 1e-300)
corr_out = {}
for mi, name in enumerate(map_names):
    corr_out[name] = {}
    for stat, X131 in [("band0", ctrl_bands[:, mi, :, 0] * 1e4),
                       ("aperture0p5deg", ctrl_aper[:, mi] * 1e4)]:
        entry = {}
        for scope, cols in [("across131", np.arange(131)), ("across14", idx14)]:
            C = corr_matrix(X131[:, cols])
            off = C[iu150]
            entry[scope] = {"offdiag_corr": summ(off),
                            "frac_offdiag_gt0p3": float((off > 0.3).mean()),
                            "frac_offdiag_gt0p5": float((off > 0.5).mean())}
            if scope == "across131":
                lam = np.linalg.eigvalsh((C + C.T) / 2)
                entry[scope]["corr_matrix_eigen_participation_neff"] = float(
                    lam.sum() ** 2 / (lam ** 2).sum())
                entry[scope]["corr_matrix_max_eigenvalue"] = float(lam.max())
                if stat == "band0":
                    entry[scope]["corr_with_aperture_jaccard"] = float(
                        np.corrcoef(off, jac_ap[iu150])[0, 1])
        # stack14 mean series lag autocorrelation
        x = np.nanmean(X131[:, idx14], axis=1)
        xc = x - x.mean()
        entry["stack14_mean_series"] = {
            "mean_x1e4": float(x.mean()), "sd_x1e4": float(x.std(ddof=1)),
            "lag_autocorr_1_to_10": [float((xc[:-k] @ xc[k:]) / (xc @ xc))
                                     for k in range(1, 11)]}
        corr_out[name][stat] = entry
        print("corr", name, stat,
              "131 offdiag mean", round(entry["across131"]["offdiag_corr"]["mean"], 3),
              "median", round(entry["across131"]["offdiag_corr"]["median"], 3),
              "14 mean", round(entry["across14"]["offdiag_corr"]["mean"], 3),
              "lag1", round(entry["stack14_mean_series"]["lag_autocorr_1_to_10"][0], 3),
              flush=True)

# ---------- 3. real14 vs control spatial/selection ----------
def coord_block(ra, dec, lon, lat):
    return {"ra_deg": summ(ra), "dec_deg": summ(dec),
            "gal_lon_deg": summ(lon), "gal_lat_deg": summ(lat)}
real_vs_ctrl = {
    "control_generation": {"method": ctrl188["method"], "design": ctrl188["design"],
                           "seeds": ctrl188["seeds"],
                           "draw_act253": ctrl188["draw_act253"]},
    "theta14_deg": summ(theta14),
    "theta_slot_match_max_abs_diff_deg": float(np.max(np.abs(
        np.array(ctrl188["act253"]["theta_deg"])[ov_pos][idx14] - theta14))),
    "real14_coords": coord_block(b_ra[overlap[idx14]], b_dec[overlap[idx14]],
                                 b_lon[overlap[idx14]], b_lat[overlap[idx14]]),
    "ctrl14_coords_all_stacks": coord_block(
        ctrl_ra_all[:, idx14].ravel(), ctrl_dec_all[:, idx14].ravel(),
        ctrl_lon[:, idx14].ravel(), ctrl_lat[:, idx14].ravel()),
    "ctrl14_dec_range_per_stack_deg": summ(
        ctrl_dec_all[:, idx14].max(axis=1) - ctrl_dec_all[:, idx14].min(axis=1)),
    "real14_dec_range_deg": float(b_dec[overlap[idx14]].max()
                                  - b_dec[overlap[idx14]].min()),
    "real14_coverage_band0": summ(real_cov[idx14, 0]),
    "ctrl14_coverage_band0": summ(ctrl_cov[:, idx14, 0].ravel()),
    "real14_coverage_aperture0p5": summ(real_cov_ap[idx14]),
    "ctrl14_coverage_aperture0p5": summ(ctrl_cov_ap[:, idx14].ravel()),
    "note": ("real14: LOWZ North voids inside ACT coverage, post-selected after "
             "seeing Planck values; controls: per-system geometric draws in "
             "footprint with theta assigned per slot. Exchangeability of the "
             "14 real centres with control centres is not established."),
}
print("real14 dec range", round(real_vs_ctrl["real14_dec_range_deg"], 2),
      "ctrl median range", round(real_vs_ctrl["ctrl14_dec_range_per_stack_deg"]["median"], 2),
      "cov0 real/ctrl", round(real_vs_ctrl["real14_coverage_band0"]["mean"], 3),
      round(real_vs_ctrl["ctrl14_coverage_band0"]["mean"], 3), flush=True)

# ---------- 4. Z precision (np.spacing) ----------
SYSTEMS = ["LOWZ North", "LOWZ South", "CMASS North", "CMASS South"]
ZRANGE = {"LOWZ": (0.15, 0.43, True), "CMASS": (0.43, 0.70, False)}
def z_spacing_stats(path, kind):
    """Stream FITS, Z column only semantics: exact counts in standard range,
    exact spacing distribution via frexp exponent histogram in stored dtype."""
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
        dtype = np.dtype({"names": names, "formats": formats,
                          "offsets": offsets, "itemsize": rowbytes})
        lo, hi, lo_inc = ZRANGE[kind]
        n_std = 0; exp_counts = Counter(); zmin, zmax = np.inf, -np.inf
        spacing_sample = []
        remaining = nrows
        while remaining > 0:
            take = min(remaining, 1000000)
            buf = fh.read(take * rowbytes); assert len(buf) == take * rowbytes
            arr = np.frombuffer(buf, dtype=dtype); remaining -= take
            zraw = arr["Z"]  # stored dtype, big-endian
            z = np.asarray(zraw, dtype=np.float64)
            m = ((z >= lo) if lo_inc else (z > lo)) & (z <= hi) & np.isfinite(z)
            if not m.any(): continue
            n_std += int(m.sum())
            zmin = min(zmin, float(z[m].min())); zmax = max(zmax, float(z[m].max()))
            _, e = np.frexp(z[m])
            ue, ce = np.unique(e, return_counts=True)
            for a, b in zip(ue.tolist(), ce.tolist()): exp_counts[a] += b
            if len(spacing_sample) < 5:
                # np.spacing in stored dtype (native conversion preserves value)
                native = np.asarray(zraw[m][:1000]).astype(
                    np.float32 if tforms["Z"].endswith("E") else np.float64)
                spacing_sample.append(np.spacing(native))
    mant_bits = 23 if tforms["Z"].endswith("E") else 52
    # spacing for value in [2^(e-1), 2^e) is 2^(e-1-mant_bits)
    exps = np.array(sorted(exp_counts)); cnts = np.array([exp_counts[e] for e in exps], float)
    spacings = 2.0 ** (exps - 1 - mant_bits)
    cum = np.cumsum(cnts) / cnts.sum()
    med_spacing = float(spacings[np.searchsorted(cum, 0.5)])
    samp = np.concatenate(spacing_sample) if spacing_sample else np.array([])
    return {"z_tform": tforms["Z"], "n_rows_total": int(nrows), "n_std_range": int(n_std),
            "z_min_std": zmin, "z_max_std": zmax,
            "spacing_stored_dtype": {"min": float(spacings.min()),
                                     "median_exact_from_exponent_histogram": med_spacing,
                                     "max": float(spacings.max()),
                                     "exponent_histogram": {str(int(e)): int(exp_counts[e])
                                                            for e in exps},
                                     "np_spacing_sample_unique": sorted(set(samp.tolist()))[:10]},
            "spacing_if_float64": float(np.spacing(np.float64(0.3)))}

zprec = {}
for system in SYSTEMS:
    kind, hemi = system.split()
    gp = BH / f"boss_galaxy/galaxy_DR12v5_{kind}_{hemi}.fits.gz"
    rp = BH / f"boss_random/random0_DR12v5_{kind}_{hemi}.fits.gz"
    zprec[system] = {"galaxy": z_spacing_stats(gp, kind)}
    print(system, "gal z spacing median",
          zprec[system]["galaxy"]["spacing_stored_dtype"]["median_exact_from_exponent_histogram"],
          round(time.time() - t0, 1), flush=True)
    zprec[system]["random"] = z_spacing_stats(rp, kind)
    print(system, "rnd z spacing median",
          zprec[system]["random"]["spacing_stored_dtype"]["median_exact_from_exponent_histogram"],
          round(time.time() - t0, 1), flush=True)

# void catalogue z text precision
def decimals(s):
    return len(s.split(".")[1]) if "." in s else 0
z_strs = [p[5] for p in rows]
dec_all = Counter(decimals(s) for s in z_strs)
idx673 = np.where(MAIN673)[0]
dec_673 = Counter(decimals(z_strs[i]) for i in idx673)
dec_14 = Counter(decimals(z_strs[i]) for i in overlap[idx14])
void_z_prec = {
    "source": "mao2017_mrt.txt z column (6th field) as text",
    "decimal_places_all1228": {str(k): v for k, v in sorted(dec_all.items())},
    "decimal_places_planck673": {str(k): v for k, v in sorted(dec_673.items())},
    "decimal_places_lowz14": {str(k): v for k, v in sorted(dec_14.items())},
    "z14_values": [float(z_strs[i]) for i in overlap[idx14]],
    "implied_quantization_half_width": 0.0005,
    "note": ("void z text has 3 decimal places; implied rounding half-width "
             "5e-4 dominates galaxy float32 spacing (~3e-8) and random "
             "float64 spacing (~6e-17) in dz=z_gal-z_void. tol=1e-4 counts "
             "in v206 are boundary-neighbourhood counts, not boundary-equality counts."),
}
print("void z decimals", dict(dec_all), flush=True)

result = {"round": "v207", "timestamp_jst": now_jst(),
          "label": "exploratory/post-hoc; frozen v191 unchanged; descriptive only",
          "design_file": "v207_design.md", "design_sha256": DESIGN_SHA,
          "design_drive_id": DESIGN_DRIVE_ID, "seed": SEED,
          "wording": "ACT/Planck: common post-measurement conditions, not identical map operator",
          "v206_reproduction_d14_band0_x1e4": repro,
          "spatial_overlap_within_stack": within,
          "spatial_overlap_between_stacks": between,
          "pixel_overlap": pixel_overlap,
          "inter_stack_correlation": corr_out,
          "real14_vs_control": real_vs_ctrl,
          "catalogue_z_spacing": zprec,
          "void_z_text_precision": void_z_prec,
          "null_construction_note": ("d_null(s)=X_s-mean_{s'!=s}X_s' induces "
                                     "corr(d_null(s),d_null(s'))=-1/149 by construction "
                                     "even if X_s independent; raw stack-mean sd reported "
                                     "in inter_stack_correlation stack14_mean_series"),
          "cache": "not used",
          "warnings": ["exploratory/post-hoc; 14 post-selected, 117 remainder not independent",
                       "descriptive only; correlations/ranks are not significance/p",
                       "control independence/exchangeability not proven by this round",
                       "ACT absence of centre excess is not proof of no signal",
                       "tol=1e-4 counts are boundary-neighbourhood, not boundary-equality"]}
(BH / "v207_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
print("json written", round(time.time() - t0, 1), flush=True)

def fmt(x, nd=2):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.{nd}f}"
md = ["# v207 対照150スタック依存性＋Z精度（探索的・事後、2026-12-24）", "",
      "凍結v191無判定不変。記述のみ。設計を計算前にDrive単独先行共有"
      f"（id {DESIGN_DRIVE_ID}、sha256 `{DESIGN_SHA}`）。",
      "ACT/Planckは「共通の後段測定条件での比較」であり、同一マップ演算子ではない。",
      f"v206再現 d14帯0: Planck {repro['planck_unified']:+.1f} / ACT {repro['act_unified']:+.1f} ×10⁻⁴。",
      "", "## 空間的重なり（14件分）", "",
      f"- スタック内ペア距離中央値: 実14件 {within['real14_pair_deg']['median']:.1f}° / "
      f"対照 {within['ctrl_pair_deg_all_stacks']['median']:.1f}°",
      f"- <3°ペア: 実14件 {within['real14_pairs_lt3deg']} / 対照1スタック平均 "
      f"{within['ctrl_pairs_lt3deg_per_stack']['mean']:.2f}",
      f"- 最近接距離中央値: 実14件 {within['real14_nn_deg']['median']:.2f}° / "
      f"対照 {within['ctrl_nn_deg_all']['median']:.2f}°",
      f"- スタック間同スロット距離 <1° 割合 {between['same_slot_frac_lt1deg']:.4f}、"
      f"<θ 割合 {between['same_slot_frac_lt_theta']:.4f}",
      f"- スタック間最近接中心距離中央値 {between['nearest_any_centre_dist_deg']['median']:.3f}°、"
      f"完全重複 {between['exact_duplicate_centres_across_stacks_lt1e-6deg']} 件",
      f"- 開口0.5°画素Jaccard中央値（マスク後） "
      f"{pixel_overlap['aperture0p5deg']['common_masked']['jaccard_between_stacks']['median']:.4f}、"
      f"帯<1.8θ Jaccard中央値（マスク後） "
      f"{pixel_overlap['bands_lt1p8theta']['common_masked']['jaccard_between_stacks']['median']:.4f}",
      "", "## スタック間相関（非対角、記述のみ）", "",
      "| マップ | 統計量 | 131件平均/中央値 | 14件平均 | ラグ1自己相関 |",
      "|---|---|---:|---:|---:|"]
for name in map_names:
    for stat in ("band0", "aperture0p5deg"):
        e = corr_out[name][stat]
        md.append(f"| {name} | {stat} | {e['across131']['offdiag_corr']['mean']:+.3f}/"
                  f"{e['across131']['offdiag_corr']['median']:+.3f} | "
                  f"{e['across14']['offdiag_corr']['mean']:+.3f} | "
                  f"{e['stack14_mean_series']['lag_autocorr_1_to_10'][0]:+.3f} |")
md += ["", "## 実14件 vs 対照", "",
       f"- Dec範囲: 実14件 {real_vs_ctrl['real14_dec_range_deg']:.1f}° / "
       f"対照中央値 {real_vs_ctrl['ctrl14_dec_range_per_stack_deg']['median']:.1f}°",
       f"- 帯0被覆率平均: 実 {real_vs_ctrl['real14_coverage_band0']['mean']:.3f} / "
       f"対照 {real_vs_ctrl['ctrl14_coverage_band0']['mean']:.3f}",
       f"- θスロット対応 最大差 {real_vs_ctrl['theta_slot_match_max_abs_diff_deg']:.2e}°",
       "", "## Z精度（np.spacing）", "",
       "| 系統 | 銀河TFORM | 銀河spacing中央値 | ランダムTFORM | ランダムspacing中央値 |",
       "|---|---|---:|---|---:|"]
for system in SYSTEMS:
    g, r = zprec[system]["galaxy"], zprec[system]["random"]
    md.append(f"| {system} | {g['z_tform']} | "
              f"{g['spacing_stored_dtype']['median_exact_from_exponent_histogram']:.3e} | "
              f"{r['z_tform']} | "
              f"{r['spacing_stored_dtype']['median_exact_from_exponent_histogram']:.3e} |")
md += [f"- ボイドz文字列表現の小数桁（1228件）: {dict(dec_all)}。"
       "含意される丸め半幅5×10⁻⁴がΔzの支配項。",
       "- tol=1e-4件数は境界近傍件数であり、境界一致件数ではない。",
       "", "## 留保", ""] + [f"- {w}" for w in result["warnings"]]
(BH / "v207_checks.md").write_text("\n".join(md) + "\n")

inputs = [BH / "v207_checks.py", BH / "v207_design.md",
          BH / "v206_checks.json", BH / "v206_manifest.json",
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
manifest = {"round": "v207", "timestamp_jst": now_jst(),
            "script_sha256_at_start": SCRIPT_SHA_AT_START,
            "design_file": "v207_design.md", "design_sha256": DESIGN_SHA,
            "design_shared_alone_before_calculation": f"Drive AI共有 (id {DESIGN_DRIVE_ID})",
            "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "healpy": hp.__version__,
            "cache_used": False, "seed": SEED,
            "inputs": {str(p.relative_to(BH.parent)): sha(p) for p in inputs},
            "elapsed_s": round(time.time() - t0, 1)}
(BH / "v207_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
print("done", round(time.time() - t0), flush=True)
