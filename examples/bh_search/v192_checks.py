#!/usr/bin/env python3
"""v192: post-opening sensitivity analyses (ChatGPT v190/v191 reviews).

Frozen v191 judgement is NOT changed; all results labelled sensitivity.
1. Block bootstrap error both sides (NSIDE2/NSIDE4 spatial blocks):
   real-only (v191 method), corresponding blocks independent draws,
   paired same block multiplicities for real voids and control centres
   (control centres blocked by their own coordinates), control-only diag.
2. badfield unphot complete exclusion: regenerate v188 candidates
   (same seed), apply all MANGLE incl. unphot, redraw ACT253 controls
   150 stacks x 3 seeds, d/A before-after.
3. ACT122 = ACT253 minus Planck673 overlap (131) sensitivity A.
4. Transfer uncertainty from 20 paired sim_inputs/outputs (checkpoint
   records embedded in JSON): per-pair and bootstrap A-scale.
No significance conversion. Descriptive widths only.
"""
from __future__ import annotations
import hashlib, itertools, json, platform, re, sys, time
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import healpy as hp
from scipy import sparse
from scipy.spatial import cKDTree
from astropy.coordinates import SkyCoord
import astropy.units as u

t_start = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
ACT = DATA / "act_dr6_lensing_v1"
GEOM = BH / "boss_random/geometry"
RAND = BH / "boss_random"
NB = 7
EDGES = np.array([0, .125, .25, .375, .5, 1.0, 1.4, 1.8])
SYSTEMS = ["CMASS North", "CMASS South", "LOWZ North", "LOWZ South"]
H = 0.674
warnings = []
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
def now_jst():
    return datetime.now(timezone(timedelta(hours=9))).isoformat()
def log(*a):
    print(*a, f"[{time.time()-t_start:.0f}s]", flush=True)

# ---------- catalogue / sample ----------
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
sys_id = np.array([SYSTEMS.index(s) for s in sample])
ctrl_doc = json.loads((BH / "boss_controls_v188.json").read_text())
ctrl = ctrl_doc["act253"]
key = {(s, i): k for k, (s, i) in enumerate(zip(sample, bid))}
idx = np.array([key[(e.rsplit("|", 1)[0], int(e.rsplit("|", 1)[1]))]
                for e in ctrl["void_ids"]])
sys253 = np.array([SYSTEMS.index(s) for s in ctrl["void_system"]])
counts = np.array([(sys253 == i).sum() for i in range(4)], float)
assert counts.tolist() == [72, 99, 22, 60]
w_sys = counts / counts.sum()
theta253 = theta_b[idx]
stack_ra = np.array(ctrl["stacks_ra_deg"]); stack_dec = np.array(ctrl["stacks_dec_deg"])
assert stack_ra.shape == (150, 253)
filt = np.loadtxt(ACT / "kappa_filter_act_dr6_lensing_v1_baseline.txt")
fl = filt[:1025, 1]
assert np.where(fl == 0)[0].tolist() == [0, 1]
v191 = json.loads((BH / "v191_checks.json").read_text())
v190 = json.loads((BH / "v190_checks.json").read_text())

def alm_to_map256(alm1024):
    m512 = hp.alm2map(alm1024, 512)
    ms = hp.smoothing(m512, fwhm=np.deg2rad(0.5), lmax=1024)
    return hp.ud_grade(ms, 256)

z = np.load(BH / "act_sims_weights_v189.npz")
W = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=z["shape"])
tmap = z["template_map256"]
def unpack(vals):
    stacks_sys = vals[:150 * 4 * NB].reshape(150, 4, NB)
    pervoid = vals[150 * 4 * NB:150 * 4 * NB + 253 * NB].reshape(253, NB)
    sys_real = vals[150 * 4 * NB + 253 * NB:].reshape(4, NB)
    stacks = np.tensordot(stacks_sys, w_sys, axes=([1], [0]))
    return {"stacks_sys": stacks_sys, "pervoid": pervoid, "sys_real": sys_real,
            "stacks": stacks, "ctrl_mean": stacks.mean(axis=0),
            "sys_ctrl_mean": stacks_sys.mean(axis=0),
            "real": w_sys @ sys_real}
_tu = unpack(W @ tmap)
t_vec = (_tu["real"] - _tu["ctrl_mean"]) * 1e4
t_pervoid = _tu["pervoid"] * 1e4
log("t_vec", np.round(t_vec, 3).tolist())

def gls(d, t, C):
    X = np.column_stack([t, np.ones(len(t))]); Ci = np.linalg.inv(C)
    covb = np.linalg.inv(X.T @ Ci @ X)
    beta = covb @ (X.T @ Ci @ d); r = d - X @ beta
    return {"A": float(beta[0]), "c_x1e4": float(beta[1]),
            "formal_se": float(np.sqrt(covb[0, 0])),
            "chi2": float(r @ Ci @ r), "dof": int(len(t) - 2)}
def branch(A, s_max, d):
    if 1.8 / s_max < 2: return "no_judgement_R"
    lo, hi = A - s_max, A + s_max
    sign_ok = bool(d[0] < 0 and d[5] > 0)
    nsa = hi >= 2.25 and lo <= 3.47 and not (lo <= 1 <= hi)
    theory = lo <= 1 <= hi and not (hi >= 2.25 and lo <= 3.47)
    if nsa and sign_ok: return "NSA_range"
    if theory and sign_ok: return "theory"
    return "no_judgement_width"
recs400 = [json.loads(l) for l in (BH / "act_sims_power_checkpoint.jsonl")
           .read_text().splitlines() if l.strip()]
D0 = np.array([r["conditions"]["A0"]["d_x1e4"] for r in recs400])
C_sims = np.cov(D0.T, ddof=1) / 0.980
# linear GLS A projection vector for sims_cov / t_vec
X = np.column_stack([t_vec, np.ones(NB)]); Ci = np.linalg.inv(C_sims)
u_proj = (np.linalg.inv(X.T @ Ci @ X) @ X.T @ Ci)[0]

# ---------- real data map (as v191) + per-centre measurement ----------
alm = hp.read_alm(str(ACT / "kappa_alm_data_act_dr6_lensing_v1_baseline.fits"))
lmax_data = int(hp.Alm.getlmax(len(alm)))
alm1024 = hp.resize_alm(alm, lmax_data, lmax_data, 1024, 1024); del alm
bad = np.where(~np.isfinite(alm1024))[0]
assert all(hp.Alm.getlm(1024, int(i))[0] < 2 for i in bad)
alm1024[bad] = 0.0
alm1024 = hp.almxfl(alm1024, fl)
map256 = alm_to_map256(alm1024)
u191 = unpack(W @ map256)
pervoid = u191["pervoid"] * 1e4
real = u191["real"] * 1e4; ctrl_mean_w = u191["ctrl_mean"] * 1e4
d_v191 = real - ctrl_mean_w
log("d reproduce", np.round(d_v191, 3).tolist(),
    "maxdiff vs v191 json", float(np.max(np.abs(d_v191 - v191["d_x1e4"]))))

_zmask = np.load(ACT / "mask_act_dr6_baseline_nside256_equatorial.npz")
valid256 = _zmask["frac_ge_0p99"] >= 0.99
vec256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
def measure_centres(ra_c, dec_c, th_c, maps):
    """Band means per centre for list of maps (valid256 pixels only).
    Returns array (n_maps, n_centres, NB) x1e4."""
    out = np.zeros((len(maps), len(ra_c), NB))
    for j in range(len(ra_c)):
        c = hp.ang2vec(np.deg2rad(90 - dec_c[j]), np.deg2rad(ra_c[j]))
        pix = hp.query_disc(256, c, np.deg2rad(EDGES[-1] * th_c[j]),
                            inclusive=True)
        ang = np.degrees(np.arccos(np.clip(vec256[pix] @ c, -1, 1))) / th_c[j]
        band = np.searchsorted(EDGES, ang, side="right") - 1
        ok = (band >= 0) & (band < NB) & valid256[pix]
        pix, band = pix[ok], band[ok]
        n = np.bincount(band, minlength=NB).astype(float)
        for mi, m in enumerate(maps):
            s = np.bincount(band, weights=m[pix], minlength=NB)
            out[mi, j] = s / np.maximum(n, 1)
    return out * 1e4
theta_slots = np.tile(theta253, 150)
cv_data, cv_tmpl = measure_centres(stack_ra.ravel(), stack_dec.ravel(),
                                   theta_slots, [map256, tmap])
cv_data = cv_data.reshape(150, 253, NB); cv_tmpl = cv_tmpl.reshape(150, 253, NB)
def ctrl_mean_from(cv, slot_mask=None, weights=None):
    w = w_sys if weights is None else weights
    out = np.zeros(NB)
    for s in range(4):
        m = sys253 == s
        if slot_mask is not None: m = m & slot_mask
        if m.sum(): out += w[s] * cv[:, m].reshape(-1, NB).mean(axis=0)
    return out
ctrl_mean_c = ctrl_mean_from(cv_data)
log("ctrl mean centre vs W maxdiff",
    float(np.max(np.abs(ctrl_mean_c - ctrl_mean_w))))
assert np.max(np.abs(ctrl_mean_c - ctrl_mean_w)) < 0.02

# ---------- 1. block bootstrap both sides ----------
def block_sums(vals, blk, sys_arr, nblk):
    """vals (n,NB); returns sums (nblk,4,NB), counts (nblk,4)."""
    sums = np.zeros((nblk, 4, NB)); cnts = np.zeros((nblk, 4))
    for s in range(4):
        m = sys_arr == s
        for b in range(NB):
            sums[:, s, b] = np.bincount(blk[m], weights=vals[m, b],
                                        minlength=nblk)
        cnts[:, s] = np.bincount(blk[m], minlength=nblk)
    return sums, cnts
def est_from_mult(mult, sums, cnts, w):
    tot_s = np.tensordot(mult, sums, axes=([0], [0]))  # 4xNB
    tot_c = mult @ cnts                                # 4
    out = np.zeros(NB); wsum = 0.0
    for s in range(4):
        if tot_c[s] > 0:
            out += w[s] * tot_s[s] / tot_c[s]; wsum += w[s]
    return out / wsum if wsum > 0 else out
def block_analysis(real_vals, real_ra, real_dec, real_sys, w,
                   cv, cv_ra, cv_dec, cv_sys_slots, t, label,
                   nboot=2000, seed=192):
    """cv: (150,nslot,NB) control centre values; cv_sys_slots per slot."""
    u = None
    Xl = np.column_stack([t, np.ones(NB)]); Cil = np.linalg.inv(C_sims)
    u = (np.linalg.inv(Xl.T @ Cil @ Xl) @ Xl.T @ Cil)[0]
    res = {}
    cv_flat = cv.reshape(-1, NB)
    cv_sys_flat = np.tile(cv_sys_slots, cv.shape[0])
    for nside in (2, 4):
        blk_r = hp.ang2pix(nside, np.deg2rad(90 - real_dec),
                           np.deg2rad(real_ra))
        blk_c = hp.ang2pix(nside, np.deg2rad(90 - cv_dec),
                           np.deg2rad(cv_ra))
        nblk = hp.nside2npix(nside)
        sums_r, cnts_r = block_sums(real_vals, blk_r, real_sys, nblk)
        sums_c, cnts_c = block_sums(cv_flat, blk_c, cv_sys_flat, nblk)
        full_r = est_from_mult(np.ones(nblk), sums_r, cnts_r, w)
        full_c = est_from_mult(np.ones(nblk), sums_c, cnts_c, w)
        rng = np.random.default_rng(seed + nside)
        mult_r = rng.multinomial(nblk, np.ones(nblk) / nblk,
                                 size=nboot).astype(float)
        mult_c = rng.multinomial(nblk, np.ones(nblk) / nblk,
                                 size=nboot).astype(float)
        methods = {"real_only_v191": [], "corresponding_independent": [],
                   "paired_same_multiplicity": [], "control_only_diag": []}
        for i in range(nboot):
            rb = est_from_mult(mult_r[i], sums_r, cnts_r, w)
            cb_ind = est_from_mult(mult_c[i], sums_c, cnts_c, w)
            cb_pair = est_from_mult(mult_r[i], sums_c, cnts_c, w)
            methods["real_only_v191"].append(u @ (rb - full_c))
            methods["corresponding_independent"].append(u @ (rb - cb_ind))
            methods["paired_same_multiplicity"].append(u @ (rb - cb_pair))
            methods["control_only_diag"].append(u @ (full_r - cb_ind))
        entry = {"n_blocks_total": int(nblk),
                 "n_blocks_with_voids": int(len(np.unique(blk_r))),
                 "n_blocks_with_controls": int(len(np.unique(blk_c))),
                 "A_full": float(u @ (full_r - full_c)), "methods": {}}
        for k, v in methods.items():
            v = np.array(v)
            entry["methods"][k] = {"sd": float(v.std(ddof=1)),
                                   "mean_A": float(v.mean()),
                                   "q16_q84": [float(np.quantile(v, .16)),
                                               float(np.quantile(v, .84))]}
        # delete-one-block jackknife, paired (blocks with voids or controls)
        used = np.unique(np.concatenate([blk_r, blk_c]))
        A_jk = []
        for b in used:
            mult = np.ones(nblk); mult[b] = 0
            A_jk.append(u @ (est_from_mult(mult, sums_r, cnts_r, w)
                             - est_from_mult(mult, sums_c, cnts_c, w)))
        A_jk = np.array(A_jk); B = len(used)
        entry["jackknife_paired_sd"] = float(
            np.sqrt(((B - 1) / B) * np.sum((A_jk - A_jk.mean()) ** 2)))
        entry["jackknife_n_blocks"] = int(B)
        res[f"nside{nside}"] = entry
        log(label, f"NS{nside}",
            {k: round(v["sd"], 3) for k, v in entry["methods"].items()},
            "jk", round(entry["jackknife_paired_sd"], 3))
    return res
block_full = block_analysis(pervoid, ra[idx], dec[idx], sys253, w_sys,
                            cv_data, stack_ra.ravel(), stack_dec.ravel(),
                            sys253, t_vec, "block253")
other = {"formal": v191["s_max"]["formal_max_current_separated"],
         "rotation": v191["s_max"]["rotation_sd_200_data_map"],
         "analytic_lge10": v191["s_max"]["analytic_lge10_sd_v190_scaled"]}
block_sd_methods = {}
for method in ("real_only_v191", "corresponding_independent",
               "paired_same_multiplicity"):
    sd = max(block_full[f"nside{ns}"]["methods"][method]["sd"]
             for ns in (2, 4))
    s_max_m = max(sd, *other.values())
    block_sd_methods[method] = {
        "block_sd_max_ns2_ns4": float(sd), "s_max_with_other_components":
        float(s_max_m), "R": float(1.8 / s_max_m),
        "branch_sims_cov_A": branch(v191["fits"]["sims_cov"]["A"],
                                    s_max_m, d_v191)}
log("block s_max methods", block_sd_methods)

# ---------- 3. ACT122 non-overlap ----------
planck_ids = set(ctrl_doc["planck673_injection_reference"]["void_ids"])
act_ids = ctrl["void_ids"]
keep122 = np.array([e not in planck_ids for e in act_ids])
assert keep122.sum() == 122
counts122 = np.array([(sys253[keep122] == i).sum() for i in range(4)], float)
w122 = counts122 / counts122.sum()
real122 = np.zeros(NB)
for s in range(4):
    m = keep122 & (sys253 == s)
    real122 += w122[s] * pervoid[m].mean(axis=0)
ctrl122 = ctrl_mean_from(cv_data, slot_mask=keep122, weights=w122)
d122 = real122 - ctrl122
t_real122 = np.zeros(NB)
for s in range(4):
    m = keep122 & (sys253 == s)
    t_real122 += w122[s] * t_pervoid[m].mean(axis=0)
t122 = t_real122 - ctrl_mean_from(cv_tmpl, slot_mask=keep122, weights=w122)
# subset covariances: stacks subset + per-void subset (separated formula)
stacks122 = np.zeros((150, NB))
for st in range(150):
    for s in range(4):
        m = keep122 & (sys253 == s)
        stacks122[st] += w122[s] * cv_data[st, m].mean(axis=0)
S122 = np.cov(stacks122.T, ddof=1)
C_cur122 = S122 * (1 + 1 / 150)
C_sep122 = S122 / 150
for s in range(4):
    m = keep122 & (sys253 == s)
    C_sep122 = C_sep122 + (w122[s] ** 2) * np.cov(pervoid[m].T, ddof=1) / counts122[s]
fits122 = {name: gls(d122, t122, C) for name, C in
           (("current_subset", C_cur122), ("separated_subset", C_sep122),
            ("sims_cov_full253_for_comparison", C_sims))}
block122 = block_analysis(pervoid[keep122], ra[idx][keep122],
                          dec[idx][keep122], sys253[keep122], w122,
                          cv_data[:, keep122],
                          stack_ra[:, keep122].ravel(),
                          stack_dec[:, keep122].ravel(),
                          sys253[keep122], t122, "block122")
sd122 = max(block122[f"nside{ns}"]["methods"]["paired_same_multiplicity"]["sd"]
            for ns in (2, 4))
s122 = max(sd122, fits122["separated_subset"]["formal_se"])
act122 = {"n": 122, "overlap_with_planck673": 131,
          "counts_by_system": {SYSTEMS[i]: int(counts122[i]) for i in range(4)},
          "weights": w122.tolist(), "d_x1e4": d122.tolist(),
          "t_x1e4": t122.tolist(), "real_x1e4": real122.tolist(),
          "ctrl_x1e4": ctrl122.tolist(), "fits": fits122,
          "block": block122, "paired_block_sd_max": float(sd122),
          "s_sensitivity_max_formal_pairedblock": float(s122),
          "R_sensitivity": float(1.8 / s122),
          "branch_sensitivity_separated_A": branch(
              fits122["separated_subset"]["A"], s122, d122),
          "note": "sensitivity only; subset composition differs, "
                  "not an independent confirmation sample"}
log("ACT122 A", {k: round(v["A"], 3) for k, v in fits122.items()},
    "s", round(s122, 3), act122["branch_sensitivity_separated_A"])

# ---------- 4. transfer uncertainty ----------
pairs = [json.loads(l) for l in
         (BH / "v190_transfer_checkpoint.jsonl").read_text().splitlines()
         if l.strip()]
pairs.sort(key=lambda r: r["sim_id"])
assert len(pairs) == 20
EDGES_L = [(b["L_lo"], b["L_hi"] + 1) for b in pairs[0]["transfer_bins"]]
def template_alm1024():
    PROF_R = np.array([0.0, 0.5, 0.8, 0.95, 1.07, 1.25, 1.6, 2.0])
    PROF_G = np.array([0.007, 0.05, 0.25, 0.70, 1.55, 1.15, 1.02, 1.00])
    g_boss = 1.0 + (0.30 - 1.0) / (PROF_G[0] - 1.0) * (PROF_G - 1.0)
    btab = np.linspace(0, 2.0, 401); ltab = np.zeros_like(btab)
    for i, b in enumerate(btab):
        lm = np.sqrt(max(4.0 - b * b, 0.0))
        if lm == 0: continue
        ls = np.linspace(-lm, lm, 400)
        x = np.sqrt(b * b + ls * ls)
        delta = (np.interp(x, PROF_R, g_boss, left=g_boss[0], right=1.0) - 1.0) / 2.0
        ltab[i] = np.trapezoid(delta, ls)
    pref = (1.5 * 0.315 * (67.4 / 299792.458) ** 2 * (1 + z_b)
            * (dc_b / H) * (1 - (dc_b / H) / (9346 / H)) * (r_b / H))
    vec512 = np.array(hp.pix2vec(512, np.arange(hp.nside2npix(512)))).T
    inj = np.zeros(hp.nside2npix(512))
    for k in range(1228):
        c = hp.ang2vec(np.deg2rad(90 - dec[k]), np.deg2rad(ra[k]))
        pix = hp.query_disc(512, c, np.deg2rad(2.0 * theta_b[k]),
                            inclusive=True)
        x = np.degrees(np.arccos(np.clip(vec512[pix] @ c, -1, 1))) / theta_b[k]
        inj[pix] += pref[k] * np.interp(x, btab, ltab, left=ltab[0], right=0.0)
    return hp.almxfl(hp.map2alm(inj, lmax=1024), fl)
talm = template_alm1024()
def t_of_alm(a):
    uu = unpack(W @ alm_to_map256(a))
    return (uu["real"] - uu["ctrl_mean"]) * 1e4
# t linear in bin slopes: indicator-filter template per bin
t_bin = []
for lo, hi in EDGES_L:
    f_ind = np.zeros(1025); f_ind[lo:hi] = 1.0
    t_bin.append(t_of_alm(hp.almxfl(talm, f_ind)))
t_bin = np.array(t_bin)  # nbin x NB
grad = (t_bin @ u_proj)  # d(A_scale)/d(slope_k), unnormalized
fsky = float(v190["transfer"]["fsky_mask_mean256"])
slopes = np.array([[b["slope"] for b in p["transfer_bins"]] for p in pairs])
nums = np.array([[b["cross_num"] for b in p["transfer_bins"]] for p in pairs])
dens = np.array([[b["input_den"] for b in p["transfer_bins"]] for p in pairs])
pooled = nums.sum(axis=0) / dens.sum(axis=0)
scale_pooled_norm = float(grad @ pooled / fsky)
scale_pooled_raw = float(grad @ pooled)
scale_per_pair_norm = slopes @ grad / fsky
rng_b = np.random.default_rng(192)
boot_scales = []
for _ in range(4000):
    sel = rng_b.integers(0, 20, 20)
    boot_scales.append(grad @ (nums[sel].sum(axis=0)
                               / dens[sel].sum(axis=0)) / fsky)
boot_scales = np.array(boot_scales)
cov_slopes = np.cov(slopes.T, ddof=1)
var_scale_mean = float((grad / fsky) @ cov_slopes @ (grad / fsky) / 20)
A_obs = v191["fits"]["sims_cov"]["A"]
transfer = {
    "n_pairs": 20, "fsky_mask_mean256": fsky,
    "bins": [{"L_lo": int(lo), "L_hi": int(hi - 1),
              "pooled_slope": float(pooled[k]),
              "per_pair_slope_mean": float(slopes[:, k].mean()),
              "per_pair_slope_sd": float(slopes[:, k].std(ddof=1)),
              "slope_se_mean": float(slopes[:, k].std(ddof=1) / np.sqrt(20)),
              "gradient_dAscale_dslope_norm": float(grad[k] / fsky)}
             for k, (lo, hi) in enumerate(EDGES_L)],
    "slope_covariance_across_pairs": cov_slopes.tolist(),
    "A_scale_pooled_normalized": scale_pooled_norm,
    "A_scale_pooled_raw": scale_pooled_raw,
    "A_scale_v190_reported_normalized":
        v190["transfer"]["A_scale_transfer_normalized_by_fsky"],
    "A_scale_masked_template_response_v190":
        v190["transfer"]["A_scale_masked_template_response"],
    "A_scale_per_pair_normalized": scale_per_pair_norm.tolist(),
    "A_scale_per_pair_mean_sd_se": [float(scale_per_pair_norm.mean()),
                                    float(scale_per_pair_norm.std(ddof=1)),
                                    float(scale_per_pair_norm.std(ddof=1)
                                          / np.sqrt(20))],
    "A_scale_bootstrap_pairs_mean_sd_q16_q84":
        [float(boot_scales.mean()), float(boot_scales.std(ddof=1)),
         float(np.quantile(boot_scales, .16)),
         float(np.quantile(boot_scales, .84))],
    "A_scale_se_from_slope_covariance": float(np.sqrt(var_scale_mean)),
    "A_obs_sims_cov": A_obs,
    "A_corrected_divide_by_scale_pooled_norm": float(A_obs / scale_pooled_norm),
    "A_correction_uncertainty_from_scale_se":
        float(abs(A_obs) * boot_scales.std(ddof=1) / scale_pooled_norm ** 2),
    "checkpoint_records": [{"sim_id": p["sim_id"],
                            "input_sha256": p["input_sha256"],
                            "output_sha256": p["output_sha256"],
                            "input_bytes": p["input_bytes"],
                            "output_bytes": p["output_bytes"],
                            "slopes": [b["slope"] for b in p["transfer_bins"]]}
                           for p in pairs],
    "note": ("A_scale linear in bin slopes via indicator-filter template "
             "decomposition; bootstrap resamples 20 pairs (pooled slope). "
             "Low-L bins dominate gradient; per-pair scatter there is "
             "included. Masked-template response 0.996 (v190) is a "
             "deterministic operator diagnostic, not the same quantity "
             "as slope/fsky scale.")}
log("transfer scale pooled norm", round(scale_pooled_norm, 4),
    "boot sd", round(float(boot_scales.std(ddof=1)), 4),
    "per-pair sd", round(float(scale_per_pair_norm.std(ddof=1)), 4))
del talm

# ---------- 2. unphot complete exclusion: regenerate candidates ----------
_basis = SkyCoord(l=[0, 90, 0] * u.deg, b=[0, 0, 90] * u.deg,
                  frame="galactic").icrs
ROT_G2E = np.array([_basis.cartesian.x.value, _basis.cartesian.y.value,
                    _basis.cartesian.z.value])
FILES = ["random0_DR12v5_CMASS_North", "random0_DR12v5_CMASS_South",
         "random0_DR12v5_LOWZ_North", "random0_DR12v5_LOWZ_South"]
cz = np.load(RAND / "random_occupancy256.npz", allow_pickle=True)
foot_sys = [cz["random0_DR12v5_" + s.replace(" ", "_")] > 0 for s in SYSTEMS]
del cz
m4096 = hp.read_map(DATA / "act_dr6_lensing_v1/"
                    "mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits")
act_cov256 = hp.ud_grade((m4096 >= 0.99).astype(np.float32), 256).astype(float)
del m4096
TREE256 = cKDTree(vec256)
def make_candidates(foot, ncand, rng):
    pool = np.where(foot)[0]
    pix = rng.choice(pool, ncand, replace=True)
    vec = vec256[pix].copy()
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
        g = SkyCoord(ra=cra[i:i+25000] * u.deg,
                     dec=cdec[i:i+25000] * u.deg).galactic
        lo[i:i+25000] = g.l.deg; la[i:i+25000] = g.b.deg
        ec[i:i+25000] = np.abs(g.barycentrictrueecliptic.lat.deg)
    return lo, la, ec
BB = [0, 20, 30, 45, 60, 90]; EB = [0, 20, 40, 60, 90]
def cell(absb, abse):
    i = np.clip(np.searchsorted(BB, absb, side="right") - 1, 0, 4)
    j = np.clip(np.searchsorted(EB, abse, side="right") - 1, 0, 3)
    return i * 4 + j
SEED_CAND = 2026122101
rng_ps = np.random.default_rng(SEED_CAND)
parts = []
for si, s in enumerate(SYSTEMS):
    cra, cdec, kf = make_candidates(foot_sys[si], 70000, rng_ps)
    clo, cla, cec = eq2gal_ecl(cra, cdec)
    parts.append({"lon": clo, "lat": cla, "cell": cell(np.abs(cla), cec),
                  "sys": np.full(len(clo), si), "ra": cra, "dec": cdec})
    log("candidates", s, len(clo))
CAND = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
del parts
cand_pts = np.stack([np.cos(np.deg2rad(CAND["dec"])) * np.cos(np.deg2rad(CAND["ra"])),
                     np.cos(np.deg2rad(CAND["dec"])) * np.sin(np.deg2rad(CAND["ra"])),
                     np.sin(np.deg2rad(CAND["dec"]))], axis=1)

def parse_ply_fast(path):
    data = path.read_bytes()
    ncaps = np.array([int(x) for x in re.findall(rb"\(\s*(\d+) caps", data)],
                     dtype=np.int64)
    body = re.sub(rb"(?m)^polygon.*\n", b"", data[data.index(b"\npolygon "):])
    del data
    arr = np.fromstring(body, sep=" "); del body
    assert arr.size % 4 == 0 and arr.size // 4 == ncaps.sum(), path.name
    return arr.reshape(-1, 4), ncaps
def _poly_vertices(caps, ncaps):
    starts = np.concatenate([[0], np.cumsum(ncaps)[:-1]])
    centres = np.zeros((len(ncaps), 3)); radii = np.full(len(ncaps), np.pi)
    nvert = np.zeros(len(ncaps), int)
    for nc in sorted(set(ncaps.tolist())):
        if nc < 2: continue
        polys = np.where(ncaps == nc)[0]
        idxp = starts[polys][:, None] + np.arange(nc)[None, :]
        C = caps[idxp]; verts = []
        for i, j in itertools.combinations(range(nc), 2):
            ni, nj = C[:, i, :3], C[:, j, :3]
            ai = 1 - np.abs(C[:, i, 3]); aj = 1 - np.abs(C[:, j, 3])
            g = np.sum(ni * nj, axis=1); det = 1 - g * g
            ok = np.abs(det) > 1e-12
            alpha = (ai - aj * g) / np.where(ok, det, 1)
            beta = (aj - ai * g) / np.where(ok, det, 1)
            base = alpha[:, None] * ni + beta[:, None] * nj
            rem = 1 - np.sum(base * base, axis=1); ok &= rem >= -1e-9
            cr = np.cross(ni, nj)
            cr /= np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-300)
            for sgn in (1, -1):
                v = base + sgn * np.sqrt(np.maximum(rem, 0))[:, None] * cr
                d = np.einsum("pk,pik->pi", v, C[:, :, :3]); cm = C[:, :, 3]
                sat = np.where(cm >= 0, d >= 1 - cm - 1e-9,
                               d <= 1 + cm + 1e-9).all(axis=1) & ok
                verts.append((polys[sat], v[sat]))
        vp = np.concatenate([a for a, b in verts])
        vv = np.concatenate([b for a, b in verts])
        cen = np.zeros((len(ncaps), 3)); np.add.at(cen, vp, vv)
        cnt = np.bincount(vp, minlength=len(ncaps)); nvert += cnt
        has = np.where(cnt > 0)[0]
        nn = np.linalg.norm(cen[has], axis=1, keepdims=True)
        good = nn[:, 0] > 1e-9; has = has[good]; cen[has] /= nn[good]
        ang = np.arccos(np.clip(np.sum(vv * cen[vp], axis=1), -1, 1))
        rad = np.zeros(len(ncaps)); np.maximum.at(rad, vp, ang)
        loc = {p_: k for k, p_ in enumerate(polys)}
        rows_ = np.array([loc[p_] for p_ in has if p_ in loc])
        if len(rows_):
            Cc = C[rows_]; cc = cen[polys[rows_]]
            for i in range(nc):
                n = Cc[:, i, :3]; a = 1 - np.abs(Cc[:, i, 3])
                uu = cc - np.sum(cc * n, axis=1, keepdims=True) * n
                un = np.linalg.norm(uu, axis=1, keepdims=True)
                uu = np.where(un > 1e-12, uu / np.maximum(un, 1e-300), 0)
                x = a[:, None] * n - np.sqrt(np.maximum(1 - a * a, 0))[:, None] * uu
                d = np.einsum("pk,pik->pi", x, Cc[:, :, :3]); cm = Cc[:, :, 3]
                sat = np.where(cm >= 0, d >= 1 - cm - 1e-9,
                               d <= 1 + cm + 1e-9).all(axis=1) & (un[:, 0] > 1e-12)
                angx = np.arccos(np.clip(np.sum(x * cc, axis=1), -1, 1))
                np.maximum.at(rad, polys[rows_][sat], angx[sat])
        centres[has] = cen[has]; radii[has] = rad[has]
    return centres, radii, nvert
def points_in_polys_fast(pts, caps, ncaps):
    starts = np.concatenate([[0], np.cumsum(ncaps)[:-1]])
    poly_id = np.repeat(np.arange(len(ncaps)), ncaps)
    cm = caps[:, 3]
    r = np.where(cm >= 0, np.arccos(np.clip(1 - cm, -1, 1)),
                 np.pi - np.arccos(np.clip(1 + cm, -1, 1)))
    min_r = np.minimum.reduceat(r, starts)
    is_min = r == min_r[poly_id]
    first = np.full(len(ncaps), len(caps), dtype=np.int64)
    ii = np.where(is_min)[0]
    np.minimum.at(first, poly_id[ii], ii)
    centre = caps[first, :3] * np.where(caps[first, 3] >= 0, 1.0, -1.0)[:, None]
    radius = min_r.copy()
    cen, rad, nv = _poly_vertices(caps, ncaps)
    use = (nv > 0) & (rad < radius)
    centre[use] = cen[use]; radius[use] = rad[use] * 1.05 + np.deg2rad(0.002)
    chord = 2 * np.sin(np.minimum(radius, np.pi) / 2)
    frac = (1 - np.cos(np.minimum(radius, np.pi))) / 2
    order = np.argsort(-frac)
    inside = np.zeros(len(pts), bool)
    active = np.arange(len(pts)); tree = cKDTree(pts); last = len(pts)
    i = 0
    while i < len(order):
        j = i; est = 0.0
        while j < len(order) and j - i < 5000:
            est += frac[order[j]] * len(active)
            if est > 2e6 and j > i: break
            j += 1
        sel = order[i:j]; i = j
        if len(active) == 0: break
        lists = tree.query_ball_point(centre[sel], chord[sel])
        cnts = np.array([len(x) for x in lists])
        if cnts.sum():
            pair_poly = np.repeat(sel, cnts)
            pair_pt = active[np.concatenate(lists).astype(np.int64)]
            cnt = ncaps[pair_poly]
            exp = np.repeat(np.arange(len(pair_pt)), cnt)
            cap_idx = (np.arange(cnt.sum())
                       - np.repeat(np.cumsum(cnt) - cnt, cnt)
                       + np.repeat(starts[pair_poly], cnt))
            d = np.sum(pts[pair_pt[exp]] * caps[cap_idx, :3], axis=1)
            cm_e = caps[cap_idx, 3]
            ok = np.where(cm_e >= 0, d >= 1 - cm_e - 1e-12,
                          d <= 1 + cm_e + 1e-12)
            pair_ok = np.minimum.reduceat(ok.astype(np.int8),
                                          np.cumsum(cnt) - cnt) > 0
            inside[pair_pt[pair_ok]] = True
        if (~inside).sum() < 0.9 * last:
            active = np.where(~inside)[0]; last = len(active)
            if len(active): tree = cKDTree(pts[active])
    return inside

mangle_files = {
    "acceptance_boss_geometry": "boss_geometry_2014_05_28.ply",
    "excl_centerpost": "centerpost_mask_dr12.ply",
    "excl_bright_object": "bright_object_mask_rykoff_pix.ply",
    "excl_badfield_postprocess": "badfield_mask_postprocess_pixs8.ply",
    "excl_collision_priority": "collision_priority_mask_dr12.ply",
    "excl_allsky_bright_star": "allsky_bright_star_mask_pix.ply"}
accept = np.ones(len(cand_pts), bool)
mangle_info = {}
for name, fn in mangle_files.items():
    caps, ncaps = parse_ply_fast(GEOM / fn)
    inside = points_in_polys_fast(cand_pts, caps, ncaps)
    mangle_info[name] = {"file": fn, "n_polygons": int(len(ncaps)),
                         "candidate_inside_frac": float(inside.mean())}
    accept &= inside if name.startswith("acceptance") else ~inside
    log("mangle", name, len(ncaps), round(float(inside.mean()), 5),
        "accept so far", round(float(accept.mean()), 5))
    del caps, ncaps
accept_partial = accept.copy()
log("acceptance partial (v188 reproduction)", float(accept_partial.mean()),
    int(accept_partial.sum()), "/", len(accept_partial))
# unphot: v190 chunked bounding-cap method
unphot_path = GEOM / "badfield_mask_unphot_seeing_extinction_pixs8_dr12.ply"
caps, ncaps = parse_ply_fast(unphot_path)
log("unphot polygons", len(ncaps), "caps", len(caps))
starts = np.concatenate([[0], np.cumsum(ncaps)[:-1]])
def _bounding_caps_chunked():
    centres = np.zeros((len(ncaps), 3), np.float32)
    radii = np.full(len(ncaps), np.pi, np.float32)
    for nc in sorted(set(ncaps.tolist())):
        if nc < 2: continue
        polys_all = np.where(ncaps == nc)[0]
        for j0 in range(0, len(polys_all), 50000):
            polys = polys_all[j0:j0 + 50000]
            idxp = starts[polys][:, None] + np.arange(nc)[None, :]
            C = caps[idxp]; verts_p, verts_v = [], []
            for i, j in itertools.combinations(range(nc), 2):
                ni, nj = C[:, i, :3], C[:, j, :3]
                ai = 1 - np.abs(C[:, i, 3]); aj = 1 - np.abs(C[:, j, 3])
                g = np.sum(ni * nj, axis=1); det = 1 - g * g
                ok = np.abs(det) > 1e-12
                alpha = (ai - aj * g) / np.where(ok, det, 1)
                beta = (aj - ai * g) / np.where(ok, det, 1)
                base = alpha[:, None] * ni + beta[:, None] * nj
                rem = 1 - np.sum(base * base, axis=1); ok &= rem >= -1e-9
                cr = np.cross(ni, nj)
                cr /= np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-300)
                for sgn in (1, -1):
                    v = base + sgn * np.sqrt(np.maximum(rem, 0))[:, None] * cr
                    d = np.einsum("pk,pik->pi", v, C[:, :, :3]); cmv = C[:, :, 3]
                    sat = np.where(cmv >= 0, d >= 1 - cmv - 1e-9,
                                   d <= 1 + cmv + 1e-9).all(axis=1) & ok
                    verts_p.append(np.where(sat)[0]); verts_v.append(v[sat])
            vp = np.concatenate(verts_p); vv = np.concatenate(verts_v)
            cen = np.zeros((len(polys), 3)); np.add.at(cen, vp, vv)
            cnt = np.bincount(vp, minlength=len(polys))
            has = np.where(cnt > 0)[0]
            nn = np.linalg.norm(cen[has], axis=1, keepdims=True)
            good = nn[:, 0] > 1e-9; has = has[good]; cen[has] /= nn[good]
            ang = np.arccos(np.clip(np.sum(vv * cen[vp], axis=1), -1, 1))
            rad = np.zeros(len(polys)); np.maximum.at(rad, vp, ang)
            for i in range(nc):
                n = C[:, i, :3]; a = 1 - np.abs(C[:, i, 3])
                uu = cen - np.sum(cen * n, axis=1, keepdims=True) * n
                un = np.linalg.norm(uu, axis=1, keepdims=True)
                uu = np.where(un > 1e-12, uu / np.maximum(un, 1e-300), 0)
                x = a[:, None] * n - np.sqrt(np.maximum(1 - a * a, 0))[:, None] * uu
                d = np.einsum("pk,pik->pi", x, C[:, :, :3]); cmv = C[:, :, 3]
                sat = np.where(cmv >= 0, d >= 1 - cmv - 1e-9,
                               d <= 1 + cmv + 1e-9).all(axis=1) & (un[:, 0] > 1e-12)
                angx = np.arccos(np.clip(np.sum(x * cen, axis=1), -1, 1))
                np.maximum.at(rad, np.where(sat)[0], angx[sat])
            centres[polys[has]] = cen[has].astype(np.float32)
            radii[polys[has]] = (rad[has] * 1.05
                                 + np.deg2rad(0.002)).astype(np.float32)
        log("unphot bounding caps nc", nc)
    return centres, radii
_bc, _br = _bounding_caps_chunked()
def inside_unphot(pts):
    tree = cKDTree(pts); inside = np.zeros(len(pts), bool)
    chord = 2 * np.sin(np.minimum(_br, np.pi) / 2)
    for j0 in range(0, len(ncaps), 5000):
        sel = np.arange(j0, min(j0 + 5000, len(ncaps)))
        lists = tree.query_ball_point(_bc[sel], chord[sel])
        cnts = np.array([len(x) for x in lists])
        if cnts.sum() == 0: continue
        pair_poly = np.repeat(sel, cnts)
        pair_pt = np.concatenate(lists).astype(np.int64)
        cnt = ncaps[pair_poly]
        exp = np.repeat(np.arange(len(pair_pt)), cnt)
        cap_idx = (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                   + np.repeat(starts[pair_poly], cnt))
        d = np.sum(pts[pair_pt[exp]] * caps[cap_idx, :3], axis=1)
        cm_e = caps[cap_idx, 3]
        ok = np.where(cm_e >= 0, d >= 1 - cm_e - 1e-12,
                      d <= 1 + cm_e + 1e-12)
        pair_ok = np.minimum.reduceat(ok.astype(np.int8),
                                      np.cumsum(cnt) - cnt) > 0
        inside[pair_pt[pair_ok]] = True
    return inside
in_unphot_cand = inside_unphot(cand_pts)
log("unphot candidate inside frac", float(in_unphot_cand.mean()))
accept_complete = accept_partial & ~in_unphot_cand
log("acceptance complete", float(accept_complete.mean()),
    int(accept_complete.sum()))
del caps, _bc, _br
CAND_M = {k: v[accept_complete] for k, v in CAND.items()}
del CAND, cand_pts

def coverage_batch(lons, lats, ths, covmap):
    _la, _lo = np.deg2rad(lats), np.deg2rad(lons)
    cg = np.stack([np.cos(_la) * np.cos(_lo), np.cos(_la) * np.sin(_lo),
                   np.sin(_la)], axis=1)
    c = cg @ ROT_G2E.T
    rad = np.deg2rad(EDGES[NB] * ths)
    lists = TREE256.query_ball_point(c, 2 * np.sin(rad / 2))
    cnts = np.array([len(x) for x in lists])
    pair = np.repeat(np.arange(len(lons)), cnts)
    pix = np.concatenate(lists).astype(int) if cnts.sum() else np.empty(0, int)
    ca = np.sum(vec256[pix] * c[pair], axis=1)
    sep = np.degrees(np.arccos(np.clip(ca, -1, 1))) / ths[pair]
    band = np.searchsorted(EDGES[1:NB + 1], sep, side="right")
    ok = band < NB
    idxb = pair[ok] * NB + band[ok]
    ssum = np.bincount(idxb, weights=covmap[pix[ok]],
                       minlength=len(lons) * NB)
    scnt = np.bincount(idxb, minlength=len(lons) * NB)
    return np.where(scnt > 0, ssum / np.maximum(scnt, 1),
                    0.0).reshape(len(lons), NB)
def draw_controls_act(cand, seed, nstack=150):
    cells_real = cell(np.abs(glat[idx]), ecl[idx])
    pools = {(c_, si): np.where((cand["cell"] == c_)
                                 & (cand["sys"] == si))[0]
             for c_ in range(20) for si in range(4)}
    needed = {(int(cells_real[n]), int(sys253[n])) for n in range(253)}
    assert all(len(pools[k]) > 0 for k in needed)
    r = np.random.default_rng(seed)
    stacks, rejects = [], 0
    for _ in range(nstack):
        chosen = np.empty(253, int); done = np.zeros(253, bool)
        for _round in range(500):
            todo = np.where(~done)[0]
            if len(todo) == 0: break
            pick = np.array([pools[(cells_real[n], sys253[n])][
                r.integers(len(pools[(cells_real[n], sys253[n])]))]
                for n in todo])
            cov = coverage_batch(cand["lon"][pick], cand["lat"][pick],
                                 theta253[todo], act_cov256)
            good = (cov >= 0.9).all(axis=1)
            chosen[todo[good]] = pick[good]; done[todo[good]] = True
            rejects += int((~good).sum())
        assert done.all()
        stacks.append(chosen.copy())
    return stacks, {"rejects": int(rejects),
                    "reject_rate": float(rejects / (rejects + nstack * 253)),
                    "min_needed_pool_size":
                        int(min(len(pools[k]) for k in needed))}
unphot_seeds = [2026122102, 2026122201, 2026122202]
unphot_results = []
for seed in unphot_seeds:
    stacks_idx, info = draw_controls_act(CAND_M, seed)
    ra_new = np.array([[CAND_M["ra"][c] for c in st] for st in stacks_idx])
    dec_new = np.array([[CAND_M["dec"][c] for c in st] for st in stacks_idx])
    nv_data, nv_tmpl = measure_centres(ra_new.ravel(), dec_new.ravel(),
                                       theta_slots, [map256, tmap])
    nv_data = nv_data.reshape(150, 253, NB)
    nv_tmpl = nv_tmpl.reshape(150, 253, NB)
    ctrl_new = ctrl_mean_from(nv_data)
    t_new = _tu["real"] * 1e4 - ctrl_mean_from(nv_tmpl)
    d_new = real - ctrl_new
    stacks_new = np.zeros((150, NB))
    for st in range(150):
        for s in range(4):
            m = sys253 == s
            stacks_new[st] += w_sys[s] * nv_data[st, m].mean(axis=0)
    S_new = np.cov(stacks_new.T, ddof=1)
    C_cur_new = S_new * (1 + 1 / 150)
    C_sep_new = S_new / 150
    for s in range(4):
        m = sys253 == s
        C_sep_new = C_sep_new + (w_sys[s] ** 2) * np.cov(pervoid[m].T, ddof=1) / counts[s]
    fits_new = {name: gls(d_new, t_new, C) for name, C in
                (("current", C_cur_new), ("separated", C_sep_new),
                 ("sims_cov", C_sims))}
    # A with frozen t_vec for direct comparison
    A_frozen_t = gls(d_new, t_vec, C_sims)["A"]
    entry = {"seed": seed, "draw_info": info,
             "ctrl_mean_x1e4": ctrl_new.tolist(),
             "d_x1e4": d_new.tolist(), "t_new_x1e4": t_new.tolist(),
             "delta_d_vs_v191_x1e4": (d_new - d_v191).tolist(),
             "delta_t_vs_frozen_x1e4": (t_new - t_vec).tolist(),
             "fits": fits_new, "A_sims_cov_frozen_t": float(A_frozen_t),
             "branch_design_smax_sims_cov": branch(
                 fits_new["sims_cov"]["A"], v191["s_max"]["s_max_design"],
                 d_new)}
    unphot_results.append(entry)
    log("unphot seed", seed, "A sims", round(fits_new["sims_cov"]["A"], 3),
        "A frozen t", round(A_frozen_t, 3),
        "d centre", round(float(d_new[0]), 2),
        entry["branch_design_smax_sims_cov"])
A_unphot = np.array([e["fits"]["sims_cov"]["A"] for e in unphot_results])
unphot = {
    "candidate_n": int(len(accept_complete)),
    "acceptance_partial_v188_reproduction": float(accept_partial.mean()),
    "acceptance_complete_with_unphot": float(accept_complete.mean()),
    "candidate_unphot_inside_frac": float(in_unphot_cand.mean()),
    "mangle_partial_info": mangle_info,
    "seeds": unphot_seeds, "results": unphot_results,
    "A_sims_cov_mean_seed_sd": [float(A_unphot.mean()),
                                float(A_unphot.std(ddof=1))],
    "A_v191_sims_cov": v191["fits"]["sims_cov"]["A"],
    "note": ("candidates regenerated with v188 seed; complete MANGLE "
             "incl. unphot; composition/strata/coverage rules identical; "
             "sensitivity only, frozen controls/judgement unchanged")}

result = {
    "round": "v192", "timestamp_jst": now_jst(),
    "label": "post-opening sensitivity; frozen v191 judgement unchanged",
    "v191_reference": {"d_x1e4": v191["d_x1e4"], "fits": v191["fits"],
                       "s_max_design": v191["s_max"]["s_max_design"],
                       "R_design": v191["s_max"]["R_design"]},
    "block_both_sides": {"full253": block_full,
                         "other_components": other,
                         "s_max_by_method": block_sd_methods,
                         "method_note": (
                             "spatial blocks NSIDE2/4; control centres "
                             "blocked by own coordinates, system label "
                             "from assigned slot; corresponding = "
                             "independent block draws real/control; "
                             "paired = same block multiplicities; "
                             "composition weights fixed w_sys, system "
                             "means renormalized over selected")},
    "badfield_unphot_complete_exclusion": unphot,
    "act122_nonoverlap": act122,
    "transfer_uncertainty": transfer,
    "branch_stability_summary": {
        "block_methods_branch": {k: v["branch_sims_cov_A"]
                                 for k, v in block_sd_methods.items()},
        "unphot_seeds_branch": [e["branch_design_smax_sims_cov"]
                                for e in unphot_results],
        "act122_branch_sensitivity":
            act122["branch_sensitivity_separated_A"]},
    "warnings": warnings + [
        "sensitivity analyses only; frozen v191 no-judgement unchanged",
        "block bootstrap sd is a spatial-error proxy, not full covariance",
        "ACT122 subset composition differs; not independent confirmation",
        "transfer scale definition ambiguity: slope/fsky vs masked response",
        "A conditional on assumed profile and b=2.0",
        "descriptive widths are not confidence intervals; no significance"],
}
(BH / "v192_checks.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=1))
log("json written")

def fmt(v, nd=3):
    return f"{v:.{nd}f}"
L = ["# v192 感度解析（開封後、凍結判定は変更しない）", "",
     f"v191参照: A(sims_cov)={v191['fits']['sims_cov']['A']:.3f}, "
     f"s_max={v191['s_max']['s_max_design']:.3f}, 無判定。", "",
     "## 1. ブロック誤差（両側）", "",
     "| NSIDE | real-only | corresponding独立 | paired | control-only | JK paired |",
     "|---|---:|---:|---:|---:|---:|"]
for ns in (2, 4):
    e = block_full[f"nside{ns}"]["methods"]
    L.append(f"| {ns} | {e['real_only_v191']['sd']:.3f} | "
             f"{e['corresponding_independent']['sd']:.3f} | "
             f"{e['paired_same_multiplicity']['sd']:.3f} | "
             f"{e['control_only_diag']['sd']:.3f} | "
             f"{block_full[f'nside{ns}']['jackknife_paired_sd']:.3f} |")
L += ["", "| 方式 | block sd(max) | s_max | R | 分岐 |", "|---|---:|---:|---:|---|"]
for k, v in block_sd_methods.items():
    L.append(f"| {k} | {v['block_sd_max_ns2_ns4']:.3f} | "
             f"{v['s_max_with_other_components']:.3f} | {v['R']:.2f} | "
             f"{v['branch_sims_cov_A']} |")
L += ["", "## 2. badfield unphot完全除外", "",
      f"- 候補受入率: 部分除外 {accept_partial.mean():.4f} → "
      f"完全除外 {accept_complete.mean():.4f}",
      f"- A(sims_cov) seed平均 {A_unphot.mean():.3f} ± seed sd "
      f"{A_unphot.std(ddof=1):.3f}（v191 {v191['fits']['sims_cov']['A']:.3f}）",
      "", "| seed | d中心 | d帯5 | A(sims) | A(凍結t) | 分岐 |",
      "|---|---:|---:|---:|---:|---|"]
for e in unphot_results:
    L.append(f"| {e['seed']} | {e['d_x1e4'][0]:.2f} | {e['d_x1e4'][5]:.2f} | "
             f"{e['fits']['sims_cov']['A']:.3f} | "
             f"{e['A_sims_cov_frozen_t']:.3f} | "
             f"{e['branch_design_smax_sims_cov']} |")
L += ["", "## 3. ACT122（Planck重複131除外）", "",
      f"- 構成 {act122['counts_by_system']}",
      f"- d×10⁻⁴ {[round(float(x),2) for x in d122]}",
      f"- A separated {fits122['separated_subset']['A']:.3f} "
      f"(形式SE {fits122['separated_subset']['formal_se']:.3f}), "
      f"current {fits122['current_subset']['A']:.3f}, "
      f"sims_cov比較 {fits122['sims_cov_full253_for_comparison']['A']:.3f}",
      f"- paired block sd {sd122:.3f}, s感度 {s122:.3f}, "
      f"R {1.8/s122:.2f}, 分岐 {act122['branch_sensitivity_separated_A']}",
      "", "## 4. Transfer不確かさ（20組）", "",
      f"- Aスケール pooled正規化 {scale_pooled_norm:.3f} "
      f"(v190 {transfer['A_scale_v190_reported_normalized']:.3f}), "
      f"bootstrap sd {boot_scales.std(ddof=1):.3f}, "
      f"per-pair sd {scale_per_pair_norm.std(ddof=1):.3f}",
      f"- A補正 {A_obs:.3f}/{scale_pooled_norm:.3f} = "
      f"{A_obs/scale_pooled_norm:.3f} ± "
      f"{transfer['A_correction_uncertainty_from_scale_se']:.3f}（scale誤差のみ）",
      "- checkpoint 20組のid/hash/slopeはJSONに収録。", "",
      "## 留保", "",
      "- 感度解析のみ。凍結v191無判定は変更しない",
      "- ブロックsdは空間誤差proxyであり完全共分散ではない",
      "- ACT122は構成が異なり独立確認ではない",
      "- 有意度換算なし"]
(BH / "v192_checks.md").write_text("\n".join(L) + "\n")

inputs = [BH / "boss_controls_v188.json", BH / "v190_checks.json",
          BH / "v191_checks.json", BH / "v192_checks.py",
          BH / "act_sims_weights_v189.npz",
          BH / "act_sims_power_checkpoint.jsonl",
          BH / "v190_transfer_checkpoint.jsonl",
          RAND / "random_occupancy256.npz",
          ACT / "kappa_alm_data_act_dr6_lensing_v1_baseline.fits",
          ACT / "kappa_filter_act_dr6_lensing_v1_baseline.txt",
          ACT / "mask_act_dr6_baseline_nside256_equatorial.npz",
          ACT / "mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits"]
inputs += sorted(GEOM.glob("*.ply"))
manifest = {"round": "v192", "timestamp_jst": now_jst(),
            "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "healpy": hp.__version__,
            "seeds": {"block_bootstrap_base": 192,
                      "transfer_bootstrap": 192,
                      "candidates": SEED_CAND,
                      "unphot_draws": unphot_seeds},
            "inputs": {str(p.relative_to(BH.parent)): sha(p) for p in inputs},
            "elapsed_s": round(time.time() - t_start, 1)}
(BH / "v192_manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=1))
log("done")
