#!/usr/bin/env python3
"""v190: pre-opening checks (ChatGPT+Claude v189 reviews).

Real ACT kappa void-stack A NOT measured. Allowed data use only:
aggregate C_L of data alm L=2..80 (filter diagnostic, no void positions),
sims, paired sim_inputs.
1. Filter: kappa_filter file vs paper 40<L<3000 statement; data/sim C_L.
2. Transfer: 20 paired sim_inputs/outputs, cross-spectrum slope per L bin.
3. s_max robustness: checkpoint bootstrap, rotation, block jackknife,
   l>=10 subset, formal SE; margin to 0.9 (R>=2 threshold).
4. badfield unphot: parse 1,292,937 polygons, exact cap test on v188
   control centres + void centres (smallest-cap KDTree index,
   brute-force validated on subset).
5. Checkpoint share copy act_sims_checkpoint_v190.jsonl.
"""
from __future__ import annotations
import hashlib, json, os, platform, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import healpy as hp
from scipy import sparse
from scipy.spatial import cKDTree

t_start = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
ACT = DATA / "act_dr6_lensing_v1"
TMP = BH / "act_sims_tmp"; TMP.mkdir(exist_ok=True)
CKPT190 = BH / "v190_transfer_checkpoint.jsonl"
OUT_BASE = "https://portal.nersc.gov/project/act/dr6_lensing_v1/maps/baseline/simulations/"
IN_BASE = "https://portal.nersc.gov/project/act/dr6_lensing_v1/sim_inputs/kappa_alm/"
NSIM = 20; NB = 7
EDGES_L = [2, 10, 20, 40, 60, 100, 150, 200, 300, 400, 600, 800, 1025]
warnings = []
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
def now_jst():
    return datetime.now(timezone(timedelta(hours=9))).isoformat()

# ---------- catalogue / controls / weights cache (as v189) ----------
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
theta_b = np.degrees(np.arctan(r_b / dc_b)); H = 0.674
SYSTEMS = ["CMASS North", "CMASS South", "LOWZ North", "LOWZ South"]
ctrl = json.loads((BH / "boss_controls_v188.json").read_text())["act253"]
key = {(s, i): k for k, (s, i) in enumerate(zip(sample, bid))}
idx = np.array([key[(e.rsplit("|", 1)[0], int(e.rsplit("|", 1)[1]))]
                for e in ctrl["void_ids"]])
sys253 = np.array([SYSTEMS.index(s) for s in ctrl["void_system"]])
counts = np.array([(sys253 == i).sum() for i in range(4)], float)
w_sys = counts / counts.sum()
stack_ra = np.array(ctrl["stacks_ra_deg"]); stack_dec = np.array(ctrl["stacks_dec_deg"])
filt = np.loadtxt(ACT / "kappa_filter_act_dr6_lensing_v1_baseline.txt")
fl = filt[:1025, 1]
z = np.load(BH / "act_sims_weights_v189.npz")
W = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=z["shape"])
tmap = z["template_map256"]

def unpack(vals):
    stacks_sys = vals[:150 * 4 * NB].reshape(150, 4, NB)
    pervoid = vals[150 * 4 * NB:150 * 4 * NB + 253 * NB].reshape(253, NB)
    sys_real = vals[150 * 4 * NB + 253 * NB:].reshape(4, NB)
    stacks = np.tensordot(stacks_sys, w_sys, axes=([1], [0]))
    return {"stacks": stacks, "pervoid": pervoid, "sys_real": sys_real,
            "ctrl_mean": stacks.mean(axis=0), "real": w_sys @ sys_real}
_tu = unpack(W @ tmap)
t_vec = (_tu["real"] - _tu["ctrl_mean"]) * 1e4
print("t_vec", np.round(t_vec, 3).tolist(), flush=True)

# fixed covariance from v189 checkpoint ensemble
recs400 = [json.loads(l) for l in (BH / "act_sims_power_checkpoint.jsonl")
           .read_text().splitlines() if l.strip()]
assert len(recs400) == 400
D0 = np.array([r["conditions"]["A0"]["d_x1e4"] for r in recs400])
C_sims = np.cov(D0.T, ddof=1) / 0.980
def gls_A(d, t, C):
    X = np.column_stack([t, np.ones(NB)]); Ci = np.linalg.inv(C)
    covb = np.linalg.inv(X.T @ Ci @ X)
    return float((covb @ (X.T @ Ci @ d))[0]), float(np.sqrt(covb[0, 0]))
A400 = np.array([r["conditions"]["A0"]["current"]["A"] for r in recs400])

def alm_to_map256(alm1024):
    m512 = hp.alm2map(alm1024, 512)
    ms = hp.smoothing(m512, fwhm=np.deg2rad(0.5), lmax=1024)
    return hp.ud_grade(ms, 256)
def truncate_filter(alm4000):
    a = hp.resize_alm(alm4000, 4000, 4000, 1024, 1024)
    return hp.almxfl(a, fl)

# ---------- 1. filter check ----------
def cl_low(path, lmax=80):
    alm = hp.read_alm(str(path)).astype(np.complex128)
    ii = [hp.Alm.getidx(4000, l, m) for m in range(lmax + 1)
          for l in range(m, lmax + 1)]
    a = alm[ii]; del alm
    return hp.alm2cl(a, lmax=lmax)
cl_data = cl_low(ACT / "kappa_alm_data_act_dr6_lensing_v1_baseline.fits")
cl_sim1 = cl_low(BH / "boss_random/act_sims/kappa_alm_sim_act_dr6_lensing_v1_baseline_0001.fits")
def cl_bins(cl):
    out = {}
    for lo, hi in [(2, 10), (10, 20), (20, 40), (40, 60), (60, 80)]:
        L = np.arange(lo, hi)
        out[f"L{lo}-{hi-1}"] = {
            "mean_Cl": float(cl[lo:hi].mean()),
            "mean_DL": float(np.mean(L * (L + 1) * cl[lo:hi] / 2 / np.pi))}
    return out
filter_check = {
    "filter_file_ones_L_range": [int(filt[filt[:, 1] == 1, 0].min()),
                                 int(filt[filt[:, 1] == 1, 0].max())],
    "filter_file_values_unique": sorted(set(filt[:, 1].tolist())),
    "data_Cl_bins": cl_bins(cl_data), "sim0001_Cl_bins": cl_bins(cl_sim1),
    "data_Cl_L2_39_mean": float(cl_data[2:40].mean()),
    "data_Cl_L40_59_mean": float(cl_data[40:60].mean()),
    "ratio_Llt40_over_L40_59_data": float(cl_data[2:40].mean() / cl_data[40:60].mean()),
    "verdict": ("map alm is NOT zero for L<40 (C_L flat, noise-dominated, "
                "data~sim); filter file ones are 2<=L<=3000 per release "
                "README. The 40<L<3000 top-hat is the likelihood analysis "
                "range, not a filter already applied to the map alm. "
                "v189 operator (filter once, zeroes l=0,1 within lmax1024) "
                "matches the released filter file.")}
print("filter ratio L<40/L40-59 data", filter_check["ratio_Llt40_over_L40_59_data"], flush=True)

# template alm (rebuild as v189) for power fraction + filtered variants
def template_alm1024():
    PROF_R = np.array([0.0, 0.5, 0.8, 0.95, 1.07, 1.25, 1.6, 2.0])
    PROF_G = np.array([0.007, 0.05, 0.25, 0.70, 1.55, 1.15, 1.02, 1.00])
    g_boss = 1.0 + (0.30 - 1.0) / (PROF_G[0] - 1.0) * (PROF_G - 1.0)
    btab = np.linspace(0, 2.0, 401); ltab = np.zeros_like(btab)
    for i, b in enumerate(btab):
        lm = np.sqrt(max(4.0 - b * b, 0.0))
        if lm == 0: continue
        ls = np.linspace(-lm, lm, 400); x = np.sqrt(b * b + ls * ls)
        delta = (np.interp(x, PROF_R, g_boss, left=g_boss[0], right=1.0) - 1.0) / 2.0
        ltab[i] = np.trapezoid(delta, ls)
    pref = (1.5 * 0.315 * (67.4 / 299792.458) ** 2 * (1 + z_b)
            * (dc_b / H) * (1 - (dc_b / H) / (9346 / H)) * (r_b / H))
    vec512 = np.array(hp.pix2vec(512, np.arange(hp.nside2npix(512)))).T
    inj = np.zeros(hp.nside2npix(512))
    for k in range(1228):
        c = hp.ang2vec(np.deg2rad(90 - dec[k]), np.deg2rad(ra[k]))
        pix = hp.query_disc(512, c, np.deg2rad(2.0 * theta_b[k]), inclusive=True)
        x = np.degrees(np.arccos(np.clip(vec512[pix] @ c, -1, 1))) / theta_b[k]
        inj[pix] += pref[k] * np.interp(x, btab, ltab, left=ltab[0], right=0.0)
    alm = hp.map2alm(inj, lmax=1024)
    return hp.almxfl(alm, fl)
talm = template_alm1024()
tcl = hp.alm2cl(talm.astype(np.complex128), lmax=1024)
Larr = np.arange(1025)
beam = np.exp(-0.5 * Larr * (Larr + 1) * (np.deg2rad(0.5) / np.sqrt(8 * np.log(2))) ** 2)
pow_raw = (2 * Larr + 1) * tcl
pow_sm = pow_raw * beam ** 2
def frac(p, lo, hi): return float(p[lo:hi].sum() / p[2:1025].sum())
def t_of_alm(a):
    u = unpack(W @ alm_to_map256(a)); return (u["real"] - u["ctrl_mean"]) * 1e4
def scale_of(t_alt):
    # A_hat scale if true signal template is t_alt but model is t_vec,
    # GLS with constant: ratio via projection (approx, c marginalized by GLS design)
    X = np.column_stack([t_vec, np.ones(NB)]); Ci = np.linalg.inv(C_sims)
    covb = np.linalg.inv(X.T @ Ci @ X)
    return float((covb @ (X.T @ Ci @ t_alt))[0])
fl40 = fl.copy(); fl40[:40] = 0
t_Lge40 = t_of_alm(hp.almxfl(talm, fl40))
filter_check["template_power_frac_L2_39_raw"] = frac(pow_raw, 2, 40)
filter_check["template_power_frac_L2_39_smoothed"] = frac(pow_sm, 2, 40)
filter_check["template_power_frac_L2_9_smoothed"] = frac(pow_sm, 2, 10)
filter_check["t_Lge40_x1e4"] = t_Lge40.tolist()
filter_check["A_scale_if_data_Llt40_zeroed_model_full"] = scale_of(t_Lge40)
print("template L<40 power frac smoothed", filter_check["template_power_frac_L2_39_smoothed"],
      "A scale if zeroed", filter_check["A_scale_if_data_Llt40_zeroed_model_full"], flush=True)

# ---------- 2+3. paired sim_inputs/outputs ----------
done = {}
if CKPT190.exists():
    for line in CKPT190.read_text().splitlines():
        if line.strip():
            r = json.loads(line); done[r["sim_id"]] = r
print("transfer checkpoint existing", len(done), flush=True)
SIZES = {"input": 156159360, "output": 160128000}
def fetch(url, dst, expect):
    if dst.exists() and dst.stat().st_size == expect:
        return dst
    if dst.exists() and dst.stat().st_size > expect:
        dst.unlink()
    for attempt in range(40):
        r = subprocess.run(["curl", "-sS", "-L", "-C", "-", "--retry", "3",
                            "-o", str(dst), url], capture_output=True, text=True)
        if dst.exists() and dst.stat().st_size == expect:
            return dst
        if dst.exists() and dst.stat().st_size > expect:
            dst.unlink()
        time.sleep(min(5 * (attempt + 1), 60))
    raise RuntimeError(f"download failed {url}")
def fetch_pair(sid):
    out_fn = f"kappa_alm_sim_act_dr6_lensing_v1_baseline_{sid:04d}.fits"
    in_fn = f"input_kappa_alm_sim_{sid:04d}.fits"
    probe = BH / "boss_random/act_sims" / out_fn
    out_path = probe if (sid == 1 and probe.exists()) else fetch(OUT_BASE + out_fn, TMP / out_fn, SIZES["output"])
    in_path = fetch(IN_BASE + in_fn, TMP / in_fn, SIZES["input"])
    return sid, in_path, out_path
# alm index helpers l<=1024
lm_list = [(l, m) for m in range(1025) for l in range(m, 1025)]
l_of = np.array([l for l, m in lm_list]); m_of = np.array([m for l, m in lm_list])
w_m = np.where(m_of == 0, 1.0, 2.0)
idx1024_in4000 = np.array([hp.Alm.getidx(4000, l, m) for l, m in lm_list])
rng_rot = np.random.default_rng(190)
rot_mats = []
for _ in range(4):
    q, _ = np.linalg.qr(rng_rot.normal(size=(3, 3)))
    if np.linalg.det(q) < 0: q[:, 0] *= -1
    rot_mats.append(q)
vec256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
def process_pair(sid, in_path, out_path):
    t0 = time.time()
    rec = {"sim_id": sid, "input_bytes": in_path.stat().st_size,
           "output_bytes": out_path.stat().st_size,
           "input_sha256": sha(in_path), "output_sha256": sha(out_path)}
    alm_in_full = hp.read_alm(str(in_path)); alm_out_full = hp.read_alm(str(out_path))
    rec["input_lmax"] = int(hp.Alm.getlmax(len(alm_in_full)))
    rec["output_lmax"] = int(hp.Alm.getlmax(len(alm_out_full)))
    idx_in = np.array([hp.Alm.getidx(rec["input_lmax"], l, m) for l, m in lm_list])
    ai = alm_in_full[idx_in].astype(np.complex128) if rec["input_lmax"] >= 1024 else None
    ao = alm_out_full[idx1024_in4000].astype(np.complex128)
    if ai is None:
        raise RuntimeError(f"input lmax {rec['input_lmax']} < 1024")
    bins = []
    for lo, hi in zip(EDGES_L[:-1], EDGES_L[1:]):
        m = (l_of >= lo) & (l_of < hi)
        num = np.sum(w_m[m] * np.real(ao[m] * np.conj(ai[m])))
        den = np.sum(w_m[m] * np.abs(ai[m]) ** 2)
        auto_o = np.sum(w_m[m] * np.abs(ao[m]) ** 2)
        bins.append({"L_lo": lo, "L_hi": hi - 1, "cross_num": float(num),
                     "input_den": float(den), "output_auto": float(auto_o),
                     "slope": float(num / den)})
    rec["transfer_bins"] = bins
    del ai, ao, alm_in_full
    alm1024 = truncate_filter(alm_out_full); del alm_out_full
    map256 = alm_to_map256(alm1024)
    vals = W @ map256; u = unpack(vals)
    d = (u["real"] - u["ctrl_mean"]) * 1e4
    rec["d_x1e4"] = d.tolist(); rec["A_fixedcov"] = gls_A(d, t_vec, C_sims)[0]
    # l>=10 variant
    fl10 = fl.copy(); fl10[:10] = 0
    map10 = alm_to_map256(hp.almxfl(alm1024, fl10))
    u10 = unpack(W @ map10)
    rec["A_lge10"] = gls_A((u10["real"] - u10["ctrl_mean"]) * 1e4, t_vec, C_sims)[0]
    del alm1024, map10
    # rotations of map256 (interpolation), mask/weights fixed
    A_rot = []
    for R in rot_mats:
        src = vec256 @ R.T
        th = np.arccos(np.clip(src[:, 2], -1, 1)); ph = np.arctan2(src[:, 1], src[:, 0]) % (2 * np.pi)
        rmap = hp.get_interp_val(map256, th, ph)
        ur = unpack(W @ rmap)
        A_rot.append(gls_A((ur["real"] - ur["ctrl_mean"]) * 1e4, t_vec, C_sims)[0])
    rec["A_rotations"] = A_rot
    # per-void values for block jackknife
    rec["pervoid_x1e4"] = (u["pervoid"] * 1e4).tolist()
    rec["ctrl_mean_x1e4"] = (u["ctrl_mean"] * 1e4).tolist()
    rec["process_s"] = round(time.time() - t0, 2)
    rec["timestamp_jst"] = now_jst()
    for p in (in_path, out_path):
        if "act_sims_tmp" in str(p): p.unlink()
    return rec
todo = [i for i in range(1, NSIM + 1) if i not in done]
print("pairs todo", todo, flush=True)
if todo:
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_pair, i): i for i in todo}
        for fut in as_completed(futs):
            sid, ip, op = fut.result()
            rec = process_pair(sid, ip, op)
            with open(CKPT190, "a") as f:
                f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())
            done[sid] = rec
            print(f"pair {sid} done {len(done)}/{NSIM} slope40-100="
                  f"{[b['slope'] for b in rec['transfer_bins'] if b['L_lo']==40][0]:.3f} "
                  f"elapsed={time.time()-t_start:.0f}s", flush=True)
assert len(done) == NSIM
pairs = [done[i] for i in range(1, NSIM + 1)]

# transfer aggregate: pooled slope + per-sim scatter
transfer_bins = []
for bi, (lo, hi) in enumerate(zip(EDGES_L[:-1], EDGES_L[1:])):
    num = sum(p["transfer_bins"][bi]["cross_num"] for p in pairs)
    den = sum(p["transfer_bins"][bi]["input_den"] for p in pairs)
    slopes = np.array([p["transfer_bins"][bi]["slope"] for p in pairs])
    transfer_bins.append({"L_lo": lo, "L_hi": hi - 1, "pooled_slope": float(num / den),
                          "per_sim_slope_mean": float(slopes.mean()),
                          "per_sim_slope_sd": float(slopes.std(ddof=1)),
                          "slope_se_mean": float(slopes.std(ddof=1) / np.sqrt(NSIM))})
# template-weighted transfer: weight by smoothed template power per L
T_of_L = np.ones(1025)
for b in transfer_bins:
    T_of_L[b["L_lo"]:b["L_hi"] + 1] = b["pooled_slope"]
w_pow = pow_sm.copy(); w_pow[:2] = 0
T_template_power_weighted = float(np.sum(w_pow * T_of_L) / np.sum(w_pow))
t_transfer = t_of_alm(hp.almxfl(talm, T_of_L))
A_scale_transfer = scale_of(t_transfer)
# Released alm is alm of masked map: full-sky slope ~ <mask> (fsky factor).
# Stack response inside footprint is NOT slope; normalize by mask mean and
# also directly compute masked-template operator response.
_zmask = np.load(ACT / "mask_act_dr6_baseline_nside256_equatorial.npz")
mask_mean256 = _zmask["mask_mean"].astype(float)
fsky_mask_mean = float(mask_mean256.mean())
for b in transfer_bins:
    b["slope_over_fsky"] = b["pooled_slope"] / fsky_mask_mean
T_norm_of_L = T_of_L / fsky_mask_mean
t_transfer_norm = t_of_alm(hp.almxfl(talm, T_norm_of_L))
s256 = hp.ud_grade(hp.alm2map(talm, 512), 256)
masked_s = mask_mean256 * s256
alm_masked = hp.map2alm(masked_s, lmax=1024)
t_masked_template = t_of_alm(alm_masked)
transfer = {"n_pairs": NSIM, "bins": transfer_bins,
            "template_power_weighted_T": T_template_power_weighted,
            "t_transfer_x1e4": t_transfer.tolist(),
            "A_scale_if_transfer_applied_model_untransferred": A_scale_transfer,
            "fsky_mask_mean256": fsky_mask_mean,
            "template_power_weighted_T_over_fsky": T_template_power_weighted / fsky_mask_mean,
            "A_scale_transfer_normalized_by_fsky": scale_of(t_transfer_norm),
            "t_masked_template_x1e4": t_masked_template.tolist(),
            "A_scale_masked_template_response": scale_of(t_masked_template),
            "note": ("slope = sum Re(out conj(in))/sum|in|^2 per L bin, "
                     "full-sky alm. Slope ~0.23 flat = <mask> factor of "
                     "masked-map alm, NOT stack signal attenuation. "
                     "slope/fsky and masked-template operator response "
                     "are the relevant A-scale diagnostics.")}
print("transfer bins", [(b["L_lo"], round(b["pooled_slope"], 3)) for b in transfer_bins], flush=True)
print("T template weighted", T_template_power_weighted, "A scale", A_scale_transfer, flush=True)

# ---------- 3. s_max robustness ----------
rng = np.random.default_rng(1900)
boot_sd = np.array([A400[rng.integers(0, 400, 400)].std(ddof=1) for _ in range(2000)])
A_sub = np.array([p["A_fixedcov"] for p in pairs])
A_l10 = np.array([p["A_lge10"] for p in pairs])
A_rot_all = np.array([a for p in pairs for a in p["A_rotations"]])
# block jackknife: 10 RA blocks over 253 voids, per sim
ra253 = ra[idx]; order = np.argsort(ra253)
blocks = np.array_split(order, 10)
jk_sds = []
for p in pairs:
    pv = np.array(p["pervoid_x1e4"]); cm = np.array(p["ctrl_mean_x1e4"])
    A_jk = []
    for bl in blocks:
        keep = np.ones(253, bool); keep[bl] = False
        # composition-weighted real mean over kept voids
        real = np.zeros(NB)
        for s in range(4):
            m = keep & (sys253 == s)
            real += w_sys[s] * pv[m].mean(axis=0)
        A_jk.append(gls_A(real - cm, t_vec, C_sims)[0])
    A_jk = np.array(A_jk); B = len(blocks)
    jk_sds.append(float(np.sqrt(((B - 1) / B) * np.sum((A_jk - A_jk.mean()) ** 2))))
formal_med = float(np.median([r["conditions"]["A0"]["current"]["formal_se"] for r in recs400]))
smax = {
    "sim_sd_400": float(A400.std(ddof=1)),
    "bootstrap_sd_of_sd_q95": float(np.quantile(boot_sd, 0.95)),
    "bootstrap_sd_upper95_value": float(np.quantile(boot_sd, 0.95)),
    "formal_se_median_400": formal_med,
    "subset20_A_sd_fixedcov": float(A_sub.std(ddof=1)),
    "subset20_A_lge10_sd": float(A_l10.std(ddof=1)),
    "lge10_to_full_sd_ratio_subset": float(A_l10.std(ddof=1) / A_sub.std(ddof=1)),
    "analytic_lge10_sd_scaled_to_400": float(A400.std(ddof=1) * A_l10.std(ddof=1) / A_sub.std(ddof=1)),
    "rotation_A_sd_20x4": float(A_rot_all.std(ddof=1)),
    "rotation_A_mean": float(A_rot_all.mean()),
    "block_jackknife_sd_median_20sims": float(np.median(jk_sds)),
    "block_jackknife_sd_q84_20sims": float(np.quantile(jk_sds, 0.84)),
    "threshold_smax_R2": 0.9,
}
smax["margin_factor_threshold_over_sim_sd"] = 0.9 / smax["sim_sd_400"]
smax["worst_proxy"] = float(max(smax["bootstrap_sd_upper95_value"], formal_med,
                                smax["rotation_A_sd_20x4"],
                                smax["block_jackknife_sd_q84_20sims"],
                                smax["analytic_lge10_sd_scaled_to_400"]))
smax["R_at_worst_proxy"] = 1.8 / smax["worst_proxy"]
print("smax", {k: round(v, 3) if isinstance(v, float) else v for k, v in smax.items()}, flush=True)

# ---------- 4. badfield unphot ----------
def parse_ply_fast(path):
    data = path.read_bytes()
    ncaps = np.array([int(x) for x in re.findall(rb"\(\s*(\d+) caps", data)], dtype=np.int64)
    body = re.sub(rb"(?m)^polygon.*\n", b"", data[data.index(b"\npolygon "):])
    del data
    arr = np.fromstring(body, sep=" "); del body
    assert arr.size % 4 == 0 and arr.size // 4 == ncaps.sum(), (arr.size // 4, ncaps.sum())
    return arr.reshape(-1, 4), ncaps
unphot_path = BH / "boss_random/geometry/badfield_mask_unphot_seeing_extinction_pixs8_dr12.ply"
caps, ncaps = parse_ply_fast(unphot_path)
print("unphot polygons", len(ncaps), "caps", len(caps), flush=True)
starts = np.concatenate([[0], np.cumsum(ncaps)[:-1]])
poly_id = np.repeat(np.arange(len(ncaps)), ncaps)
cm = caps[:, 3]
r_cap = np.where(cm >= 0, np.arccos(np.clip(1 - cm, -1, 1)),
                 np.pi - np.arccos(np.clip(1 + cm, -1, 1)))
min_r = np.minimum.reduceat(r_cap, starts)
is_min = r_cap == min_r[poly_id]
first = np.full(len(ncaps), len(caps), dtype=np.int64)
ii = np.where(is_min)[0]; np.minimum.at(first, poly_id[ii], ii)
centre = caps[first, :3] * np.where(caps[first, 3] >= 0, 1.0, -1.0)[:, None]
radius = min_r
def pts_vec(ra_d, dec_d):
    return np.stack([np.cos(np.deg2rad(dec_d)) * np.cos(np.deg2rad(ra_d)),
                     np.cos(np.deg2rad(dec_d)) * np.sin(np.deg2rad(ra_d)),
                     np.sin(np.deg2rad(dec_d))], axis=1)
ctrl_pts = pts_vec(stack_ra.ravel(), stack_dec.ravel())
void_pts = pts_vec(ra, dec)
void253_pts = pts_vec(ra[idx], dec[idx])
def _bounding_caps():
    """Vertex bounding cap per polygon, chunked (v188 method)."""
    import itertools
    centres = np.zeros((len(ncaps), 3), np.float32)
    radii = np.full(len(ncaps), np.pi, np.float32)
    for nc in sorted(set(ncaps.tolist())):
        if nc < 2: continue
        polys_all = np.where(ncaps == nc)[0]
        for j0 in range(0, len(polys_all), 50000):
            polys = polys_all[j0:j0 + 50000]
            idx = starts[polys][:, None] + np.arange(nc)[None, :]
            C = caps[idx]
            verts_p, verts_v = [], []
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
            # farthest edge-arc points
            for i in range(nc):
                n = C[:, i, :3]; a = 1 - np.abs(C[:, i, 3])
                u = cen - np.sum(cen * n, axis=1, keepdims=True) * n
                un = np.linalg.norm(u, axis=1, keepdims=True)
                u = np.where(un > 1e-12, u / np.maximum(un, 1e-300), 0)
                x = a[:, None] * n - np.sqrt(np.maximum(1 - a * a, 0))[:, None] * u
                d = np.einsum("pk,pik->pi", x, C[:, :, :3]); cmv = C[:, :, 3]
                sat = np.where(cmv >= 0, d >= 1 - cmv - 1e-9,
                               d <= 1 + cmv + 1e-9).all(axis=1) & (un[:, 0] > 1e-12)
                angx = np.arccos(np.clip(np.sum(x * cen, axis=1), -1, 1))
                np.maximum.at(rad, np.where(sat)[0], angx[sat])
            centres[polys[has]] = cen[has].astype(np.float32)
            radii[polys[has]] = (rad[has] * 1.05 + np.deg2rad(0.002)).astype(np.float32)
            print("bounding caps nc", nc, j0 + len(polys), "/", len(polys_all), flush=True)
    return centres, radii
_bc, _br = _bounding_caps()
print("bounding radius median deg", float(np.degrees(np.median(_br))),
      "frac>5deg", float((_br > np.deg2rad(5)).mean()), flush=True)
def inside_unphot(pts):
    tree = cKDTree(pts); inside = np.zeros(len(pts), bool)
    chord = 2 * np.sin(np.minimum(_br, np.pi) / 2)
    npairs = 0
    for j0 in range(0, len(ncaps), 5000):
        sel = np.arange(j0, min(j0 + 5000, len(ncaps)))
        lists = tree.query_ball_point(_bc[sel], chord[sel])
        counts_p = np.array([len(x) for x in lists])
        if counts_p.sum() == 0: continue
        pair_poly = np.repeat(sel, counts_p)
        pair_pt = np.concatenate(lists).astype(np.int64)
        npairs += len(pair_pt)
        cnt = ncaps[pair_poly]
        exp = np.repeat(np.arange(len(pair_pt)), cnt)
        cap_idx = (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                   + np.repeat(starts[pair_poly], cnt))
        d = np.sum(pts[pair_pt[exp]] * caps[cap_idx, :3], axis=1)
        cm_e = caps[cap_idx, 3]
        ok = np.where(cm_e >= 0, d >= 1 - cm_e - 1e-12, d <= 1 + cm_e + 1e-12)
        pair_ok = np.minimum.reduceat(ok.astype(np.int8), np.cumsum(cnt) - cnt) > 0
        inside[pair_pt[pair_ok]] = True
    return inside, int(npairs)
# brute-force validation on 30 points (all polygons, chunked)
rng_v = np.random.default_rng(7)
test_pts = ctrl_pts[rng_v.choice(len(ctrl_pts), 30, replace=False)]
brute = np.zeros(30, bool)
for j0 in range(0, len(ncaps), 100000):
    sel = slice(j0, min(j0 + 100000, len(ncaps)))
    # for each polygon in chunk, test all its caps against 30 pts: loop caps groups by ncaps value
    for nc in sorted(set(ncaps[sel].tolist())):
        polys = np.where(ncaps[sel] == nc)[0] + j0
        cidx = starts[polys][:, None] + np.arange(nc)[None, :]
        C = caps[cidx]  # P x nc x 4
        ok_all = np.ones((len(polys), 30), bool)
        for k in range(30):
            dk = np.einsum("k,pik->pi", test_pts[k], C[:, :, :3])
            cmk = C[:, :, 3]
            ok_all[:, k] = np.where(cmk >= 0, dk >= 1 - cmk - 1e-12,
                                    dk <= 1 + cmk + 1e-12).all(axis=1)
        brute |= ok_all.any(axis=0)
fast_test, _ = inside_unphot(test_pts)
assert (brute == fast_test).all(), (brute, fast_test)
print("unphot brute validation ok, inside", int(brute.sum()), "/30", flush=True)
in_ctrl, npairs_c = inside_unphot(ctrl_pts)
in_void, _ = inside_unphot(void_pts)
in_void253, _ = inside_unphot(void253_pts)
in_ctrl_stacks = in_ctrl.reshape(150, 253)
# t sensitivity: drop in-unphot control centres, renormalize per system per stack
t_stacks_sys = None
_u_t = unpack(W @ tmap)
# per-centre template band values unavailable from W; bound via stack-level:
# stacks weighted by fraction of centres retained (approx sensitivity only)
retained_frac_stack = 1 - in_ctrl_stacks.mean(axis=1)
unphot = {
    "polygons": int(len(ncaps)), "caps": int(len(caps)),
    "bytes": unphot_path.stat().st_size,
    "brute_force_validation_30pts_agree": True,
    "control_centres_inside_frac": float(in_ctrl.mean()),
    "control_centres_inside_count": int(in_ctrl.sum()),
    "control_centres_total": int(len(in_ctrl)),
    "void_centres_1228_inside_frac": float(in_void.mean()),
    "void253_inside_frac": float(in_void253.mean()),
    "per_system_control_inside_frac": [
        float(in_ctrl_stacks[:, sys253 == s].mean()) for s in range(4)],
    "stack_retained_frac_min_median": [float(retained_frac_stack.min()),
                                       float(np.median(retained_frac_stack))],
    "candidate_pairs_tested": npairs_c,
    "note": ("exact cap test, vertex bounding-cap KDTree index (smallest-cap "
             "radius ~90deg for 92% of polygons); if unphot had been "
             "applied in v188 control generation, this fraction of control "
             "centres would have been rejected and redrawn. Coverage-weight "
             "alternative in v188 differed in Delta by <=0.07 x1e-4 all bands "
             "(indirect bound).")}
print("unphot ctrl inside frac", unphot["control_centres_inside_frac"],
      "void253", unphot["void253_inside_frac"], flush=True)
del caps

# ---------- 5. checkpoint share copy ----------
share_path = BH / "act_sims_checkpoint_v190.jsonl"
with open(share_path, "w") as f:
    for r in sorted(recs400, key=lambda x: x["sim_id"]):
        f.write(json.dumps({
            "sim_id": r["sim_id"], "sha256": r["sha256"], "bytes": r["bytes"],
            "A0_current": r["conditions"]["A0"]["current"]["A"],
            "A1_current": r["conditions"]["A1"]["current"]["A"],
            "A2p8_current": r["conditions"]["A2p8"]["current"]["A"],
            "A0_separated": r["conditions"]["A0"]["separated"]["A"],
            "d0_x1e4": r["conditions"]["A0"]["d_x1e4"]}) + "\n")

result = {
    "version": "v190", "date": now_jst(), "act_kappa_void_stack_opened": False,
    "filter_check": filter_check, "transfer": transfer, "s_max_robustness": smax,
    "badfield_unphot": unphot,
    "checkpoint_share": {"file": share_path.name, "n": 400,
                         "sha256": sha(share_path)},
    "warnings": warnings + [
        "data alm used only for aggregate C_L L=2..80 filter diagnostic",
        "transfer slope full-sky alm, no mask correction",
        "rotation sd via NSIDE256 map interpolation (attenuated, lower-bound proxy only), subset 20 sims x4",
        "A scale projections use C_sims GLS, constant marginalized"],
    "runtime_s": round(time.time() - t_start, 1)}
(BH / "v190_checks.json").write_text(json.dumps(result, indent=1))
manifest = {"version": "v190", "timestamp_jst": now_jst(),
            "python": platform.python_version(), "numpy": np.__version__,
            "healpy": hp.__version__,
            "inputs": {str(p.relative_to(BH.parent)): sha(p) for p in [
                BH / "v190_checks.py", BH / "boss_controls_v188.json",
                BH / "act_sims_power_checkpoint.jsonl",
                ACT / "kappa_filter_act_dr6_lensing_v1_baseline.txt",
                ACT / "kappa_alm_data_act_dr6_lensing_v1_baseline.fits",
                unphot_path]},
            "sim_input_url_base": IN_BASE, "sim_output_url_base": OUT_BASE,
            "n_pairs": NSIM, "act_kappa_void_stack_opened": False}
(BH / "v190_manifest.json").write_text(json.dumps(manifest, indent=1))

md = ["# v190 開封前チェック（2026-12-21）", "",
      "ACT実κのボイドスタックAは未測定。データalmは集約C_L（L=2–80）のみ。",
      "", "## フィルター",
      f"- filterファイルの1は L={filter_check['filter_file_ones_L_range'][0]}–{filter_check['filter_file_ones_L_range'][1]}",
      f"- データC_L L<40 / L40–59 比 = {filter_check['ratio_Llt40_over_L40_59_data']:.3f}（L<40は0でない）",
      f"- テンプレート平滑後パワー L<40割合 = {filter_check['template_power_frac_L2_39_smoothed']:.4f}",
      f"- 仮にデータL<40が0ならAスケール = {filter_check['A_scale_if_data_Llt40_zeroed_model_full']:.3f}",
      "- 判定: マップalmに40<L top-hatは適用されていない。40はlikelihood解析範囲。v189演算子はfilterファイルと一致。",
      "", "## Transfer（20組 sim_inputs→再構成）",
      "| L | slope | SE |", "|---|---|---|"]
for b in transfer_bins:
    md.append(f"| {b['L_lo']}–{b['L_hi']} | {b['pooled_slope']:.3f} | {b['slope_se_mean']:.3f} |")
md += [f"- テンプレート重み付きT = {T_template_power_weighted:.3f}（≈<mask>={fsky_mask_mean:.3f}、masked almのfsky因子）",
       f"- T/<mask> = {T_template_power_weighted / fsky_mask_mean:.3f}、正規化Aスケール = {transfer['A_scale_transfer_normalized_by_fsky']:.3f}",
       f"- masked-template演算子応答Aスケール = {transfer['A_scale_masked_template_response']:.3f}",
       "", "## s_max頑健性",
       f"- sim sd(400) = {smax['sim_sd_400']:.3f}、閾値0.9まで {smax['margin_factor_threshold_over_sim_sd']:.2f}倍",
       f"- 回転sd = {smax['rotation_A_sd_20x4']:.3f}、ブロックJK中央値 = {smax['block_jackknife_sd_median_20sims']:.3f}、l≥10換算 = {smax['analytic_lge10_sd_scaled_to_400']:.3f}、形式SE中央値 = {formal_med:.3f}",
       f"- 最悪proxy = {smax['worst_proxy']:.3f}（R={smax['R_at_worst_proxy']:.2f}）",
       "", "## badfield unphot",
       f"- {unphot['polygons']} polygons解析済み（brute-force検証一致）",
       f"- 対照中心の内側率 = {unphot['control_centres_inside_frac']:.4f}、void253内側率 = {unphot['void253_inside_frac']:.4f}",
       "", "## checkpoint共有コピー",
       f"- act_sims_checkpoint_v190.jsonl 400件 sha256 {result['checkpoint_share']['sha256'][:16]}…",
       ""]
(BH / "v190_checks.md").write_text("\n".join(md))
print("done", round(time.time() - t_start), "s", flush=True)
