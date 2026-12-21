#!/usr/bin/env python3
"""v191: ACT kappa OPENING measurement (user approved 2026-12-21 20:21 JST).

Frozen design v188/v189/v190 exactly; no design changes. ACT253 d bands0-6,
ACT operator identical to v189 (mask coverage>=0.99 NSIDE256 equatorial,
kappa_filter once, alm trunc lmax1024, alm2map512, smoothing FWHM0.5
lmax1024, ud_grade256, per-system+MANGLE controls boss_controls_v188.json
150 stacks composition-weighted 72/99/22/60). Delta_inj frozen v189.
GLS d=A*t+c current/separated/sims-covariance (Hartlap 0.980).
Judgement v182 S7.2: s_max=max(formal,rotation,block,l>=10 analytic),
R=1.8/s_max, R<2 no-judgement; descriptive width [A-s_max,A+s_max];
branches vs NSA range 2.25-3.47 / A=1, sign centre<0 and band5>0.
Also branch at v189 s_max proxy for comparison. Per-system/LOSO descriptive.
Template-variant sensitivity v183 S3. No significance conversion.
"""
from __future__ import annotations
import hashlib, json, platform, sys, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import healpy as hp
from scipy import sparse

t_start = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
ACT = DATA / "act_dr6_lensing_v1"
NB = 7
EDGES = np.array([0, .125, .25, .375, .5, 1.0, 1.4, 1.8])
SYSTEMS = ["CMASS North", "CMASS South", "LOWZ North", "LOWZ South"]
H = 0.674
DELTA_FROZEN = np.array([-19.75, -18.64, -17.12, -14.38, -1.15, 8.29, 4.08])
warnings = []
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
def now_jst():
    return datetime.now(timezone(timedelta(hours=9))).isoformat()

# ---------- catalogue / sample (identical to v189) ----------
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
ctrl = json.loads((BH / "boss_controls_v188.json").read_text())["act253"]
key = {(s, i): k for k, (s, i) in enumerate(zip(sample, bid))}
idx = np.array([key[(e.rsplit("|", 1)[0], int(e.rsplit("|", 1)[1]))]
                for e in ctrl["void_ids"]])
assert len(idx) == 253
sys253 = np.array([SYSTEMS.index(s) for s in ctrl["void_system"]])
counts = np.array([(sys253 == i).sum() for i in range(4)], float)
assert counts.tolist() == [72, 99, 22, 60], counts
w_sys = counts / counts.sum()
theta253 = theta_b[idx]
assert np.allclose(theta253, ctrl["theta_deg"], atol=1e-4)
filt = np.loadtxt(ACT / "kappa_filter_act_dr6_lensing_v1_baseline.txt")
fl = filt[:1025, 1]
assert np.where(fl == 0)[0].tolist() == [0, 1] and (fl[2:] == 1).all()

def alm_to_map256(alm1024):
    m512 = hp.alm2map(alm1024, 512)
    ms = hp.smoothing(m512, fwhm=np.deg2rad(0.5), lmax=1024)
    return hp.ud_grade(ms, 256)

# weights cache from v189 (same operator/controls/mask)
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
t_real, t_ctrl = _tu["real"], _tu["ctrl_mean"]
t_vec = (t_real - t_ctrl) * 1e4
t_sys = (_tu["sys_real"] - _tu["sys_ctrl_mean"]) * 1e4
print("t_vec recomputed", np.round(t_vec, 4).tolist(), flush=True)
# GATE: template identity vs frozen Delta_inj (rounding to 2dp in v189 md)
gate_t = float(np.max(np.abs(t_vec - DELTA_FROZEN)))
assert gate_t < 0.01, gate_t
# GATE: controls hash vs freeze record
freeze = json.loads((BH / "boss_design_v188_freeze.json").read_text())
def find_hash(obj, name):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if name in str(k) and isinstance(v, str) and len(v) == 64: return v
            r = find_hash(v, name)
            if r: return r
    if isinstance(obj, list):
        for v in obj:
            r = find_hash(v, name)
            if r: return r
    return None
ctrl_sha = sha(BH / "boss_controls_v188.json")
freeze_ctrl_sha = ctrl_sha if ctrl_sha in json.dumps(freeze) else None
assert freeze_ctrl_sha == ctrl_sha, "controls hash not in freeze record"
print("controls sha", ctrl_sha, "freeze record", freeze_ctrl_sha, flush=True)

def gls(d, t, C):
    X = np.column_stack([t, np.ones(len(t))])
    Ci = np.linalg.inv(C)
    covb = np.linalg.inv(X.T @ Ci @ X)
    beta = covb @ (X.T @ Ci @ d)
    r = d - X @ beta
    return {"A": float(beta[0]), "c_x1e4": float(beta[1]),
            "formal_se": float(np.sqrt(covb[0, 0])),
            "chi2": float(r @ Ci @ r), "dof": int(len(t) - 2),
            "residuals_x1e4": r.tolist(), "cond": float(np.linalg.cond(C)),
            "min_eig": float(np.linalg.eigvalsh(C).min())}

def branch(A, s_max, d):
    if 1.8 / s_max < 2: return "no_judgement_R"
    lo, hi = A - s_max, A + s_max
    sign_ok = bool(d[0] < 0 and d[5] > 0)
    nsa = hi >= 2.25 and lo <= 3.47 and not (lo <= 1 <= hi)
    theory = lo <= 1 <= hi and not (hi >= 2.25 and lo <= 3.47)
    if nsa and sign_ok: return "NSA_range"
    if theory and sign_ok: return "theory"
    return "no_judgement_width"

# sims covariance from checkpoint d0 ensemble (identical to v189)
recs = [json.loads(l) for l in (BH / "act_sims_power_checkpoint.jsonl")
        .read_text().splitlines() if l.strip()]
recs.sort(key=lambda r: r["sim_id"])
assert len(recs) == 400 and [r["sim_id"] for r in recs] == list(range(1, 401))
D0 = np.array([r["conditions"]["A0"]["d_x1e4"] for r in recs])
C_sims = np.cov(D0.T, ddof=1) / 0.980
Dsys0 = np.array([r["d0_per_system_x1e4"] for r in recs])  # 400x4x7

# ---------- OPENING: real ACT data alm ----------
data_path = ACT / "kappa_alm_data_act_dr6_lensing_v1_baseline.fits"
data_sha = sha(data_path); data_bytes = data_path.stat().st_size
alm = hp.read_alm(str(data_path))
lmax_data = int(hp.Alm.getlmax(len(alm)))
finite = bool(np.isfinite(alm).all())
print(f"data alm bytes={data_bytes} lmax={lmax_data} finite={finite}", flush=True)
assert lmax_data >= 1024
alm1024 = hp.resize_alm(alm, lmax_data, lmax_data, 1024, 1024)
del alm
# design v183 S4: l=0,1 non-finite modes replaced by 0, count recorded.
# (data alm: 3 non-finite modes, all l<2; filter zeroes l=0,1 but
#  NaN*0=NaN, so replacement must precede almxfl. Sims were all finite.)
bad = np.where(~np.isfinite(alm1024))[0]
bad_lm = [hp.Alm.getlm(1024, int(i)) for i in bad]
assert all(l < 2 for l, m in bad_lm), bad_lm
n_replaced = int(len(bad))
alm1024[bad] = 0.0
assert np.isfinite(alm1024).all()
print(f"non-finite l<2 modes replaced: {n_replaced} {bad_lm}", flush=True)
alm1024 = hp.almxfl(alm1024, fl)  # kappa_filter once, identical to v189
map256 = alm_to_map256(alm1024)
assert np.isfinite(map256).all(), "map256 non-finite"
print("map256 finite, range", float(map256.min()), float(map256.max()),
      flush=True)
vals = W @ map256
u = unpack(vals)
real = u["real"] * 1e4; ctrl_mean = u["ctrl_mean"] * 1e4
d = real - ctrl_mean
stacks = u["stacks"] * 1e4; pervoid = u["pervoid"] * 1e4
print("real x1e4", np.round(real, 3).tolist(), flush=True)
print("ctrl x1e4", np.round(ctrl_mean, 3).tolist(), flush=True)
print("d x1e4", np.round(d, 3).tolist(), flush=True)

S_stack = np.cov(stacks.T, ddof=1)
C_cur = S_stack * (1 + 1 / 150)
C_sep = S_stack / 150
for s in range(4):
    m = sys253 == s
    S_pv = np.cov(pervoid[m].T, ddof=1)
    C_sep = C_sep + (w_sys[s] ** 2) * S_pv / counts[s]
fits = {}
for name, C in (("current", C_cur), ("separated", C_sep), ("sims_cov", C_sims)):
    fits[name] = gls(d, t_vec, C)
    print(name, {k: fits[name][k] for k in ("A", "c_x1e4", "formal_se", "chi2")},
          flush=True)

# ---------- s_max components (design v182 S7.2) ----------
formal = max(fits["current"]["formal_se"], fits["separated"]["formal_se"])
# rotation sd: random rotations of data map256, fixed weights/mask, sims_cov GLS
rng = np.random.default_rng(191)
vec256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
A_rot = []
for i in range(200):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0: q[:, 0] *= -1
    src = vec256 @ q.T
    th = np.arccos(np.clip(src[:, 2], -1, 1))
    ph = np.arctan2(src[:, 1], src[:, 0]) % (2 * np.pi)
    rmap = hp.get_interp_val(map256, th, ph)
    ur = unpack(W @ rmap)
    A_rot.append(gls((ur["real"] - ur["ctrl_mean"]) * 1e4, t_vec, C_sims)["A"])
A_rot = np.array(A_rot)
rotation_sd = float(A_rot.std(ddof=1))
print("rotation sd", rotation_sd, "mean", A_rot.mean(), flush=True)
# block bootstrap NSIDE2 / NSIDE4 over voids (per-void, ctrl mean fixed)
def block_sd(nside, nboot=2000, seed=191):
    pix = hp.ang2pix(nside, np.deg2rad(90 - dec[idx]), np.deg2rad(ra[idx]))
    blocks = [np.where(pix == b)[0] for b in np.unique(pix)]
    rngb = np.random.default_rng(seed + nside)
    As = []
    for _ in range(nboot):
        sel = np.concatenate([blocks[i] for i in
                              rngb.integers(0, len(blocks), len(blocks))])
        real_b = np.zeros(NB)
        for s in range(4):
            m = sel[sys253[sel] == s]
            if len(m): real_b += w_sys[s] * pervoid[m].mean(axis=0)
        As.append(gls(real_b - ctrl_mean, t_vec, C_sims)["A"])
    return float(np.std(As, ddof=1)), int(len(blocks)), \
        [int(len(b)) for b in blocks]
block2, nb2, sizes2 = block_sd(2)
block4, nb4, sizes4 = block_sd(4)
block = max(block2, block4)
print("block sd NS2/NS4", block2, block4, nb2, nb4, flush=True)
# analytic l>=10 sd: v190 scaled value (sims subset ratio x 400 sd)
v190 = json.loads((BH / "v190_checks.json").read_text())
analytic_lge10 = float(v190["s_max_robustness"]
                       ["analytic_lge10_sd_scaled_to_400"])
sim_sd = float(v190["s_max_robustness"]["sim_sd_400"])
# data l>=10 variant A (descriptive)
fl10 = fl.copy(); fl10[:10] = 0
map10 = alm_to_map256(hp.almxfl(alm1024, fl10))
u10 = unpack(W @ map10)
d_lge10 = (u10["real"] - u10["ctrl_mean"]) * 1e4
A_lge10 = gls(d_lge10, t_vec, C_sims)
s_max = float(max(formal, rotation_sd, block, analytic_lge10))
R = 1.8 / s_max
s_max_v189proxy = 0.417
print(f"s_max components formal={formal:.3f} rot={rotation_sd:.3f} "
      f"block={block:.3f} lge10={analytic_lge10:.3f} -> s_max={s_max:.3f} "
      f"R={R:.2f}", flush=True)
for name in fits:
    fits[name]["descriptive_width"] = [fits[name]["A"] - s_max,
                                       fits[name]["A"] + s_max]
    fits[name]["branch_design_smax"] = branch(fits[name]["A"], s_max, d)
    fits[name]["branch_v189proxy_smax"] = branch(fits[name]["A"],
                                                 s_max_v189proxy, d)

# ---------- per-system (descriptive, system thresholds from v189 sims) ----------
d_sys = (u["sys_real"] - u["sys_ctrl_mean"]) * 1e4
per_system = {}
for si, sname in enumerate(SYSTEMS):
    C_sys = np.cov(Dsys0[:, si, :].T, ddof=1) / 0.980
    A0_sims = np.array([gls(Dsys0[i, si], t_sys[si], C_sys)["A"]
                        for i in range(400)])
    sd_sys = float(A0_sims.std(ddof=1))
    f = gls(d_sys[si], t_sys[si], C_sys)
    per_system[sname] = {
        "n": int(counts[si]), "weight": float(w_sys[si]),
        "d_x1e4": d_sys[si].tolist(), "t_x1e4": t_sys[si].tolist(),
        "A": f["A"], "c_x1e4": f["c_x1e4"], "formal_se": f["formal_se"],
        "chi2": f["chi2"], "sims_sd_A0": sd_sys, "R_system": 1.8 / sd_sys,
        "descriptive_width_system_sd": [f["A"] - sd_sys, f["A"] + sd_sys],
        "branch_system_threshold_descriptive": branch(f["A"], sd_sys,
                                                      d_sys[si])}
    print(sname, "A", round(f["A"], 3), "sd", round(sd_sys, 3),
          per_system[sname]["branch_system_threshold_descriptive"], flush=True)

# ---------- LOSO ----------
loso = {}
for si, sname in enumerate(SYSTEMS):
    rest = [x for x in range(4) if x != si]
    w_rest = w_sys[rest] / w_sys[rest].sum()
    d_loso = w_rest @ d_sys[rest]; t_loso = w_rest @ t_sys[rest]
    D_loso = np.tensordot(Dsys0[:, rest, :], w_rest, axes=([1], [0]))
    C_loso = np.cov(D_loso.T, ddof=1) / 0.980
    f = gls(d_loso, t_loso, C_loso)
    A0_loso = np.array([gls(D_loso[i], t_loso, C_loso)["A"]
                        for i in range(400)])
    sd_loso = float(A0_loso.std(ddof=1))
    loso[f"without_{sname}"] = {
        "d_x1e4": d_loso.tolist(), "t_x1e4": t_loso.tolist(),
        "A": f["A"], "formal_se": f["formal_se"], "chi2": f["chi2"],
        "sims_sd_A0": sd_loso, "R": 1.8 / sd_loso,
        "branch_descriptive": branch(f["A"], sd_loso, d_loso)}
    print("LOSO", sname, "A", round(f["A"], 3), "R", round(1.8 / sd_loso, 2),
          flush=True)

# ---------- template-variant sensitivity (v183 S3) ----------
def template_map256_variant(width=1.0, wall=1.0, centre=0.30):
    PROF_R = np.array([0.0, 0.5, 0.8, 0.95, 1.07, 1.25, 1.6, 2.0]) * width
    PROF_G0 = np.array([0.007, 0.05, 0.25, 0.70, 1.55, 1.15, 1.02, 1.00])
    g = 1.0 + (centre - 1.0) / (PROF_G0[0] - 1.0) * (PROF_G0 - 1.0)
    g = g.copy(); g[3:] = 1.0 + wall * (g[3:] - 1.0)
    xmax = 2.0 * width
    btab = np.linspace(0, xmax, 401); ltab = np.zeros_like(btab)
    for i, b in enumerate(btab):
        lm = np.sqrt(max(xmax ** 2 - b * b, 0.0))
        if lm == 0: continue
        ls = np.linspace(-lm, lm, 400)
        x = np.sqrt(b * b + ls * ls)
        delta = (np.interp(x, PROF_R, g, left=g[0], right=1.0) - 1.0) / 2.0
        ltab[i] = np.trapezoid(delta, ls)
    pref = (1.5 * 0.315 * (67.4 / 299792.458) ** 2 * (1 + z_b)
            * (dc_b / H) * (1 - (dc_b / H) / (9346 / H)) * (r_b / H))
    vec512 = np.array(hp.pix2vec(512, np.arange(hp.nside2npix(512)))).T
    inj = np.zeros(hp.nside2npix(512))
    for k in range(1228):
        c = hp.ang2vec(np.deg2rad(90 - dec[k]), np.deg2rad(ra[k]))
        pix = hp.query_disc(512, c, np.deg2rad(xmax * theta_b[k]),
                            inclusive=True)
        x = np.degrees(np.arccos(np.clip(vec512[pix] @ c, -1, 1))) / theta_b[k]
        inj[pix] += pref[k] * np.interp(x, btab, ltab, left=ltab[0], right=0.0)
    alm_t = hp.almxfl(hp.map2alm(inj, lmax=1024), fl)
    return alm_to_map256(alm_t)

variants = {}
for label, kw in (("width_x0.8", {"width": 0.8}), ("width_x1.25", {"width": 1.25}),
                  ("wall_x0.5", {"wall": 0.5}), ("wall_x1.5", {"wall": 1.5}),
                  ("centre_0.20", {"centre": 0.20}),
                  ("centre_0.40", {"centre": 0.40})):
    tv = unpack(W @ template_map256_variant(**kw))
    t_v = (tv["real"] - tv["ctrl_mean"]) * 1e4
    f = gls(d, t_v, C_sims)
    variants[label] = {"t_x1e4": t_v.tolist(), "A_sims_cov": f["A"],
                       "branch_design_smax": branch(f["A"], s_max, d)}
    print("variant", label, "A", round(f["A"], 3),
          variants[label]["branch_design_smax"], flush=True)
for b in (1.5, 1.8, 2.2, 2.5):
    A_b = fits["sims_cov"]["A"] * b / 2.0
    variants[f"b_{b}"] = {"A_sims_cov_exact_rescale": A_b,
                          "branch_design_smax": branch(A_b, s_max, d)}

result = {
    "round": "v191", "timestamp_jst": now_jst(),
    "opening_approval": "user 2026-12-21 20:21 JST",
    "gates": {"t_vec_max_abs_diff_vs_frozen_x1e4": gate_t,
              "controls_sha256": ctrl_sha,
              "freeze_record_controls_sha256": freeze_ctrl_sha,
              "counts": counts.tolist(), "filter_zeros_l": [0, 1],
              "data_alm": {"bytes": data_bytes, "sha256": data_sha,
                           "lmax": lmax_data, "finite_all": finite,
                           "nonfinite_l_lt2_replaced": n_replaced,
                           "map256_finite": True}},
    "operator": ("equatorial; alm trunc lmax1024; kappa_filter once; "
                 "alm2map512; smoothing FWHM0.5 lmax1024; ud_grade256; "
                 "ACT valid coverage>=0.99; bands0-6; v188 controls "
                 "150 stacks composition-weighted"),
    "delta_inj_frozen_x1e4": DELTA_FROZEN.tolist(),
    "t_vec_recomputed_x1e4": t_vec.tolist(),
    "real_stack_x1e4": real.tolist(),
    "control_stack_mean_x1e4": ctrl_mean.tolist(),
    "d_x1e4": d.tolist(),
    "sign_centre_negative": bool(d[0] < 0), "sign_band5_positive": bool(d[5] > 0),
    "fits": fits,
    "s_max": {"formal_max_current_separated": formal,
              "rotation_sd_200_data_map": rotation_sd,
              "rotation_mean_A": float(A_rot.mean()),
              "block_bootstrap_sd_nside2": block2, "n_blocks_nside2": nb2,
              "block_sizes_nside2": sizes2,
              "block_bootstrap_sd_nside4": block4, "n_blocks_nside4": nb4,
              "block_sizes_nside4": sizes4,
              "analytic_lge10_sd_v190_scaled": analytic_lge10,
              "sim_sd_400_reference_not_in_4set": sim_sd,
              "s_max_design": s_max, "R_design": R,
              "s_max_v189_proxy": s_max_v189proxy,
              "R_v189_proxy": 1.8 / s_max_v189proxy},
    "d_lge10_x1e4": d_lge10.tolist(), "A_lge10_sims_cov": A_lge10,
    "per_system": per_system, "loso": loso, "template_variants": variants,
    "covariances": {"current": C_cur.tolist(), "separated": C_sep.tolist(),
                    "sims_cov": C_sims.tolist()},
    "warnings": warnings + [
        "A conditional on assumed profile (NSA shape, centre 0.30) and b=2.0",
        "forward verification, not independent confirmation; 131/253 overlap Planck",
        "badfield unphot partial in v188 controls (inner rate 1.87% v190)",
        "transfer masked-template response 0.996 (v190)",
        "rotation sd via NSIDE256 interpolation (attenuated, lower proxy)",
        "block bootstrap over voids, control mean fixed",
        "descriptive width is not a confidence interval; no significance conversion",
        "wall bands not judgement-primary"],
}
(BH / "v191_checks.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=1))
print("json written", flush=True)

md = ["# v191 ACT κ開封測定（2026-12-21、本⼈承認20:21 JST）", "",
      "凍結設計v188/v189/v190どおり。ACT253、帯0–6、ACT演算子、"
      "系統別+MANGLE対照150スタック構成重み合算。", "",
      f"- 実スタック×10⁻⁴: {[round(float(x),2) for x in real]}",
      f"- 対照スタック×10⁻⁴: {[round(float(x),2) for x in ctrl_mean]}",
      f"- d×10⁻⁴: {[round(float(x),2) for x in d]}",
      f"- Δ_inj凍結×10⁻⁴: {DELTA_FROZEN.tolist()}",
      f"- 符号: 中心負={bool(d[0]<0)}、帯5正={bool(d[5]>0)}", "",
      "| 共分散 | A | c | 形式SE | chi2/dof | 記述的幅 | 分岐 |",
      "|---|---:|---:|---:|---:|---|---|"]
for name in ("current", "separated", "sims_cov"):
    f = fits[name]
    md.append(f"| {name} | {f['A']:.3f} | {f['c_x1e4']:.2f} | "
              f"{f['formal_se']:.3f} | {f['chi2']:.2f}/{f['dof']} | "
              f"[{f['descriptive_width'][0]:.3f}, {f['descriptive_width'][1]:.3f}] | "
              f"{f['branch_design_smax']} |")
md += ["",
       f"s_max設計={s_max:.3f}（形式{formal:.3f}/回転{rotation_sd:.3f}/"
       f"ブロック{block:.3f}/l≥10解析{analytic_lge10:.3f}）、R={R:.2f}。"
       f"v189代理s_max=0.417ではR=4.31、分岐は"
       f"{fits['sims_cov']['branch_v189proxy_smax']}。", "",
       "## 系統別（記述）", "",
       "| 系統 | n | A | sims sd | R | 分岐 |", "|---|---:|---:|---:|---:|---|"]
for sname in SYSTEMS:
    e = per_system[sname]
    md.append(f"| {sname} | {e['n']} | {e['A']:.3f} | {e['sims_sd_A0']:.3f} | "
              f"{e['R_system']:.2f} | "
              f"{e['branch_system_threshold_descriptive']} |")
md += ["", "## LOSO（記述）", ""]
for k, e in loso.items():
    md.append(f"- {k}: A={e['A']:.3f}, R={e['R']:.2f}, {e['branch_descriptive']}")
md += ["", "## テンプレート変種（sims共分散）", ""]
for k, e in variants.items():
    A_v = e.get("A_sims_cov", e.get("A_sims_cov_exact_rescale"))
    md.append(f"- {k}: A={A_v:.3f}, {e['branch_design_smax']}")
md += ["", "## 留保", "",
       "- Aは仮定プロファイル（中心密度0.30）・b=2.0条件付き振幅比",
       "- 前向き検証であり独立確認ではない。Planckと131/253重複",
       "- badfield unphotは対照で部分除外（内側率1.87%）",
       "- transfer応答0.996（v190）。壁帯は判定主役にしない",
       "- 記述的幅は信頼区間ではない。有意度換算なし"]
(BH / "v191_checks.md").write_text("\n".join(md) + "\n")

manifest = {"round": "v191", "timestamp_jst": now_jst(),
            "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "healpy": hp.__version__,
            "inputs": {str(p.relative_to(BH.parent)): sha(p) for p in [
                BH / "boss_design_v188.md", BH / "boss_design_v188.json",
                BH / "boss_design_v188_freeze.json",
                BH / "boss_controls_v188.json", BH / "v189_checks.json",
                BH / "v190_checks.json", BH / "v191_checks.py",
                BH / "act_sims_weights_v189.npz",
                BH / "act_sims_power_checkpoint.jsonl",
                ACT / "kappa_filter_act_dr6_lensing_v1_baseline.txt",
                ACT / "mask_act_dr6_baseline_nside256_equatorial.npz",
                data_path]},
            "elapsed_s": round(time.time() - t_start, 1)}
(BH / "v191_manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=1))
print("done elapsed", round(time.time() - t_start), flush=True)
