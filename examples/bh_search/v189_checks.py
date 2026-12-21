#!/usr/bin/env python3
"""v189: ACT DR6 lensing sims 400 power evaluation (design v188).

Real ACT kappa NOT opened. Stream: 4-parallel download, process, delete,
checkpoint per sim (resume-safe). Paired conditions {0, A=1, A=2.8} on the
same sims, same operator, same v188 controls.

Operator (equatorial, design v182 S4 + v183 lmax + v188 controls):
 alm truncate lmax=1024 -> kappa_filter once (filter=1 for 2<=l<=~3000,
 0 else, so within lmax=1024 this zeroes l=0,1 only; applied equally to
 sims and template, exactly once) -> alm2map NSIDE512 -> smoothing
 FWHM0.5deg lmax1024 -> ud_grade256 -> ACT valid (coverage>=0.99) ->
 band means bands0-6, composition-weighted (72/99/22/60).
Template: all 1228 voids simultaneous injection (assumed profile/b=2.0),
 equatorial map512 -> map2alm1024 -> same operator. t = real-control
 expected diff. Injection into a sim = add A * template band values
 (exact by linearity of every operator stage; verified explicitly on
 sim0001 map level). Per-condition covariances are recomputed from the
 shifted per-stack/per-void values, mimicking the analysis procedure.
GLS d = A*t + c, current and separated covariances (v182 S6), plus
 sims-ensemble covariance GLS (Hartlap 0.980) as named sensitivity.
Judgement: s_max proxy = sd of A_hat across sims (per method);
 R=1.8/s_max; R<2 => no-judgement regardless of real A.
"""
from __future__ import annotations
import hashlib, json, os, platform, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import healpy as hp
from scipy import sparse
from scipy.stats import norm

t_start = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
ACT = DATA / "act_dr6_lensing_v1"
CKPT = BH / "act_sims_power_checkpoint.jsonl"
CACHE = BH / "act_sims_weights_v189.npz"
TMP = BH / "act_sims_tmp"; TMP.mkdir(exist_ok=True)  # /tmp is 512MB tmpfs
BASE = "https://portal.nersc.gov/project/act/dr6_lensing_v1/maps/baseline/simulations/"
SIZE = 160128000; NSIM = 400; NB = 7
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
ctrl = json.loads((BH / "boss_controls_v188.json").read_text())["act253"]
key = {(s, i): k for k, (s, i) in enumerate(zip(sample, bid))}
idx = np.array([key[tuple(e.rsplit("|", 1)[0:1] + [int(e.rsplit("|", 1)[1])])]
                if False else key[(e.rsplit("|", 1)[0], int(e.rsplit("|", 1)[1]))]
                for e in ctrl["void_ids"]])
assert len(idx) == 253
sys253 = np.array([SYSTEMS.index(s) for s in ctrl["void_system"]])
counts = np.array([(sys253 == i).sum() for i in range(4)], float)
assert counts.tolist() == [72, 99, 22, 60], counts
w_sys = counts / counts.sum()
theta253 = theta_b[idx]
assert np.allclose(theta253, ctrl["theta_deg"], atol=1e-4)
stack_ra = np.array(ctrl["stacks_ra_deg"]); stack_dec = np.array(ctrl["stacks_dec_deg"])
assert stack_ra.shape == (150, 253)
filt = np.loadtxt(ACT / "kappa_filter_act_dr6_lensing_v1_baseline.txt")
assert filt.shape == (4001, 2)
fl = filt[:1025, 1]
print("filter l<=1024: zeros at", np.where(fl == 0)[0].tolist(),
      "ones elsewhere:", bool((fl[2:] == 1).all()), flush=True)

def alm_to_map256(alm1024):
    m512 = hp.alm2map(alm1024, 512)
    ms = hp.smoothing(m512, fwhm=np.deg2rad(0.5), lmax=1024)
    return hp.ud_grade(ms, 256)

def truncate_filter(alm4000):
    a = hp.resize_alm(alm4000, 4000, 4000, 1024, 1024)
    a = hp.almxfl(a, fl)
    return a

# ---------- weights + template (cached) ----------
# rows: [stacks per-system 150x4x7][per-void 253x7][per-system real 4x7]
# combined stack = sum_sys w_sys * stack_sys; ctrl mean = mean over stacks;
# real weighted = sum_sys w_sys * sys_real. Built blockwise (memory).
NROW = 150 * 4 * NB + 253 * NB + 4 * NB
def build_weights():
    z = np.load(ACT / "mask_act_dr6_baseline_nside256_equatorial.npz")
    valid = z["frac_ge_0p99"] >= 0.99
    vec = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
    def centre_entries(lon, lat, th):
        c = hp.ang2vec(np.deg2rad(90 - lat), np.deg2rad(lon))
        pix = hp.query_disc(256, c, np.deg2rad(EDGES[-1] * th), inclusive=True)
        ang = np.degrees(np.arccos(np.clip(vec[pix] @ c, -1, 1))) / th
        band = np.searchsorted(EDGES, ang, side="right") - 1
        ok = (band >= 0) & (band < NB) & valid[pix]
        pix, band = pix[ok], band[ok]
        denom = np.bincount(band, minlength=NB).astype(float)
        if (denom == 0).any():
            warnings.append(f"empty band lon={lon} lat={lat} denom={denom}")
        return pix, band, 1.0 / np.maximum(denom[band], 1)
    blocks = []
    for st in range(150):
        R, C, V = [], [], []
        for j in range(253):
            s = sys253[j]
            pix, band, w = centre_entries(stack_ra[st, j], stack_dec[st, j], theta253[j])
            R.append(s * NB + band); C.append(pix); V.append(w / counts[s])
        blocks.append(sparse.csr_matrix(
            (np.concatenate(V), (np.concatenate(R), np.concatenate(C))),
            shape=(4 * NB, hp.nside2npix(256))))
        if st % 25 == 0: print("weights stack", st, round(time.time() - t_start), flush=True)
    R, C, V = [], [], []
    for j in range(253):
        s = sys253[j]
        pix, band, w = centre_entries(ra[idx[j]], dec[idx[j]], theta253[j])
        R.append(j * NB + band); C.append(pix); V.append(w)
        R.append(253 * NB + s * NB + band); C.append(pix); V.append(w / counts[s])
    blocks.append(sparse.csr_matrix(
        (np.concatenate(V), (np.concatenate(R), np.concatenate(C))),
        shape=(253 * NB + 4 * NB, hp.nside2npix(256))))
    W = sparse.vstack(blocks, format="csr"); W.sum_duplicates()
    return W, valid

def template_map256():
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
        pix = hp.query_disc(512, c, np.deg2rad(2.0 * theta_b[k]), inclusive=True)
        x = np.degrees(np.arccos(np.clip(vec512[pix] @ c, -1, 1))) / theta_b[k]
        inj[pix] += pref[k] * np.interp(x, btab, ltab, left=ltab[0], right=0.0)
    alm = hp.map2alm(inj, lmax=1024)
    alm = hp.almxfl(alm, fl)  # filter once, same as sims
    return alm_to_map256(alm)

if CACHE.exists():
    z = np.load(CACHE)
    W = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=z["shape"])
    tmap = z["template_map256"]
    print("weights cache loaded nnz", W.nnz, flush=True)
else:
    W, valid = build_weights()
    tmap = template_map256()
    np.savez_compressed(CACHE, data=W.data, indices=W.indices, indptr=W.indptr,
                        shape=np.array(W.shape), template_map256=tmap)
    print("weights built nnz", W.nnz, round(time.time() - t_start), flush=True)

def unpack(vals):
    stacks_sys = vals[:150 * 4 * NB].reshape(150, 4, NB)
    pervoid = vals[150 * 4 * NB:150 * 4 * NB + 253 * NB].reshape(253, NB)
    sys_real = vals[150 * 4 * NB + 253 * NB:].reshape(4, NB)
    stacks = np.tensordot(stacks_sys, w_sys, axes=([1], [0]))  # 150x7
    return {"stacks_sys": stacks_sys, "pervoid": pervoid, "sys_real": sys_real,
            "stacks": stacks, "ctrl_mean": stacks.mean(axis=0),
            "sys_ctrl_mean": stacks_sys.mean(axis=0),
            "real": w_sys @ sys_real}

_tu = unpack(W @ tmap)
t_real, t_ctrl = _tu["real"], _tu["ctrl_mean"]
t_vec = (t_real - t_ctrl) * 1e4
t_stacks, t_pervoid = _tu["stacks"], _tu["pervoid"]
t_sys = (_tu["sys_real"] - _tu["sys_ctrl_mean"]) * 1e4
print("t_vec x1e4", np.round(t_vec, 3).tolist(), flush=True)
print("t_sys centre", np.round(t_sys[:, 0], 3).tolist(), flush=True)

def gls(d, t, C):
    X = np.column_stack([t, np.ones(NB)])
    Ci = np.linalg.inv(C)
    covb = np.linalg.inv(X.T @ Ci @ X)
    beta = covb @ (X.T @ Ci @ d)
    return float(beta[0]), float(beta[1]), float(np.sqrt(covb[0, 0]))

def analyse(vals, Ainj):
    u = unpack(vals)
    real = u["real"] + Ainj * t_real
    ctrlm = u["ctrl_mean"] + Ainj * t_ctrl
    stacks = u["stacks"] + Ainj * t_stacks
    pervoid = u["pervoid"] + Ainj * t_pervoid
    d = (real - ctrlm) * 1e4
    S_stack = np.cov((stacks * 1e4).T, ddof=1)
    C_cur = S_stack * (1 + 1 / 150)
    C_sep = S_stack / 150
    for s in range(4):
        m = sys253 == s
        S_pv = np.cov((pervoid[m] * 1e4).T, ddof=1)
        C_sep = C_sep + (w_sys[s] ** 2) * S_pv / counts[s]
    out = {"d_x1e4": d.tolist()}
    for name, C in (("current", C_cur), ("separated", C_sep)):
        A, c, se = gls(d, t_vec, C)
        out[name] = {"A": A, "c_x1e4": c, "formal_se": se,
                     "cond": float(np.linalg.cond(C))}
    return out

# ---------- download / process ----------
done = {}
if CKPT.exists():
    for line in CKPT.read_text().splitlines():
        if line.strip():
            r = json.loads(line); done[r["sim_id"]] = r
print("checkpoint existing", len(done), flush=True)

def fetch(sid):
    fn = f"kappa_alm_sim_act_dr6_lensing_v1_baseline_{sid:04d}.fits"
    probe = BH / "boss_random/act_sims" / fn
    if sid == 1 and probe.exists() and probe.stat().st_size == SIZE:
        return sid, probe, 0.0, True
    dst = TMP / fn
    t0 = time.time()
    for attempt in range(40):
        r = subprocess.run(["curl", "-sS", "-L", "-C", "-", "--retry", "3",
                            "-o", str(dst), BASE + fn],
                           capture_output=True, text=True)
        if dst.exists() and dst.stat().st_size == SIZE:
            return sid, dst, time.time() - t0, False
        if dst.exists() and dst.stat().st_size > SIZE:
            dst.unlink()
        time.sleep(min(5 * (attempt + 1), 60))
    raise RuntimeError(f"download failed sim {sid}: {r.stderr[-500:]}")

def process(sid, path, dl_s, is_probe):
    t0 = time.time()
    assert path.stat().st_size == SIZE, (sid, path.stat().st_size)
    digest = sha(path)
    alm = hp.read_alm(str(path))
    assert len(alm) == hp.Alm.getsize(4000), len(alm)
    finite = bool(np.isfinite(alm).all())
    alm1024 = truncate_filter(alm); del alm
    map256 = alm_to_map256(alm1024); del alm1024
    vals = W @ map256
    rec = {"sim_id": sid, "sha256": digest, "bytes": SIZE, "finite_alm": finite,
           "download_s": round(dl_s, 2), "process_s": round(time.time() - t0, 2),
           "probe_reused": is_probe, "timestamp_jst": now_jst(),
           "conditions": {}}
    for label, Ainj in (("A0", 0.0), ("A1", 1.0), ("A2p8", 2.8)):
        rec["conditions"][label] = analyse(vals, Ainj)
    # per-system d0
    _u = unpack(vals)
    rec["d0_per_system_x1e4"] = ((_u["sys_real"] - _u["sys_ctrl_mean"]) * 1e4).tolist()
    if sid == 1:
        # explicit map-level linearity verification
        for Ainj in (1.0, 2.8):
            vals_inj = W @ (map256 + Ainj * tmap)
            _ui = unpack(vals_inj)
            d_explicit = (_ui["real"] - _ui["ctrl_mean"]) * 1e4
            d_linear = np.array(rec["conditions"]["A0"]["d_x1e4"]) + Ainj * t_vec
            rec[f"linearity_max_abs_diff_A{Ainj}"] = float(
                np.max(np.abs(d_explicit - d_linear)))
    if not is_probe:
        path.unlink()
    return rec

todo = [i for i in range(1, NSIM + 1) if i not in done]
print("todo", len(todo), flush=True)
if todo:
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch, i): i for i in todo}
        n = 0
        for fut in as_completed(futs):
            sid, path, dl_s, is_probe = fut.result()
            rec = process(sid, path, dl_s, is_probe)
            with open(CKPT, "a") as f:
                f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())
            done[sid] = rec; n += 1
            print(f"sim {sid} done {len(done)}/400 dl={dl_s:.0f}s "
                  f"A0cur={rec['conditions']['A0']['current']['A']:.3f} "
                  f"elapsed={time.time()-t_start:.0f}s", flush=True)
assert len(done) == 400, len(done)
recs = [done[i] for i in range(1, 401)]

# ---------- aggregate ----------
def branch(A, s_max, d):
    if 1.8 / s_max < 2: return "no_judgement_R"
    lo, hi = A - s_max, A + s_max
    sign_ok = d[0] < 0 and d[5] > 0
    nsa = hi >= 2.25 and lo <= 3.47 and not (lo <= 1 <= hi)
    theory = lo <= 1 <= hi and not (hi >= 2.25 and lo <= 3.47)
    if nsa and sign_ok: return "NSA_range"
    if theory and sign_ok: return "theory"
    return "no_judgement_width"

agg = {}
# sims-ensemble covariance GLS (fixed cov from d0 ensemble, Hartlap)
D0 = np.array([r["conditions"]["A0"]["d_x1e4"] for r in recs])
C_sims = np.cov(D0.T, ddof=1) / 0.980
for method in ("current", "separated", "sims_cov"):
    agg[method] = {}
    Ahat = {}
    for label, Atrue in (("A0", 0.0), ("A1", 1.0), ("A2p8", 2.8)):
        if method == "sims_cov":
            Ahat[label] = np.array([
                gls(np.array(r["conditions"][label]["d_x1e4"]), t_vec, C_sims)[0]
                for r in recs])
            se_med = gls(D0[0], t_vec, C_sims)[2]
        else:
            Ahat[label] = np.array([r["conditions"][label][method]["A"] for r in recs])
            se_med = float(np.median([r["conditions"][label][method]["formal_se"]
                                      for r in recs]))
        a = Ahat[label]
        agg[method][label] = {
            "A_true": Atrue, "mean": float(a.mean()), "bias": float(a.mean() - Atrue),
            "sd": float(a.std(ddof=1)), "median": float(np.median(a)),
            "q16": float(np.quantile(a, .16)), "q84": float(np.quantile(a, .84)),
            "mean_se_of_mean": float(a.std(ddof=1) / np.sqrt(400)),
            "sd_rel_est_err": float(1 / np.sqrt(2 * 399)),
            "formal_se_median": float(se_med)}
    sd0 = agg[method]["A0"]["sd"]
    s_max = max(sd0, agg[method]["A0"]["formal_se_median"])
    R = 1.8 / s_max
    agg[method]["s_max_proxy"] = float(s_max)
    agg[method]["R"] = float(R)
    agg[method]["separation_1p8_over_sd"] = float(1.8 / sd0)
    agg[method]["overlap_normal_approx"] = float(2 * norm.cdf(-0.9 / sd0))
    # empirical histogram overlap A1 vs A2.8
    bins = np.linspace(-6, 9, 151)
    h1, _ = np.histogram(Ahat["A1"], bins, density=True)
    h2, _ = np.histogram(Ahat["A2p8"], bins, density=True)
    agg[method]["overlap_histogram"] = float(np.minimum(h1, h2).sum() * np.diff(bins)[0])
    for label, Atrue in (("A0", 0.0), ("A1", 1.0), ("A2p8", 2.8)):
        branches = [branch(Ahat[label][i], s_max,
                           np.array(recs[i]["conditions"][label]["d_x1e4"]))
                    for i in range(400)]
        from collections import Counter
        cnt = Counter(branches)
        nojudge = cnt.get("no_judgement_R", 0) + cnt.get("no_judgement_width", 0)
        if label == "A1": mis = cnt.get("NSA_range", 0)
        elif label == "A2p8": mis = cnt.get("theory", 0)
        else: mis = cnt.get("NSA_range", 0) + cnt.get("theory", 0)
        agg[method][label]["branches"] = dict(cnt)
        agg[method][label]["no_judgement_rate"] = nojudge / 400
        agg[method][label]["misclassification_rate"] = mis / 400
        agg[method][label]["rate_binomial_se_max"] = float(np.sqrt(.25 / 400))


# ---------- per-system recovery / false detection / CMASS South decomposition ----------
# Review correction (Claude/ChatGPT v188): d and Delta_inj here use the
# IDENTICAL estimator: ACT mask valid set, ACT filter once, same controls.
# Checkpoint sims were processed with this ACT operator from the start
# (not Planck common mask), so none are discarded.
per_system = {}
Dsys = np.array([r["d0_per_system_x1e4"] for r in recs])  # 400x4x7
for si, sname in enumerate(SYSTEMS):
    C_sys = np.cov(Dsys[:, si, :].T, ddof=1) / 0.980
    entry = {"n": int(counts[si]), "t_x1e4": t_sys[si].tolist()}
    Ahat_s = {}
    for label, Atrue in (("A0", 0.0), ("A1", 1.0), ("A2p8", 2.8)):
        Ahat_s[label] = np.array([gls(Dsys[i, si] + Atrue * t_sys[si],
                                      t_sys[si], C_sys)[0] for i in range(400)])
        a = Ahat_s[label]
        entry[label] = {"mean": float(a.mean()), "bias": float(a.mean() - Atrue),
                        "sd": float(a.std(ddof=1))}
    s_max_s = entry["A0"]["sd"]; R_s = 1.8 / s_max_s
    entry["R"] = float(R_s)
    for label, Atrue in (("A0", 0.0), ("A1", 1.0), ("A2p8", 2.8)):
        from collections import Counter
        br = [branch(Ahat_s[label][i], s_max_s, Dsys[i, si] + Atrue * t_sys[si])
              for i in range(400)]
        cnt = Counter(br)
        noj = cnt.get("no_judgement_R", 0) + cnt.get("no_judgement_width", 0)
        if label == "A1": mis = cnt.get("NSA_range", 0)
        elif label == "A2p8": mis = cnt.get("theory", 0)
        else: mis = cnt.get("NSA_range", 0) + cnt.get("theory", 0)
        entry[label]["branches"] = dict(cnt)
        entry[label]["no_judgement_rate"] = noj / 400
        entry[label]["misclassification_rate"] = mis / 400
        entry[label]["false_detection_rate"] = (
            (cnt.get("NSA_range", 0) + cnt.get("theory", 0)) / 400
            if label == "A0" else None)
    per_system[sname] = entry

pref_all = (1.5 * 0.315 * (67.4 / 299792.458) ** 2 * (1 + z_b)
            * (dc_b / H) * (1 - (dc_b / H) / (9346 / H)) * (r_b / H))
_zmask = np.load(ACT / "mask_act_dr6_baseline_nside256_equatorial.npz")
_valid = _zmask["frac_ge_0p99"] >= 0.99
_vec256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
cov0 = np.zeros(253)
for j in range(253):
    c = hp.ang2vec(np.deg2rad(90 - dec[idx[j]]), np.deg2rad(ra[idx[j]]))
    pix = hp.query_disc(256, c, np.deg2rad(EDGES[1] * theta253[j]), inclusive=True)
    cov0[j] = _valid[pix].mean()
decomp = {}
for si, sname in enumerate(SYSTEMS):
    m = sys253 == si
    contrib = w_sys[si] * t_sys[si, 0]
    # leave-one-system-out combined d/t/A sd
    rest = [x for x in range(4) if x != si]
    w_rest = w_sys[rest] / w_sys[rest].sum()
    D_loso = np.tensordot(Dsys[:, rest, :], w_rest, axes=([1], [0]))
    t_loso = w_rest @ t_sys[rest]
    C_loso = np.cov(D_loso.T, ddof=1) / 0.980
    A_loso = np.array([gls(D_loso[i], t_loso, C_loso)[0] for i in range(400)])
    decomp[sname] = {
        "n": int(counts[si]), "weight": float(w_sys[si]),
        "theta_deg_median": float(np.median(theta253[m])),
        "z_median": float(np.median(z_b[idx[m]])),
        "Reff_Mpc_h_median": float(np.median(r_b[idx[m]])),
        "pref_median": float(np.median(pref_all[idx[m]])),
        "pref_mean": float(np.mean(pref_all[idx[m]])),
        "band0_valid_frac_mean": float(cov0[m].mean()),
        "t_centre_x1e4": float(t_sys[si, 0]),
        "contribution_centre_x1e4": float(contrib),
        "contribution_share_centre": float(contrib / t_vec[0]),
        "loso_t_centre_x1e4": float(t_loso[0]),
        "loso_A0_sd": float(A_loso.std(ddof=1)),
        "loso_R": float(1.8 / A_loso.std(ddof=1))}
estimator_identity = {
    "d_and_delta_inj_same_estimator": True,
    "valid_set": "ACT mask NSIDE256 coverage frac_ge_0p99>=0.99 (equatorial)",
    "filter": "kappa_filter applied exactly once to sims and template "
              "(=1 for 2<=l<=1024, zeroes l=0,1 within lmax=1024)",
    "controls": "boss_controls_v188.json act253, 150 stacks, per-system+MANGLE",
    "delta_inj_act_operator_x1e4": t_vec.tolist(),
    "delta_inj_per_system_x1e4": t_sys.tolist(),
    "v188_delta_inj_planck_common_mask_x1e4": {
        "composition_weighted": [-19.58, -18.83, -17.23, -14.67, -1.13, 8.40, 4.05],
        "direct_pooled": [-19.23, -18.44, -16.87, -14.42, -0.94, 8.47, 4.09],
        "note": "v188 injection reference on Planck common-mask valid set; "
                "not used for ACT A. ACT-operator Delta_inj above is the frozen one."},
    "checkpoint_sims_discarded": 0,
    "checkpoint_note": "all checkpoint sims processed with ACT operator from start"}
false_detection = {m: agg[m]["A0"]["misclassification_rate"] for m in agg}

power_ok = agg["separated"]["R"] >= 2 and agg["current"]["R"] >= 2
verdict = ("検出力あり（R>=2）" if power_ok else
           "検出力不足（R<2）: 実測Aの値にかかわらず無判定")
result = {
    "version": "v189", "date": "2026-12-21", "act_kappa_opened": False,
    "n_sims": 400, "paired_conditions": [0.0, 1.0, 2.8],
    "operator": "equatorial; alm trunc lmax1024; kappa_filter once "
                "(=1 for 2<=l<=1024, zeroes l=0,1); alm2map512; "
                "smoothing FWHM0.5 lmax1024; ud_grade256; ACT valid "
                "coverage>=0.99; bands0-6 composition-weighted",
    "t_vec_x1e4": t_vec.tolist(), "t_per_system_x1e4": t_sys.tolist(),
    "aggregate": agg, "power_verdict": verdict,
    "estimator_identity": estimator_identity,
    "per_system_recovery": per_system,
    "false_detection_rate_A0": false_detection,
    "system_decomposition": decomp,
    "C_sims_x1e8": (C_sims * 100).tolist(),
    "d0_mean_x1e4": D0.mean(axis=0).tolist(),
    "d0_sd_x1e4": D0.std(axis=0, ddof=1).tolist(),
    "download_total_s_sum": float(sum(r["download_s"] for r in recs)),
    "linearity_check_sim0001": {k: recs[0][k] for k in recs[0]
                                if k.startswith("linearity")},
    "warnings": warnings + [
        "filter within lmax=1024 only zeroes l=0,1; true input->reconstruction "
        "transfer at l<=1024 assumed unity (kappa_filter proxy applied once); "
        "paired sim_inputs exist in release but were not fetched/used in v189",
        "s_max proxy = sim sd of A_hat (rotation/block/l>=10 components not "
        "recomputed per sim); formal SE median included in max",
        "A conditional on assumed profile (NSA shape, centre 0.30) and b=2.0",
        "MANGLE exclusion partial (badfield unphot unparsed) in v188 controls",
        "ACT forward verification, not independent confirmation; 131/253 overlap Planck",
        "no-judgement counted separately from misclassification"],
    "runtime_s": time.time() - t_start}
(BH / "v189_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))

def fmt(m):
    a = agg[m]
    lines = [f"### {m}（s_max代理={a['s_max_proxy']:.3f}, R={a['R']:.2f}）", "",
             "| 条件 | 平均回収 | 偏り | sd | 中央値 | 無判定率 | 誤分類率 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for label in ("A0", "A1", "A2p8"):
        x = a[label]
        lines.append(f"| A={x['A_true']} | {x['mean']:.3f} | {x['bias']:+.3f} | "
                     f"{x['sd']:.3f} | {x['median']:.3f} | "
                     f"{x['no_judgement_rate']:.3f} | {x['misclassification_rate']:.3f} |")
    lines += ["", f"A=1と2.8の重なり: ヒストグラム {a['overlap_histogram']:.3f}、"
              f"正規近似 {a['overlap_normal_approx']:.3f}、分離 1.8/sd="
              f"{a['separation_1p8_over_sd']:.2f}。400試行の率の二項SE最大0.025、"
              f"sd相対推定誤差{a['A0']['sd_rel_est_err']:.3f}。", ""]
    return lines

md = ["# v189: ACT sims 400 検出力評価（設計v188）", "",
      "ACT κ未開封。同一400 sims×{無注入,A=1,A=2.8}対応付け、"
      "別系統+MANGLE対照（v188）、帯0–6、lmax1024、フィルター一度だけ等しく適用。"
      "凍結v4・13件不変。有意度・共通振幅は保留。", "",
      f"注入期待差 Δ_inj（×10⁻⁴）: {np.round(t_vec,2).tolist()}", "",
      f"## 判定: {verdict}", ""]
for m in ("current", "separated", "sims_cov"): md += fmt(m)
md += ["## 推定量の同一性（v188査読修正）", "",
       "dとΔ_injは同一推定量（ACTマスク有効集合・ACTフィルター一度・"
       "v188対照）。v188のΔ_injはPlanck共通マスク上の注入参照であり、"
       "ACTのAには使わない。checkpoint simsは最初からACT演算子で"
       "処理済みのため破棄0件。", "",
       f"Δ_inj（ACT演算子、凍結）×10⁻⁴: {np.round(t_vec,2).tolist()}", "",
       "## 系統別回収（sims共分散GLS）", "",
       "| 系統 | n | Δ中心 | A0 sd | R | A1偏り | A2.8偏り | 無判定率(A1) | 誤検出率(A0) |",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for sname in SYSTEMS:
    e = per_system[sname]
    md.append(f"| {sname} | {e['n']} | {e['t_x1e4'][0]:.2f} | {e['A0']['sd']:.3f} | "
              f"{e['R']:.2f} | {e['A1']['bias']:+.3f} | {e['A2p8']['bias']:+.3f} | "
              f"{e['A1']['no_judgement_rate']:.3f} | {e['A0']['false_detection_rate']:.3f} |")
md += ["", "## 系統分解（CMASS South依存）", "",
       "| 系統 | 重み | θ中央値° | z中央値 | pref中央値 | 帯0有効率 | Δ中心寄与share | LOSO R |",
       "|---|---:|---:|---:|---:|---:|---:|---:|"]
for sname in SYSTEMS:
    e = decomp[sname]
    md.append(f"| {sname} | {e['weight']:.3f} | {e['theta_deg_median']:.2f} | "
              f"{e['z_median']:.3f} | {e['pref_median']:.3e} | "
              f"{e['band0_valid_frac_mean']:.3f} | {e['contribution_share_centre']:.3f} | "
              f"{e['loso_R']:.2f} |")
md += [""]
md += ["## 注意", ""] + [f"- {w}" for w in result["warnings"]] + [
    "", "取得は4並列流し処理（各256秒級×400、集約約2.5MB/s、中断・再開を挟み総計約7時間）、処理後削除。"
    "sim識別子・SHA-256・時刻は act_sims_power_checkpoint.jsonl。"]
(BH / "v189_checks.md").write_text("\n".join(md) + "\n")

manifest = {"version": "v189", "timestamp_jst": now_jst(),
            "python": platform.python_version(),
            "numpy": np.__version__, "healpy": hp.__version__,
            "inputs": {str(p.relative_to(BH.parent)): sha(p) for p in [
                BH / "boss_design_v188.md", BH / "boss_design_v188.json",
                BH / "boss_design_v188_freeze.json", BH / "boss_controls_v188.json",
                BH / "v189_checks.py", ACT / "kappa_filter_act_dr6_lensing_v1_baseline.txt",
                ACT / "mask_act_dr6_baseline_nside256_equatorial.npz",
                DATA / "boss_voids/mao2017_mrt.txt"]},
            "sims_url_base": BASE, "sim_bytes_each": SIZE,
            "checkpoint": "act_sims_power_checkpoint.jsonl",
            "checkpoint_sha256": sha(CKPT), "n_sims": 400,
            "act_kappa_opened": False}
(BH / "v189_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
print("DONE", verdict, "runtime", round(time.time() - t_start), flush=True)
for m in agg: print(m, "R", round(agg[m]["R"], 3), "sd0", round(agg[m]["A0"]["sd"], 3),
                    "bias1", round(agg[m]["A1"]["bias"], 3))
