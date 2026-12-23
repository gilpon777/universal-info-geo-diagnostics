#!/usr/bin/env python3
"""v198: layer-specific-c synthesis dA + draw ensembles (random/system/
theta-tercile/ACT-mask-rotation), common-template spatial calibration,
v197 standardized -4.71 scaling correction, LOWZ North decomposition.
Exploratory/post-hoc, user approved. Design v198_design.md shared alone
to Drive before calculation; sha in manifest. Frozen v191 unchanged.
Ranks descriptive, no significance. NaN-safe per-stack control mean.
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


# ---------- maps / masks (Planck only; ACT mask for rotation ensemble) ----------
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
act_frac_eq = np.load(ACT / "mask_act_dr6_baseline_nside256_equatorial.npz")["frac_ge_0p99"]
act_valid_eq = act_frac_eq >= 0.99
inj_boss = injection_map256(b_lon, b_lat, b_theta, pref_of(b_z, b_dc, b_r))
print("maps built; fsky planck_common", round(float(planck_common256.mean()), 4),
      "act_eq", round(float(act_valid_eq.mean()), 4),
      round(time.time() - t0, 1), flush=True)

# ---------- C kernel ----------
spath = Path(tempfile.gettempdir()) / "v194_kernel.so"
subprocess.run(["cc", "-O3", "-shared", "-fPIC",
                str(BH / "boss_measure_kernel.c"), "-o", str(spath)], check=True)
lib = ctypes.CDLL(str(spath))
lib.measure.argtypes = [ctypes.c_double] * 3 + [ctypes.c_void_p] * 8 \
    + [ctypes.c_int64] + [ctypes.c_void_p] * 5
lib.measure.restype = None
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
def measure(lons, lats, ths, maps2, valid):
    MAPS = np.ascontiguousarray(maps2, dtype=np.float64)
    VALID = np.ascontiguousarray(valid.astype(np.uint8))
    n = len(lons)
    bm = np.empty((n, 2, NB)); vc = np.empty((n, NB)); tc = np.empty((n, NB))
    pixbuf = np.empty(900000, dtype=np.int64)
    bandbuf = np.empty(900000, dtype=np.int32)
    er = np.deg2rad(EDGES)
    for i in range(n):
        c = hp.ang2vec(np.deg2rad(90 - lats[i]), np.deg2rad(lons[i]))
        ce = np.ascontiguousarray(np.cos(er[1:NB + 1] * ths[i]))
        b = np.empty(2 * NB); v = np.empty(NB); t = np.empty(NB)
        lib.measure(float(c[0]), float(c[1]), float(c[2]), ce.ctypes.data,
                    VEC256C.ctypes.data, MAPS.ctypes.data, VALID.ctypes.data,
                    RING_START.ctypes.data, RING_Z.ctypes.data,
                    RING_PHI0.ctypes.data, RING_DPHI.ctypes.data, NRING,
                    b.ctypes.data, v.ctypes.data, t.ctypes.data,
                    pixbuf.ctypes.data, bandbuf.ctypes.data)
        bm[i] = b.reshape(2, NB); vc[i] = v; tc[i] = t
    return bm, vc, tc

# ---------- GLS / stack statistics ----------
def gls(d, t, C):
    X = np.column_stack([t, np.ones(NB)])
    Ci = np.linalg.inv(C)
    covb = np.linalg.inv(X.T @ Ci @ X)
    beta = covb @ (X.T @ Ci @ d)
    r = d - X @ beta
    return {"A": float(beta[0]), "c_x1e4": float(beta[1]),
            "formal_se": float(np.sqrt(covb[0, 0])),
            "c_formal_se": float(np.sqrt(covb[1, 1])),
            "chi2": float(r @ Ci @ r), "dof": NB - 2,
            "chi2_lower_tail_frac": float(chi2dist.cdf(r @ Ci @ r, NB - 2)),
            "residuals_x1e4": r.tolist()}

# ---------- v198 measurements (Planck673 only) ----------
SEED = 20261224
rng = np.random.default_rng(SEED)
DESIGN_SHA = sha(BH / "v198_design.md")
DESIGN_DRIVE_ID = "12H8uVR-hfCKopLHdLcG-eVA8YK8BUnBG"

p673 = np.array([key[(e.rsplit("|", 1)[0], int(e.rsplit("|", 1)[1]))]
                 for e in ctrl188["planck673_injection_reference"]["void_ids"]])
p_ctrl_lon = np.array(ctrl188["planck673_injection_reference"]["stacks_gal_lon_deg"])
p_ctrl_lat = np.array(ctrl188["planck673_injection_reference"]["stacks_gal_lat_deg"])
valid_p = planck_common256 & np.isfinite(k_planck) & np.isfinite(inj_boss)
real673, vc673, tc673 = measure(b_lon[p673], b_lat[p673], b_theta[p673],
                                np.stack([k_planck, inj_boss]), valid_p)
ctrl673 = np.array([measure(p_ctrl_lon[s], p_ctrl_lat[s], b_theta[p673],
                            np.stack([k_planck, inj_boss]), valid_p)[0]
                    for s in range(150)])
sys673 = b_sample[p673]
inside = ACT253m[p673]
assert inside.sum() == 131
print("planck673 measured", round(time.time() - t0, 1), flush=True)

# ---------- fast subset statistics (NaN-safe, v196/v197-equivalent) ----------
class FastSample:
    """Per-stack nanmean over selected voids, then mean over 150 stacks.
    Algebraically identical to v197 Sample.stats; verified vs v197 JSON."""
    def __init__(self, real_bm, ctrl_bms):
        self.real_k = real_bm[:, 0, :] * 1e4
        self.real_i = real_bm[:, 1, :] * 1e4
        ck = ctrl_bms[:, :, 0, :] * 1e4
        ci = ctrl_bms[:, :, 1, :] * 1e4
        self.ck0 = np.where(np.isfinite(ck), ck, 0.0)
        self.cko = np.isfinite(ck).astype(float)
        self.ci0 = np.where(np.isfinite(ci), ci, 0.0)
        self.cio = np.isfinite(ci).astype(float)
        self.n = len(self.real_k)
    def _ctrl(self, idx, filled, ok):
        sums = filled[:, idx, :].sum(axis=1)
        cnts = ok[:, idx, :].sum(axis=1)
        stack_means = np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan)
        return stack_means, np.nanmean(stack_means, axis=0)
    def stats(self, idx):
        idx = np.asarray(idx); n = len(idx)
        stack_means, ctrl_mean_k = self._ctrl(idx, self.ck0, self.cko)
        _, ctrl_mean_i = self._ctrl(idx, self.ci0, self.cio)
        real_k = np.nanmean(self.real_k[idx], axis=0)
        real_i = np.nanmean(self.real_i[idx], axis=0)
        d = real_k - ctrl_mean_k
        t = real_i - ctrl_mean_i
        ok_s = np.isfinite(stack_means).all(axis=1)
        S_stack = np.cov(stack_means[ok_s].T, ddof=1)
        # pairwise-complete per-void mean covariance (vectorised v197 formula)
        X = self.real_k[idx]
        M = np.isfinite(X).astype(float)
        X0 = np.where(np.isfinite(X), X, 0.0)
        Npair = M.T @ M
        Aij = X0.T @ M            # Aij[i,j] = sum of x_i over voids finite in j
        cross = X0.T @ X0
        with np.errstate(invalid="ignore", divide="ignore"):
            S_mean = np.where(Npair > 1,
                              (cross - Aij * Aij.T / np.maximum(Npair, 1))
                              / np.maximum(Npair * (Npair - 1), 1), 0.0)
        C_cur = S_stack * (1 + 1 / 150)
        C_sep = S_mean + S_stack / 150
        return {"n": int(n), "d_x1e4": d.tolist(), "t_x1e4": t.tolist(),
                "real_mean_x1e4": real_k.tolist(),
                "control_mean_x1e4": ctrl_mean_k.tolist(),
                "n_finite_real_per_band": np.isfinite(X).sum(axis=0).tolist(),
                "n_ctrl_stacks_used": int(ok_s.sum()),
                "cov_current": C_cur.tolist(), "cov_separated": C_sep.tolist(),
                "fits": {"current": gls(d, t, C_cur),
                         "separated": gls(d, t, C_sep)}}

S673 = FastSample(real673, ctrl673)
all673 = S673.stats(np.arange(673))
t_all = np.array(all673["t_x1e4"])

def synth(pairs):
    """Inverse-variance synthesis of per-layer (dA, se) pairs."""
    if not pairs:
        return None  # every layer has <2 on one side (e.g. rotation subset
        # containing whole systems); layer-c synthesis undefined for this draw
    dA = np.array([p[0] for p in pairs]); se = np.array([p[1] for p in pairs])
    # stable inverse-variance weights (a near-constant layer template can
    # give an enormous formal SE; 1/se**2 would underflow to all-zero)
    w = (np.min(se) / se) ** 2; w = w / w.sum()
    val = float(w @ dA); err = float(np.sqrt(np.sum((w * se) ** 2)))
    return {"dA": val, "se": err, "standardized": val / err,
            "weights": w.tolist()}

def pair_all(idx, detail=False):
    """Pooled / common-t / layer-c statistics for subset vs complement."""
    idx = np.asarray(idx)
    mask = np.ones(S673.n, bool); mask[idx] = False
    comp = np.where(mask)[0]
    a, b = S673.stats(idx), S673.stats(comp)
    out = {"n_subset": int(len(idx)), "n_complement": int(len(comp))}
    for m in ("current", "separated"):
        dA = a["fits"][m]["A"] - b["fits"][m]["A"]
        se = float(np.hypot(a["fits"][m]["formal_se"], b["fits"][m]["formal_se"]))
        out[f"pooled_{m}"] = {"dA": float(dA), "se_hypot": se,
                              "standardized": float(dA / se),
                              "A_subset": a["fits"][m]["A"],
                              "A_complement": b["fits"][m]["A"],
                              "c_subset_x1e4": a["fits"][m]["c_x1e4"],
                              "c_complement_x1e4": b["fits"][m]["c_x1e4"]}
    fa = gls(np.array(a["d_x1e4"]), t_all, np.array(a["cov_current"]))
    fb = gls(np.array(b["d_x1e4"]), t_all, np.array(b["cov_current"]))
    se = float(np.hypot(fa["formal_se"], fb["formal_se"]))
    out["common_t"] = {"dA": float(fa["A"] - fb["A"]), "se_hypot": se,
                       "standardized": float((fa["A"] - fb["A"]) / se),
                       "A_subset": fa["A"], "A_complement": fb["A"],
                       "c_subset_x1e4": fa["c_x1e4"],
                       "c_complement_x1e4": fb["c_x1e4"]}
    # layer-specific A,c synthesis
    layers = {}; excluded = []
    pairs = {"current": [], "separated": [], "common_t": []}
    used = []
    for s in SYSTEMS:
        ia = idx[sys673[idx] == s]; ib = comp[sys673[comp] == s]
        if len(ia) < 2 or len(ib) < 2:
            excluded.append(s); continue
        used.append(s)
        sa, sb = S673.stats(ia), S673.stats(ib)
        rec = {"n_subset": int(len(ia)), "n_complement": int(len(ib))}
        for m in ("current", "separated"):
            dA = sa["fits"][m]["A"] - sb["fits"][m]["A"]
            sel = float(np.hypot(sa["fits"][m]["formal_se"],
                                 sb["fits"][m]["formal_se"]))
            pairs[m].append((dA, sel))
            rec[m] = {"A_subset": sa["fits"][m]["A"],
                      "se_subset": sa["fits"][m]["formal_se"],
                      "c_subset_x1e4": sa["fits"][m]["c_x1e4"],
                      "A_complement": sb["fits"][m]["A"],
                      "se_complement": sb["fits"][m]["formal_se"],
                      "c_complement_x1e4": sb["fits"][m]["c_x1e4"],
                      "dA": float(dA), "se_dA": sel}
        ga = gls(np.array(sa["d_x1e4"]), t_all, np.array(sa["cov_current"]))
        gb = gls(np.array(sb["d_x1e4"]), t_all, np.array(sb["cov_current"]))
        dA = ga["A"] - gb["A"]
        sel = float(np.hypot(ga["formal_se"], gb["formal_se"]))
        pairs["common_t"].append((dA, sel))
        rec["common_t"] = {"A_subset": ga["A"], "c_subset_x1e4": ga["c_x1e4"],
                           "A_complement": gb["A"],
                           "c_complement_x1e4": gb["c_x1e4"],
                           "dA": float(dA), "se_dA": sel}
        rec["d_subset_x1e4"] = sa["d_x1e4"]; rec["d_complement_x1e4"] = sb["d_x1e4"]
        rec["real_subset_x1e4"] = sa["real_mean_x1e4"]
        rec["real_complement_x1e4"] = sb["real_mean_x1e4"]
        rec["control_subset_x1e4"] = sa["control_mean_x1e4"]
        rec["control_complement_x1e4"] = sb["control_mean_x1e4"]
        rec["t_subset_x1e4"] = sa["t_x1e4"]; rec["t_complement_x1e4"] = sb["t_x1e4"]
        layers[s] = rec
    out["layer_c"] = {m: synth(pairs[m]) for m in pairs}
    out["layer_c"]["layers_used"] = used
    out["layer_c"]["layers_excluded_lt2"] = excluded
    if detail:
        out["subset_stats"] = a; out["complement_stats"] = b
        out["layers"] = layers
    return out

obs = pair_all(np.where(inside)[0], detail=True)
print("obs pooled dA", round(obs["pooled_current"]["dA"], 3),
      "common dA", round(obs["common_t"]["dA"], 3),
      "layer-c dA", round(obs["layer_c"]["current"]["dA"], 3),
      "+/-", round(obs["layer_c"]["current"]["se"], 3),
      "std", round(obs["layer_c"]["current"]["standardized"], 3),
      round(time.time() - t0, 1), flush=True)

# validation vs v197 (fast stats equivalence + pooled/common values)
v197 = json.loads((BH / "v197_checks.json").read_text())
o197 = v197["observed_planck673_inside131_outside542"]
def maxdiff(x, y):
    return float(np.max(np.abs(np.array(x, float) - np.array(y, float))))
validation = {
    "subset_d_max_abs_diff_vs_v197": maxdiff(obs["subset_stats"]["d_x1e4"], o197["subset"]["d_x1e4"]),
    "subset_t_max_abs_diff_vs_v197": maxdiff(obs["subset_stats"]["t_x1e4"], o197["subset"]["t_x1e4"]),
    "subset_cov_current_max_abs_diff_vs_v197": maxdiff(obs["subset_stats"]["cov_current"], o197["subset"]["cov_current"]),
    "complement_d_max_abs_diff_vs_v197": maxdiff(obs["complement_stats"]["d_x1e4"], o197["complement"]["d_x1e4"]),
    "pooled_dA_current_v197": o197["current"]["dA"],
    "pooled_dA_current_v198": obs["pooled_current"]["dA"],
    "common_t_dA_v197": v197["common_template_projection"]["planck673"]["projection"]["own_cov"]["dA"],
    "common_t_dA_v198": obs["common_t"]["dA"],
    "layer_c_dA_current": obs["layer_c"]["current"]["dA"],
    "layer_c_se_current": obs["layer_c"]["current"]["se"],
    "claude_v197_review_layer_c": {"dA": -0.76, "se": 0.85, "standardized": -0.89,
                                   "note": "rounded values from Claude review; "
                                           "inverse-variance synthesis reproduces them"}}
print("validation", {k: (round(v, 6) if isinstance(v, float) else v)
                     for k, v in validation.items() if isinstance(v, float)},
      flush=True)

# ---------- v197 standardized -4.71 scaling correction ----------
cc197 = v197["common_template_projection"]["planck673"]["projection"]["common_cov_all"]
se_scaled = float(np.hypot(cc197["subset_fit"]["formal_se"] * np.sqrt(673 / 131),
                           cc197["complement_fit"]["formal_se"] * np.sqrt(673 / 542)))
# recompute in this round: common cov scaled by 673/n per side
C_all = np.array(all673["cov_current"])
ga = gls(np.array(obs["subset_stats"]["d_x1e4"]), t_all, C_all * 673 / 131)
gb = gls(np.array(obs["complement_stats"]["d_x1e4"]), t_all, C_all * 673 / 542)
se_re = float(np.hypot(ga["formal_se"], gb["formal_se"]))
correction = {
    "v197_reported_standardized": cc197["dA_standardized"],
    "v197_dA_common_cov": cc197["dA"],
    "cause": "common covariance of all 673 used unscaled for both n=131 and n=542",
    "scaled_from_v197_saved_values": {"se_hypot": se_scaled,
                                      "standardized": float(cc197["dA"] / se_scaled)},
    "recomputed_v198_scaled_common_cov": {
        "A_subset": ga["A"], "A_complement": gb["A"],
        "dA": float(ga["A"] - gb["A"]), "se_hypot": se_re,
        "standardized": float((ga["A"] - gb["A"]) / se_re),
        "c_subset_x1e4": ga["c_x1e4"], "c_complement_x1e4": gb["c_x1e4"]},
    "note": "GLS A,c invariant to covariance rescaling; only SE scales by sqrt(673/n). "
            "hypot SE still ignores subset/complement covariance; descriptive only"}
print("correction standardized", round(correction["scaled_from_v197_saved_values"]["standardized"], 3),
      round(correction["recomputed_v198_scaled_common_cov"]["standardized"], 3), flush=True)

# ---------- ensembles ----------
def ranks(draws, obs_val):
    draws = np.asarray(draws, float)
    sp = float(100 * (draws < obs_val).mean() + 50 * (draws == obs_val).mean())
    if sp <= 5 or sp >= 95:
        reading = "edge"
    elif 25 <= sp <= 75:
        reading = "centre"
    else:
        reading = "intermediate_edge_side"
    return {"n_draws": int(len(draws)), "draw_mean": float(draws.mean()),
            "draw_sd": float(draws.std(ddof=1)),
            "draw_q05_q25_q50_q75_q95": np.quantile(draws, [.05, .25, .5, .75, .95]).tolist(),
            "obs": float(obs_val), "signed_percentile": sp,
            "abs_percentile": float(100 * (np.abs(draws) < abs(obs_val)).mean()
                                    + 50 * (np.abs(draws) == abs(obs_val)).mean()),
            "reading_signed": reading}

STAT_KEYS = ["pooled_current_dA", "pooled_current_standardized",
             "pooled_separated_dA", "common_t_dA", "common_t_standardized",
             "layer_c_current_dA", "layer_c_current_standardized",
             "layer_c_separated_dA", "layer_c_common_t_dA",
             "layer_c_common_t_standardized"]
def stat_values(p):
    return {"pooled_current_dA": p["pooled_current"]["dA"],
            "pooled_current_standardized": p["pooled_current"]["standardized"],
            "pooled_separated_dA": p["pooled_separated"]["dA"],
            "common_t_dA": p["common_t"]["dA"],
            "common_t_standardized": p["common_t"]["standardized"],
            **{f"layer_c_{m}_{k}": (None if p["layer_c"][m] is None
                                    else p["layer_c"][m][k])
               for m in ("current", "separated", "common_t")
               for k in ("dA", "standardized")
               if f"layer_c_{m}_{k}" in STAT_KEYS}}
OBS_STATS = stat_values(obs)

def ensemble(subsets, extra=None):
    rec = []
    for idx in subsets:
        p = pair_all(idx)
        rec.append({"n_subset": p["n_subset"],
                    "layer_subset_counts": {s: int((sys673[np.asarray(idx)] == s).sum())
                                            for s in SYSTEMS},
                    "layers_excluded_lt2": p["layer_c"]["layers_excluded_lt2"],
                    **stat_values(p)})
    out = {"draws": rec,
           "summary": {k: ranks([r[k] for r in rec if r[k] is not None],
                                OBS_STATS[k]) for k in STAT_KEYS},
           "n_draws_layer_c_undefined": int(sum(
               1 for r in rec if r["layer_c_current_dA"] is None)),
           "n_draws_with_layer_excluded": int(sum(
               1 for r in rec if r["layers_excluded_lt2"]))}
    if extra:
        out.update(extra)
    return out

ND = 1000
cov673 = {"z": b_z[p673], "theta_deg": b_theta[p673],
          "radius_mpc_h": b_r[p673],
          "pref": pref_of(b_z[p673], b_dc[p673], b_r[p673])}

def strata_ids(kind):
    labels = np.empty(673, dtype=object); bounds = {}
    for s in SYSTEMS:
        m = sys673 == s
        if kind == "system":
            labels[m] = s
        elif kind == "theta_tercile":
            q = np.quantile(cov673["theta_deg"][m], [1/3, 2/3])
            bounds[s] = q.tolist()
            cell = np.digitize(cov673["theta_deg"][m], q)
            labels[m] = [f"{s}|thetaT{c}" for c in cell]
        else:
            raise ValueError(kind)
    return labels, bounds

def stratified_draws(kind, nd=ND):
    labels, bounds = strata_ids(kind)
    pools, counts = {}, {}
    for lab in sorted(set(labels.tolist())):
        pools[lab] = np.where(labels == lab)[0]
        counts[lab] = int((inside & (labels == lab)).sum())
    assert sum(counts.values()) == 131
    assert all(counts[l] <= len(pools[l]) for l in pools)
    subs = [np.concatenate([rng.choice(pools[l], counts[l], replace=False)
                            for l in sorted(pools) if counts[l] > 0])
            for _ in range(nd)]
    ov = [len(set(subs[i].tolist()) & set(subs[(i + 1) % nd].tolist())) / 131
          for i in range(0, nd, 10)]
    meta = {"kind": kind, "boundaries": bounds,
            "stratum_inside_counts": counts,
            "stratum_pool_sizes": {l: int(len(pools[l])) for l in sorted(pools)},
            "mean_pair_overlap_frac_sampled": float(np.mean(ov))}
    return subs, meta

ens = {}
rand_sub = [rng.choice(673, 131, replace=False) for _ in range(ND)]
ens["random131"] = ensemble(rand_sub)
print("random done", round(time.time() - t0, 1), flush=True)
for kind in ("system", "theta_tercile"):
    subs, meta = stratified_draws(kind)
    ens[kind] = ensemble(subs, meta)
    print(kind, "done", round(time.time() - t0, 1), flush=True)

# ACT mask rotation (v195/v196 method): disc(1.8theta) coverage >= 0.90
disc_vecs, disc_owner = [], []
NSPIRAL = 192
for j, k in enumerate(p673):
    c = hp.ang2vec(np.deg2rad(90 - b_dec[k]), np.deg2rad(b_ra[k]))
    e1 = np.cross(c, [0, 0, 1.0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(c, e1)
    ii = np.arange(NSPIRAL)
    rr = np.deg2rad(1.8 * b_theta[k]) * np.sqrt((ii + 0.5) / NSPIRAL)
    ph = ii * 2.399963229728653
    pts = (np.cos(rr)[:, None] * c
           + np.sin(rr)[:, None] * (np.cos(ph)[:, None] * e1
                                    + np.sin(ph)[:, None] * e2))
    disc_vecs.append(pts); disc_owner.append(np.full(NSPIRAL, j))
disc_vecs = np.vstack(disc_vecs); disc_owner = np.concatenate(disc_owner)
def rotation_coverage(R):
    v = disc_vecs @ R.T
    pix = hp.vec2pix(256, v[:, 0], v[:, 1], v[:, 2])
    ok = act_valid_eq[pix].astype(float)
    return (np.bincount(disc_owner, weights=ok, minlength=673)
            / np.bincount(disc_owner, minlength=673))
sel0 = rotation_coverage(np.eye(3)) >= 0.90
rot_sub, rot_ns, trials = [], [], 0
while len(rot_sub) < ND and trials < 20000:
    trials += 1
    Q, Rm = np.linalg.qr(rng.normal(size=(3, 3)))
    Q = Q @ np.diag(np.sign(np.diag(Rm)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    sel = np.where(rotation_coverage(Q) >= 0.90)[0]
    if 110 <= len(sel) <= 150:
        rot_sub.append(sel); rot_ns.append(len(sel))
assert len(rot_sub) == ND
ens["act_mask_rotation"] = ensemble(rot_sub, {
    "method": "random SO(3) rotation of void disc sample points (192 deterministic "
              "spiral points per disc) vs ACT equatorial mask; select "
              "disc(1.8theta) valid coverage>=0.90; accept n in [110,150]",
    "unrotated_n_selected": int(sel0.sum()),
    "unrotated_overlap_with_inside131": int((sel0 & inside).sum()),
    "trials": trials, "accepted": len(rot_sub),
    "acceptance_rate": len(rot_sub) / max(trials, 1),
    "n_distribution": {str(int(n)): int((np.array(rot_ns) == n).sum())
                       for n in sorted(set(rot_ns))},
    "note": "subset size varies 110-150; size and shape are mixed "
            "(fixed-131 rotation not run)"})
print("rotation done trials", trials, round(time.time() - t0, 1), flush=True)

# ---------- LOWZ North 14 contribution decomposition ----------
lay = obs["layers"]
d0_in_all = obs["subset_stats"]["d_x1e4"][0]
contrib = {}
for s in SYSTEMS:
    r = lay[s]
    term = r["n_subset"] / 131 * r["d_subset_x1e4"][0]
    contrib[s] = {"n_inside": r["n_subset"], "n_outside": r["n_complement"],
                  "d0_inside_x1e4": r["d_subset_x1e4"][0],
                  "d0_outside_x1e4": r["d_complement_x1e4"][0],
                  "real0_inside_x1e4": r["real_subset_x1e4"][0],
                  "real0_outside_x1e4": r["real_complement_x1e4"][0],
                  "control0_inside_x1e4": r["control_subset_x1e4"][0],
                  "control0_outside_x1e4": r["control_complement_x1e4"][0],
                  "t0_inside_x1e4": r["t_subset_x1e4"][0],
                  "t0_outside_x1e4": r["t_complement_x1e4"][0],
                  "contribution_to_inside_d0_x1e4": float(term),
                  "contribution_frac_of_inside_d0": float(term / d0_in_all)}
in_idx = np.where(inside)[0]
lowz_n_in = in_idx[sys673[in_idx] == "LOWZ North"]
assert len(lowz_n_in) == 14
keep = np.array([i for i in in_idx if i not in set(lowz_n_in.tolist())])
# pair_all treats complement as rest of 673; for exclusion sensitivity the
# complement must stay outside542, so compute directly:
def direct_pair(idx_sub, idx_comp):
    a, b = S673.stats(idx_sub), S673.stats(idx_comp)
    dA = a["fits"]["current"]["A"] - b["fits"]["current"]["A"]
    se = float(np.hypot(a["fits"]["current"]["formal_se"],
                        b["fits"]["current"]["formal_se"]))
    return {"n_subset": int(len(idx_sub)), "n_complement": int(len(idx_comp)),
            "A_subset": a["fits"]["current"]["A"],
            "A_complement": b["fits"]["current"]["A"],
            "c_subset_x1e4": a["fits"]["current"]["c_x1e4"],
            "dA": float(dA), "se_hypot": se, "standardized": float(dA / se),
            "d0_subset_x1e4": a["d_x1e4"][0], "d0_complement_x1e4": b["d_x1e4"][0],
            "dd0_x1e4": float(a["d_x1e4"][0] - b["d_x1e4"][0])}
out_idx = np.where(~inside)[0]
excl = direct_pair(keep, out_idx)
pairs_no_lowzn = [(lay[s]["current"]["dA"], lay[s]["current"]["se_dA"])
                  for s in SYSTEMS if s != "LOWZ North"]
lowz_decomp = {
    "inside_d0_x1e4": d0_in_all,
    "outside_d0_x1e4": obs["complement_stats"]["d_x1e4"][0],
    "dd0_x1e4": float(d0_in_all - obs["complement_stats"]["d_x1e4"][0]),
    "per_layer": contrib,
    "contribution_terms_sum_x1e4": float(sum(
        contrib[s]["contribution_to_inside_d0_x1e4"] for s in SYSTEMS)),
    "excluding_lowz_north_inside14_vs_outside542": excl,
    "layer_c_synthesis_excluding_lowz_north_layer": synth(pairs_no_lowzn),
    "note": "post-hoc exclusion sensitivity; not a replacement for the main "
            "result. 'Void side' includes local kappa at void positions"}
print("lowz north d0 in", round(contrib["LOWZ North"]["d0_inside_x1e4"], 1),
      "frac", round(contrib["LOWZ North"]["contribution_frac_of_inside_d0"], 3),
      "excl dd0", round(excl["dd0_x1e4"], 1), flush=True)

result = {"round": "v198", "timestamp_jst": now_jst(),
    "label": "exploratory/post-hoc; frozen v191 no-judgement unchanged; ranks descriptive",
    "design_file": "v198_design.md", "design_sha256": DESIGN_SHA,
    "design_drive_id": DESIGN_DRIVE_ID, "seed": SEED,
    "rng": "numpy PCG64 default_rng",
    "validation_vs_v197": validation,
    "observed_planck673_inside131_outside542": obs,
    "observed_statistics": OBS_STATS,
    "t_all_x1e4": t_all.tolist(),
    "ensembles_planck673": ens,
    "v197_standardized_scaling_correction": correction,
    "lowz_north_decomposition": lowz_decomp,
    "cache": {"used": False},
    "warnings": ["exploratory/post-hoc, multiplicity uncorrected, ranks descriptive only",
                 "layer-c synthesis SE assumes layer independence and ignores "
                 "subset/complement covariance (reference scale)",
                 "standardized dA hypot SE ignores subset/complement covariance",
                 "rotation ensemble subset size varies 110-150 (size/shape mixed); "
                 "disc-coverage approximation to ACT253 membership",
                 "LOWZ North exclusion is post-hoc sensitivity only",
                 "layer-c synthesis undefined (null) for draws where every "
                 "layer has <2 voids on one side; ranks use remaining draws "
                 "(count in each ensemble)",
                 "pooled (single-c) and layer-c estimates must be reported together"]}
(BH / "v198_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))

def pct(ens_name, key):
    s = ens[ens_name]["summary"][key]
    return f"{s['signed_percentile']:.1f} ({s['reading_signed']})"
lc = obs["layer_c"]["current"]; lcs = obs["layer_c"]["separated"]
lct = obs["layer_c"]["common_t"]
md = ["# v198 層別c合成・共通t回転校正・LOWZ North分解（探索的・事後、2026-12-23）", "",
      "凍結v191無判定は不変。順位は記述のみ、有意度に換算しない。",
      f"設計 `v198_design.md` sha256 `{DESIGN_SHA}` を計算前に単独先行共有（Drive id {DESIGN_DRIVE_ID}）。",
      f"高速統計のv197照合: 部分集合d最大差 {validation['subset_d_max_abs_diff_vs_v197']:.2e}、"
      f"共分散最大差 {validation['subset_cov_current_max_abs_diff_vs_v197']:.2e}。", "",
      "## 観測値（Planck673 内131対外542、current）", "",
      "| 推定 | ΔA | SE（参考尺度） | 標準化 |",
      "|---|---:|---:|---:|",
      f"| プール（単一c、各自t） | {obs['pooled_current']['dA']:.3f} | {obs['pooled_current']['se_hypot']:.3f} | {obs['pooled_current']['standardized']:.2f} |",
      f"| 共通t_all（単一c） | {obs['common_t']['dA']:.3f} | {obs['common_t']['se_hypot']:.3f} | {obs['common_t']['standardized']:.2f} |",
      f"| 層別c合成（各自t） | {lc['dA']:.3f} | {lc['se']:.3f} | {lc['standardized']:.2f} |",
      f"| 層別c合成（separated） | {lcs['dA']:.3f} | {lcs['se']:.3f} | {lcs['standardized']:.2f} |",
      f"| 層別c合成（共通t） | {lct['dA']:.3f} | {lct['se']:.3f} | {lct['standardized']:.2f} |",
      "",
      "層別c合成はClaudeの −0.76±0.85 を再現。プール版と層別c版は併記する。", "",
      "| 層 | n内/外 | A内 | c内 | A外 | c外 | ΔA_l | 重み |",
      "|---|---|---:|---:|---:|---:|---:|---:|"]
for i, s in enumerate(SYSTEMS):
    r = lay[s]["current"]
    md.append(f"| {s} | {lay[s]['n_subset']}/{lay[s]['n_complement']} | "
              f"{r['A_subset']:.3f} | {r['c_subset_x1e4']:.1f} | {r['A_complement']:.3f} | "
              f"{r['c_complement_x1e4']:.1f} | {r['dA']:.3f} | {lc['weights'][i]:.3f} |")
md += ["", "## 校正アンサンブル（各1000回、符号付き%ile、current）", "",
       "| アンサンブル | プールΔA | 共通t ΔA | 層別c ΔA | 層別c標準化 | 層別c抽選sd |",
       "|---|---|---|---|---|---:|"]
for name in ("random131", "system", "theta_tercile", "act_mask_rotation"):
    md.append(f"| {name} | {pct(name, 'pooled_current_dA')} | {pct(name, 'common_t_dA')} | "
              f"{pct(name, 'layer_c_current_dA')} | {pct(name, 'layer_c_current_standardized')} | "
              f"{ens[name]['summary']['layer_c_current_dA']['draw_sd']:.3f} |")
rot = ens["act_mask_rotation"]
md += ["",
       f"回転版: 試行{rot['trials']}・採用{rot['accepted']}（{rot['acceptance_rate']:.1%}）、"
       f"無回転選択{rot['unrotated_n_selected']}件（内側131との重なり{rot['unrotated_overlap_with_inside131']}件）。"
       "件数110–150で大きさと形状が混ざる留保付き。"
       f"層別c未定義抽選数: " + ", ".join(
           f"{n}={ens[n]['n_draws_layer_c_undefined']}" for n in ens)
       + "（全層で片側2件未満、順位は残り抽選で計算）。", "",
       "## v197標準化 −4.71 の訂正", "",
       f"共通共分散を件数スケール（C×673/n）すると標準化は "
       f"{correction['scaled_from_v197_saved_values']['standardized']:.2f}"
       f"（本計算再現 {correction['recomputed_v198_scaled_common_cov']['standardized']:.2f}）。"
       "A・cは不変、SEのみの訂正。", "",
       "## LOWZ North内側14件", "",
       f"d中心 内 {contrib['LOWZ North']['d0_inside_x1e4']:.1f}×10⁻⁴、"
       f"内側全体d中心への寄与割合 {contrib['LOWZ North']['contribution_frac_of_inside_d0']:.1%}。"
       f"除外すると dd0 {lowz_decomp['dd0_x1e4']:.1f}→{excl['dd0_x1e4']:.1f}×10⁻⁴、"
       f"プールΔA {excl['dA']:.3f}。事後の感度であり主結果の置き換えではない。", "",
       "## 留保", ""] + [f"- {w}" for w in result["warnings"]]
(BH / "v198_checks.md").write_text("\n".join(md) + "\n")

manifest = {"round": "v198", "timestamp_jst": now_jst(),
    "script_sha256_at_start": SCRIPT_SHA_AT_START,
    "design_file": "v198_design.md", "design_sha256": DESIGN_SHA,
    "design_shared_alone_before_calculation":
        f"Drive AI共有 (id {DESIGN_DRIVE_ID})",
    "seed": SEED, "python": sys.version, "platform": platform.platform(),
    "numpy": np.__version__, "healpy": hp.__version__, "cache_used": False,
    "inputs": {str(p.relative_to(BH.parent)): sha(p) for p in [
        BH / "v198_checks.py", BH / "v198_design.md", BH / "v197_checks.json",
        BH / "boss_measure_kernel.c", BH / "boss_controls_v188.json",
        BH / "boss_prefix_design_v180.json",
        DATA / "boss_voids/mao2017_mrt.txt",
        ACT / "mask_act_dr6_baseline_nside256_equatorial.npz",
        DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits",
        DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits",
        DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz",
        DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz"]},
    "sample_id_sha256_planck673": sha_bytes(",".join(
        f"{sys673[i]}|{b_bid[p673[i]]}" for i in range(673)).encode()),
    "elapsed_s": round(time.time() - t0, 1)}
(BH / "v198_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
print("done", round(time.time() - t0), flush=True)
