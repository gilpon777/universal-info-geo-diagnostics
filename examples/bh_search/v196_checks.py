#!/usr/bin/env python3
"""v196 audit/correction of v195 (ChatGPT v195 review):
BUG FIX: Sample.ctrl_k_mean used mean over 150 stacks (NaN-propagating),
then nanmean over voids dropped any void with a NaN control band
(overlap131 band0: 103/131 dropped), distorting d and t (t0 -16.87->-10.93)
and diff-map A -0.1103 (v194) -> -0.2961 (v195). Covariance was unaffected
(stack_means used nanmean). Fix: control mean = mean over stacks of
per-stack nanmean over selected voids, identical to v194 stack_stats.
Same seed/draws as v195 for paired comparison. Original v195 header:
v195: inside/outside calibration ensembles + 4-layer/control decomposition.

Exploratory/post-hoc, user approved after Claude+ChatGPT v195 design reviews.
Design v195_design.md shared alone to Drive before calculation; sha in manifest.
Frozen v191 no-judgement unchanged. Ranks descriptive, no significance.
Main statistics: raw dA and standardized dA (current), separated sensitivity.
Ensembles: random131, contiguous131, ACT-mask rotation (n110-150), 4-layer
composition-matched131; 1000 draws each. Plus ACT253 131v122 random/composition.
Sensitivity: diff-map spatial block bootstrap, ACT mask erosion, block swap.
Cache: none.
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

# ---------- maps / masks ----------
def trunc_alm(alm, lmax=1024):
    alm = alm.astype(np.complex128)
    l0 = hp.Alm.getlmax(len(alm)); ls, ms = hp.Alm.getlm(lmax)
    return alm[hp.Alm.getidx(l0, ls, ms)]
def alm_map256(alm1024):
    return hp.ud_grade(hp.smoothing(hp.alm2map(alm1024, 512),
                                    fwhm=np.deg2rad(0.5), lmax=1024), 256)
pr3_alm = trunc_alm(hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits")
                    - hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits"))
filt = np.loadtxt(ACT / "kappa_filter_act_dr6_lensing_v1_baseline.txt")
fl = filt[:1025, 1]
assert np.where(fl == 0)[0].tolist() == [0, 1] and (fl[2:] == 1).all()
k_planck = alm_map256(pr3_alm)
k_planck_matched = alm_map256(hp.almxfl(pr3_alm, fl))  # l<2 zeroed, as ACT filter
alm_act_raw = hp.read_alm(str(ACT / "kappa_alm_data_act_dr6_lensing_v1_baseline.fits"))
alm_act = trunc_alm(alm_act_raw)
n_nonfinite = int((~np.isfinite(alm_act)).sum())
alm_act[~np.isfinite(alm_act)] = 0.0
alm_act = hp.almxfl(alm_act, fl)
rot_cg = hp.Rotator(coord=["C", "G"])
k_act_gal = alm_map256(rot_cg.rotate_alm(alm_act))
pr3_cov = hp.ud_grade(hp.read_map(DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz"), 256)
pr4_cov = hp.ud_grade(hp.read_map(DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz"), 256)
planck_common256 = (pr3_cov >= 0.99) & (pr4_cov >= 0.99)
act_frac_eq = np.load(ACT / "mask_act_dr6_baseline_nside256_equatorial.npz")["frac_ge_0p99"]
act_valid_eq = act_frac_eq >= 0.99
act_frac_gal = rot_cg.rotate_map_pixel(act_frac_eq.astype(float))
act_valid_gal = act_frac_gal >= 0.99
common_valid = planck_common256 & act_valid_gal \
    & np.isfinite(k_planck) & np.isfinite(k_act_gal)
inj_boss = injection_map256(b_lon, b_lat, b_theta, pref_of(b_z, b_dc, b_r))
print("maps built; fsky planck_common", round(float(planck_common256.mean()), 4),
      "act_gal", round(float(act_valid_gal.mean()), 4),
      "common", round(float(common_valid.mean()), 4),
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
def stack_stats(label, real_bm, ctrl_bms, systems, weighting="equal",
                vc=None, tc=None):
    """real_bm (n,2,NB) [kappa,inj]; ctrl_bms (S,n,2,NB)."""
    n = len(systems); S = ctrl_bms.shape[0]
    if weighting == "equal":
        w = np.ones(n) / n
    elif weighting == "composition":
        counts = np.array([(systems == s).sum() for s in SYSTEMS], float)
        comp = counts / counts.sum()
        w = np.array([comp[SYSTEMS.index(s)] / counts[SYSTEMS.index(s)]
                      for s in systems])
    else:
        raise ValueError(weighting)
    def wmean(x):  # centre,band
        ok = np.isfinite(x)
        return np.nansum(x * w[:, None] * ok, axis=0) / np.sum(w[:, None] * ok, axis=0)
    real = np.stack([wmean(real_bm[:, m, :]) for m in range(2)])
    ctrl_stack = np.stack([np.stack([wmean(ctrl_bms[s, :, m, :])
                                     for m in range(2)]) for s in range(S)])
    ctrl_mean = ctrl_stack.mean(axis=0)
    d = (real[0] - ctrl_mean[0]) * 1e4
    t = (real[1] - ctrl_mean[1]) * 1e4
    S_stack = np.cov(ctrl_stack[:, 0, :].T, ddof=1) * 1e8
    pervoid = real_bm[:, 0, :] * 1e4
    S_mean = np.zeros((NB, NB))
    for i in range(NB):
        for j in range(NB):
            ok = np.isfinite(pervoid[:, i]) & np.isfinite(pervoid[:, j])
            ww = w[ok] / w[ok].sum()
            xi = pervoid[ok, i] - np.sum(ww * pervoid[ok, i])
            xj = pervoid[ok, j] - np.sum(ww * pervoid[ok, j])
            S_mean[i, j] = np.sum(ww ** 2 * xi * xj) / max(1 - np.sum(ww ** 2), 1e-9)
    C_cur = S_stack * (1 + 1 / S)
    C_sep = S_mean + S_stack / S
    out = {"label": label, "n_voids": int(n), "weighting": weighting,
           "counts_per_system": {s: int((systems == s).sum()) for s in SYSTEMS},
           "ess_weights": float(1 / np.sum(w ** 2)),
           "real_stack_x1e4": (real[0] * 1e4).tolist(),
           "control_stack_mean_x1e4": (ctrl_mean[0] * 1e4).tolist(),
           "d_x1e4": d.tolist(), "t_template_x1e4": t.tolist(),
           "covariance_current_x1e8": C_cur.tolist(),
           "covariance_separated_x1e8": C_sep.tolist(),
           "covariance_method": "current=S_stack(1+1/150); separated=weighted "
                                "per-void mean cov + S_stack/150",
           "fits": {nm: gls(d, t, C) for nm, C in
                    (("current", C_cur), ("separated", C_sep))},
           "n_finite_real_per_band": np.isfinite(real_bm[:, 0, :]).sum(axis=0).tolist()}
    if vc is not None:
        out["coverage_real_mean_per_band"] = \
            (vc / np.maximum(tc, 1)).mean(axis=0).tolist()
    print(label, weighting, "A_cur", round(out["fits"]["current"]["A"], 3),
          "A_sep", round(out["fits"]["separated"]["A"], 3),
          "c_cur", round(out["fits"]["current"]["c_x1e4"], 2),
          "d0", round(float(d[0]), 2), "t0", round(float(t[0]), 2),
          round(time.time() - t0, 1), flush=True)
    return out


# ---------- v195 measurements ----------
SEED = 20261222
rng = np.random.default_rng(SEED)
DESIGN_SHA = sha(BH / "v195_design.md")

# Planck673 (as v194 coverage)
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

# ACT253 (ACT map/operator, v188 act253 controls)
act_ids = np.array([key[(e.rsplit("|", 1)[0], int(e.rsplit("|", 1)[1]))]
                    for e in ctrl188["act253"]["void_ids"]])
a_ctrl_lon = np.array(ctrl188["act253"]["stacks_gal_lon_deg"])
a_ctrl_lat = np.array(ctrl188["act253"]["stacks_gal_lat_deg"])
valid_a = act_valid_gal & np.isfinite(k_act_gal) & np.isfinite(inj_boss)
real253, vc253, tc253 = measure(b_lon[act_ids], b_lat[act_ids], b_theta[act_ids],
                                np.stack([k_act_gal, inj_boss]), valid_a)
ctrl253 = np.array([measure(a_ctrl_lon[s], a_ctrl_lat[s], b_theta[act_ids],
                            np.stack([k_act_gal, inj_boss]), valid_a)[0]
                    for s in range(150)])
sys253 = b_sample[act_ids]
inside253 = MAIN673[act_ids]
assert inside253.sum() == 131
print("act253 measured", round(time.time() - t0, 1), flush=True)

# ---------- fast subset statistics ----------
class Sample:
    def __init__(self, real_bm, ctrl_bms):
        self.real_k = real_bm[:, 0, :] * 1e4
        self.real_i = real_bm[:, 1, :] * 1e4
        self.ctrl_k = ctrl_bms[:, :, 0, :] * 1e4      # (150,n,7)
        self.ctrl_i = ctrl_bms[:, :, 1, :] * 1e4
        self.ctrl_k_mean = self.ctrl_k.mean(axis=0)   # (n,7)
        self.ctrl_i_mean = self.ctrl_i.mean(axis=0)
        self.n = len(self.real_k)
    def ctrl_mean(self, idx, channel="k"):
        arr = self.ctrl_k if channel == "k" else self.ctrl_i
        return np.nanmean(arr[:, idx, :], axis=1).mean(axis=0)
    def weighted_ctrl_mean(self, idx, w, channel="k"):
        x = (self.ctrl_k if channel == "k" else self.ctrl_i)[:, idx, :]
        ok = np.isfinite(x)
        per_stack = (np.nansum(x * w[None, :, None] * ok, axis=1)
                     / np.sum(w[None, :, None] * ok, axis=1))
        return per_stack.mean(axis=0)
    def stats(self, idx):
        idx = np.asarray(idx); n = len(idx)
        d = np.nanmean(self.real_k[idx], 0) - self.ctrl_mean(idx, "k")
        t = np.nanmean(self.real_i[idx], 0) - self.ctrl_mean(idx, "i")
        stack_means = np.nanmean(self.ctrl_k[:, idx, :], axis=1)   # (150,7)
        S_stack = np.cov(stack_means.T, ddof=1)
        pervoid = self.real_k[idx]
        S_mean = np.zeros((NB, NB))
        for i in range(NB):
            for j in range(NB):
                ok = np.isfinite(pervoid[:, i]) & np.isfinite(pervoid[:, j])
                if ok.sum() > 1:
                    xi = pervoid[ok, i] - pervoid[ok, i].mean()
                    xj = pervoid[ok, j] - pervoid[ok, j].mean()
                    S_mean[i, j] = np.sum(xi * xj) / (ok.sum() * (ok.sum() - 1))
        C_cur = S_stack * (1 + 1 / 150)
        C_sep = S_mean + S_stack / 150
        return {"n": int(n), "d_x1e4": d.tolist(), "t_x1e4": t.tolist(),
                "real_mean_x1e4": np.nanmean(self.real_k[idx], 0).tolist(),
                "control_mean_x1e4": self.ctrl_mean(idx, "k").tolist(),
                "n_finite_real_per_band": np.isfinite(self.real_k[idx]).sum(0).tolist(),
                "cov_current": C_cur.tolist(), "cov_separated": C_sep.tolist(),
                "fits": {"current": gls(d, t, C_cur), "separated": gls(d, t, C_sep)}}
    def pair(self, idx):
        idx = np.asarray(idx)
        mask = np.ones(self.n, bool); mask[idx] = False
        comp = np.where(mask)[0]
        a, b = self.stats(idx), self.stats(comp)
        out = {"subset": a, "complement": b}
        for m in ("current", "separated"):
            dA = a["fits"][m]["A"] - b["fits"][m]["A"]
            se = float(np.hypot(a["fits"][m]["formal_se"], b["fits"][m]["formal_se"]))
            out[m] = {"dA": float(dA), "dA_se_hypot": se,
                      "dA_standardized": float(dA / se),
                      "dc_x1e4": float(a["fits"][m]["c_x1e4"] - b["fits"][m]["c_x1e4"]),
                      "dd0_x1e4": float(a["d_x1e4"][0] - b["d_x1e4"][0])}
        return out

S673, S253 = Sample(real673, ctrl673), Sample(real253, ctrl253)
obs673 = S673.pair(np.where(inside)[0])
obs253 = S253.pair(np.where(inside253)[0])
print("obs673 dA cur", round(obs673["current"]["dA"], 3),
      "std", round(obs673["current"]["dA_standardized"], 3),
      "obs253 dA", round(obs253["current"]["dA"], 3), flush=True)

def ranks(draws, obs):
    draws = np.asarray(draws, float)
    return {"n_draws": int(len(draws)),
            "draw_mean": float(draws.mean()), "draw_sd": float(draws.std(ddof=1)),
            "draw_q05_q25_q50_q75_q95": np.quantile(draws, [.05, .25, .5, .75, .95]).tolist(),
            "obs": float(obs),
            "signed_percentile": float(100 * (draws < obs).mean()
                                       + 50 * (draws == obs).mean()),
            "abs_percentile": float(100 * (np.abs(draws) < abs(obs)).mean()
                                    + 50 * (np.abs(draws) == abs(obs)).mean())}

def ensemble(sample, subsets, obs, extra=None):
    rec = []
    for idx in subsets:
        p = sample.pair(idx)
        rec.append({"n_subset": int(len(idx)),
                    "A_subset_current": p["subset"]["fits"]["current"]["A"],
                    "A_complement_current": p["complement"]["fits"]["current"]["A"],
                    "se_subset_current": p["subset"]["fits"]["current"]["formal_se"],
                    "se_complement_current": p["complement"]["fits"]["current"]["formal_se"],
                    "t_subset_x1e4": p["subset"]["t_x1e4"],
                    "t_complement_x1e4": p["complement"]["t_x1e4"],
                    **{f"{m}_{k}": p[m][k] for m in ("current", "separated")
                       for k in ("dA", "dA_standardized", "dc_x1e4", "dd0_x1e4")}})
    out = {"draws": rec, "summary": {}}
    for m in ("current", "separated"):
        for k in ("dA", "dA_standardized", "dc_x1e4", "dd0_x1e4"):
            out["summary"][f"{m}_{k}"] = ranks([r[f"{m}_{k}"] for r in rec], obs[m][k])
    if extra: out.update(extra)
    return out

ND = 1000
# 1 random131
rand_sub = [rng.choice(673, 131, replace=False) for _ in range(ND)]
ens_random = ensemble(S673, rand_sub, obs673)
print("random done", round(time.time() - t0, 1), flush=True)
# 2 contiguous131: nearest to random centre (673 centres uniform)
vec673 = np.array(hp.ang2vec(np.deg2rad(90 - b_lat[p673]), np.deg2rad(b_lon[p673])))
assert vec673.shape == (673, 3)
cont_sub, cont_meta = [], []
for _ in range(ND):
    c = rng.integers(673)
    dist = np.arccos(np.clip(vec673 @ vec673[c], -1, 1))
    idx = np.argsort(dist)[:131]
    cont_sub.append(idx)
    cont_meta.append({"centre_index": int(c),
                      "max_ang_radius_deg": float(np.degrees(dist[idx].max()))})
ens_cont = ensemble(S673, cont_sub, obs673, {"meta": cont_meta,
    "max_radius_deg_median": float(np.median([m["max_ang_radius_deg"] for m in cont_meta]))})
print("contiguous done", round(time.time() - t0, 1), flush=True)
# 3 ACT mask rotation: disc(1.8theta) coverage>=0.90 under rotated positions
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
    cov = np.bincount(disc_owner, weights=ok, minlength=673) / \
          np.bincount(disc_owner, minlength=673)
    return cov
cov0 = rotation_coverage(np.eye(3))
sel0 = cov0 >= 0.90
rot_sub, rot_ns, trials = [], [], 0
while len(rot_sub) < ND and trials < 20000:
    trials += 1
    Q, Rm = np.linalg.qr(rng.normal(size=(3, 3)))
    Q = Q @ np.diag(np.sign(np.diag(Rm)))
    if np.linalg.det(Q) < 0: Q[:, 0] *= -1
    sel = np.where(rotation_coverage(Q) >= 0.90)[0]
    if 110 <= len(sel) <= 150:
        rot_sub.append(sel); rot_ns.append(len(sel))
ens_rot = ensemble(S673, rot_sub, obs673, {
    "method": "random SO(3) rotation of void disc sample points (192 deterministic "
              "spiral points per disc) vs ACT equatorial mask; "
              "select disc(1.8theta) valid coverage>=0.90; accept n in [110,150]",
    "unrotated_n_selected": int(sel0.sum()),
    "unrotated_overlap_with_inside131": int((sel0 & inside).sum()),
    "trials": trials, "accepted": len(rot_sub),
    "acceptance_rate": len(rot_sub) / max(trials, 1),
    "n_distribution": {str(int(n)): int((np.array(rot_ns) == n).sum())
                       for n in sorted(set(rot_ns))}})
print("rotation done trials", trials, round(time.time() - t0, 1), flush=True)
# 4 composition-matched131
inside_counts = {s: int((sys673[inside] == s).sum()) for s in SYSTEMS}
pools = {s: np.where(sys673 == s)[0] for s in SYSTEMS}
comp_sub = []
for _ in range(ND):
    comp_sub.append(np.concatenate(
        [rng.choice(pools[s], inside_counts[s], replace=False) for s in SYSTEMS]))
sel_freq = np.bincount(np.concatenate(comp_sub), minlength=673) / ND
pair_overlap = []
for i in range(0, ND, 10):
    a = set(comp_sub[i].tolist())
    pair_overlap.append(len(a & set(comp_sub[(i + 1) % ND].tolist())) / 131)
ens_comp = ensemble(S673, comp_sub, obs673, {
    "inside_counts": inside_counts,
    "pool_sizes": {s: int(len(pools[s])) for s in SYSTEMS},
    "mean_pair_overlap_frac_sampled": float(np.mean(pair_overlap)),
    "selection_freq_max": float(sel_freq.max()),
    "selection_freq_by_system_max": {s: float(sel_freq[pools[s]].max()) for s in SYSTEMS}})
print("composition done", round(time.time() - t0, 1), flush=True)
# ACT253 ensembles
rand253 = [rng.choice(253, 131, replace=False) for _ in range(ND)]
ens_253_random = ensemble(S253, rand253, obs253)
inside253_counts = {s: int((sys253[inside253] == s).sum()) for s in SYSTEMS}
pools253 = {s: np.where(sys253 == s)[0] for s in SYSTEMS}
comp253 = [np.concatenate([rng.choice(pools253[s], inside253_counts[s], replace=False)
                            for s in SYSTEMS]) for _ in range(ND)]
ens_253_comp = ensemble(S253, comp253, obs253,
                        {"inside_counts": inside253_counts,
                         "pool_sizes": {s: int(len(pools253[s])) for s in SYSTEMS}})
print("act253 ensembles done", round(time.time() - t0, 1), flush=True)

# ---------- 4-layer / layer-internal / control-side ----------
def dist_stats(x):
    return {"median": float(np.median(x)),
            "q25": float(np.quantile(x, .25)), "q75": float(np.quantile(x, .75))}
pref673 = pref_of(b_z[p673], b_dc[p673], b_r[p673])
layers = {}
for s in SYSTEMS:
    layers[s] = {}
    for nm, m in (("inside", inside), ("outside", ~inside), ("all", np.ones(673, bool))):
        sel = np.where(m & (sys673 == s))[0]
        st = S673.stats(sel) if len(sel) > 2 else None
        layers[s][nm] = {"n": int(len(sel)),
            "A_current": st["fits"]["current"]["A"] if st else None,
            "se_current": st["fits"]["current"]["formal_se"] if st else None,
            "A_separated": st["fits"]["separated"]["A"] if st else None,
            "se_separated": st["fits"]["separated"]["formal_se"] if st else None,
            "c_current": st["fits"]["current"]["c_x1e4"] if st else None,
            "d_x1e4": st["d_x1e4"] if st else None,
            "t_x1e4": st["t_x1e4"] if st else None,
            "real_mean_x1e4": st["real_mean_x1e4"] if st else None,
            "control_mean_x1e4": st["control_mean_x1e4"] if st else None,
            "z": dist_stats(b_z[p673][sel]), "theta_deg": dist_stats(b_theta[p673][sel]),
            "radius_mpc_h": dist_stats(b_r[p673][sel]), "pref": dist_stats(pref673[sel])}
# composition reweighting: outside reweighted to inside system composition
w_out = np.zeros(673)
for s in SYSTEMS:
    m = (~inside) & (sys673 == s)
    w_out[m] = (inside_counts[s] / 131) / m.sum()
def weighted_stats(sample, idx, w):
    w = w[idx] / w[idx].sum()
    d = w @ sample.real_k[idx] - sample.weighted_ctrl_mean(idx, w)
    t = w @ sample.real_i[idx] - sample.weighted_ctrl_mean(idx, w, "i")
    stack_means = np.einsum("sni,n->si", sample.ctrl_k[:, idx, :], w)
    S_stack = np.cov(stack_means.T, ddof=1)
    pervoid = sample.real_k[idx]
    mu = w @ pervoid
    S_mean = ((pervoid - mu).T * (w ** 2)) @ (pervoid - mu) / max(1 - np.sum(w ** 2), 1e-9)
    C_cur, C_sep = S_stack * (1 + 1 / 150), S_mean + S_stack / 150
    return {"d_x1e4": d.tolist(), "t_x1e4": t.tolist(), "ess": float(1 / np.sum(w ** 2)),
            "fits": {"current": gls(d, t, C_cur), "separated": gls(d, t, C_sep)}}
out_rew = weighted_stats(S673, np.where(~inside)[0], w_out)
in_st, out_st = obs673["subset"], obs673["complement"]
control_side = {
    "inside": {"real_mean_x1e4": in_st["real_mean_x1e4"],
               "control_mean_x1e4": in_st["control_mean_x1e4"],
               "d_x1e4": in_st["d_x1e4"], "t_x1e4": in_st["t_x1e4"],
               "cov_current": in_st["cov_current"], "fits": in_st["fits"]},
    "outside": {"real_mean_x1e4": out_st["real_mean_x1e4"],
                "control_mean_x1e4": out_st["control_mean_x1e4"],
                "d_x1e4": out_st["d_x1e4"], "t_x1e4": out_st["t_x1e4"],
                "cov_current": out_st["cov_current"], "fits": out_st["fits"]},
    "outside_reweighted_to_inside_composition": out_rew,
    "dA_after_reweighting_current": float(in_st["fits"]["current"]["A"]
                                          - out_rew["fits"]["current"]["A"]),
    "note": "A-c degeneracy: compare real vs control means per band; "
            "reweighting removes 4-layer composition only, not layer-internal z/theta"}

# ---------- sensitivity: overlap131 map-only, erosion, block bootstrap/swap ----------
ov = overlap1228
pos_in_253 = {g: i for i, g in enumerate(act_ids)}
ov_pos = np.array([pos_in_253[g] for g in ov])
ov_ctrl_lon = a_ctrl_lon[:, ov_pos]; ov_ctrl_lat = a_ctrl_lat[:, ov_pos]
common_valid = planck_common256 & act_valid_gal & np.isfinite(k_planck) & np.isfinite(k_act_gal)
def measure_ov(kmap, valid):
    rb, vc, tc = measure(b_lon[ov], b_lat[ov], b_theta[ov], np.stack([kmap, inj_boss]), valid)
    cb = np.array([measure(ov_ctrl_lon[s], ov_ctrl_lat[s], b_theta[ov],
                           np.stack([kmap, inj_boss]), valid)[0] for s in range(150)])
    return rb, cb
bmP, cbP = measure_ov(k_planck, common_valid)
bmA, cbA = measure_ov(k_act_gal, common_valid)
# eroded ACT mask: all 8 neighbours valid
neigh = hp.get_all_neighbours(256, np.arange(hp.nside2npix(256)))
eroded_act = act_valid_gal & np.all(act_valid_gal[np.maximum(neigh, 0)] | (neigh < 0), axis=0)
common_eroded = planck_common256 & eroded_act & np.isfinite(k_planck) & np.isfinite(k_act_gal)
bmPe, cbPe = measure_ov(k_planck, common_eroded)
bmAe, cbAe = measure_ov(k_act_gal, common_eroded)
ov_sys = b_sample[ov]
erosion = {"fsky_common": float(common_valid.mean()),
           "fsky_common_eroded": float(common_eroded.mean()),
           "planck": stack_stats("ov131_planck_common", bmP, cbP, ov_sys),
           "act": stack_stats("ov131_act_common", bmA, cbA, ov_sys),
           "planck_eroded": stack_stats("ov131_planck_eroded", bmPe, cbPe, ov_sys),
           "act_eroded": stack_stats("ov131_act_eroded", bmAe, cbAe, ov_sys)}
bmD = bmP.copy(); bmD[:, 0, :] = bmP[:, 0, :] - bmA[:, 0, :]
cbD = cbP.copy(); cbD[:, :, 0, :] = cbP[:, :, 0, :] - cbA[:, :, 0, :]
SD = Sample(bmD, cbD)
# spatial blocks by nside=4 galactic pixel
block_id = hp.ang2pix(4, np.deg2rad(90 - b_lat[ov]), np.deg2rad(b_lon[ov]))
blocks = [np.where(block_id == b)[0] for b in sorted(set(block_id.tolist()))]
boot_A = []
for _ in range(500):
    pick = rng.integers(0, len(blocks), len(blocks))
    idx = np.concatenate([blocks[i] for i in pick])
    # duplicated voids: stats via Sample on duplicated arrays
    boot_A.append(Sample(bmD[idx], cbD[:, idx]).stats(np.arange(len(idx)))
                  ["fits"]["current"]["A"])
block_boot = {"n_blocks": len(blocks), "block_sizes": [len(b) for b in blocks],
              "diff_A_current": SD.stats(np.arange(131))["fits"]["current"],
              "bootstrap_A_sd": float(np.std(boot_A, ddof=1)),
              "bootstrap_A_q05_q50_q95": np.quantile(boot_A, [.05, .5, .95]).tolist(),
              "n_bootstrap": 500}
# block swap sensitivity on Planck673: swap spatial blocks in/out preserving approx n
block673 = hp.ang2pix(4, np.deg2rad(90 - b_lat[p673]), np.deg2rad(b_lon[p673]))
blocks673 = [np.where(block673 == b)[0] for b in sorted(set(block673.tolist()))]
swap_dA = []
for _ in range(500):
    order = rng.permutation(len(blocks673)); sel, tot = [], 0
    for i in order:
        if tot + len(blocks673[i]) <= 150:
            sel.append(blocks673[i]); tot += len(blocks673[i])
        if tot >= 110: break
    if 110 <= tot <= 150:
        swap_dA.append(S673.pair(np.concatenate(sel))["current"]["dA"])
block_swap = {"n_blocks": len(blocks673), "n_draws": len(swap_dA),
              "dA_current": ranks(swap_dA, obs673["current"]["dA"]),
              "note": "spatial-block subset sensitivity, not independent test"}
print("sensitivity done", round(time.time() - t0, 1), flush=True)
# ---------- v196 audit extras ----------
cont_r = np.array([m["max_ang_radius_deg"] for m in cont_meta])
rot_ns_arr = np.array(rot_ns, float)
rot_dA = np.array([r["current_dA"] for r in ens_rot["draws"]])
rot_z = np.array([r["current_dA_standardized"] for r in ens_rot["draws"]])
def nbin(lo, hi):
    m = (rot_ns_arr >= lo) & (rot_ns_arr <= hi)
    return {"n_draws": int(m.sum()), "dA_sd": float(rot_dA[m].std(ddof=1)),
            "signed_percentile_obs": float(100 * (rot_dA[m] < obs673["current"]["dA"]).mean()),
            "standardized_signed_percentile_obs":
                float(100 * (rot_z[m] < obs673["current"]["dA_standardized"]).mean())}
audit196 = {
  "diff_map_cause": "Sample.ctrl_k_mean/ctrl_i_mean used np.mean over 150 stacks "
    "(NaN-propagating); nanmean over voids then dropped voids with any NaN "
    "control band. Overlap131: control NaN 1276/137550 per kappa channel, "
    "band0 678, voids dropped band0 103/131, band1 81, band2 64, band3 42. "
    "d0 12.77->18.23, t0 -16.87->-10.93 (x1e4); covariance identical "
    "(stack_means already nanmean); A -0.1103 (v194 stack_stats) -> -0.2961 "
    "(v195 Sample). Fix in v196: per-stack nanmean then mean over stacks, "
    "identical to stack_stats; corrected diff A in sensitivity.diff_map_block_bootstrap.",
  "contiguous_radius_deg": {"median": float(np.median(cont_r)),
    "q90": float(np.quantile(cont_r, .9)), "q95": float(np.quantile(cont_r, .95)),
    "max": float(cont_r.max()), "n_gt45": int((cont_r > 45).sum()),
    "n_gt90": int((cont_r > 90).sum()), "n_draws": int(len(cont_r)),
    "assessment": "nearest-131 to a uniform centre among 673 sparse voids is "
      "often hemispheric, not a local contiguous region nor ACT-shaped; "
      "treat contiguous ensemble as weak spatial-correlation sensitivity only. "
      "ACT-mask rotation ensemble is the shape-matched calibration."},
  "rotation_n_variation": {"n_range": [int(rot_ns_arr.min()), int(rot_ns_arr.max())],
    "corr_n_dA": float(np.corrcoef(rot_ns_arr, rot_dA)[0, 1]),
    "corr_n_abs_dA": float(np.corrcoef(rot_ns_arr, np.abs(rot_dA))[0, 1]),
    "bins": {"110-120": nbin(110, 120), "121-131": nbin(121, 131),
             "132-150": nbin(132, 150), "125-137": nbin(125, 137)},
    "assessment": "n variation mixes subset-size noise with shape; binned "
      "percentiles in JSON; fixed-n=131 rotation rerun recommended if "
      "rotation ensemble becomes decision-relevant."},
  "standardized_dA_limitation": "hypot formal SE assumes subset/complement "
    "independent; they partition 673 and share the same 150 control stacks, "
    "so covariance is ignored. Standardized dA is a reference scale only; "
    "ensemble ranks of the same statistic remain descriptive calibration.",
  "block_wording": "v195 'block swap' was random spatial-block subset "
    "selection (110-150 voids), not an explicit inside/outside block swap; "
    "renamed spatial_block_subset in v196. No swap claim stands.",
  "scope_of_bug": "All v195 Sample-based values (observed pairs, ensembles, "
    "layers, ACT253, block subset, diff bootstrap) used the buggy control "
    "mean wherever control bands had NaNs; v196 recomputes all with fix, "
    "same seed and draw sequence. v194 stack_stats values unaffected. "
    "Frozen v191 judgement unchanged (separate estimator)."}
print("audit extras done", flush=True)


result = {"round": "v196", "timestamp_jst": now_jst(),
    "label": "exploratory/post-hoc; frozen v191 no-judgement unchanged; ranks descriptive",
    "design_file": "v195_design.md", "design_sha256": DESIGN_SHA,
    "seed": SEED, "rng": "numpy PCG64 default_rng",
    "se_column_correction": "v193/v194 md tables mixed A current with separated SE; "
                            "JSON values correct; see v195_design.md section 0",
    "observed_planck673_inside131_outside542": obs673,
    "observed_act253_inside131_outside122": obs253,
    "ensembles_planck673": {"random131": ens_random, "contiguous131": ens_cont,
                            "act_mask_rotation": ens_rot,
                            "composition_matched131": ens_comp},
    "ensembles_act253": {"random131": ens_253_random,
                         "composition_matched131": ens_253_comp},
    "four_layer_decomposition": layers,
    "control_side_decomposition": control_side,
    "sensitivity": {"mask_erosion_map_only": erosion,
                    "diff_map_block_bootstrap": block_boot,
                    "spatial_block_subset_planck673": block_swap},
    "audit_v196": audit196,
    "cache": {"used": False},
    "warnings": ["exploratory/post-hoc, multiplicity uncorrected, ranks descriptive only",
                 "standardized dA uses formal SE hypot; subset/complement not independent",
                 "rotation ensemble disc-coverage approximation to ACT253 membership",
                 "composition matching removes 4-layer counts only, not layer-internal z/theta",
                 "ACT253 calibration shares voids with Planck673, not independent"]}
(BH / "v196_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))

def summ_row(name, ens):
    s = ens["summary"]
    r, z = s["current_dA"], s["current_dA_standardized"]
    return (f"| {name} | {r['obs']:.3f} | {r['draw_mean']:.3f} | {r['draw_sd']:.3f} | "
            f"{r['signed_percentile']:.1f} | {r['abs_percentile']:.1f} | "
            f"{z['obs']:.2f} | {z['draw_sd']:.2f} | {z['signed_percentile']:.1f} | "
            f"{z['abs_percentile']:.1f} |")
md = ["# v196 v195監査・修正（探索的・事後、2026-12-22）", "",
      "修正: Sample対照平均のNaN伝播バグ（下記監査節）。seed・抽選はv195と同一。",
      "# v195 内外分割の校正と4層分解（修正版）", "",
      "凍結v191無判定は不変。順位は記述のみ、有意度に換算しない。",
      f"設計 `v195_design.md` sha256 `{DESIGN_SHA}` を計算前に単独先行共有（Drive）。",
      "表記訂正: v193/v194 md表のSE列混在は設計§0のとおり。JSONが正。", "",
      "## 観測値（Planck673、内131対外542）", "",
      "| 標本 | n | A current | SE current | A separated | SE separated | c current | d中心 | t中心 |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for nm, st in (("内側", in_st), ("外側", out_st)):
    f = st["fits"]
    md.append(f"| {nm} | {st['n']} | {f['current']['A']:.3f} | {f['current']['formal_se']:.3f} | "
              f"{f['separated']['A']:.3f} | {f['separated']['formal_se']:.3f} | "
              f"{f['current']['c_x1e4']:.2f} | {st['d_x1e4'][0]:.2f} | {st['t_x1e4'][0]:.2f} |")
md += [f"", f"ΔA current = {obs673['current']['dA']:.3f}、標準化 = "
       f"{obs673['current']['dA_standardized']:.2f}、Δc = {obs673['current']['dc_x1e4']:.2f}、"
       f"Δd0 = {obs673['current']['dd0_x1e4']:.2f}（×10⁻⁴）。", "",
       "## 校正アンサンブル（各1000回、current）", "",
       "| アンサンブル | 観測ΔA | 抽選平均 | 抽選sd | 符号付%ile | 絶対値%ile | 観測標準化ΔA | 抽選sd | 符号付%ile | 絶対値%ile |",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
       summ_row("無作為131", ens_random), summ_row("連続領域131", ens_cont),
       summ_row("ACTマスク回転", ens_rot), summ_row("4層構成一致131", ens_comp),
       "", f"回転版: 試行{trials}回・採用{len(rot_sub)}回（採用率{len(rot_sub)/trials:.3f}）、"
       f"無回転選択{int(sel0.sum())}件・内側131との重なり{int((sel0 & inside).sum())}件。",
       f"構成一致: 内側件数{inside_counts}、プール{ {s: int(len(pools[s])) for s in SYSTEMS} }、"
       f"抽選間平均重複率{ens_comp['mean_pair_overlap_frac_sampled']:.3f}。",
       "", "## ACT253内 131対122（Planck側と標本共有、独立でない）", "",
       "| アンサンブル | 観測ΔA | 抽選平均 | 抽選sd | 符号付%ile | 絶対値%ile | 観測標準化ΔA | 抽選sd | 符号付%ile | 絶対値%ile |",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
       summ_row("無作為131", ens_253_random), summ_row("4層構成一致131", ens_253_comp),
       "", "## 4層分解（Planck673）", "",
       "| 層 | 内n | 内A cur±SE | 外n | 外A cur±SE | 内z中央 | 外z中央 | 内θ中央 | 外θ中央 |",
       "|---|---:|---|---:|---|---:|---:|---:|---:|"]
for s in SYSTEMS:
    L = layers[s]
    md.append(f"| {s} | {L['inside']['n']} | {L['inside']['A_current']:.3f}±{L['inside']['se_current']:.3f} | "
              f"{L['outside']['n']} | {L['outside']['A_current']:.3f}±{L['outside']['se_current']:.3f} | "
              f"{L['inside']['z']['median']:.3f} | {L['outside']['z']['median']:.3f} | "
              f"{L['inside']['theta_deg']['median']:.2f} | {L['outside']['theta_deg']['median']:.2f} |")
md += ["", f"外側を内側構成比に再重み付けしたA current = {out_rew['fits']['current']['A']:.3f}"
       f"（ESS {out_rew['ess']:.0f}）、再重み付け後ΔA = "
       f"{control_side['dA_after_reweighting_current']:.3f}。層内z・θ分布差はJSON参照。",
       "", "## 対照側分解", "",
       f"内側: ボイド平均中心 {in_st['real_mean_x1e4'][0]:.2f}、対照平均中心 "
       f"{in_st['control_mean_x1e4'][0]:.2f}、d中心 {in_st['d_x1e4'][0]:.2f}。",
       f"外側: ボイド平均中心 {out_st['real_mean_x1e4'][0]:.2f}、対照平均中心 "
       f"{out_st['control_mean_x1e4'][0]:.2f}、d中心 {out_st['d_x1e4'][0]:.2f}（×10⁻⁴）。帯別はJSON。",
       "", "## 感度解析", "",
       f"マスク侵食: 共通fsky {common_valid.mean():.4f}→{common_eroded.mean():.4f}、"
       f"Planck A {erosion['planck']['fits']['current']['A']:.3f}→"
       f"{erosion['planck_eroded']['fits']['current']['A']:.3f}、ACT A "
       f"{erosion['act']['fits']['current']['A']:.3f}→"
       f"{erosion['act_eroded']['fits']['current']['A']:.3f}（current）。",
       f"差分マップA空間ブロック再標本化: ブロック{len(blocks)}個、sd {block_boot['bootstrap_A_sd']:.3f}。",
       f"空間ブロック部分集合ΔA: 抽選{len(swap_dA)}回、符号付%ile "
       f"{block_swap['dA_current']['signed_percentile']:.1f}、絶対値%ile "
       f"{block_swap['dA_current']['abs_percentile']:.1f}。",
       "", "## 留保", "",
       "- 探索的・事後、多重性未補正。順位は記述のみで有意度・p値に換算しない",
       "- 「端」=両側5%以内、「中央付近」=25–75%ile（設計で事前固定）",
       "- 標準化ΔAの分母は形式SEの二乗和平方根。部分集合と補集合は独立でない",
       "- 回転版は円盤被覆率によるACT253所属条件の近似",
       "- 構成一致は4層件数のみ除去し、層内z・θ分布差は残る"]
md += ["", "## 監査（ChatGPT v195査読への回答）", "",
       "- 差分マップ不一致の原因: " + audit196["diff_map_cause"],
       f"- 連続領域包含半径: 中央値{audit196['contiguous_radius_deg']['median']:.1f}°、"
       f"q90 {audit196['contiguous_radius_deg']['q90']:.1f}°、>45° {audit196['contiguous_radius_deg']['n_gt45']}/1000、"
       f">90° {audit196['contiguous_radius_deg']['n_gt90']}/1000。局所連続領域とは言えず、"
       "形状一致校正はACTマスク回転版が担う。",
       "- 回転版n変動: 件数別percentileはJSON audit_v196.rotation_n_variation。"
       "n固定版は回転版が判定に効く場合に再実行。",
       "- 標準化ΔA: " + audit196["standardized_dA_limitation"],
       "- ブロック: " + audit196["block_wording"],
       "- 影響範囲: " + audit196["scope_of_bug"]]
(BH / "v196_checks.md").write_text("\n".join(md) + "\n")
manifest = {"round": "v196", "timestamp_jst": now_jst(),
    "script_sha256_at_start": SCRIPT_SHA_AT_START,
    "design_file": "v195_design.md", "design_sha256": DESIGN_SHA,
    "design_shared_alone_before_calculation": "Drive AI共有 (id 1l6SwgqsRd0oPDhQHB1BJ8DwMbLroneH5)",
    "seed": SEED, "python": sys.version, "platform": platform.platform(),
    "numpy": np.__version__, "healpy": hp.__version__, "cache_used": False,
    "inputs": {str(p.relative_to(BH.parent)): sha(p) for p in [
        BH / "v196_checks.py", BH / "v195_design.md", BH / "boss_measure_kernel.c",
        BH / "boss_controls_v188.json", BH / "boss_prefix_design_v180.json",
        DATA / "boss_voids/mao2017_mrt.txt",
        ACT / "kappa_filter_act_dr6_lensing_v1_baseline.txt",
        ACT / "mask_act_dr6_baseline_nside256_equatorial.npz"]},
    "sample_id_sha256_planck673": sha_bytes(",".join(
        f"{sys673[i]}|{b_bid[p673[i]]}" for i in range(673)).encode()),
    "elapsed_s": round(time.time() - t0, 1)}
(BH / "v196_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
print("done", round(time.time() - t0), flush=True)
