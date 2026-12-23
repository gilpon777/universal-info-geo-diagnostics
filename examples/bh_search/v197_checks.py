#!/usr/bin/env python3
"""v197: layer-internal distributions + theta/z-stratified composition draws,
common-template (t_all) projection, region-matched control decomposition,
ACT253 contiguous/strata calibration. Exploratory/post-hoc, user approved.
Design v197_design.md shared alone to Drive before calculation; sha in manifest.
Frozen v191 no-judgement unchanged. Ranks descriptive, no significance.
Base: v196 corrected code (NaN-safe per-stack control mean). Old NaN-propagating
ctrl_k_mean/ctrl_i_mean attributes removed. Cache: none.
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



# ---------- v197 measurements ----------
SEED = 20261223
rng = np.random.default_rng(SEED)
DESIGN_SHA = sha(BH / "v197_design.md")
DESIGN_DRIVE_ID = "12qRBuZrX3oiKokOZntPv3PxZs7NaJ1w7"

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

# ---------- fast subset statistics (v196 NaN-safe; no ctrl_*_mean attrs) ----------
class Sample:
    def __init__(self, real_bm, ctrl_bms):
        self.real_k = real_bm[:, 0, :] * 1e4
        self.real_i = real_bm[:, 1, :] * 1e4
        self.ctrl_k = ctrl_bms[:, :, 0, :] * 1e4      # (150,n,7)
        self.ctrl_i = ctrl_bms[:, :, 1, :] * 1e4
        self.n = len(self.real_k)
    def _arr(self, channel):
        return self.ctrl_k if channel == "k" else self.ctrl_i
    def ctrl_stack_means(self, idx, channel="k", entry_ok=None):
        """Per-stack nanmean over selected voids. entry_ok: optional bool
        (150,n) region filter over control entries (selected-void columns)."""
        x = self._arr(channel)[:, idx, :]
        ok = np.isfinite(x)
        if entry_ok is not None:
            ok = ok & entry_ok[:, :, None]
        cnt = ok.sum(axis=1)
        return np.where(cnt > 0, np.nansum(np.where(ok, x, 0.0), axis=1)
                        / np.maximum(cnt, 1), np.nan)
    def ctrl_mean(self, idx, channel="k", entry_ok=None):
        return np.nanmean(self.ctrl_stack_means(idx, channel, entry_ok), axis=0)
    def weighted_ctrl_mean(self, idx, w, channel="k"):
        x = self._arr(channel)[:, idx, :]
        ok = np.isfinite(x)
        per_stack = (np.nansum(np.where(ok, x, 0.0) * w[None, :, None], axis=1)
                     / np.sum(w[None, :, None] * ok, axis=1))
        return per_stack.mean(axis=0)
    def stats(self, idx, entry_ok=None):
        idx = np.asarray(idx); n = len(idx)
        d = np.nanmean(self.real_k[idx], 0) - self.ctrl_mean(idx, "k", entry_ok)
        t = np.nanmean(self.real_i[idx], 0) - self.ctrl_mean(idx, "i", entry_ok)
        stack_means = self.ctrl_stack_means(idx, "k", entry_ok)
        ok_s = np.isfinite(stack_means).all(axis=1)
        S_stack = np.cov(stack_means[ok_s].T, ddof=1)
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
                "control_mean_x1e4": self.ctrl_mean(idx, "k", entry_ok).tolist(),
                "n_finite_real_per_band": np.isfinite(self.real_k[idx]).sum(0).tolist(),
                "n_ctrl_stacks_used": int(ok_s.sum()),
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
all673 = S673.stats(np.arange(673))
all253 = S253.stats(np.arange(253))
print("obs673 dA cur", round(obs673["current"]["dA"], 3),
      "std", round(obs673["current"]["dA_standardized"], 3),
      "obs253 dA", round(obs253["current"]["dA"], 3), flush=True)

# validation vs v196
v196 = json.loads((BH / "v196_checks.json").read_text())
validation = {
    "planck673_dA_current_v196": v196["observed_planck673_inside131_outside542"]["current"]["dA"],
    "planck673_dA_current_v197": obs673["current"]["dA"],
    "act253_dA_current_v196": v196["observed_act253_inside131_outside122"]["current"]["dA"],
    "act253_dA_current_v197": obs253["current"]["dA"]}
validation["abs_diff_planck673"] = abs(validation["planck673_dA_current_v196"]
                                      - validation["planck673_dA_current_v197"])
validation["abs_diff_act253"] = abs(validation["act253_dA_current_v196"]
                                    - validation["act253_dA_current_v197"])

# ---------- common-template projection ----------
def common_fit(st, t_all, cov):
    return gls(np.array(st["d_x1e4"]), np.array(t_all), np.array(cov))
def common_pair(sample, idx, t_all, cov_all=None):
    idx = np.asarray(idx)
    mask = np.ones(sample.n, bool); mask[idx] = False
    a, b = sample.stats(idx), sample.stats(np.where(mask)[0])
    out = {}
    for cov_name, covs in (("own_cov", (a["cov_current"], b["cov_current"])),
                           ("own_cov_separated", (a["cov_separated"], b["cov_separated"])),
                           ("common_cov_all", (cov_all, cov_all))):
        if covs[0] is None:
            continue
        fa = common_fit(a, t_all, covs[0]); fb = common_fit(b, t_all, covs[1])
        dA = fa["A"] - fb["A"]
        se = float(np.hypot(fa["formal_se"], fb["formal_se"]))
        out[cov_name] = {"subset_fit": fa, "complement_fit": fb, "dA": float(dA),
                         "dA_se_hypot": se, "dA_standardized": float(dA / se),
                         "dc_x1e4": float(fa["c_x1e4"] - fb["c_x1e4"])}
    return out

t_all673 = all673["t_x1e4"]; t_all253 = all253["t_x1e4"]
common673 = common_pair(S673, np.where(inside)[0], t_all673, all673["cov_current"])
common253 = common_pair(S253, np.where(inside253)[0], t_all253, all253["cov_current"])
common_template = {
    "planck673": {"t_all_x1e4": t_all673, "all673_fit_own_t": all673["fits"],
                  "t_inside_x1e4": obs673["subset"]["t_x1e4"],
                  "t_outside_x1e4": obs673["complement"]["t_x1e4"],
                  "projection": common673,
                  "note": "same X=[t_all,1] for inside/outside; hypot SE ignores "
                          "subset/complement covariance (shared controls, partition)"},
    "act253": {"t_all_x1e4": t_all253, "all253_fit_own_t": all253["fits"],
               "t_inside_x1e4": obs253["subset"]["t_x1e4"],
               "t_outside_x1e4": obs253["complement"]["t_x1e4"],
               "projection": common253}}
print("common template done", round(time.time() - t0, 1), flush=True)

# ---------- ensembles ----------
def ranks(draws, obs):
    draws = np.asarray(draws, float)
    sp = float(100 * (draws < obs).mean() + 50 * (draws == obs).mean())
    if sp <= 5 or sp >= 95:
        reading = "edge"
    elif 25 <= sp <= 75:
        reading = "centre"
    else:
        reading = "intermediate_edge_side" if (sp < 25 or sp > 75) else "intermediate"
    return {"n_draws": int(len(draws)),
            "draw_mean": float(draws.mean()), "draw_sd": float(draws.std(ddof=1)),
            "draw_q05_q25_q50_q75_q95": np.quantile(draws, [.05, .25, .5, .75, .95]).tolist(),
            "obs": float(obs), "signed_percentile": sp,
            "abs_percentile": float(100 * (np.abs(draws) < abs(obs)).mean()
                                    + 50 * (np.abs(draws) == abs(obs)).mean()),
            "reading_signed": reading}

def ensemble(sample, subsets, obs, common_obs_dA, t_all, extra=None):
    rec = []
    for idx in subsets:
        p = sample.pair(idx)
        cp = common_pair(sample, idx, t_all)
        rec.append({"n_subset": int(len(idx)),
                    "A_subset_current": p["subset"]["fits"]["current"]["A"],
                    "A_complement_current": p["complement"]["fits"]["current"]["A"],
                    "se_subset_current": p["subset"]["fits"]["current"]["formal_se"],
                    "se_complement_current": p["complement"]["fits"]["current"]["formal_se"],
                    "t_subset_x1e4": p["subset"]["t_x1e4"],
                    "t_complement_x1e4": p["complement"]["t_x1e4"],
                    "common_dA_own_cov": cp["own_cov"]["dA"],
                    "common_dA_standardized": cp["own_cov"]["dA_standardized"],
                    **{f"{m}_{k}": p[m][k] for m in ("current", "separated")
                       for k in ("dA", "dA_standardized", "dc_x1e4", "dd0_x1e4")}})
    out = {"draws": rec, "summary": {}}
    for m in ("current", "separated"):
        for k in ("dA", "dA_standardized", "dc_x1e4", "dd0_x1e4"):
            out["summary"][f"{m}_{k}"] = ranks([r[f"{m}_{k}"] for r in rec], obs[m][k])
    out["summary"]["common_dA_own_cov"] = ranks(
        [r["common_dA_own_cov"] for r in rec], common_obs_dA)
    out["summary"]["common_dA_standardized"] = ranks(
        [r["common_dA_standardized"] for r in rec],
        common673["own_cov"]["dA_standardized"] if sample is S673
        else common253["own_cov"]["dA_standardized"])
    if extra: out.update(extra)
    return out

ND = 1000
cov673 = {"z": b_z[p673], "theta_deg": b_theta[p673], "radius_mpc_h": b_r[p673],
          "pref": pref_of(b_z[p673], b_dc[p673], b_r[p673])}
cov253 = {"z": b_z[act_ids], "theta_deg": b_theta[act_ids],
          "radius_mpc_h": b_r[act_ids],
          "pref": pref_of(b_z[act_ids], b_dc[act_ids], b_r[act_ids])}

def strata_ids(systems, cov, kind):
    """Stratum label per void; boundaries from full-sample covariate dist only."""
    labels = np.empty(len(systems), dtype=object); bounds = {}
    for s in SYSTEMS:
        m = systems == s
        if kind in ("theta_tercile", "z_tercile"):
            var = "theta_deg" if kind.startswith("theta") else "z"
            q = np.quantile(cov[var][m], [1/3, 2/3]); bounds[s] = q.tolist()
            cell = np.digitize(cov[var][m], q)
            labels[m] = [f"{s}|{var}T{c}" for c in cell]
        elif kind == "theta_z_median":
            qt = float(np.median(cov["theta_deg"][m])); qz = float(np.median(cov["z"][m]))
            bounds[s] = {"theta_median": qt, "z_median": qz}
            labels[m] = [f"{s}|th{int(t > qt)}z{int(z > qz)}"
                         for t, z in zip(cov["theta_deg"][m], cov["z"][m])]
        elif kind == "system":
            labels[m] = s
        else:
            raise ValueError(kind)
    return labels, bounds

def stratified_draws(systems, cov, inside_mask, kind, nd=ND):
    labels, bounds = strata_ids(systems, cov, kind)
    pools, counts = {}, {}
    for lab in sorted(set(labels.tolist())):
        pools[lab] = np.where(labels == lab)[0]
        counts[lab] = int((inside_mask & (labels == lab)).sum())
    assert sum(counts.values()) == int(inside_mask.sum())
    assert all(counts[l] <= len(pools[l]) for l in pools)
    subs = [np.concatenate([rng.choice(pools[l], counts[l], replace=False)
                            for l in sorted(pools) if counts[l] > 0])
            for _ in range(nd)]
    freq = np.bincount(np.concatenate(subs), minlength=len(systems)) / nd
    ov = [len(set(subs[i].tolist()) & set(subs[(i + 1) % nd].tolist()))
          / int(inside_mask.sum()) for i in range(0, nd, 10)]
    meta = {"kind": kind, "boundaries": bounds,
            "stratum_inside_counts": counts,
            "stratum_pool_sizes": {l: int(len(pools[l])) for l in sorted(pools)},
            "mean_pair_overlap_frac_sampled": float(np.mean(ov)),
            "selection_freq_max": float(freq.max())}
    return subs, meta

ens673 = {}
rand_sub = [rng.choice(673, 131, replace=False) for _ in range(ND)]
ens673["random131"] = ensemble(S673, rand_sub, obs673,
                               common673["own_cov"]["dA"], t_all673)
print("random done", round(time.time() - t0, 1), flush=True)
for kind in ("system", "theta_tercile", "z_tercile", "theta_z_median"):
    subs, meta = stratified_draws(sys673, cov673, inside, kind)
    ens673[kind] = ensemble(S673, subs, obs673, common673["own_cov"]["dA"],
                            t_all673, meta)
    print(kind, "done", round(time.time() - t0, 1), flush=True)

# ACT253: contiguous131 + strata
vec253 = np.array(hp.ang2vec(np.deg2rad(90 - b_lat[act_ids]),
                             np.deg2rad(b_lon[act_ids])))
cont_sub, cont_r = [], []
for _ in range(ND):
    c = rng.integers(253)
    dist = np.arccos(np.clip(vec253 @ vec253[c], -1, 1))
    idx = np.argsort(dist)[:131]
    cont_sub.append(idx); cont_r.append(float(np.degrees(dist[idx].max())))
cont_r = np.array(cont_r)
ens253 = {"contiguous131": ensemble(
    S253, cont_sub, obs253, common253["own_cov"]["dA"], t_all253,
    {"max_radius_deg": {"median": float(np.median(cont_r)),
                        "q90": float(np.quantile(cont_r, .9)),
                        "max": float(cont_r.max()),
                        "n_gt45": int((cont_r > 45).sum()),
                        "n_gt90": int((cont_r > 90).sum())},
     "note": "nearest-131 among sparse 253; radius distribution recorded; "
             "not ACT-shape-matched"})}
print("act253 contiguous done", round(time.time() - t0, 1), flush=True)
subs, meta = stratified_draws(sys253, cov253, inside253, "theta_z_median")
ens253["theta_z_median"] = ensemble(S253, subs, obs253,
                                    common253["own_cov"]["dA"], t_all253, meta)
print("act253 strata done", round(time.time() - t0, 1), flush=True)

# ---------- layer-internal distributions ----------
def dist_stats(x):
    return {"n": int(len(x)), "mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)),
            "median": float(np.median(x)), "q25": float(np.quantile(x, .25)),
            "q75": float(np.quantile(x, .75))}
def ks_d(a, b):
    vals = np.sort(np.concatenate([a, b]))
    ca = np.searchsorted(np.sort(a), vals, side="right") / len(a)
    cb = np.searchsorted(np.sort(b), vals, side="right") / len(b)
    return float(np.max(np.abs(ca - cb)))
def compare_dist(a, b):
    """a=inside, b=outside; descriptive only."""
    sp = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return {"inside": dist_stats(a), "outside": dist_stats(b),
            "median_diff_in_minus_out": float(np.median(a) - np.median(b)),
            "standardized_mean_diff": float((np.mean(a) - np.mean(b)) / sp),
            "ks_D": ks_d(a, b)}
layer_dist = {"overall": {v: compare_dist(cov673[v][inside], cov673[v][~inside])
                          for v in cov673},
              "by_layer": {}}
layers = {}
for s in SYSTEMS:
    layer_dist["by_layer"][s] = {
        v: compare_dist(cov673[v][inside & (sys673 == s)],
                        cov673[v][(~inside) & (sys673 == s)]) for v in cov673}
    layers[s] = {}
    for nm, m in (("inside", inside), ("outside", ~inside)):
        sel = np.where(m & (sys673 == s))[0]
        st = S673.stats(sel)
        layers[s][nm] = {"n": int(len(sel)),
            "A_current": st["fits"]["current"]["A"],
            "se_current": st["fits"]["current"]["formal_se"],
            "A_separated": st["fits"]["separated"]["A"],
            "se_separated": st["fits"]["separated"]["formal_se"],
            "c_current": st["fits"]["current"]["c_x1e4"],
            "d_x1e4": st["d_x1e4"], "t_x1e4": st["t_x1e4"],
            "real_mean_x1e4": st["real_mean_x1e4"],
            "control_mean_x1e4": st["control_mean_x1e4"]}

# reweight outside to inside joint-strata composition
labels673, _ = strata_ids(sys673, cov673, "theta_z_median")
w_out = np.zeros(673)
for lab in sorted(set(labels673.tolist())):
    mi = inside & (labels673 == lab); mo = (~inside) & (labels673 == lab)
    if mo.sum() > 0:
        w_out[mo] = (mi.sum() / 131) / mo.sum()
def weighted_stats(sample, idx, w):
    w = w[idx] / w[idx].sum()
    d = w @ sample.real_k[idx] - sample.weighted_ctrl_mean(idx, w)
    t = w @ sample.real_i[idx] - sample.weighted_ctrl_mean(idx, w, "i")
    stack_means = np.array([np.nansum(np.where(np.isfinite(sample.ctrl_k[s, idx, :]),
                                               sample.ctrl_k[s, idx, :], 0.0)
                                      * w[:, None], axis=0)
                            / np.sum(w[:, None]
                                     * np.isfinite(sample.ctrl_k[s, idx, :]), axis=0)
                            for s in range(150)])
    S_stack = np.cov(stack_means.T, ddof=1)
    pervoid = sample.real_k[idx]; mu = w @ pervoid
    S_mean = ((pervoid - mu).T * (w ** 2)) @ (pervoid - mu) / max(1 - np.sum(w ** 2), 1e-9)
    C_cur, C_sep = S_stack * (1 + 1 / 150), S_mean + S_stack / 150
    return {"d_x1e4": d.tolist(), "t_x1e4": t.tolist(), "ess": float(1 / np.sum(w ** 2)),
            "fits": {"current": gls(d, t, C_cur), "separated": gls(d, t, C_sep)}}
out_rew = weighted_stats(S673, np.where(~inside)[0], w_out)
reweighting = {"outside_reweighted_theta_z_strata": out_rew,
               "dA_after_reweighting_current": float(
                   obs673["subset"]["fits"]["current"]["A"]
                   - out_rew["fits"]["current"]["A"]),
               "note": "joint system x theta-median x z-median cells only; "
                       "within-cell continuous distribution differences remain"}
print("distributions done", round(time.time() - t0, 1), flush=True)

# ---------- region-matched control decomposition ----------
ctrl_pix = hp.ang2pix(256, np.deg2rad(90 - p_ctrl_lat), np.deg2rad(p_ctrl_lon))
ctrl_in_act = act_valid_gal[ctrl_pix]          # (150,673) entry in ACT coverage
in_idx, out_idx = np.where(inside)[0], np.where(~inside)[0]
def region_stats(idx, want_in):
    entry_ok = (ctrl_in_act[:, idx] if want_in else ~ctrl_in_act[:, idx])
    st = S673.stats(idx, entry_ok=entry_ok)
    st["control_entries_kept_frac"] = float(entry_ok.mean())
    st["control_entries_kept_per_void_mean"] = float(entry_ok.sum(axis=0).mean())
    st["control_entries_kept_per_void_min"] = int(entry_ok.sum(axis=0).min())
    st["control_entries_kept_per_stack_mean"] = float(entry_ok.sum(axis=1).mean())
    return st
reg_in = region_stats(in_idx, True)
reg_out = region_stats(out_idx, False)
def decomp(st_in, st_out):
    return {"real_centre_in": st_in["real_mean_x1e4"][0],
            "real_centre_out": st_out["real_mean_x1e4"][0],
            "ctrl_centre_in": st_in["control_mean_x1e4"][0],
            "ctrl_centre_out": st_out["control_mean_x1e4"][0],
            "d0_in": st_in["d_x1e4"][0], "d0_out": st_out["d_x1e4"][0],
            "delta_real_centre": st_in["real_mean_x1e4"][0] - st_out["real_mean_x1e4"][0],
            "delta_ctrl_centre": st_in["control_mean_x1e4"][0] - st_out["control_mean_x1e4"][0],
            "delta_d0": st_in["d_x1e4"][0] - st_out["d_x1e4"][0],
            "A_in_current": st_in["fits"]["current"]["A"],
            "A_out_current": st_out["fits"]["current"]["A"],
            "dA_current": st_in["fits"]["current"]["A"] - st_out["fits"]["current"]["A"],
            "c_in_current": st_in["fits"]["current"]["c_x1e4"],
            "c_out_current": st_out["fits"]["current"]["c_x1e4"],
            "t0_in": st_in["t_x1e4"][0], "t0_out": st_out["t_x1e4"][0]}
region_matched = {
    "method": "control entries filtered by whether control centre lies in ACT "
              "galactic mask (act_valid_gal, nside256); inside131 keeps in-ACT "
              "entries only, outside542 keeps out-of-ACT entries only; "
              "void/theta assignment retained",
    "ctrl_entry_in_act_frac_all": float(ctrl_in_act.mean()),
    "inside_region_matched": reg_in, "outside_region_matched": reg_out,
    "decomposition_global_controls": decomp(obs673["subset"], obs673["complement"]),
    "decomposition_region_matched": decomp(reg_in, reg_out),
    "note": "'void side' includes local kappa at void positions, not only "
            "void-intrinsic properties; region filtering reduces control "
            "entries (see kept fractions) and changes t as well as d"}
print("region matched done", round(time.time() - t0, 1), flush=True)

result = {"round": "v197", "timestamp_jst": now_jst(),
    "label": "exploratory/post-hoc; frozen v191 no-judgement unchanged; ranks descriptive",
    "design_file": "v197_design.md", "design_sha256": DESIGN_SHA,
    "design_drive_id": DESIGN_DRIVE_ID, "seed": SEED,
    "rng": "numpy PCG64 default_rng",
    "validation_vs_v196": validation,
    "observed_planck673_inside131_outside542": obs673,
    "observed_act253_inside131_outside122": obs253,
    "common_template_projection": common_template,
    "ensembles_planck673": ens673,
    "ensembles_act253": ens253,
    "layer_internal_distributions": layer_dist,
    "four_layer_decomposition": layers,
    "reweighting": reweighting,
    "region_matched_controls": region_matched,
    "cache": {"used": False},
    "warnings": ["exploratory/post-hoc, multiplicity uncorrected, ranks descriptive only",
                 "standardized dA hypot SE ignores subset/complement covariance",
                 "strata matching removes cell counts only, not within-cell distributions",
                 "ACT253 split is post-hoc and shares voids/sky with Planck673",
                 "contiguous131 among sparse voids can be hemispheric (radius recorded)",
                 "region-matched controls reduce entries and change t as well as d"]}
(BH / "v197_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))

def ens_row(name, ens):
    s = ens["summary"]; r, z, c = s["current_dA"], s["current_dA_standardized"], s["common_dA_own_cov"]
    return (f"| {name} | {r['draw_sd']:.3f} | {r['signed_percentile']:.1f} ({r['reading_signed']}) | "
            f"{r['abs_percentile']:.1f} | {z['draw_sd']:.2f} | {z['signed_percentile']:.1f} ({z['reading_signed']}) | "
            f"{c['obs']:.3f} | {c['draw_sd']:.3f} | {c['signed_percentile']:.1f} ({c['reading_signed']}) |")
cp = common673["own_cov"]; cpc = common673["common_cov_all"]
md = ["# v197 層内分布・共通テンプレート・領域一致対照（探索的・事後、2026-12-23）", "",
      "凍結v191無判定は不変。順位は記述のみ、有意度に換算しない。",
      f"設計 `v197_design.md` sha256 `{DESIGN_SHA}` を計算前に単独先行共有（Drive id {DESIGN_DRIVE_ID}）。",
      f"v196との照合: Planck673 ΔA {obs673['current']['dA']:.3f}（差 {validation['abs_diff_planck673']:.2e}）、"
      f"ACT253 ΔA {obs253['current']['dA']:.3f}（差 {validation['abs_diff_act253']:.2e}）。", "",
      "## 共通テンプレート射影（Planck673、t_all中心 "
      f"{t_all673[0]:.2f}、内t中心 {obs673['subset']['t_x1e4'][0]:.2f}、"
      f"外t中心 {obs673['complement']['t_x1e4'][0]:.2f} ×10⁻⁴）", "",
      "| 版 | A内 | A外 | ΔA | 標準化ΔA | c内 | c外 |",
      "|---|---:|---:|---:|---:|---:|---:|",
      f"| 自身共分散 current | {cp['subset_fit']['A']:.3f} | {cp['complement_fit']['A']:.3f} | "
      f"{cp['dA']:.3f} | {cp['dA_standardized']:.2f} | {cp['subset_fit']['c_x1e4']:.2f} | "
      f"{cp['complement_fit']['c_x1e4']:.2f} |",
      f"| 共通共分散（全673） | {cpc['subset_fit']['A']:.3f} | {cpc['complement_fit']['A']:.3f} | "
      f"{cpc['dA']:.3f} | {cpc['dA_standardized']:.2f} | {cpc['subset_fit']['c_x1e4']:.2f} | "
      f"{cpc['complement_fit']['c_x1e4']:.2f} |",
      f"| 参考: 各自t（v196） | {obs673['subset']['fits']['current']['A']:.3f} | "
      f"{obs673['complement']['fits']['current']['A']:.3f} | {obs673['current']['dA']:.3f} | "
      f"{obs673['current']['dA_standardized']:.2f} | {obs673['subset']['fits']['current']['c_x1e4']:.2f} | "
      f"{obs673['complement']['fits']['current']['c_x1e4']:.2f} |", "",
      "## 校正アンサンブル（Planck673、各1000回、current）", "",
      "| アンサンブル | ΔA抽選sd | 符号付%ile | 絶対値%ile | 標準化sd | 標準化符号付%ile | 共通t ΔA観測 | 共通t抽選sd | 共通t符号付%ile |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
      ens_row("無作為131", ens673["random131"]),
      ens_row("4層構成一致", ens673["system"]),
      ens_row("系統×θ三分位", ens673["theta_tercile"]),
      ens_row("系統×z三分位", ens673["z_tercile"]),
      ens_row("系統×θ中央×z中央", ens673["theta_z_median"]), "",
      f"外側を系統×θ中央×z中央の内側構成に再重み付け: A {out_rew['fits']['current']['A']:.3f}"
      f"（ESS {out_rew['ess']:.0f}）、ΔA {reweighting['dA_after_reweighting_current']:.3f}。", "",
      "## 層内分布（内−外、中央値差と標準化平均差・KS D）", "",
      "| 層 | 変数 | 内中央 | 外中央 | 中央値差 | 標準化平均差 | KS D |",
      "|---|---|---:|---:|---:|---:|---:|"]
for s in ["overall"] + SYSTEMS:
    src = layer_dist["overall"] if s == "overall" else layer_dist["by_layer"][s]
    for v in ("z", "theta_deg", "radius_mpc_h", "pref"):
        d = src[v]
        md.append(f"| {s} | {v} | {d['inside']['median']:.3g} | {d['outside']['median']:.3g} | "
                  f"{d['median_diff_in_minus_out']:.3g} | {d['standardized_mean_diff']:.2f} | {d['ks_D']:.2f} |")
dg, dr = region_matched["decomposition_global_controls"], region_matched["decomposition_region_matched"]
md += ["", "## 領域一致対照（中心帯 ×10⁻⁴）", "",
       "| 版 | Δreal | Δctrl | Δd0 | A内 | A外 | ΔA | c内 | c外 | t0内 | t0外 |",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
       f"| 全域対照 | {dg['delta_real_centre']:.2f} | {dg['delta_ctrl_centre']:.2f} | {dg['delta_d0']:.2f} | "
       f"{dg['A_in_current']:.3f} | {dg['A_out_current']:.3f} | {dg['dA_current']:.3f} | "
       f"{dg['c_in_current']:.2f} | {dg['c_out_current']:.2f} | {dg['t0_in']:.2f} | {dg['t0_out']:.2f} |",
       f"| 領域一致 | {dr['delta_real_centre']:.2f} | {dr['delta_ctrl_centre']:.2f} | {dr['delta_d0']:.2f} | "
       f"{dr['A_in_current']:.3f} | {dr['A_out_current']:.3f} | {dr['dA_current']:.3f} | "
       f"{dr['c_in_current']:.2f} | {dr['c_out_current']:.2f} | {dr['t0_in']:.2f} | {dr['t0_out']:.2f} |",
       "", f"対照エントリ保持率: 内 {reg_in['control_entries_kept_frac']:.3f}"
       f"（ボイドあたり平均 {reg_in['control_entries_kept_per_void_mean']:.1f}/150）、"
       f"外 {reg_out['control_entries_kept_frac']:.3f}"
       f"（平均 {reg_out['control_entries_kept_per_void_mean']:.1f}/150）。", "",
       "## ACT253内 131対122（事後分割、Planck側と共有）", "",
       "| アンサンブル | ΔA抽選sd | 符号付%ile | 絶対値%ile | 標準化sd | 標準化符号付%ile | 共通t ΔA観測 | 共通t抽選sd | 共通t符号付%ile |",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
       ens_row("連続領域131", ens253["contiguous131"]),
       ens_row("系統×θ中央×z中央", ens253["theta_z_median"]), "",
       f"連続領域包含半径: 中央値 {ens253['contiguous131']['max_radius_deg']['median']:.1f}°、"
       f"q90 {ens253['contiguous131']['max_radius_deg']['q90']:.1f}°、"
       f">90° {ens253['contiguous131']['max_radius_deg']['n_gt90']}/1000。", "",
       "## 留保", "",
       "- 探索的・事後、多重性未補正。順位は記述のみで有意度・p値に換算しない",
       "- 「端」=両側5%以内、「中央付近」=25–75%ile、その間は中間と明記",
       "- 標準化ΔAの分母は形式SE hypot。部分集合と補集合は独立でない",
       "- 層一致はセル件数のみ除去し、セル内連続分布差は残る",
       "- 「ボイド側」にはその位置の局所κも含まれる"]
(BH / "v197_checks.md").write_text("\n".join(md) + "\n")
manifest = {"round": "v197", "timestamp_jst": now_jst(),
    "script_sha256_at_start": SCRIPT_SHA_AT_START,
    "design_file": "v197_design.md", "design_sha256": DESIGN_SHA,
    "design_shared_alone_before_calculation":
        f"Drive AI共有 (id {DESIGN_DRIVE_ID})",
    "seed": SEED, "python": sys.version, "platform": platform.platform(),
    "numpy": np.__version__, "healpy": hp.__version__, "cache_used": False,
    "inputs": {str(p.relative_to(BH.parent)): sha(p) for p in [
        BH / "v197_checks.py", BH / "v197_design.md", BH / "v196_checks.json",
        BH / "boss_measure_kernel.c", BH / "boss_controls_v188.json",
        BH / "boss_prefix_design_v180.json",
        DATA / "boss_voids/mao2017_mrt.txt",
        ACT / "kappa_filter_act_dr6_lensing_v1_baseline.txt",
        ACT / "mask_act_dr6_baseline_nside256_equatorial.npz",
        ACT / "kappa_alm_data_act_dr6_lensing_v1_baseline.fits",
        DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits",
        DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits",
        DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz",
        DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz",
        BH / "v197_manifest_inputs_supplement.json"]},
    "sample_id_sha256_planck673": sha_bytes(",".join(
        f"{sys673[i]}|{b_bid[p673[i]]}" for i in range(673)).encode()),
    "elapsed_s": round(time.time() - t0, 1)}
(BH / "v197_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
print("done", round(time.time() - t0), flush=True)
