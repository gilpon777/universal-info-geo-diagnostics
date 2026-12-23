#!/usr/bin/env python3
"""v199: LOWZ North inside-14 decomposition (per-void real/control kappa,
d, t, geometry, coverage; distribution comparison; leave-one-out;
spatial clustering; layer-covariance note). Exploratory/post-hoc, user
approved. Design v199_design.md shared alone to Drive before calculation;
sha in manifest. Frozen v191 unchanged. Descriptive only, no significance.
NaN-safe per-stack control mean (v196-v198 base).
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


# ---------- maps / masks (Planck only) ----------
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
inj_boss = injection_map256(b_lon, b_lat, b_theta, pref_of(b_z, b_dc, b_r))
print("maps built; fsky planck_common", round(float(planck_common256.mean()), 4),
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

# ---------- v199 measurements (Planck673 only) ----------
SEED = 20261225
rng = np.random.default_rng(SEED)
DESIGN_SHA = sha(BH / "v199_design.md")
DESIGN_DRIVE_ID = "1pLiO19JeG9J_6kp00-Yh686eLZ0V-nC-"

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
rng = np.random.default_rng(SEED)

# ---------- per-void quantities (all 673) ----------
def stack_nanmean(filled, ok):
    """Per-void mean over 150 control stacks (NaN-safe). filled/ok: (150,n,NB)."""
    s = filled.sum(axis=0); c = ok.sum(axis=0)
    return np.where(c > 0, s / np.maximum(c, 1), np.nan), c

ctrl_k_void, ctrl_k_nstack = stack_nanmean(S673.ck0, S673.cko)
ctrl_i_void, _ = stack_nanmean(S673.ci0, S673.cio)
real_k_void = S673.real_k
real_i_void = S673.real_i
d_void = real_k_void - ctrl_k_void
t_void = real_i_void - ctrl_i_void
# control stack-to-stack sd per void (centre band), NaN-safe
ck_raw = np.where(S673.cko > 0, S673.ck0, np.nan)
with np.errstate(invalid="ignore"):
    ctrl_stack_sd0 = np.nanstd(ck_raw[:, :, 0], axis=0, ddof=1)
coverage = np.where(tc673 > 0, vc673 / np.maximum(tc673, 1), np.nan)
pref673 = pref_of(b_z[p673], b_dc[p673], b_r[p673])

in_idx = np.where(inside)[0]
out_idx = np.where(~inside)[0]
lowz_all = np.where(sys673 == "LOWZ North")[0]
ln_in = np.array([i for i in in_idx if sys673[i] == "LOWZ North"])
ln_out = np.array([i for i in out_idx if sys673[i] == "LOWZ North"])
in_other = np.array([i for i in in_idx if sys673[i] != "LOWZ North"])
assert len(ln_in) == 14 and len(ln_out) == 174 and len(in_other) == 117
print("groups ok", len(ln_in), len(ln_out), round(time.time() - t0, 1), flush=True)

QUANT = {
    "d0_x1e4": d_void[:, 0], "real0_x1e4": real_k_void[:, 0],
    "control0_x1e4": ctrl_k_void[:, 0], "t0_x1e4": t_void[:, 0],
    "z": b_z[p673], "radius_mpc_h": b_r[p673], "theta_deg": b_theta[p673],
    "pref": pref673, "coverage_band0": coverage[:, 0],
    "coverage_all_bands": np.nansum(vc673, axis=1) / np.maximum(np.nansum(tc673, axis=1), 1),
    "gal_lat_deg": b_lat[p673],
}
GROUPS = {"lowz_north_inside14": ln_in, "lowz_north_outside174": ln_out,
          "inside_other_layers117": in_other, "inside131": in_idx,
          "outside542": out_idx, "planck673": np.arange(673)}

def dist_summary(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)),
            "q25": float(np.quantile(x, .25)), "q75": float(np.quantile(x, .75)),
            "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "min": float(x.min()), "max": float(x.max())}

def ks_d(a, b):
    a = np.sort(np.asarray(a, float)[np.isfinite(a)])
    b = np.sort(np.asarray(b, float)[np.isfinite(b)])
    grid = np.concatenate([a, b])
    ca = np.searchsorted(a, grid, side="right") / len(a)
    cb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(ca - cb)))

distributions = {}
for qname, q in QUANT.items():
    distributions[qname] = {g: dist_summary(q[idx]) for g, idx in GROUPS.items()}
    distributions[qname]["ks_d_14_vs_lowz_outside"] = ks_d(q[ln_in], q[ln_out])
    distributions[qname]["ks_d_14_vs_inside_other"] = ks_d(q[ln_in], q[in_other])
    # where each of the 14 sits in comparison distributions (descriptive %ile)
    for gname in ("lowz_north_outside174", "inside_other_layers117"):
        ref = q[GROUPS[gname]]; ref = ref[np.isfinite(ref)]
        distributions[qname][f"percentiles_of_14_in_{gname}"] = [
            float(100 * (ref < v).mean() + 50 * (ref == v).mean())
            if np.isfinite(v) else None for v in q[ln_in]]

# ---------- per-void table for the 14 ----------
per_void = []
for j in ln_in:
    k = p673[j]
    per_void.append({
        "system": str(sys673[j]), "void_id": int(b_bid[k]),
        "ra_deg": float(b_ra[k]), "dec_deg": float(b_dec[k]),
        "gal_lon_deg": float(b_lon[k]), "gal_lat_deg": float(b_lat[k]),
        "z": float(b_z[k]), "radius_mpc_h": float(b_r[k]),
        "theta_deg": float(b_theta[k]), "pref": float(pref673[j]),
        "real_bands_x1e4": real_k_void[j].tolist(),
        "control_bands_x1e4": ctrl_k_void[j].tolist(),
        "d_bands_x1e4": d_void[j].tolist(),
        "t_bands_x1e4": t_void[j].tolist(),
        "valid_pix_per_band": vc673[j].tolist(),
        "total_pix_per_band": tc673[j].tolist(),
        "coverage_per_band": coverage[j].tolist(),
        "control_n_stacks_finite_band0": int(ctrl_k_nstack[j, 0]),
        "control_stack_sd_band0_x1e4": float(ctrl_stack_sd0[j])})
per_void_sorted = sorted(per_void, key=lambda r: -r["d_bands_x1e4"][0])

# validation vs v198 layer values
v198 = json.loads((BH / "v198_checks.json").read_text())
ln198 = v198["lowz_north_decomposition"]["per_layer"]["LOWZ North"]
mean14 = {name: float(np.nanmean(arr[ln_in])) for name, arr in
          [("d0", d_void[:, 0]), ("real0", real_k_void[:, 0]),
           ("control0", ctrl_k_void[:, 0]), ("t0", t_void[:, 0])]}
validation = {
    "mean14_per_void_basis_x1e4": mean14,
    "v198_stack_basis_x1e4": {"d0": ln198["d0_inside_x1e4"],
                              "real0": ln198["real0_inside_x1e4"],
                              "control0": ln198["control0_inside_x1e4"],
                              "t0": ln198["t0_inside_x1e4"]},
    "diff_per_void_minus_v198_x1e4": {
        "d0": mean14["d0"] - ln198["d0_inside_x1e4"],
        "real0": mean14["real0"] - ln198["real0_inside_x1e4"],
        "control0": mean14["control0"] - ln198["control0_inside_x1e4"],
        "t0": mean14["t0"] - ln198["t0_inside_x1e4"]},
    "note": "per-void control mean (mean over stacks per void, then mean over "
            "voids) vs v198 stack basis (per-stack void nanmean, then stack "
            "mean); identical when no NaN in control bands"}
print("validation mean14 d0", round(mean14["d0"], 2),
      "v198", round(ln198["d0_inside_x1e4"], 2), flush=True)

# ---------- dominance structure ----------
d0_14 = d_void[ln_in, 0]
order = np.argsort(-d0_14)
dominance = {
    "d0_values_sorted_desc_x1e4": d0_14[order].tolist(),
    "void_ids_sorted_desc": [int(b_bid[p673[ln_in[i]]]) for i in order],
    "n_positive": int((d0_14 > 0).sum()), "n_negative": int((d0_14 < 0).sum()),
    "mean_x1e4": float(d0_14.mean()), "median_x1e4": float(np.median(d0_14)),
    "sd_x1e4": float(d0_14.std(ddof=1)),
    "real0_mean_x1e4": float(np.nanmean(real_k_void[ln_in, 0])),
    "real0_median_x1e4": float(np.nanmedian(real_k_void[ln_in, 0])),
    "control0_mean_x1e4": float(np.nanmean(ctrl_k_void[ln_in, 0])),
    "control0_median_x1e4": float(np.nanmedian(ctrl_k_void[ln_in, 0])),
    "topk_share_of_sum": {str(k): float(d0_14[order][:k].sum() / d0_14.sum())
                          for k in (1, 2, 3, 5, 7)},
    "topk_share_of_positive_sum": {
        str(k): float(d0_14[order][:k].sum() / d0_14[d0_14 > 0].sum())
        for k in (1, 2, 3, 5, 7)},
    "note": "shares of the (signed) sum; post-hoc description"}
# real/control split of the inside-vs-outside centre difference for LOWZ North
dominance["lowz_north_centre_split_vs_outside"] = {
    "dd0_x1e4": float(np.nanmean(d_void[ln_in, 0]) - np.nanmean(d_void[ln_out, 0])),
    "real_part_x1e4": float(np.nanmean(real_k_void[ln_in, 0])
                            - np.nanmean(real_k_void[ln_out, 0])),
    "control_part_x1e4": float(-(np.nanmean(ctrl_k_void[ln_in, 0])
                                 - np.nanmean(ctrl_k_void[ln_out, 0]))),
    "note": "dd0 = real_part + control_part (per-void basis)"}

def pooled_dA(idx_sub, idx_comp):
    a, b = S673.stats(idx_sub), S673.stats(idx_comp)
    dA = a["fits"]["current"]["A"] - b["fits"]["current"]["A"]
    se = float(np.hypot(a["fits"]["current"]["formal_se"],
                        b["fits"]["current"]["formal_se"]))
    return {"n_subset": int(len(idx_sub)), "dA": float(dA), "se_hypot": se,
            "standardized": float(dA / se),
            "d0_subset_x1e4": a["d_x1e4"][0],
            "dd0_x1e4": float(a["d_x1e4"][0] - b["d_x1e4"][0])}

base_pooled = pooled_dA(in_idx, out_idx)
loo = []
for j in ln_in:
    keep14 = np.array([i for i in ln_in if i != j])
    keep_in = np.array([i for i in in_idx if i != j])
    p = pooled_dA(keep_in, out_idx)
    loo.append({"void_id": int(b_bid[p673[j]]), "d0_x1e4": float(d_void[j, 0]),
                "mean14_without_x1e4": float(np.nanmean(d_void[keep14, 0])),
                "pooled_dA_without": p["dA"],
                "pooled_dA_change": float(p["dA"] - base_pooled["dA"]),
                "inside_d0_without_x1e4": p["d0_subset_x1e4"],
                "dd0_without_x1e4": p["dd0_x1e4"]})
loo_sorted = sorted(loo, key=lambda r: -abs(r["pooled_dA_change"]))
leave_k = {}
for k in (1, 2, 3):
    drop = set(ln_in[order][:k].tolist())
    keep_in = np.array([i for i in in_idx if i not in drop])
    keep14 = np.array([i for i in ln_in if i not in drop])
    p = pooled_dA(keep_in, out_idx)
    leave_k[str(k)] = {"dropped_void_ids": [int(b_bid[p673[i]]) for i in ln_in[order][:k]],
                       "mean14_remaining_x1e4": float(np.nanmean(d_void[keep14, 0])),
                       "pooled": p,
                       "note": "post-hoc sensitivity, not main result"}
print("dominance median", round(dominance["median_x1e4"], 1),
      "npos", dominance["n_positive"], "/14 top3 share",
      round(dominance["topk_share_of_sum"]["3"], 3), flush=True)

# ---------- spatial clustering ----------
def unit_vec(idx):
    ra = np.deg2rad(b_ra[p673[idx]]); dec = np.deg2rad(b_dec[p673[idx]])
    return np.column_stack([np.cos(dec) * np.cos(ra),
                            np.cos(dec) * np.sin(ra), np.sin(dec)])
def ang_dist_deg(idx_a, idx_b):
    va, vb = unit_vec(idx_a), unit_vec(idx_b)
    return np.degrees(np.arccos(np.clip(va @ vb.T, -1, 1)))

D14 = ang_dist_deg(ln_in, ln_in)
np.fill_diagonal(D14, np.inf)
nn14 = D14.min(axis=1)
nn_to_lnout = ang_dist_deg(ln_in, ln_out).min(axis=1)
nn_to_inother = ang_dist_deg(ln_in, in_other).min(axis=1)
# random-14 reference from LOWZ North all 188
D188 = ang_dist_deg(lowz_all, lowz_all)
np.fill_diagonal(D188, np.inf)
rand_nn_median = []
for _ in range(1000):
    sel = rng.choice(len(lowz_all), 14, replace=False)
    sub = D188[np.ix_(sel, sel)]
    rand_nn_median.append(float(np.median(sub.min(axis=1))))
rand_nn_median = np.array(rand_nn_median)
obs_nn_median = float(np.median(nn14))
spatial = {
    "pairwise_ang_dist_deg": dist_summary(D14[np.isfinite(D14)]),
    "nearest_neighbour_within14_deg": {**dist_summary(nn14),
                                       "values": nn14.tolist()},
    "nearest_to_lowz_north_outside_deg": dist_summary(nn_to_lnout),
    "nearest_to_inside_other_layers_deg": dist_summary(nn_to_inother),
    "ra_range_deg": [float(b_ra[p673[ln_in]].min()), float(b_ra[p673[ln_in]].max())],
    "dec_range_deg": [float(b_dec[p673[ln_in]].min()), float(b_dec[p673[ln_in]].max())],
    "gal_lon_range_deg": [float(b_lon[p673[ln_in]].min()), float(b_lon[p673[ln_in]].max())],
    "gal_lat_range_deg": [float(b_lat[p673[ln_in]].min()), float(b_lat[p673[ln_in]].max())],
    "centroid_ra_dec_deg": [float(np.degrees(np.arctan2(
        unit_vec(ln_in)[:, 1].mean(), unit_vec(ln_in)[:, 0].mean())) % 360),
        float(np.degrees(np.arcsin(unit_vec(ln_in)[:, 2].mean()
                                   / np.linalg.norm(unit_vec(ln_in).mean(axis=0)))))],
    "random14_from_lowz_north188_nn_median_deg": {
        **dist_summary(rand_nn_median), "obs_nn_median_deg": obs_nn_median,
        "obs_percentile_descriptive": float(
            100 * (rand_nn_median < obs_nn_median).mean()),
        "n_draws": 1000, "seed": SEED},
    "note": "descriptive only; ACT-coverage selection itself is spatially "
            "structured, so clustering vs random-14 is not a null test"}
print("spatial nn median", round(obs_nn_median, 2), "random14 median of medians",
      round(float(np.median(rand_nn_median)), 2), flush=True)

# correlations of d0 within the 14 (descriptive, n=14)
def corr_pair(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
        return {"pearson": None, "spearman": None, "n": int(m.sum())}
    rx = np.argsort(np.argsort(x[m])).astype(float)
    ry = np.argsort(np.argsort(y[m])).astype(float)
    return {"pearson": float(np.corrcoef(x[m], y[m])[0, 1]),
            "spearman": float(np.corrcoef(rx, ry)[0, 1]), "n": int(m.sum())}
correlations = {name: corr_pair(d0_14, QUANT[name][ln_in])
                for name in ("real0_x1e4", "control0_x1e4", "t0_x1e4", "z",
                             "radius_mpc_h", "theta_deg", "pref",
                             "coverage_band0", "gal_lat_deg")}

# ---------- layer covariance note (control-stack component) ----------
# Per-stack layer/inside-outside control means -> covariance across 150 stacks
# of the control contribution to each subset mean (centre band + GLS A approx
# via fixed t/c design is beyond cheap scope; centre band recorded).
def stack_ctrl_means(idx):
    filled = S673.ck0[:, idx, 0]; ok = S673.cko[:, idx, 0]
    s = filled.sum(axis=1); c = ok.sum(axis=1)
    return np.where(c > 0, s / np.maximum(c, 1), np.nan)
subsets_cov = {}
for s in SYSTEMS:
    subsets_cov[f"{s} inside"] = np.array([i for i in in_idx if sys673[i] == s])
    subsets_cov[f"{s} outside"] = np.array([i for i in out_idx if sys673[i] == s])
subsets_cov["inside131"] = in_idx; subsets_cov["outside542"] = out_idx
M = np.column_stack([stack_ctrl_means(idx) for idx in subsets_cov.values()])
ok_rows = np.isfinite(M).all(axis=1)
C_stack = np.cov(M[ok_rows].T, ddof=1) / 150.0  # covariance of the 150-stack mean
names_cov = list(subsets_cov.keys())
sd_cov = np.sqrt(np.diag(C_stack))
corr_cov = C_stack / np.outer(sd_cov, sd_cov)
layer_cov_note = {
    "quantity": "covariance across the 150 control stacks of each subset's "
                "control centre-band mean, divided by 150 (covariance of the "
                "control-mean estimator), x1e4^2",
    "subsets": names_cov, "n_stacks_used": int(ok_rows.sum()),
    "control_mean_sd_x1e4": {n: float(sd_cov[i]) for i, n in enumerate(names_cov)},
    "correlation_matrix": corr_cov.tolist(),
    "inside_outside_control_corr": float(corr_cov[names_cov.index("inside131"),
                                                  names_cov.index("outside542")]),
    "lowz_north_inside_outside_control_corr": float(
        corr_cov[names_cov.index("LOWZ North inside"),
                 names_cov.index("LOWZ North outside")]),
    "note": "control-derived component only. Real-kappa spatial covariance "
            "between layers/subsets is NOT estimated by this; layer-c "
            "synthesis SE remains a reference scale assuming independence"}

result = {"round": "v199", "timestamp_jst": now_jst(),
    "label": "exploratory/post-hoc; frozen v191 no-judgement unchanged; descriptive only",
    "design_file": "v199_design.md", "design_sha256": DESIGN_SHA,
    "design_drive_id": DESIGN_DRIVE_ID, "seed": SEED,
    "rng": "numpy PCG64 default_rng",
    "validation_vs_v198": validation,
    "per_void_lowz_north_inside14": per_void,
    "per_void_sorted_by_d0_desc": per_void_sorted,
    "distributions": distributions,
    "dominance": dominance,
    "pooled_base_inside131_vs_outside542": base_pooled,
    "leave_one_out": loo, "leave_one_out_sorted_by_abs_dA_change": loo_sorted,
    "leave_topk_out_sensitivity": leave_k,
    "spatial": spatial, "correlations_within14": correlations,
    "layer_covariance_note": layer_cov_note,
    "cache": {"used": False},
    "warnings": ["exploratory/post-hoc, multiplicity uncorrected, descriptive only; "
                 "no significance conversion",
                 "per-void d uses per-void control mean over 150 stacks; subset "
                 "statistics use v196-v198 stack basis (validation recorded)",
                 "'void side' includes local kappa at void positions; real/control "
                 "split does not separate void physics from sky structure",
                 "n=14 correlations and percentiles are unstable descriptions",
                 "exclusions are post-hoc sensitivities, not main results",
                 "pooled (single-c) and layer-c estimates must be reported together"]}
(BH / "v199_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))

def q3(name, g):
    s = distributions[name][g]
    return f"{s['median']:.3g} [{s['q25']:.3g}, {s['q75']:.3g}] (mean {s['mean']:.3g})"
md = ["# v199 LOWZ North内側14件の分解（探索的・事後、2026-12-23）", "",
      "凍結v191無判定は不変。記述のみ、有意度に換算しない。",
      f"設計 `v199_design.md` sha256 `{DESIGN_SHA}` を計算前に単独先行共有（Drive id {DESIGN_DRIVE_ID}）。",
      f"v198照合: 14件平均 d中心 {mean14['d0']:.2f}（v198 {ln198['d0_inside_x1e4']:.2f}）×10⁻⁴。", "",
      "## 14件のボイド別表（d中心降順、×10⁻⁴）", "",
      "| void id | RA | Dec | z | R | θ° | real0 | ctrl0 | d0 | t0 | 被覆0 |",
      "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for r in per_void_sorted:
    md.append(f"| {r['void_id']} | {r['ra_deg']:.2f} | {r['dec_deg']:.2f} | {r['z']:.3f} | "
              f"{r['radius_mpc_h']:.1f} | {r['theta_deg']:.2f} | {r['real_bands_x1e4'][0]:.1f} | "
              f"{r['control_bands_x1e4'][0]:.1f} | {r['d_bands_x1e4'][0]:.1f} | "
              f"{r['t_bands_x1e4'][0]:.1f} | {r['coverage_per_band'][0]:.3f} |")
md += ["", "## 分布比較（中央値 [IQR] (平均)）", "",
       "| 量 | 内側14 | LOWZ N外174 | 内側他層117 | KS D 対外 | KS D 対他層 |",
       "|---|---|---|---|---:|---:|"]
for name in QUANT:
    md.append(f"| {name} | {q3(name, 'lowz_north_inside14')} | "
              f"{q3(name, 'lowz_north_outside174')} | {q3(name, 'inside_other_layers117')} | "
              f"{distributions[name]['ks_d_14_vs_lowz_outside']:.2f} | "
              f"{distributions[name]['ks_d_14_vs_inside_other']:.2f} |")
sp = dominance["lowz_north_centre_split_vs_outside"]
md += ["", "## 支配構造", "",
       f"d中心: 正 {dominance['n_positive']}/14件、平均 {dominance['mean_x1e4']:.1f}、"
       f"中央値 {dominance['median_x1e4']:.1f}、sd {dominance['sd_x1e4']:.1f} ×10⁻⁴。"
       f"上位1/2/3/5件の合計寄与割合 "
       + "/".join(f"{dominance['topk_share_of_sum'][str(k)]:.2f}" for k in (1, 2, 3, 5)) + "。",
       f"LOWZ North内外の中心差 {sp['dd0_x1e4']:.1f} = 実測側 {sp['real_part_x1e4']:.1f} "
       f"+ 対照側 {sp['control_part_x1e4']:.1f} ×10⁻⁴（ボイド別基底）。",
       f"leave-one-outでプールΔA変化が最大の1件: void {loo_sorted[0]['void_id']} "
       f"(d0 {loo_sorted[0]['d0_x1e4']:.1f}、ΔA変化 {loo_sorted[0]['pooled_dA_change']:+.3f})。"
       f"上位3件除外（事後感度）: 残り11件平均 {leave_k['3']['mean14_remaining_x1e4']:.1f}、"
       f"プールΔA {leave_k['3']['pooled']['dA']:.3f}（基準 {base_pooled['dA']:.3f}）。", "",
       "## 空間", "",
       f"14件内最近接距離 中央値 {obs_nn_median:.2f}°"
       f"（LOWZ North全188から無作為14件の中央値分布: 中央値 "
       f"{float(np.median(rand_nn_median)):.2f}°、観測の分位 "
       f"{spatial['random14_from_lowz_north188_nn_median_deg']['obs_percentile_descriptive']:.1f}%ile、記述のみ）。"
       f"RA範囲 {spatial['ra_range_deg'][0]:.1f}–{spatial['ra_range_deg'][1]:.1f}°、"
       f"Dec範囲 {spatial['dec_range_deg'][0]:.1f}–{spatial['dec_range_deg'][1]:.1f}°。", "",
       "## 層共分散の注記", "",
       f"対照由来成分のみ: 内131対外542の対照中心平均の相関 "
       f"{layer_cov_note['inside_outside_control_corr']:.3f}、LOWZ North内外 "
       f"{layer_cov_note['lowz_north_inside_outside_control_corr']:.3f}。"
       "実測κ側の空間共分散は未推定、層別c合成SEは参考尺度のまま。", "",
       "## 留保", ""] + [f"- {w}" for w in result["warnings"]]
(BH / "v199_checks.md").write_text("\n".join(md) + "\n")

manifest = {"round": "v199", "timestamp_jst": now_jst(),
    "script_sha256_at_start": SCRIPT_SHA_AT_START,
    "design_file": "v199_design.md", "design_sha256": DESIGN_SHA,
    "design_shared_alone_before_calculation":
        f"Drive AI共有 (id {DESIGN_DRIVE_ID})",
    "seed": SEED, "python": sys.version, "platform": platform.platform(),
    "numpy": np.__version__, "healpy": hp.__version__, "cache_used": False,
    "inputs": {str(p.relative_to(BH.parent)): sha(p) for p in [
        BH / "v199_checks.py", BH / "v199_design.md", BH / "v198_checks.json",
        BH / "boss_measure_kernel.c", BH / "boss_controls_v188.json",
        BH / "boss_prefix_design_v180.json",
        DATA / "boss_voids/mao2017_mrt.txt",
        DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits",
        DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits",
        DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz",
        DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz"]},
    "sample_id_sha256_planck673": sha_bytes(",".join(
        f"{sys673[i]}|{b_bid[p673[i]]}" for i in range(673)).encode()),
    "elapsed_s": round(time.time() - t0, 1)}
(BH / "v199_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
print("done", round(time.time() - t0), flush=True)
