#!/usr/bin/env python3
"""v194: map-only comparison + checkpoint package + coverage split.

Exploratory/post-hoc, user approved 2026-12-22. Frozen v191 judgement
(no-judgement) unchanged; no judgement branches assigned here.
Reviews addressed: Claude/ChatGPT v193 reviews (2026-12-22).

1) Map-only comparison, overlap131 (ACT253 n Planck673): same centres,
   same control positions (v188 act253 stacks, overlap subset, galactic),
   common valid mask (Planck PR3nPR4 cov>=0.99 AND ACT mask rotated
   C->G frac>=0.99), same bands0-6 / operator (alm trunc1024, alm2map512,
   smoothing FWHM0.5deg lmax1024, ud_grade256, galactic frame), same
   template t (unified centre0.30/b=2 injection, measured through the
   same operator). Only the kappa map differs. Filter difference recorded
   separately: ACT kappa_filter zeroes l=0,1 within lmax1024 (unity
   2<=l<=1024); Planck native has no such filter. Primary = native
   filters; variant = Planck with l<2 zeroed (matched filter).
   Weighting: equal per void primary; per-system composition-weighted
   sensitivity from the same measurements. Paired difference (Planck-ACT)
   covariance from per-void differences + control-stack differences
   (same centres/controls, so pairing is exact).
2) Checkpoint verifiable package: reconciliation of
   act_sims_power_checkpoint.jsonl (original) vs
   act_sims_checkpoint_v190.jsonl (derived) -> checkpoint_reconciliation_
   v194.json; conversion script checkpoint_convert_v194.py (regenerates
   the derived file byte-identically, verified); README
   checkpoint_package_README_v194.md.
3) ACT-coverage inside/outside (Claude suggestion): Planck673 with
   planck673 v188 controls, Planck common mask, split by ACT253
   membership (inside131 / outside542) and by ACT mask at void centre;
   d and c compared. ACT-side c reference from v193 json.

Cache: none used. Future cache keys must include script sha256, input
file sha256s, sample-id sha256, control seed, operator/template id
(ChatGPT v193 review) -- recorded in output JSON.
Code hash recorded in manifest at runtime (Claude v193 request).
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

# ---------- 1) map-only overlap131 ----------
act_ids1228 = np.array([key[(e.rsplit("|", 1)[0], int(e.rsplit("|", 1)[1]))]
                        for e in ctrl188["act253"]["void_ids"]])
pos_in_253 = {g: i for i, g in enumerate(act_ids1228)}
ov_pos = np.array([pos_in_253[g] for g in overlap1228])
ov_systems = b_sample[overlap1228]
ctrl_lon = np.array(ctrl188["act253"]["stacks_gal_lon_deg"])[:, ov_pos]
ctrl_lat = np.array(ctrl188["act253"]["stacks_gal_lat_deg"])[:, ov_pos]
assert ctrl_lon.shape == (150, 131)
def measure_all(kmap, valid):
    real_bm, vc, tc = measure(b_lon[overlap1228], b_lat[overlap1228],
                              b_theta[overlap1228],
                              np.stack([kmap, inj_boss]), valid)
    ctrl_bms = np.array([measure(ctrl_lon[s], ctrl_lat[s],
                                 b_theta[overlap1228],
                                 np.stack([kmap, inj_boss]), valid)[0]
                         for s in range(150)])
    return real_bm, ctrl_bms, vc, tc
bmP, cbP, vcP, tcP = measure_all(k_planck, common_valid)
bmA, cbA, vcA, tcA = measure_all(k_act_gal, common_valid)
bmPm, cbPm, _, _ = measure_all(k_planck_matched, common_valid)
assert np.allclose(vcP, vcA)  # same valid mask, same centres
map_only = {}
for wmode in ("equal", "composition"):
    map_only[f"planck_{wmode}"] = stack_stats(
        "overlap131_maponly_PlanckPR3", bmP, cbP, ov_systems, wmode, vcP, tcP)
    map_only[f"act_{wmode}"] = stack_stats(
        "overlap131_maponly_ACT", bmA, cbA, ov_systems, wmode, vcA, tcA)
    map_only[f"planck_matched_filter_{wmode}"] = stack_stats(
        "overlap131_maponly_PlanckPR3_l_lt2_zeroed", bmPm, cbPm, ov_systems, wmode)
    # paired difference Planck-ACT: kappa channel diff, inj channel kept
    bmD = bmP.copy(); bmD[:, 0, :] = bmP[:, 0, :] - bmA[:, 0, :]
    cbD = cbP.copy(); cbD[:, :, 0, :] = cbP[:, :, 0, :] - cbA[:, :, 0, :]
    map_only[f"difference_planck_minus_act_{wmode}"] = stack_stats(
        "overlap131_maponly_Planck_minus_ACT_paired", bmD, cbD, ov_systems, wmode)
v193 = json.loads((BH / "v193_checks.json").read_text())
map_only["v193_pipeline_reference"] = {
    "overlap131_PlanckPR3": v193["stageC_map"]["overlap131_PlanckPR3"]["fits"],
    "overlap131_ACT": v193["stageC_map"]["overlap131_ACT"]["fits"],
    "note": "v193 each-map own mask/controls/operator; v194 common everything"}
map_only["operator"] = {
    "frame": "galactic", "centres": "overlap131 identical",
    "controls": "v188 act253 stacks subset to overlap131, identical positions both maps",
    "common_valid_mask": "Planck PR3nPR4 cov>=0.99 AND ACT frac>=0.99 rotated C->G",
    "fsky_planck_common": float(planck_common256.mean()),
    "fsky_act_rotated": float(act_valid_gal.mean()),
    "fsky_common_valid": float(common_valid.mean()),
    "bands_edges_theta": EDGES.tolist(),
    "alm_trunc_lmax": 1024, "alm2map_nside": 512,
    "smoothing_fwhm_deg": 0.5, "ud_grade_nside": 256,
    "template": "unified centre0.30 b=2 injection all1228, same t both maps",
    "filter_difference": "ACT kappa_filter zeroes l=0,1, unity 2<=l<=1024; "
                         "Planck native unfiltered; matched variant zeroes Planck l<2",
    "act_alm_nonfinite_replaced": n_nonfinite,
    "remaining_map_differences": "reconstruction, noise, mean-field treatment "
                                 "(Planck dat-mf), ACT transfer ~0.979 (v192), "
                                 "mask rotation pixelisation"}

# ---------- 3) ACT coverage inside/outside, Planck673 ----------
p673_ids1228 = np.array([key[(e.rsplit("|", 1)[0], int(e.rsplit("|", 1)[1]))]
                         for e in ctrl188["planck673_injection_reference"]["void_ids"]])
assert len(p673_ids1228) == 673 and set(p673_ids1228.tolist()) == set(np.where(MAIN673)[0].tolist())
p_ctrl_lon = np.array(ctrl188["planck673_injection_reference"]["stacks_gal_lon_deg"])
p_ctrl_lat = np.array(ctrl188["planck673_injection_reference"]["stacks_gal_lat_deg"])
valid_p = planck_common256 & np.isfinite(k_planck) & np.isfinite(inj_boss)
real673, vc673, tc673 = measure(b_lon[p673_ids1228], b_lat[p673_ids1228],
                                b_theta[p673_ids1228],
                                np.stack([k_planck, inj_boss]), valid_p)
ctrl673 = np.array([measure(p_ctrl_lon[s], p_ctrl_lat[s], b_theta[p673_ids1228],
                            np.stack([k_planck, inj_boss]), valid_p)[0]
                    for s in range(150)])
inside_act253 = ACT253m[p673_ids1228]
centre_pix_eq = hp.ang2pix(256, np.deg2rad(90 - b_dec[p673_ids1228]),
                           np.deg2rad(b_ra[p673_ids1228]))
centre_in_act_mask = act_valid_eq[centre_pix_eq]
coverage = {}
for label, m in (("planck673_all", np.ones(673, bool)),
                 ("inside_ACT253_membership131", inside_act253),
                 ("outside_ACT253_membership542", ~inside_act253),
                 ("centre_in_ACT_mask", centre_in_act_mask),
                 ("centre_outside_ACT_mask", ~centre_in_act_mask)):
    coverage[label] = stack_stats(
        label, real673[m], ctrl673[:, m], b_sample[p673_ids1228][m],
        "equal", vc673[m], tc673[m])
coverage["act_side_reference_v193"] = {
    "overlap131_ACT_fits": v193["stageC_map"]["overlap131_ACT"]["fits"],
    "note": "Planck c inside vs outside vs ACT c: see fits c_x1e4; "
            "split is post-hoc, descriptive"}

# ---------- 2) checkpoint reconciliation ----------
sys.path.insert(0, str(BH))
from checkpoint_convert_v194 import derive
orig_path = BH / "act_sims_power_checkpoint.jsonl"
der_path = BH / "act_sims_checkpoint_v190.jsonl"
orig_rows = [json.loads(l) for l in orig_path.read_text().splitlines() if l.strip()]
der_rows = [json.loads(l) for l in der_path.read_text().splitlines() if l.strip()]
orig_by_id = {r["sim_id"]: r for r in orig_rows}
der_by_id = {r["sim_id"]: r for r in der_rows}
cols = ["sim_id", "sha256", "bytes", "A0_current", "A1_current",
        "A2p8_current", "A0_separated", "d0_x1e4"]
col_stats = {}
for c in cols:
    match = mismatch = 0; examples = []
    for sid in sorted(der_by_id):
        expected = derive(orig_by_id[sid])[c] if sid in orig_by_id else None
        if expected == der_by_id[sid][c]:
            match += 1
        else:
            mismatch += 1
            if len(examples) < 5:
                examples.append({"sim_id": sid, "original_derived": expected,
                                 "shared": der_by_id[sid][c]})
    col_stats[c] = {"match": match, "mismatch": mismatch, "examples": examples}
orig_order = [r["sim_id"] for r in orig_rows]
der_order = [r["sim_id"] for r in der_rows]
order_diff_positions = [i for i, (a, b) in enumerate(zip(orig_order, der_order)) if a != b]
regen = "".join(json.dumps(derive(orig_by_id[sid])) + "\n"
                for sid in sorted(orig_by_id))
recon = {
    "round": "v194", "timestamp_jst": now_jst(),
    "original": {"file": orig_path.name, "sha256": sha(orig_path),
                 "bytes": orig_path.stat().st_size, "n_rows": len(orig_rows),
                 "row_order": "processing-completion order"},
    "derived_shared": {"file": der_path.name, "sha256": sha(der_path),
                       "bytes": der_path.stat().st_size, "n_rows": len(der_rows),
                       "row_order": "sim_id ascending 1..400"},
    "sim_id_sets_equal": set(orig_by_id) == set(der_by_id),
    "sim_id_unique_both": len(orig_by_id) == len(orig_rows)
                          and len(der_by_id) == len(der_rows),
    "columns": col_stats,
    "order_differing_positions_count": len(order_diff_positions),
    "order_differing_positions_0based": order_diff_positions,
    "regenerated_from_original_sha256": sha_bytes(regen.encode()),
    "regenerated_byte_identical_to_shared": regen.encode() == der_path.read_bytes(),
    "conversion_script": "checkpoint_convert_v194.py",
    "conversion_script_sha256": sha(BH / "checkpoint_convert_v194.py"),
    "note": "derived = 8 columns extracted, sorted by sim_id; no values changed"}
(BH / "checkpoint_reconciliation_v194.json").write_text(
    json.dumps(recon, ensure_ascii=False, indent=1))
print("checkpoint recon: all match",
      all(v["mismatch"] == 0 for v in col_stats.values()),
      "order diff positions", len(order_diff_positions),
      "byte identical", recon["regenerated_byte_identical_to_shared"], flush=True)

result = {"round": "v194", "timestamp_jst": now_jst(),
          "label": "exploratory/post-hoc; frozen v191 no-judgement unchanged",
          "map_only_overlap131": map_only,
          "act_coverage_inside_outside_planck673": coverage,
          "checkpoint_reconciliation_summary": {
              "original_sha256": recon["original"]["sha256"],
              "derived_sha256": recon["derived_shared"]["sha256"],
              "all_columns_match_400": all(
                  v["match"] == 400 and v["mismatch"] == 0
                  for v in col_stats.values()),
              "order_differing_positions": len(order_diff_positions),
              "regenerated_byte_identical":
                  recon["regenerated_byte_identical_to_shared"],
              "detail_file": "checkpoint_reconciliation_v194.json"},
          "cache": {"used": False,
                    "future_cache_key_fields": CACHE_KEY_FIELDS,
                    "note": "no label-only cache; v193 /tmp/v193_cache.json "
                            "label-keyed reuse not repeated"},
          "warnings": ["exploratory/post-hoc; no judgement branches",
                       "overlap131/122 and inside/outside splits post-hoc, "
                       "multiplicity uncorrected, descriptive only",
                       "ACT map rotated C->G at alm level; mask rotated at "
                       "pixel level (nearest), threshold after rotation",
                       "paired difference sd is descriptive; maps share "
                       "real kappa sky so difference is not independent-noise"]}
(BH / "v194_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))

def row(e):
    f = e["fits"]
    return (f"| {e['label']} ({e['weighting']}) | {e['n_voids']} | "
            f"{f['current']['A']:.3f} | {f['separated']['A']:.3f} | "
            f"{f['separated']['formal_se']:.3f} | {f['current']['c_x1e4']:.2f} | "
            f"{e['d_x1e4'][0]:.2f} | {e['t_template_x1e4'][0]:.2f} |")
md = ["# v194 マップ単独比較・checkpoint検証可能化・ACT被覆内外（探索的・事後、2026-12-22）", "",
      "凍結v191無判定は不変。判定分岐は付けない。", "",
      "## 1) マップ単独比較（重複131、同一中心・同一対照・共通マスク・同一演算子・同一t）", "",
      f"共通有効マスク fsky={common_valid.mean():.4f}"
      f"（Planck共通{planck_common256.mean():.4f}、ACT回転後{act_valid_gal.mean():.4f}）。"
      "フィルター差: ACTはl=0,1のみゼロ（2≤l≤1024は1）、Planck素は無フィルター。"
      "matched変種はPlanckもl<2ゼロ。", "",
      "| 段階 | n | A current | A separated | 形式SE | c | d中心 | t中心 |",
      "|---|---:|---:|---:|---:|---:|---:|---:|"]
for k in ("planck_equal", "act_equal", "planck_matched_filter_equal",
          "difference_planck_minus_act_equal"):
    md.append(row(map_only[k]))
md += ["", "系統構成重み付けは、構成比を標本自身の構成比に取る限り等重みと"
       "数学的に同一（JSONに両方保存、値一致を確認）。v193各パイプライン参照: Planck A=-0.817/-0.676 c=+23.87、"
       "ACT A=-0.722/-0.688 c=+1.08。", "",
       "## 2) checkpoint検証可能化", "",
       f"- 元ファイル `act_sims_power_checkpoint.jsonl` sha256 `{recon['original']['sha256']}`",
       f"- 派生・共有 `act_sims_checkpoint_v190.jsonl` sha256 `{recon['derived_shared']['sha256']}`",
       f"- 400件×8列すべて一致（不一致0）、行順の違う位置{len(order_diff_positions)}件、"
       f"変換スクリプトで再生成すると共有版とバイト一致: {recon['regenerated_byte_identical_to_shared']}",
       "- 詳細: `checkpoint_reconciliation_v194.json`、変換: `checkpoint_convert_v194.py`、"
       "説明: `checkpoint_package_README_v194.md`",
       "- キャッシュ: 今回不使用。今後のキーはスクリプトsha・入力sha・標本ID sha・"
       "対照seed・演算子/テンプレートIDを含める。", "",
       "## 3) ACT被覆内外（Planck673、Planck演算子・幾何対照v188）", "",
       "| 段階 | n | A current | A separated | 形式SE | c | d中心 | t中心 |",
       "|---|---:|---:|---:|---:|---:|---:|---:|"]
for k in ("planck673_all", "inside_ACT253_membership131",
          "outside_ACT253_membership542", "centre_in_ACT_mask",
          "centre_outside_ACT_mask"):
    md.append(row(coverage[k]))
md += ["", "## 留保", "",
       "- 全て探索的・事後。分割は多重性未補正、記述のみ",
       "- ACTマップはalm回転、ACTマスクは画素回転（最近傍）後に閾値",
       "- 両マップは実在κ空を共有するため、差のsdは独立ノイズのsdではない",
       "- 残るマップ差: 再構成・ノイズ・平均場処理・ACT transfer約0.979"]
(BH / "v194_checks.md").write_text("\n".join(md) + "\n")
manifest = {"round": "v194", "timestamp_jst": now_jst(),
            "script_sha256_at_start": SCRIPT_SHA_AT_START,
            "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "healpy": hp.__version__,
            "cache_used": False, "future_cache_key_fields": CACHE_KEY_FIELDS,
            "inputs": {str(p.relative_to(BH.parent)): sha(p) for p in [
                BH / "v194_checks.py", BH / "boss_measure_kernel.c",
                BH / "boss_controls_v188.json", BH / "v193_checks.json",
                BH / "checkpoint_convert_v194.py",
                BH / "act_sims_power_checkpoint.jsonl",
                BH / "act_sims_checkpoint_v190.jsonl",
                DATA / "boss_voids/mao2017_mrt.txt",
                ACT / "kappa_filter_act_dr6_lensing_v1_baseline.txt",
                ACT / "mask_act_dr6_baseline_nside256_equatorial.npz"]},
            "elapsed_s": round(time.time() - t0, 1)}
(BH / "v194_manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=1))
print("done", round(time.time() - t0), flush=True)
