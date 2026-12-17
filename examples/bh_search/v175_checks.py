#!/usr/bin/env python3
"""v175: Claude v173-v174 + ChatGPT v173-v174-A review verification.

No sharing/upload. No kappa significance / p-value claims (formal SE,
rotation and block-bootstrap distributions are descriptive only;
multiplicity uncorrected). Frozen rules v4 and 13 labels unchanged.
BOSS kappa NOT read.

Definitions fixed before running (reuse v173):
- Sample S7=244 / S11=120 / remainder=124 exactly as v170/v172/v173,
  common256 mask (ud_grade mask2048 >=0.99 for PR3 and PR4, finite).
- Pipeline map: alm truncated lmax1024 -> alm2map NSIDE512 ->
  0.5deg FWHM smoothing (lmax1535) -> ud_grade NSIDE256.
- Band0 = disc radius 0.125*theta, pixel-centre assignment, mean over
  common256-valid pixels. All kappa values reported x1e4.
- Template/pref/LOS exactly as v152/v164/v173 B3 (PROF_R/PROF_G).
- Rotation null: galactic longitude shifts 5..355 step5, latitude/
  theta/group fixed, same mask/measurement (descriptive only).
- Block bootstrap: HEALPix NSIDE2 (NSIDE4 sensitivity) centre blocks,
  resample blocks within S7, B=2000, seed 20261218 (descriptive only).
- ACT: equatorial, valid256 = frac_ge_0p99>=0.99 from stored npz,
  alm non-finite -> 0 (as v162), same pipeline; filter NOT
  forward-modelled.
- Roman: v174_checks.json values only for FIM/S/N scaling (analytic
  uniform-sigma scaling); ASDF dq/dq2 counts only, no flag-meaning
  claim without a source definition.
"""
import hashlib, json, time
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.cosmology import Planck18
from scipy.spatial import cKDTree
from scipy.special import i0e

t0 = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
H = 0.674
WARN = []

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def stats(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    if n == 0: return {"n": 0}
    return {"n": int(n), "mean": float(x.mean()),
            "sd": float(x.std(ddof=1)) if n > 1 else None,
            "formal_se_reference": float(x.std(ddof=1)/np.sqrt(n)) if n > 1 else None,
            "median": float(np.median(x)),
            "q05_q25_q75_q95": [float(np.quantile(x, q)) for q in (.05, .25, .75, .95)],
            "min": float(x.min()), "max": float(x.max())}

def diff_entry(y, a, b):
    ya, yb = y[a], y[b]
    ya, yb = ya[np.isfinite(ya)], yb[np.isfinite(yb)]
    if len(ya) == 0 or len(yb) == 0:
        return {"n_a": int(len(ya)), "n_b": int(len(yb)), "difference_x1e4": None}
    d = float(ya.mean() - yb.mean())
    se = float(np.sqrt(ya.var(ddof=1)/len(ya) + yb.var(ddof=1)/len(yb))) \
        if len(ya) > 1 and len(yb) > 1 else None
    return {"difference_x1e4": d,
            "formal_se_reference_independent": se,
            "difference_over_formal_se_descriptive": (d/se if se else None),
            "mean_a_x1e4": float(ya.mean()), "mean_b_x1e4": float(yb.mean()),
            "median_a_x1e4": float(np.median(ya)), "median_b_x1e4": float(np.median(yb)),
            "n_a": int(len(ya)), "n_b": int(len(yb))}

# ---------------- voids (441, as v173) ----------------
vraw = np.loadtxt(DATA/"V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_gal = SkyCoord(ra=vraw[:, 4]*u.deg, dec=vraw[:, 5]*u.deg).galactic
sel = (vraw[:, 3] > 0.02) & (vraw[:, 3] < 0.114) & (vraw[:, 6] >= 12.0) \
    & (np.abs(v_gal.b.deg) > 20.0)
assert sel.sum() == 441
lon, lat = v_gal.l.deg[sel], v_gal.b.deg[sel]
ra_v, dec_v = vraw[sel, 4], vraw[sel, 5]
zz, r_n = vraw[sel, 3], vraw[sel, 6]
dc_n = np.linalg.norm(vraw[sel, 0:3], axis=1)
TH = np.degrees(np.arctan2(r_n, dc_n))
Rv, Dc = r_n/H, dc_n/H

def trunc_alm(alm, lmax=1024):
    alm = alm.astype(np.complex128)
    l0 = hp.Alm.getlmax(len(alm)); ls, ms = hp.Alm.getlm(lmax)
    return alm[hp.Alm.getidx(l0, ls, ms)]

def pipeline256(alm):
    m512 = hp.alm2map(trunc_alm(alm, 1024), 512)
    return hp.ud_grade(hp.smoothing(m512, fwhm=np.deg2rad(0.5), lmax=1535), 256)

def smooth_ud256(m512):
    return hp.ud_grade(hp.smoothing(m512, fwhm=np.deg2rad(0.5), lmax=1535), 256)

# ---------------- input files / hashes ----------------
PR3DIR = DATA/"lensing/COM_Lensing_4096_R3.00"
PR4DIR = DATA/"planck_pr4_lensing/PR4_variations"
ACTDIR = DATA/"act_dr6_lensing_v1"
ROMAN = BH/"roman_data/r0105404007001001019_0001_wfi11_f158_cal.asdf"
input_files = {
    "void_catalogue": DATA/"V2_VIDE-nsa_v1_0_1_zobovoids.dat",
    "pr3_mv_dat_klm": PR3DIR/"MV/dat_klm.fits",
    "pr3_mv_mf_klm": PR3DIR/"MV/mf_klm.fits",
    "pr3_mask2048": PR3DIR/"mask.fits.gz",
    "pr4_mask2048": PR4DIR/"mask.fits.gz",
    "act_alm": ACTDIR/"kappa_alm_data_act_dr6_lensing_v1_baseline.fits",
    "act_mask4096": ACTDIR/"mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits",
    "act_mask256_npz": ACTDIR/"mask_act_dr6_baseline_nside256_equatorial.npz",
    "act_filter": ACTDIR/"kappa_filter_act_dr6_lensing_v1_baseline.txt",
    "roman_asdf": ROMAN,
    "v174_checks_json": BH/"v174_checks.json",
}
for est in ("MV", "TT", "PP"):
    input_files[f"pr4_{est.lower()}_dat_klm"] = PR4DIR/f"PR42018like_klm_dat_{est}.fits"
    input_files[f"pr4_{est.lower()}_mf_klm"] = PR4DIR/f"PR42018like_klm_mf_{est}.fits"
input_sha256 = {k: {"path": str(p), "sha256": sha256(p)} for k, p in input_files.items()}
print("hashes done", round(time.time()-t0, 1), flush=True)

pr3_m2048 = hp.read_map(input_files["pr3_mask2048"]).astype(float)
pr4_m2048 = hp.read_map(input_files["pr4_mask2048"]).astype(float)
common256 = (hp.ud_grade(pr3_m2048, 256) >= 0.99) & (hp.ud_grade(pr4_m2048, 256) >= 0.99)
VEC256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
VEC512 = np.array(hp.pix2vec(512, np.arange(hp.nside2npix(512)))).T

# sample exactly v173 (11-band coverage at 256, boundary distance v172 def)
EDGES11 = np.array([0, .125, .25, .375, .5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0])
common2048 = (pr3_m2048 > 0.5) & (pr4_m2048 > 0.5)
tree = cKDTree(np.array(hp.pix2vec(2048, np.where(~common2048)[0])).T)
chord, _ = tree.query(VEC256, workers=4)
dist_deg = np.degrees(2*np.arcsin(np.clip(chord/2, 0, 1))); del tree, chord
tree2 = cKDTree(VEC256[~common256])
chord2, _ = tree2.query(VEC256, workers=4)
dist_unified = np.degrees(2*np.arcsin(np.clip(chord2/2, 0, 1))); del tree2, chord2

vc11 = np.zeros((441, 11)); tc11 = np.zeros((441, 11)); vc11_d1 = np.zeros((441, 11))
for i in range(441):
    c = hp.ang2vec(np.deg2rad(90-lat[i]), np.deg2rad(lon[i]))
    pix = hp.query_disc(256, c, np.deg2rad(min(7*TH[i], 179.0)), inclusive=True)
    ca = VEC256[pix] @ c
    ec = np.cos(np.deg2rad(EDGES11[1:]*TH[i]))
    band = np.searchsorted(-ec, -ca); ok = band < 11
    pix, band = pix[ok], band[ok]
    tc11[i] = np.bincount(band, minlength=11)
    cm = common256[pix]
    vc11[i] = np.bincount(band[cm], minlength=11)
    vc11_d1[i] = np.bincount(band[cm & (dist_deg[pix] > 1.0)], minlength=11)
cov11 = vc11/np.maximum(tc11, 1)
centre_pix = hp.ang2pix(256, np.deg2rad(90-lat), np.deg2rad(lon))
centre_valid = common256[centre_pix]
complete_d1 = (vc11_d1 > 0).all(axis=1)
S7 = centre_valid & (cov11[:, :7].min(1) >= 0.90) & complete_d1
S11 = centre_valid & (cov11.min(1) >= 0.90) & complete_d1
REM = S7 & ~S11
assert (S7.sum(), S11.sum(), REM.sum()) == (244, 120, 124)
groups = {"S7": S7, "S11": S11, "remainder": REM}
bdist = dist_unified[centre_pix]  # unified256 boundary distance at centre
print("sample gate ok", round(time.time()-t0, 1), flush=True)

def measure_disc(kmap, valid, radii_deg, lon_=None, lat_=None, idx=None):
    """per-void disc mean (x1e4), valid count, total count. radii scalar or array."""
    lon_ = lon if lon_ is None else lon_; lat_ = lat if lat_ is None else lat_
    idx = np.arange(441) if idx is None else np.asarray(idx)
    radii = np.broadcast_to(np.asarray(radii_deg, float), (441,)) \
        if np.ndim(radii_deg) == 0 else np.asarray(radii_deg, float)
    y = np.full(441, np.nan); vc = np.zeros(441); tc = np.zeros(441)
    for i in idx:
        c = hp.ang2vec(np.deg2rad(90-lat_[i]), np.deg2rad(lon_[i]))
        pix = hp.query_disc(256, c, np.deg2rad(radii[i]), inclusive=True)
        ca = VEC256[pix] @ c
        pix = pix[ca >= np.cos(np.deg2rad(radii[i]))]
        tc[i] = len(pix)
        m = valid[pix] & np.isfinite(kmap[pix])
        vc[i] = m.sum()
        if vc[i] > 0: y[i] = kmap[pix[m]].mean()*1e4
    return y, vc, tc

def group_entry(y):
    return {"group_mean_x1e4": {g: stats(y[m]) for g, m in groups.items()},
            "S11_minus_remainder": diff_entry(y, S11, REM)}

# ---------------- maps: dat / mf / dat-mf ----------------
alm_specs = {"pr3_mv": ("pr3_mv_dat_klm", "pr3_mv_mf_klm"),
             "pr4_mv": ("pr4_mv_dat_klm", "pr4_mv_mf_klm"),
             "pr4_tt": ("pr4_tt_dat_klm", "pr4_tt_mf_klm"),
             "pr4_pp": ("pr4_pp_dat_klm", "pr4_pp_mf_klm")}
maps = {}; band0 = {}
decomp = {}
for name, (dk, mk) in alm_specs.items():
    alm_dat = hp.read_alm(input_files[dk]).astype(np.complex128)
    alm_mf = hp.read_alm(input_files[mk]).astype(np.complex128)
    ent = {}
    ys = {}
    for lab, alm in (("dat", alm_dat), ("mf", alm_mf), ("dat_minus_mf", alm_dat-alm_mf)):
        k = pipeline256(alm)
        valid = common256 & np.isfinite(k) & (k > -1e20)
        y, vc, tc = measure_disc(k, valid, 0.125*TH)
        ys[lab] = y; ent[lab] = group_entry(y)
        if lab == "dat_minus_mf":
            maps[name] = k; band0[name] = y
            ent["band0_valid_count"] = {g: stats(vc[m]) for g, m in groups.items()}
    # linearity: (dat-mf) vs dat - mf at per-void band0 level
    resid = ys["dat_minus_mf"] - (ys["dat"] - ys["mf"])
    ent["linearity_datminusmf_minus_dat_plus_mf_x1e4"] = {
        "max_abs_S7": float(np.nanmax(np.abs(resid[S7]))),
        "rms_S7": float(np.sqrt(np.nanmean(resid[S7]**2)))}
    decomp[name] = ent
    print("map", name, round(time.time()-t0, 1), flush=True)

# 1. gate vs v173
gate = {}
for name, exp in (("pr3_mv", (196.7, 248.2, 146.7)), ("pr4_mv", (187.0, 236.7, 139.0))):
    got = [float(np.nanmean(band0[name][m])) for m in (S7, S11, REM)]
    gate[name] = {"got_S7_S11_remainder_x1e4": got, "v173_rounded": list(exp),
                  "max_abs_diff_vs_rounded": float(np.max(np.abs(np.array(got)-exp))),
                  "S11_minus_remainder": diff_entry(band0[name], S11, REM)}
print("gate", gate["pr3_mv"]["got_S7_S11_remainder_x1e4"], flush=True)

y3, y4 = band0["pr3_mv"], band0["pr4_mv"]

# ---------------- 3. theta / aperture ----------------
theta_part = {}
# tertiles within S7
qs = np.quantile(TH[S7], [1/3, 2/3])
theta_part["theta_tertiles_S7"] = {"edges_deg": qs.tolist(), "by_map": {}}
for nm, y in (("pr3_mv", y3), ("pr4_mv", y4)):
    rows = []
    for j, (lo, hi) in enumerate([(-np.inf, qs[0]), (qs[0], qs[1]), (qs[1], np.inf)]):
        m = S7 & (TH <= hi) if j == 0 else S7 & (TH > lo) & (TH <= hi)
        rows.append({"tertile": j, "theta_range_deg": [None if np.isinf(lo) else float(lo),
                                                        None if np.isinf(hi) else float(hi)],
                     "n": int(m.sum()), "n_S11": int((m & S11).sum()),
                     "n_remainder": int((m & REM).sum()),
                     "theta_median_S11": float(np.median(TH[m & S11])) if (m & S11).sum() else None,
                     "theta_median_remainder": float(np.median(TH[m & REM])) if (m & REM).sum() else None,
                     "S11_minus_remainder_band0": diff_entry(y, m & S11, m & REM)})
    theta_part["theta_tertiles_S7"]["by_map"][nm] = rows
# common theta support
lo_cs = max(TH[S11].min(), TH[REM].min()); hi_cs = min(TH[S11].max(), TH[REM].max())
m_cs = S7 & (TH >= lo_cs) & (TH <= hi_cs)
theta_part["common_theta_support"] = {
    "theta_range_deg": [float(lo_cs), float(hi_cs)],
    "n_S11": int((m_cs & S11).sum()), "n_remainder": int((m_cs & REM).sum()),
    "n_excluded_S11": int((S11 & ~m_cs).sum()), "n_excluded_remainder": int((REM & ~m_cs).sum()),
    "by_map": {nm: diff_entry(y, m_cs & S11, m_cs & REM)
               for nm, y in (("pr3_mv", y3), ("pr4_mv", y4))}}
# covariate regression
def ols(X, yv, names):
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    dof = len(yv) - X.shape[1]
    s2 = float(resid @ resid / dof)
    cov = s2*np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    ss_tot = float(((yv-yv.mean())**2).sum())
    return {"n": int(len(yv)), "coefficients": {n: float(b) for n, b in zip(names, beta)},
            "formal_se_reference": {n: float(s) for n, s in zip(names, se)},
            "group_coef_over_formal_se_descriptive": float(beta[1]/se[1]),
            "r_squared": 1-float(resid @ resid)/ss_tot,
            "residual_sd_x1e4": float(np.sqrt(s2))}
idx7 = np.where(S7)[0]
grp = S11[idx7].astype(float)
covars = {"theta_deg": TH[idx7], "z": zz[idx7], "abs_b_deg": np.abs(lat[idx7]),
          "boundary_distance_unified256_deg": bdist[idx7]}
def design(theta_vec):
    return np.column_stack([np.ones(len(idx7)), grp, theta_vec, zz[idx7],
                            np.abs(lat[idx7]), bdist[idx7]])
theta_part["covariate_regression"] = {}
for nm, y in (("pr3_mv", y3), ("pr4_mv", y4)):
    theta_part["covariate_regression"][nm] = {
        "group_only": ols(np.column_stack([np.ones(len(idx7)), grp]), y[idx7],
                          ["const", "group_S11"]),
        "group_plus_theta_z_absb_bdist": ols(
            design(TH[idx7]), y[idx7],
            ["const", "group_S11", "theta_deg", "z", "abs_b_deg", "bdist_deg"]),
        "group_plus_logtheta_z_absb_bdist": ols(
            design(np.log(TH[idx7])), y[idx7],
            ["const", "group_S11", "log_theta", "z", "abs_b_deg", "bdist_deg"])}
theta_part["covariate_group_means"] = {
    k: {"S11": float(v[grp == 1].mean()), "remainder": float(v[grp == 0].mean()),
        "S11_median": float(np.median(v[grp == 1])),
        "remainder_median": float(np.median(v[grp == 0]))}
    for k, v in covars.items()}
# matched comparison: global greedy NN without replacement
Xcov = np.column_stack([TH[idx7], zz[idx7], np.abs(lat[idx7]), bdist[idx7]])
mu, sd = Xcov.mean(0), Xcov.std(0, ddof=1)
Z = (Xcov-mu)/sd
i11 = np.where(grp == 1)[0]; irem = np.where(grp == 0)[0]
D = np.sqrt(((Z[i11][:, None, :] - Z[irem][None, :, :])**2).sum(-1))
order = np.argsort(D, axis=None)
used_a, used_b, pairs = set(), set(), []
for flat in order:
    a, b = divmod(int(flat), D.shape[1])
    if a in used_a or b in used_b: continue
    used_a.add(a); used_b.add(b); pairs.append((a, b, float(D[a, b])))
    if len(pairs) == min(len(i11), len(irem)): break
pa = np.array([p[0] for p in pairs]); pb = np.array([p[1] for p in pairs])
pdist = np.array([p[2] for p in pairs])
cov_names = ["theta_deg", "z", "abs_b_deg", "boundary_distance_unified256_deg"]
def balance(sel_a, sel_b):
    out = {}
    for j, cn in enumerate(cov_names):
        va, vb = Xcov[sel_a, j], Xcov[sel_b, j]
        pooled = np.sqrt((va.var(ddof=1)+vb.var(ddof=1))/2)
        out[cn] = {"mean_S11": float(va.mean()), "mean_remainder": float(vb.mean()),
                   "standardized_mean_difference": float((va.mean()-vb.mean())/pooled)}
    return out
matched = {"method": "global greedy nearest neighbour without replacement on "
                     "standardized theta,z,|b|,boundary distance (unified256); "
                     "pairs taken in increasing distance order",
           "n_pairs": int(len(pairs)),
           "pair_distance_standardized": stats(pdist),
           "balance_before": balance(i11, irem),
           "balance_after": balance(i11[pa], irem[pb]),
           "by_map": {}}
for nm, y in (("pr3_mv", y3), ("pr4_mv", y4)):
    pdiff = y[idx7[i11[pa]]] - y[idx7[irem[pb]]]
    matched["by_map"][nm] = {"paired_difference_x1e4": stats(pdiff),
                             "mean_paired_difference_x1e4": float(pdiff.mean()),
                             "formal_se_reference_paired": float(pdiff.std(ddof=1)/np.sqrt(len(pdiff)))}
theta_part["matched_comparison"] = matched
# fixed angular apertures
theta_part["fixed_angular_aperture"] = {}
for nm in ("pr3_mv", "pr4_mv"):
    k = maps[nm]; valid = common256 & np.isfinite(k) & (k > -1e20)
    ent = {"radius_0p125theta_reference": diff_entry(band0[nm], S11, REM)}
    for r in (0.375, 0.475, 0.5, 0.66, 0.75):
        y, vc, tc = measure_disc(k, valid, r)
        ent[f"radius_{r}_deg"] = {**diff_entry(y, S11, REM),
                                  "valid_count_median_S11": float(np.median(vc[S11])),
                                  "valid_count_median_remainder": float(np.median(vc[REM])),
                                  "coverage_median_S11": float(np.median(vc[S11]/np.maximum(tc[S11], 1))),
                                  "coverage_median_remainder": float(np.median(vc[REM]/np.maximum(tc[REM], 1)))}
    theta_part["fixed_angular_aperture"][nm] = ent
print("theta part done", round(time.time()-t0, 1), flush=True)

# ---------------- template / forward beam / B3 ----------------
PROF_R = np.array([0.0, 0.5, 0.8, 0.95, 1.07, 1.25, 1.6, 2.0])
PROF_G = np.array([0.007, 0.05, 0.25, 0.70, 1.55, 1.15, 1.02, 1.00])
def delta_of(x): return np.interp(x, PROF_R, PROF_G, left=PROF_G[0], right=1.0)-1.0
def los_int(b, n=800):
    lm = np.sqrt(max(4.0-b*b, 0.0))
    if lm == 0: return 0.0
    ls = np.linspace(-lm, lm, n)
    return np.trapezoid(delta_of(np.sqrt(b*b+ls*ls)), ls)
_BTAB = np.linspace(0, 2, 801); _LTAB = np.array([los_int(b) for b in _BTAB])
def los_fast(b): return np.interp(b, _BTAB, _LTAB, left=_LTAB[0], right=0.0)
H0 = Planck18.H0.value; Om = Planck18.Om0; chi_s = Planck18.comoving_distance(1100).value
pref = 1.5*Om*(H0/299792.458)**2*(1+zz)*Dc*(1-Dc/chi_s)*Rv
xg = np.linspace(0, 0.5, 20001)
def band_avg_los(lo, hi):
    m = (xg >= lo) & (xg <= hi)
    return float(np.trapezoid(los_fast(xg[m])*xg[m], xg[m])/np.trapezoid(xg[m], xg[m]))
input_band0 = pref*band_avg_los(0, 0.125)  # kappa units

# flat-sky Gaussian-convolved LOS profile h(x; sigma_x), x=r/theta
SIG_BEAM_DEG = 0.5/(2*np.sqrt(2*np.log(2)))
_xg = np.linspace(0, 2.0, 401)
_xp = np.linspace(0, 2.5, 1001)
_los_xp = los_fast(_xp)
def conv_profile(sigma_x):
    # h(x)=int LOS(x') (x'/s^2) exp(-(x-x')^2/(2s^2)) I0e(x x'/s^2) dx'
    X = _xg[:, None]; XP = _xp[None, :]
    arg = X*XP/sigma_x**2
    kern = (XP/sigma_x**2)*np.exp(-(X-XP)**2/(2*sigma_x**2))*i0e(arg)
    return np.trapezoid(kern*_los_xp[None, :], _xp, axis=1)
_sig_grid = np.linspace(SIG_BEAM_DEG/12.0, SIG_BEAM_DEG/1.5, 61)
_h_grid = np.array([conv_profile(s) for s in _sig_grid])
def h_of(x, theta_deg):
    s = SIG_BEAM_DEG/theta_deg
    # bilinear interp in (sigma, x)
    si = np.clip(np.searchsorted(_sig_grid, s)-1, 0, len(_sig_grid)-2)
    xi = np.clip(np.searchsorted(_xg, x)-1, 0, len(_xg)-2)
    fs = (s-_sig_grid[si])/(_sig_grid[si+1]-_sig_grid[si])
    fx = (x-_xg[xi])/(_xg[xi+1]-_xg[xi])
    return ((1-fs)*(1-fx)*_h_grid[si, xi] + (1-fs)*fx*_h_grid[si, xi+1]
            + fs*(1-fx)*_h_grid[si+1, xi] + fs*fx*_h_grid[si+1, xi+1])

def disc_avg_template(theta_deg, pref_val, radius_deg):
    r = np.linspace(0, radius_deg, 2001)
    vals = pref_val*np.array([h_of(rr/theta_deg, theta_deg) for rr in r])
    return float(2*np.trapezoid(vals*r, r)/radius_deg**2)

pref_med_S7 = float(np.median(pref[S7]))
fwd = {"assumptions": "same input radial template pref*LOS(r/theta) (v173 PROF), "
                      "pref fixed at S7 median, flat-sky Gaussian beam "
                      "FWHM 0.5deg, disc average radius 0.125theta; "
                      "theta representative = group medians 3.80/5.28deg "
                      "(actual medians in JSON)",
       "sigma_beam_deg": float(SIG_BEAM_DEG),
       "pref_median_S7": pref_med_S7,
       "theta_median_S11_deg": float(np.median(TH[S11])),
       "theta_median_remainder_deg": float(np.median(TH[REM]))}
for lab, th in (("theta_3p80", 3.80), ("theta_5p28", 5.28),
                ("theta_median_S11", float(np.median(TH[S11]))),
                ("theta_median_remainder", float(np.median(TH[REM])))):
    fwd[lab] = {"theta_deg": th, "aperture_radius_deg": 0.125*th,
                "disc_avg_x1e4": disc_avg_template(th, pref_med_S7, 0.125*th)*1e4,
                "unsmoothed_input_disc_avg_x1e4": float(pref_med_S7*band_avg_los(0, 0.125)*1e4)}
fwd["predicted_difference_theta_aperture_alone_x1e4"] = \
    fwd["theta_3p80"]["disc_avg_x1e4"] - fwd["theta_5p28"]["disc_avg_x1e4"]
fwd["predicted_difference_group_median_theta_x1e4"] = \
    fwd["theta_median_S11"]["disc_avg_x1e4"] - fwd["theta_median_remainder"]["disc_avg_x1e4"]
# fixed aperture on same template (theta differs, radius fixed 0.5deg)
for lab, th in (("theta_3p80", 3.80), ("theta_5p28", 5.28)):
    fwd[lab]["disc_avg_fixed_radius_0p5deg_x1e4"] = \
        disc_avg_template(th, pref_med_S7, 0.5)*1e4
fwd["predicted_difference_fixed_radius_0p5deg_x1e4"] = \
    fwd["theta_3p80"]["disc_avg_fixed_radius_0p5deg_x1e4"] \
    - fwd["theta_5p28"]["disc_avg_fixed_radius_0p5deg_x1e4"]
# amplitude scaling: template amplitude A needed for theta/aperture alone
obs_diff = gate["pr3_mv"]["S11_minus_remainder"]["difference_x1e4"]
pdiff = fwd["predicted_difference_theta_aperture_alone_x1e4"]
fwd["observed_S11_minus_remainder_pr3_x1e4"] = obs_diff
fwd["template_amplitude_needed_if_theta_aperture_alone"] = \
    float(obs_diff/pdiff) if pdiff != 0 else None
# constant / quadratic field sanity
a1, a2 = 0.125*3.80, 0.125*5.28
fwd["constant_field"] = {"disc_mean_difference_any_radius_x1e4": 0.0,
                         "note": "constant field gives identical disc means; "
                                 "aperture size alone creates no difference"}
fwd["quadratic_field"] = {
    "model": "kappa = c * r_deg^2 (x1e4 units for c); Gaussian smoothing adds "
             "constant 2*c*sigma_beam^2 to both, disc mean = c*a^2/2 + const",
    "disc_mean_difference_per_unit_c": float((a1**2-a2**2)/2),
    "c_needed_to_explain_observed_x1e4_per_deg2":
        float(obs_diff/((a1**2-a2**2)/2)),
    "note": "sign: smaller aperture (S11) has smaller disc mean for c>0; "
            "observed S11-remainder is positive, so c must be negative "
            "(centre-peaked curvature) with this magnitude"}
theta_part["forward_beam_template"] = fwd
print("forward beam done", round(time.time()-t0, 1), flush=True)

# B3 total injection (v173 exact) + self flat-sky + exact isolated subset
inj512 = np.zeros(hp.nside2npix(512))
for k in range(441):
    c = hp.ang2vec(np.deg2rad(90-lat[k]), np.deg2rad(lon[k]))
    pix = hp.query_disc(512, c, np.deg2rad(2*TH[k]), inclusive=True)
    x = np.degrees(np.arccos(np.clip(VEC512[pix] @ c, -1, 1)))/TH[k]
    inj512[pix] += pref[k]*los_fast(x)
inj256 = smooth_ud256(inj512)
total_y, vc_inj, tc_inj = measure_disc(inj256, common256, 0.125*TH)
# self: flat-sky convolved template averaged over actual valid band0 pixel offsets
self_y = np.full(441, np.nan)
for i in range(441):
    c = hp.ang2vec(np.deg2rad(90-lat[i]), np.deg2rad(lon[i]))
    pix = hp.query_disc(256, c, np.deg2rad(0.125*TH[i]), inclusive=True)
    ca = VEC256[pix] @ c
    pix, ca = pix[ca >= np.cos(np.deg2rad(0.125*TH[i]))], ca[ca >= np.cos(np.deg2rad(0.125*TH[i]))]
    m = common256[pix]
    if m.sum() == 0: continue
    r_deg = np.degrees(np.arccos(np.clip(ca[m], -1, 1)))
    self_y[i] = pref[i]*np.mean([h_of(r/TH[i], TH[i]) for r in r_deg])*1e4
other_y = total_y - self_y
input_y = input_band0*1e4
b3 = {"definitions": "total = simultaneous injection of all 441 templates "
                     "(v173 B3) measured band0 common256; self = flat-sky "
                     "Gaussian-convolved own template averaged over actual "
                     "valid band0 pixel offsets (pref included); "
                     "other = total - self; input = analytic unsmoothed "
                     "disc-average template",
      "wording_correction": "v173 recovery ratios 1.24 (S11) / 1.78 (remainder) "
                            "are total/input, including other-void overlap; "
                            "they are NOT pipeline recovery ratios",
      "group_means_x1e4": {}}
for lab, y in (("input_analytic", input_y), ("self_operator_applied", self_y),
               ("other_voids", other_y), ("total", total_y)):
    b3["group_means_x1e4"][lab] = {g: float(np.nanmean(y[m])) for g, m in groups.items()}
    b3["group_means_x1e4"][lab]["S11_minus_remainder"] = \
        float(np.nanmean(y[S11]) - np.nanmean(y[REM]))
b3["ratios_group_mean"] = {}
for g, m in groups.items():
    b3["ratios_group_mean"][g] = {
        "total_over_input": float(np.nanmean(total_y[m])/np.nanmean(input_y[m])),
        "self_over_input": float(np.nanmean(self_y[m])/np.nanmean(input_y[m])),
        "other_over_input": float(np.nanmean(other_y[m])/np.nanmean(input_y[m]))}
# exact isolated injection validation subset (>=8, spanning groups/theta)
cand = []
for m in (S11, REM):
    idx = np.where(m)[0][np.argsort(TH[m])]
    cand += [int(idx[j]) for j in np.linspace(0, len(idx)-1, 6).round().astype(int)]
exact_rows = []
for i in cand:
    m512 = np.zeros(hp.nside2npix(512))
    c = hp.ang2vec(np.deg2rad(90-lat[i]), np.deg2rad(lon[i]))
    pix = hp.query_disc(512, c, np.deg2rad(2*TH[i]), inclusive=True)
    x = np.degrees(np.arccos(np.clip(VEC512[pix] @ c, -1, 1)))/TH[i]
    m512[pix] += pref[i]*los_fast(x)
    k256 = smooth_ud256(m512)
    y_iso, _, _ = measure_disc(k256, common256, 0.125*TH, idx=[i])
    exact_rows.append({"void_index_441": int(i),
                       "group": "S11" if S11[i] else "remainder",
                       "theta_deg": float(TH[i]),
                       "exact_isolated_self_x1e4": float(y_iso[i]),
                       "flatsky_self_x1e4": float(self_y[i]),
                       "difference_exact_minus_flatsky_x1e4": float(y_iso[i]-self_y[i]),
                       "input_analytic_x1e4": float(input_y[i])})
errs = np.array([r["difference_exact_minus_flatsky_x1e4"] for r in exact_rows])
b3["exact_isolated_validation"] = {
    "n_voids": len(exact_rows), "rows": exact_rows,
    "error_exact_minus_flatsky_x1e4": stats(errs),
    "note": "exact = isolated template pixelised at NSIDE512, pipeline "
            "smoothing (harmonic, lmax1535), ud_grade256, common256 band0; "
            "flat-sky Gaussian operator differs by pixelisation/spherical "
            "smoothing approximations"}
# Claude expected signal diff
tot_diff = b3["group_means_x1e4"]["total"]["S11_minus_remainder"]
b3["claude_expected_signal_check"] = {
    "A_equals_1_total_injection_S11_minus_remainder_x1e4": tot_diff,
    "A_equals_1_self_S11_minus_remainder_x1e4":
        b3["group_means_x1e4"]["self_operator_applied"]["S11_minus_remainder"],
    "A_equals_1_other_S11_minus_remainder_x1e4":
        b3["group_means_x1e4"]["other_voids"]["S11_minus_remainder"],
    "observed_pr3_x1e4": obs_diff,
    "observed_over_A1_total_difference": float(obs_diff/tot_diff) if tot_diff else None,
    "caveat": "ratio reads as an amplitude difference only if the group "
              "difference were produced by this template shape with "
              "different amplitudes in the two groups; it is a scale "
              "comparison, not a fitted amplitude"}
print("B3 done", round(time.time()-t0, 1), flush=True)

# ---------------- 5. rotation + block bootstrap ----------------
rot = {"definition": "galactic longitude shift of centres, latitude/theta/"
                     "group fixed, same common256 mask and band0 measurement; "
                     "shifts are mutually correlated and the mask footprint "
                     "relative to centres changes; descriptive only, no p/sigma",
       "shifts_deg": list(range(5, 360, 5)), "by_map": {}}
for nm in ("pr3_mv", "pr4_mv"):
    k = maps[nm]; valid = common256 & np.isfinite(k) & (k > -1e20)
    diffs, nfin = [], []
    for sh in range(5, 360, 5):
        y, vc, tc = measure_disc(k, valid, 0.125*TH,
                                 lon_=(lon+sh) % 360.0, idx=idx7)
        a, b = y[S11], y[REM]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        nfin.append([int(len(a)), int(len(b))])
        diffs.append(float(a.mean()-b.mean()) if len(a) and len(b) else np.nan)
    diffs = np.array(diffs)
    obs = diff_entry(band0[nm], S11, REM)["difference_x1e4"]
    rot["by_map"][nm] = {
        "observed_difference_x1e4": obs,
        "rotation_difference_distribution_x1e4": stats(diffs),
        "n_shifts": int(np.isfinite(diffs).sum()),
        "n_finite_S11_remainder_per_shift": nfin,
        "n_finite_range_S11": [int(min(n[0] for n in nfin)), int(max(n[0] for n in nfin))],
        "n_finite_range_remainder": [int(min(n[1] for n in nfin)), int(max(n[1] for n in nfin))],
        "fraction_of_shifts_with_abs_diff_ge_observed_descriptive":
            float(np.mean(np.abs(diffs[np.isfinite(diffs)]) >= abs(obs))),
        "diffs_by_shift_x1e4": [float(d) if np.isfinite(d) else None for d in diffs]}
print("rotation done", round(time.time()-t0, 1), flush=True)

def block_bootstrap(nside, B=2000, seed=20261218):
    pix_b = hp.ang2pix(nside, np.deg2rad(90-lat[idx7]), np.deg2rad(lon[idx7]))
    blocks, inv = np.unique(pix_b, return_inverse=True)
    nb = len(blocks)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(nb, np.full(nb, 1.0/nb), size=B).astype(float)
    out = {"nside": nside, "n_blocks_occupied": int(nb),
           "block_sizes": stats(np.bincount(inv).astype(float)),
           "B": B, "seed": seed, "by_map": {}}
    X = design(TH[idx7])
    for nm, y in (("pr3_mv", y3), ("pr4_mv", y4)):
        yv = y[idx7]
        # block sums for group diff
        n11_b = np.bincount(inv, weights=grp, minlength=nb)
        s11_b = np.bincount(inv, weights=grp*yv, minlength=nb)
        nrem_b = np.bincount(inv, weights=1-grp, minlength=nb)
        srem_b = np.bincount(inv, weights=(1-grp)*yv, minlength=nb)
        N11, S11s = counts @ n11_b, counts @ s11_b
        Nrem, Srems = counts @ nrem_b, counts @ srem_b
        ok = (N11 > 0) & (Nrem > 0)
        diffs = np.full(B, np.nan); diffs[ok] = S11s[ok]/N11[ok] - Srems[ok]/Nrem[ok]
        # covariate-adjusted group coefficient, weighted by block counts
        w_void = counts[:, inv]  # B x 244
        coefs = np.full(B, np.nan)
        Xt = X.T
        for b in range(B):
            w = w_void[b]
            if w[grp == 1].sum() == 0 or w[grp == 0].sum() == 0: continue
            try:
                beta = np.linalg.solve(Xt @ (X*w[:, None]), Xt @ (yv*w))
                coefs[b] = beta[1]
            except np.linalg.LinAlgError:
                pass
        out["by_map"][nm] = {
            "observed_difference_x1e4": float(yv[grp == 1].mean()-yv[grp == 0].mean()),
            "bootstrap_difference_distribution_x1e4": stats(diffs),
            "n_valid_replicates": int(np.isfinite(diffs).sum()),
            "covariate_adjusted_group_coef_distribution_x1e4": stats(coefs),
            "n_valid_adjusted": int(np.isfinite(coefs).sum())}
    return out

boot = {"definition": "resample occupied HEALPix centre blocks within S7 with "
                      "replacement (same number of blocks), voids in a block "
                      "move together; descriptive only, no p/sigma; blocks "
                      "do not capture correlations longer than block size",
        "nside2": block_bootstrap(2), "nside4": block_bootstrap(4)}
print("bootstrap done", round(time.time()-t0, 1), flush=True)

# ---------------- 6. ACT cross-check ----------------
act_npz = np.load(input_files["act_mask256_npz"])
act_frac99 = act_npz["frac_ge_0p99"]
act_valid256 = act_frac99 >= 0.99
act_alm_raw = hp.read_alm(input_files["act_alm"]).astype(np.complex128)
n_nonfinite = int((~np.isfinite(act_alm_raw)).sum())
act_alm = np.where(np.isfinite(act_alm_raw), act_alm_raw, 0.0)
k_act = pipeline256(act_alm)
pix_act_centre = hp.ang2pix(256, np.deg2rad(90-dec_v), np.deg2rad(ra_v))
act_centre_valid = act_valid256[pix_act_centre]
sub = S7 & act_centre_valid
act_part = {"definition": "S7 subset with ACT centre-valid (equatorial "
                          "frac_ge_0p99>=0.99); ACT measured equatorial with "
                          "ACT valid256 mask; Planck PR3/PR4 measured galactic "
                          "with common256 mask on same subset; ACT alm "
                          "non-finite modes set to 0 as v162; ACT filter NOT "
                          "forward-modelled; subset small/composition differs; "
                          "not independent confirmation of the group difference",
            "act_alm_nonfinite_modes_set_zero": n_nonfinite,
            "n_S7_act_centre_valid": int(sub.sum()),
            "n_S11": int((sub & S11).sum()), "n_remainder": int((sub & REM).sum()),
            "theta_median_S11_deg": float(np.median(TH[sub & S11])) if (sub & S11).sum() else None,
            "theta_median_remainder_deg": float(np.median(TH[sub & REM])) if (sub & REM).sum() else None,
            "results": {}}
y_act, vc_act, tc_act = measure_disc(k_act, act_valid256 & np.isfinite(k_act),
                                     0.125*TH, lon_=ra_v, lat_=dec_v)
act_part["results"]["act_band0"] = {
    "S11_minus_remainder_on_subset": diff_entry(y_act, sub & S11, sub & REM),
    "group_mean_on_subset": {"S11": stats(y_act[sub & S11]),
                             "remainder": stats(y_act[sub & REM])},
    "band0_coverage_median": {
        "S11": float(np.median(vc_act[sub & S11]/np.maximum(tc_act[sub & S11], 1))),
        "remainder": float(np.median(vc_act[sub & REM]/np.maximum(tc_act[sub & REM], 1)))}}
y_act_fx, _, _ = measure_disc(k_act, act_valid256 & np.isfinite(k_act), 0.5,
                              lon_=ra_v, lat_=dec_v)
act_part["results"]["act_fixed_radius_0p5deg"] = {
    "S11_minus_remainder_on_subset": diff_entry(y_act_fx, sub & S11, sub & REM)}
for nm in ("pr3_mv", "pr4_mv"):
    act_part["results"][f"{nm}_band0_same_subset"] = {
        "S11_minus_remainder_on_subset": diff_entry(band0[nm], sub & S11, sub & REM),
        "group_mean_on_subset": {"S11": stats(band0[nm][sub & S11]),
                                 "remainder": stats(band0[nm][sub & REM])}}
    k = maps[nm]; valid = common256 & np.isfinite(k) & (k > -1e20)
    y_fx, _, _ = measure_disc(k, valid, 0.5)
    act_part["results"][f"{nm}_fixed_radius_0p5deg_same_subset"] = {
        "S11_minus_remainder_on_subset": diff_entry(y_fx, sub & S11, sub & REM)}
print("ACT done", round(time.time()-t0, 1), flush=True)

# ---------------- 7. native256 lmax sensitivity ----------------
native_sens = {}
for nm, (dk, mk) in (("pr3_mv", alm_specs["pr3_mv"]), ("pr4_mv", alm_specs["pr4_mv"])):
    alm = hp.read_alm(input_files[dk]).astype(np.complex128) \
        - hp.read_alm(input_files[mk]).astype(np.complex128)
    ent = {}
    for lmax_in in (767, 1024):
        m256 = hp.alm2map(trunc_alm(alm, lmax_in), 256)
        k = hp.smoothing(m256, fwhm=np.deg2rad(0.5), lmax=767)
        valid = common256 & np.isfinite(k) & (k > -1e20)
        y, _, _ = measure_disc(k, valid, 0.125*TH)
        ent[f"input_lmax{lmax_in}_smoothing_lmax767"] = group_entry(y)
    d767 = ent["input_lmax767_smoothing_lmax767"]["S11_minus_remainder"]["difference_x1e4"]
    d1024 = ent["input_lmax1024_smoothing_lmax767"]["S11_minus_remainder"]["difference_x1e4"]
    ent["difference_lmax1024_minus_lmax767_x1e4"] = float(d1024-d767)
    ent["note"] = "native NSIDE256 (alm2map at 256); 3*nside-1=767; v173 native256 " \
                  "used input lmax1024 with smoothing lmax767"
    native_sens[nm] = ent
print("native sens done", round(time.time()-t0, 1), flush=True)

# ---------------- 8. Roman ----------------
v174 = json.loads((BH/"v174_checks.json").read_text())
sig = v174["sigma_scenarios"]
def r_eff_from_eigs(eigs):
    e = np.array([x for x in eigs if x > 0], float)
    p = e/e.sum()
    return float(np.exp(-(p*np.log(p)).sum()))
roman = {"wording_correction": "v174 FIM main calculation and main S/N table use "
                               "the 1% scenario (sig_eff=0.01), bracketed by the "
                               "measured err-propagation lower bound and the "
                               "confusion upper scenario; it is NOT a "
                               "measured-sigma FIM",
         "sigma_scenarios": sig,
         "fim_uniform_sigma_scaling": {},
         "bh_sn_scenarios_from_v174": v174["bh_sensitivity_sigma_scenarios"],
         "bh_sn_sigma_1pct_table_from_v174": v174["bh_sensitivity_sigma_1pct"]}
for stage in ("static_1epoch", "stack_10h", "season_72d_12min"):
    eigs = np.array(v174["fim"][stage]["eigenvalues"], float)
    ent = {"eigenvalues_at_sigma_1pct": eigs.tolist(),
           "nonzero_eigenvalues_v174": v174["fim"][stage]["nonzero_eigenvalues"],
           "r_eff_v174": v174["fim"][stage]["r_eff"],
           "by_sigma": {}}
    for lab, s in sig.items():
        factor = (0.01/s)**2
        scaled = eigs*factor
        ent["by_sigma"][lab] = {
            "sigma": s, "eigenvalue_scale_factor_vs_1pct": float(factor),
            "eigenvalues_scaled": scaled.tolist(),
            "r_eff_recomputed_from_scaled_positive_eigenvalues":
                r_eff_from_eigs(scaled),
            "rank_nonzero_unchanged": bool((scaled > 0).sum() == (eigs > 0).sum())}
    roman["fim_uniform_sigma_scaling"][stage] = ent
roman["fim_scaling_note"] = ("uniform sigma rescaling multiplies the whole Fisher "
                             "matrix by (sigma_ref/sigma)^2; normalised eigenvalue "
                             "shares, r_eff and rank/null dimension are invariant "
                             "for any finite sigma>0; marginal errors and S/N "
                             "scale as sigma and 1/sigma respectively. r_eff "
                             "invariance is therefore not an independent "
                             "confirmation from measured sigma.")
# S/N scaling check + toy u0max interpolation
sn1 = {r["M_msun"]: r for r in v174["bh_sensitivity_sigma_1pct"]}
u_grid = np.array([0.5, 1.0, 1.5, 2.0])
toy = {"definition": "toy interpolation only: log S/N vs u0 from v174 1% table "
                     "(u0=0.5..2.0), S/N scaled by 0.01/sigma; u0max at S/N=5; "
                     "values outside u0 grid are log-linear extrapolations and "
                     "flagged; event rate, lens population, season window and "
                     "selection are unmodelled, so no event-count factor is "
                     "endorsed (Claude 0.5-1.35 not adopted without a rate model)",
       "by_mass": {}}
for M, r in sn1.items():
    sn_grid = np.array([r["sn_u0_0.5"], r["sn_u0_1.0"], r["sn_u0_1.5"], r["sn_u0_2.0"]])
    ent = {}
    for lab, s in sig.items():
        target_on_1pct_curve = 5.0*(s/0.01)
        # log-linear interp/extrap on (u, log sn)
        lu = np.interp(np.log(target_on_1pct_curve), np.log(sn_grid[::-1]), u_grid[::-1]) \
            if sn_grid.min() <= target_on_1pct_curve <= sn_grid.max() else None
        if lu is None:
            # extrapolate with nearest segment slope
            if target_on_1pct_curve > sn_grid.max():
                slope = (np.log(sn_grid[1])-np.log(sn_grid[0]))/(u_grid[1]-u_grid[0])
                lu = u_grid[0] + (np.log(target_on_1pct_curve)-np.log(sn_grid[0]))/slope
            else:
                slope = (np.log(sn_grid[-1])-np.log(sn_grid[-2]))/(u_grid[-1]-u_grid[-2])
                lu = u_grid[-1] + (np.log(target_on_1pct_curve)-np.log(sn_grid[-1]))/slope
        ent[lab] = {"sigma": s, "u0max_sn5_toy": float(lu),
                    "within_u0_grid_0p5_2p0": bool(0.5 <= lu <= 2.0)}
    base = ent["assumed_1pct"]["u0max_sn5_toy"]
    for lab in ent:
        ent[lab]["u0max_ratio_vs_1pct"] = float(ent[lab]["u0max_sn5_toy"]/base)
        ent[lab]["u0max_squared_ratio_vs_1pct_geometric_proxy_only"] = \
            float((ent[lab]["u0max_sn5_toy"]/base)**2)
    toy["by_mass"][f"M{M}"] = ent
roman["toy_u0max_sn5"] = toy
# dq/dq2 counts
try:
    import asdf
    with asdf.open(ROMAN, lazy_load=True) as f:
        r = f.tree["roman"]
        dq = np.asarray(r["dq"]); dq2 = np.asarray(r["dq2"])
        # shallow search for dq-related metadata paths (keys only)
        dq_paths = []
        def walk(node, path, depth):
            if depth > 4 or len(dq_paths) > 50: return
            if isinstance(node, dict):
                for kk, vv in node.items():
                    p = f"{path}/{kk}"
                    if "dq" in str(kk).lower():
                        dq_paths.append(p)
                    walk(vv, p, depth+1)
        walk(f.tree, "", 0)
    def counts(a):
        vals, cnts = np.unique(a, return_counts=True)
        order = np.argsort(-cnts)
        return {"shape": list(a.shape), "dtype": str(a.dtype),
                "n_total": int(a.size), "n_unique_values": int(len(vals)),
                "top_values": [{"value": int(vals[i]), "count": int(cnts[i]),
                                "fraction": float(cnts[i]/a.size)}
                               for i in order[:10]],
                "fraction_zero": float((a == 0).mean()),
                "fraction_nonzero": float((a != 0).mean())}
    roman["asdf_dq_dq2_counts"] = {
        "dq": counts(dq), "dq2": counts(dq2),
        "fraction_dq_zero_and_dq2_zero": float(((dq == 0) & (dq2 == 0)).mean()),
        "fraction_dq_zero_and_dq2_nonzero": float(((dq == 0) & (dq2 != 0)).mean()),
        "fraction_dq_nonzero_and_dq2_zero": float(((dq != 0) & (dq2 == 0)).mean()),
        "dq_related_key_paths_depth_le_4": dq_paths,
        "note": "counts only; flag meanings are not asserted (no definition "
                "source checked in-file beyond key paths above); v174 used "
                "dq==0 as valid and did not use dq2"}
except Exception as e:
    roman["asdf_dq_dq2_counts"] = {"error": f"{type(e).__name__}: {e}"}
    WARN.append(f"roman dq inspection failed: {e}")
roman["next_step_not_done"] = ("multi-epoch differential photometry of the same "
                               "field/stars (epoch-to-epoch scatter by crowding/"
                               "background), artificial-star injection; not done "
                               "in v175 (single epoch only)")
print("roman done", round(time.time()-t0, 1), flush=True)

WARN += [
    "formal SEs assume independent voids; spatial overlap/correlation not included",
    "S7/S11 are adaptive exploratory samples, not pre-registered; multiplicity uncorrected; no significance or p-value claimed",
    "mf is the lensing mean field; dat/mf decomposition is diagnostic only and mf is not an independent sky signal",
    "PR4 here is 2018-like (NPIPE) MV/TT/PP, not noise-independent of PR3 and not the main GMV product",
    "rotation shifts are correlated and change centre positions relative to the mask footprint; not a simulation null",
    "block bootstrap captures only correlations within block size; longer-range structure not captured",
    "ACT filter not forward-modelled; ACT subset composition differs from S7; not independent confirmation",
    "flat-sky Gaussian self operator approximates harmonic smoothing/pixelisation; validated on exact isolated subset only",
    "template amplitude ratios are scale comparisons under the assumed template shape, not fitted amplitudes",
    "Roman u0max values are toy interpolations; event rate unmodelled; no event-count factor endorsed",
    "BOSS kappa not read; frozen rules v4 and 13 labels unchanged",
]
out = {"note": "no sharing/upload; no kappa significance or p-value; frozen v4/13 "
               "labels unchanged; BOSS kappa not read",
       "input_sha256": input_sha256,
       "sample": {"n": {g: int(m.sum()) for g, m in groups.items()},
                  "theta_median_deg": {g: float(np.median(TH[m])) for g, m in groups.items()}},
       "gate_vs_v173_band0": gate,
       "dat_mf_decomposition_band0": decomp,
       "theta_aperture": theta_part,
       "b3_self_other_decomposition": b3,
       "rotation_null_descriptive": rot,
       "block_bootstrap_descriptive": boot,
       "act_crosscheck_subset": act_part,
       "native256_lmax_sensitivity": native_sens,
       "roman": roman,
       "warnings": WARN,
       "runtime_s": float(time.time()-t0)}
(BH/"v175_checks.json").write_text(json.dumps(out, indent=2))
print("json written", round(time.time()-t0, 1), flush=True)

# ---------------- markdown (numbers from JSON structures) ----------------
def f1(x): return f"{x:.1f}" if x is not None else "-"
def f2(x): return f"{x:.2f}" if x is not None else "-"
def dstr(e): return f1(e["difference_x1e4"]) if e and e.get("difference_x1e4") is not None else "-"
L = ["# v175: Claude v173–v174・ChatGPT v173–v174-A査読の検証", "",
     "共有なし。κ有意度・p値は出さない（形式SE・回転・ブロック分布は記述的参考値、多重性未補正）。凍結規則v4・13件ラベル不変。BOSSのκは読んでいない。", "",
     "## 1. gate（v173再現）"]
for nm in ("pr3_mv", "pr4_mv"):
    g = gate[nm]
    L.append(f"- {nm}: band0平均 S7/S11/残り = {f1(g['got_S7_S11_remainder_x1e4'][0])}/"
             f"{f1(g['got_S7_S11_remainder_x1e4'][1])}/{f1(g['got_S7_S11_remainder_x1e4'][2])}×10⁻⁴、"
             f"S11−残り {dstr(g['S11_minus_remainder'])}×10⁻⁴（v173丸め値との最大差 {g['max_abs_diff_vs_rounded']:.2f}）。")
L += ["", "## 2. dat / mf / dat−mf 分解（band0 S11−残り、×10⁻⁴）", "",
      "| マップ | dat | mf | dat−mf | 線形性残差max（S7） |", "|---|---|---|---|---|"]
for nm in ("pr3_mv", "pr4_mv", "pr4_tt", "pr4_pp"):
    e = decomp[nm]
    L.append(f"| {nm} | {dstr(e['dat']['S11_minus_remainder'])} | {dstr(e['mf']['S11_minus_remainder'])} | "
             f"{dstr(e['dat_minus_mf']['S11_minus_remainder'])} | "
             f"{e['linearity_datminusmf_minus_dat_plus_mf_x1e4']['max_abs_S7']:.2e} |")
L.append("mfはレンズ再構成の平均場で独立な空信号ではない。分解は診断用で、dat−mfが測定量。")
L += ["", "## 3. θ・アパーチャー（ChatGPT最優先）", "",
      "### θ三分位内 S11−残り（band0、×10⁻⁴）", "",
      "| 三分位 | n（S11/残り） | θ中央値 S11/残り（°） | PR3差 | PR4差 |", "|---|---|---|---|---|"]
for j in range(3):
    r3 = theta_part["theta_tertiles_S7"]["by_map"]["pr3_mv"][j]
    r4 = theta_part["theta_tertiles_S7"]["by_map"]["pr4_mv"][j]
    L.append(f"| {j} | {r3['n']}（{r3['n_S11']}/{r3['n_remainder']}） | "
             f"{f2(r3['theta_median_S11'])}/{f2(r3['theta_median_remainder'])} | "
             f"{dstr(r3['S11_minus_remainder_band0'])} | {dstr(r4['S11_minus_remainder_band0'])} |")
cs = theta_part["common_theta_support"]
L.append(f"- 共通θ支持 [{cs['theta_range_deg'][0]:.2f}, {cs['theta_range_deg'][1]:.2f}]°: "
         f"S11 {cs['n_S11']}件・残り {cs['n_remainder']}件、PR3差 {dstr(cs['by_map']['pr3_mv'])}、"
         f"PR4差 {dstr(cs['by_map']['pr4_mv'])}×10⁻⁴。")
for nm in ("pr3_mv", "pr4_mv"):
    reg = theta_part["covariate_regression"][nm]
    L.append(f"- {nm} 共変量回帰 group係数: groupのみ {f1(reg['group_only']['coefficients']['group_S11'])}、"
             f"+θ,z,|b|,境界距離 {f1(reg['group_plus_theta_z_absb_bdist']['coefficients']['group_S11'])}"
             f"（形式SE {f1(reg['group_plus_theta_z_absb_bdist']['formal_se_reference']['group_S11'])}）、"
             f"+logθ版 {f1(reg['group_plus_logtheta_z_absb_bdist']['coefficients']['group_S11'])}×10⁻⁴。")
mch = matched
L.append(f"- マッチド比較（貪欲NN、置換なし）: {mch['n_pairs']}ペア、標準化距離中央値 "
         f"{mch['pair_distance_standardized']['median']:.2f}。ペア差平均 PR3 "
         f"{f1(mch['by_map']['pr3_mv']['mean_paired_difference_x1e4'])}、PR4 "
         f"{f1(mch['by_map']['pr4_mv']['mean_paired_difference_x1e4'])}×10⁻⁴。")
bal_b = mch["balance_before"]["theta_deg"]["standardized_mean_difference"]
bal_a = mch["balance_after"]["theta_deg"]["standardized_mean_difference"]
L.append(f"  θの標準化平均差はマッチ前 {bal_b:.2f} → 後 {bal_a:.2f}（他共変量はJSON）。"
         "S11全120件を残り124件から120件と組にするため重なりが乏しく、バランスはほとんど改善しない。"
         "マッチド差はθ調整の証拠としては弱い。")
L += ["", "### 固定角度アパーチャー S11−残り（×10⁻⁴）", "",
      "| 半径 | PR3 | PR4 |", "|---|---|---|",
      f"| 0.125θ（従来） | {dstr(theta_part['fixed_angular_aperture']['pr3_mv']['radius_0p125theta_reference'])} | "
      f"{dstr(theta_part['fixed_angular_aperture']['pr4_mv']['radius_0p125theta_reference'])} |"]
for r in (0.375, 0.475, 0.5, 0.66, 0.75):
    L.append(f"| {r}° | {dstr(theta_part['fixed_angular_aperture']['pr3_mv'][f'radius_{r}_deg'])} | "
             f"{dstr(theta_part['fixed_angular_aperture']['pr4_mv'][f'radius_{r}_deg'])} |")
fw = theta_part["forward_beam_template"]
L.append(f"- forward beam（同一テンプレート、pref=S7中央値固定、0.5°FWHM）: θ=3.80° disc平均 "
         f"{f2(fw['theta_3p80']['disc_avg_x1e4'])}、θ=5.28° {f2(fw['theta_5p28']['disc_avg_x1e4'])}、"
         f"θ・アパーチャーのみによる予測差 {f2(fw['predicted_difference_theta_aperture_alone_x1e4'])}×10⁻⁴"
         f"（観測PR3 {f1(fw['observed_S11_minus_remainder_pr3_x1e4'])}×10⁻⁴、"
         f"これだけで説明するのに必要なテンプレート振幅比 "
         f"{fw['template_amplitude_needed_if_theta_aperture_alone']:.1f}）。")
L.append(f"- 定数場ではアパーチャー差は0。二次場 κ=c·r² では差/単位c = "
         f"{fw['quadratic_field']['disc_mean_difference_per_unit_c']:.3f}、観測を説明する c = "
         f"{fw['quadratic_field']['c_needed_to_explain_observed_x1e4_per_deg2']:.0f}×10⁻⁴/deg²（負＝中心ピーク型）。")
L += ["", "## 4. B3 自己/他ボイド分解（A=1同時注入、band0群平均×10⁻⁴）", "",
      "| 成分 | S11 | 残り | S11−残り |", "|---|---|---|---|"]
for lab, jp in (("input_analytic", "入力（解析・未平滑）"),
                ("self_operator_applied", "自己（演算子適用）"),
                ("other_voids", "他ボイド"), ("total", "合計")):
    e = b3["group_means_x1e4"][lab]
    L.append(f"| {jp} | {f2(e['S11'])} | {f2(e['remainder'])} | {f2(e['S11_minus_remainder'])} |")
for g in ("S11", "remainder"):
    r = b3["ratios_group_mean"][g]
    L.append(f"- {g}: total/input {r['total_over_input']:.2f}、self/input {r['self_over_input']:.2f}、"
             f"other/input {r['other_over_input']:.2f}。")
L.append("- 訂正: v173の1.24/1.78は total/input であり、パイプライン回収率ではない。")
ev = b3["exact_isolated_validation"]
L.append(f"- 厳密な単独注入{ev['n_voids']}件 vs 平坦空自己演算子: 差平均 "
         f"{f2(ev['error_exact_minus_flatsky_x1e4']['mean'])}、sd {f2(ev['error_exact_minus_flatsky_x1e4']['sd'])}、"
         f"範囲 [{f2(ev['error_exact_minus_flatsky_x1e4']['min'])}, {f2(ev['error_exact_minus_flatsky_x1e4']['max'])}]×10⁻⁴。")
cc = b3["claude_expected_signal_check"]
L.append(f"- Claude期待値確認: A=1合計注入のS11−残り {f2(cc['A_equals_1_total_injection_S11_minus_remainder_x1e4'])}×10⁻⁴、"
         f"観測/これ = {cc['observed_over_A1_total_difference']:.1f}（テンプレート形状・振幅差解釈の留保つき、JSON参照）。")
L += ["", "## 5. 較正（記述のみ）"]
for nm in ("pr3_mv", "pr4_mv"):
    r = rot["by_map"][nm]["rotation_difference_distribution_x1e4"]
    L.append(f"- 経度回転 {nm}: 差分布 平均 {f1(r['mean'])}、sd {f1(r['sd'])}、"
             f"範囲 [{f1(r['min'])}, {f1(r['max'])}]×10⁻⁴、観測 "
             f"{f1(rot['by_map'][nm]['observed_difference_x1e4'])}×10⁻⁴、"
             f"|差|≥|観測| のシフト割合（記述） "
             f"{rot['by_map'][nm]['fraction_of_shifts_with_abs_diff_ge_observed_descriptive']:.2f}。"
             f"有限件数 S11 {rot['by_map'][nm]['n_finite_range_S11']}、残り {rot['by_map'][nm]['n_finite_range_remainder']}。")
for ns in ("nside2", "nside4"):
    bb = boot[ns]
    for nm in ("pr3_mv", "pr4_mv"):
        d = bb["by_map"][nm]["bootstrap_difference_distribution_x1e4"]
        a = bb["by_map"][nm]["covariate_adjusted_group_coef_distribution_x1e4"]
        L.append(f"- ブロックブートストラップ NSIDE{bb['nside']}（占有ブロック{bb['n_blocks_occupied']}、B={bb['B']}）{nm}: "
                 f"差 平均 {f1(d['mean'])} sd {f1(d['sd'])}、調整後group係数 平均 {f1(a['mean'])} sd {f1(a['sd'])}×10⁻⁴。")
L.append("回転シフトは互いに相関しマスク相対位置も変わる。ブロックはブロック内相関のみ。どちらもp値・σには変換しない。")
L += ["", "## 6. ACT照合（S7内ACT中心有効サブセット）",
      f"- n={act_part['n_S7_act_centre_valid']}（S11 {act_part['n_S11']}/残り {act_part['n_remainder']}）。"
      f"ACT alm非有限モード {act_part['act_alm_nonfinite_modes_set_zero']}個を0置換。フィルター未forward。"]
for lab in ("act_band0", "act_fixed_radius_0p5deg", "pr3_mv_band0_same_subset",
            "pr3_mv_fixed_radius_0p5deg_same_subset", "pr4_mv_band0_same_subset",
            "pr4_mv_fixed_radius_0p5deg_same_subset"):
    e = act_part["results"][lab]["S11_minus_remainder_on_subset"]
    L.append(f"- {lab}: S11−残り {dstr(e)}×10⁻⁴（n {e['n_a']}/{e['n_b']}）。")
L.append("サブセットは小さく構成もS7全体と異なる。群差の独立確認とは言わない。")
L += ["", "## 7. コード修正",
      "- input_sha256にPR3 MV・PR4 MV/TT/PPのdat+mf双方、マスク、ACT alm/mask4096/mask npz/filter、ボイドカタログ、Roman ASDF、v174 JSONを記録（JSON）。"]
for nm in ("pr3_mv", "pr4_mv"):
    e = native_sens[nm]
    L.append(f"- native NSIDE256 {nm}: 入力lmax767差 "
             f"{dstr(e['input_lmax767_smoothing_lmax767']['S11_minus_remainder'])}、lmax1024差 "
             f"{dstr(e['input_lmax1024_smoothing_lmax767']['S11_minus_remainder'])}×10⁻⁴"
             f"（差 {f1(e['difference_lmax1024_minus_lmax767_x1e4'])}）。")
L += ["", "## 8. Roman（v174）訂正とσスケーリング",
      "- 訂正: v174 FIM本計算・主S/N表は1%シナリオ（実測下限と混同上限で挟んだ参考値）であり、実測σのFIMではない。"]
for stage in ("static_1epoch", "stack_10h", "season_72d_12min"):
    e = roman["fim_uniform_sigma_scaling"][stage]
    parts = []
    for lab in ("errprop_lower", "assumed_1pct", "confusion_upper"):
        b = e["by_sigma"][lab]
        parts.append(f"{lab} σ={b['sigma']*100:.3f}% 固有値倍率 {b['eigenvalue_scale_factor_vs_1pct']:.2f} "
                     f"r_eff {b['r_eff_recomputed_from_scaled_positive_eigenvalues']:.4f}")
    L.append(f"- {stage}（非零{e['nonzero_eigenvalues_v174']}/7）: " + "; ".join(parts) + "。")
L.append("- 一様σ変更では固有値全体が (0.01/σ)² 倍になるだけで、正規化シェア・r_eff・ランク/零空間次元は不変。r_eff不変は実測σによる独立確認ではない。")
L += ["", "| σシナリオ | M3 u0=0.5/1.0 S/N | M10 | M30 |", "|---|---|---|---|"]
for lab in ("errprop_lower", "assumed_1pct", "confusion_upper"):
    s = roman["bh_sn_scenarios_from_v174"][lab]
    L.append(f"| {lab} | {s['M3_u00.5']:.1f}/{s['M3_u01.0']:.1f} | {s['M10_u00.5']:.1f}/{s['M10_u01.0']:.1f} | "
             f"{s['M30_u00.5']:.1f}/{s['M30_u01.0']:.1f} |")
for M in ("M3", "M10", "M30"):
    e = toy["by_mass"][M]
    L.append(f"- toy u0max（S/N=5、{M}）: 下限σ {e['errprop_lower']['u0max_sn5_toy']:.2f}、"
             f"1% {e['assumed_1pct']['u0max_sn5_toy']:.2f}、上限σ {e['confusion_upper']['u0max_sn5_toy']:.2f}"
             f"（格子内: {e['errprop_lower']['within_u0_grid_0p5_2p0']}/"
             f"{e['assumed_1pct']['within_u0_grid_0p5_2p0']}/"
             f"{e['confusion_upper']['within_u0_grid_0p5_2p0']}）。イベント率は未モデル化で、"
             f"Claudeのイベント数倍率0.5–1.35は採用しない。")
dq = roman["asdf_dq_dq2_counts"]
if "error" not in dq:
    L.append(f"- ASDF dq/dq2: dq==0割合 {dq['dq']['fraction_zero']:.4f}、dq2==0割合 {dq['dq2']['fraction_zero']:.4f}、"
             f"両方0 {dq['fraction_dq_zero_and_dq2_zero']:.4f}、dq==0かつdq2≠0 {dq['fraction_dq_zero_and_dq2_nonzero']:.4f}。"
             f"フラグ意味は定義出典未確認のため主張しない（v174はdq==0のみ使用、dq2未使用）。")
else:
    L.append(f"- ASDF dq/dq2検査失敗: {dq['error']}")
L.append("- 次の一手は同一視野・同一星の複数エポック差分測光（混雑度/背景別の実効σ）と人工星注入。v175では未実施。")
# ---- 読み (own consideration, numbers-driven) ----
tert_diffs = [theta_part["theta_tertiles_S7"]["by_map"]["pr3_mv"][j]
              ["S11_minus_remainder_band0"]["difference_x1e4"] for j in range(3)]
reg3 = theta_part["covariate_regression"]["pr3_mv"]["group_plus_theta_z_absb_bdist"]["coefficients"]["group_S11"]
match3 = matched["by_map"]["pr3_mv"]["mean_paired_difference_x1e4"]
fx05 = theta_part["fixed_angular_aperture"]["pr3_mv"]["radius_0.5_deg"]["difference_x1e4"]
L += ["", "## 読み",
      f"- θ・アパーチャー: θ三分位内のPR3差は {f1(tert_diffs[0])}/{f1(tert_diffs[1])}/{f1(tert_diffs[2])}×10⁻⁴、"
      f"共変量調整後group係数 {f1(reg3)}、マッチドペア差 {f1(match3)}、固定半径0.5°差 {f1(fx05)}×10⁻⁴。"
      f"同一テンプレートのforward beamではθ・アパーチャーのみで {f2(fw['predicted_difference_theta_aperture_alone_x1e4'])}×10⁻⁴しか出ず、"
      f"観測{f1(obs_diff)}×10⁻⁴には振幅比{fw['template_amplitude_needed_if_theta_aperture_alone']:.0f}相当が必要。"
      "つまり「同じものを違う大きさで測った」効果は、テンプレート形状の範囲では群差の主因にならない。"
      "ただし実マップの中心付近構造がテンプレートより急峻なら話は別で、二次場換算の曲率規模がその目安になる。",
      f"- dat/mf/TT/PP: dat−mf差はPR3 MV {dstr(decomp['pr3_mv']['dat_minus_mf']['S11_minus_remainder'])}、"
      f"PR4 MV {dstr(decomp['pr4_mv']['dat_minus_mf']['S11_minus_remainder'])}、TT {dstr(decomp['pr4_tt']['dat_minus_mf']['S11_minus_remainder'])}、"
      f"PP {dstr(decomp['pr4_pp']['dat_minus_mf']['S11_minus_remainder'])}×10⁻⁴、mf単独差はPR3 {dstr(decomp['pr3_mv']['mf']['S11_minus_remainder'])}、"
      f"PR4 MV {dstr(decomp['pr4_mv']['mf']['S11_minus_remainder'])}×10⁻⁴でほぼ0。"
      "群差は平均場mfではなくdat側に乗っている。ただしdat自体が再構成出力なので、"
      "空側の揺らぎと再構成入力側系統の切り分けにはならない。"
      f"PP差 {dstr(decomp['pr4_pp']['dat_minus_mf']['S11_minus_remainder'])}×10⁻⁴は小さいが、"
      f"PPの形式SE（差）は {decomp['pr4_pp']['dat_minus_mf']['S11_minus_remainder']['formal_se_reference_independent']:.0f}×10⁻⁴と大きく、"
      "0ともMV/TT級の差とも両立する。PPで群差が消えたとは言えない。"
      "絶対水準はTT/MVで+190〜+360×10⁻⁴、PPで約0であり、大スケールオフセットは温度側に乗る。",
      f"- B3: A=1信号で期待される群差は合計 {f2(tot_diff)}×10⁻⁴で観測の約1/{cc['observed_over_A1_total_difference']:.0f}。"
      "レンズ信号そのもの（このテンプレート）では群差は説明できない。自己/他分解でv173回収比の解釈は訂正済み。",
      f"- ACTサブセット（n={act_part['n_S7_act_centre_valid']}）の差は上記の通りで、件数が少なくフィルターも未forwardのため、"
      "Planck側との一致/不一致どちらも群差の独立判定には使えない。",
      "- 回転・ブロック分布は誤差規模の目安にはなるが、相関シフト・ブロック外相関・適応的標本選択・多重性のため有意度には変換しない。"
      "残る候補はκマップ大スケール構造の揺らぎ（標本構成と結びついた形）と再構成段階系統で、切り分けはシミュレーション零分布（ACT 400 sims等）か新規標本の事前固定設計が要る。",
      "- Roman: 1%シナリオ表記に訂正。σが下限〜上限で動いても零空間・r_effは不変で、測光だけでは質量が決まらない結論は変わらない。"
      "実効σの確定には複数エポック差分測光が要る。",
      "", "## 注意"] + [f"- {w}" for w in WARN] + \
     [f"- 実行時間 {time.time()-t0:.0f}秒。"]
(BH/"v175_checks.md").write_text("\n".join(L)+"\n")
print("\n".join(L))
print("DONE", round(time.time()-t0, 1))
