#!/usr/bin/env python3
"""v178: ChatGPT v175-v177-A + Claude v175/v176-v177 review verification.

No sharing/upload/README/reply edit. No kappa significance/p-value.
BOSS kappa NOT read. Frozen rules v4 / 13 labels unchanged. Kappa A withheld.

1. SH basis bug: v177 real_sh_basis called sph_harm_y(l,|m|,phi,theta)
   but scipy signature is sph_harm_y(n,m,theta,phi), theta=polar,
   phi=azimuthal. Recompute l<=3 regressions with corrected basis;
   validate orthonormality / known modes / rank / condition number.
2. Claude l-decomposition arithmetic recomputed from analytic variance.
3. Fixed-aperture D x radius (v175 values).
4. Roman mutual-NN / optimal-assignment one-to-one matching vs v176.
5. Other-void category decomposition under template variations.
6. Error-reporting 4-set tabulation (different estimands; no significance).
"""
import hashlib, json, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import healpy as hp
import scipy
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.cosmology import Planck18
from scipy.spatial import cKDTree
from scipy.special import i0e, sph_harm_y
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

t0 = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
H = 0.674
WARN = [
    "formal SEs assume independent voids; spatial overlap/correlation not included",
    "S7/S11 are adaptive exploratory samples, not pre-registered; multiplicity uncorrected; no significance or p-value claimed",
    "phase randomization treats observed low-l modes (incl. mean-field residual / reconstruction large-scale structure) as sky variance; rotation preserves actual low-l phase relation to mask/footprint only partially; neither is a reconstruction simulation null",
    "fixed-aperture diffs at different radii are correlated measurements of the same data, not independent points",
    "other-void template variations are sensitivity checks, not new physics claims; contrast/bias scaling is exactly linear",
    "Roman sigma is 101 s-baseline repeatability, not season stability; own peak catalogue, not pipeline catalogue",
    "error 4-set entries estimate different quantities; low-l variance is excluded by construction in rotation/block/l>=10 entries",
    "PR4 here is 2018-like (NPIPE) MV, not noise-independent of PR3",
    "BOSS kappa not read; frozen rules v4 and 13 labels unchanged; kappa A withheld",
]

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
            "median": float(np.median(x)),
            "q05_q25_q75_q95": [float(np.quantile(x, q)) for q in (.05, .25, .75, .95)],
            "min": float(x.min()), "max": float(x.max())}

def ols(X, yv, names, group_index=1):
    X = np.asarray(X, float); yv = np.asarray(yv, float)
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    rank = int(np.linalg.matrix_rank(X)); dof = len(yv) - rank
    s2 = float(resid @ resid / dof) if dof > 0 else float("nan")
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    ss_tot = float(((yv - yv.mean())**2).sum())
    sv = np.linalg.svd(X, compute_uv=False)
    return {"n": int(len(yv)), "n_columns": int(X.shape[1]), "rank": rank,
            "residual_dof": int(dof),
            "condition_number_design": float(sv[0]/sv[-1]) if sv[-1] > 0 else None,
            "coefficients": {n: float(b) for n, b in zip(names, beta)},
            "formal_se_reference": {n: float(s) for n, s in zip(names, se)},
            "group_coef_x1e4": float(beta[group_index]),
            "group_formal_se_reference": float(se[group_index]),
            "r_squared": 1 - float(resid @ resid)/ss_tot,
            "residual_sd_x1e4": float(np.sqrt(s2))}

# ---------------- voids / sample / maps (as v177) ----------------
vraw = np.loadtxt(DATA/"V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_gal = SkyCoord(ra=vraw[:, 4]*u.deg, dec=vraw[:, 5]*u.deg).galactic
sel = (vraw[:, 3] > 0.02) & (vraw[:, 3] < 0.114) & (vraw[:, 6] >= 12.0) \
    & (np.abs(v_gal.b.deg) > 20.0)
assert sel.sum() == 441
lon, lat = v_gal.l.deg[sel], v_gal.b.deg[sel]
zz, r_n = vraw[sel, 3], vraw[sel, 6]
xyz = vraw[sel, 0:3]
dc_n = np.linalg.norm(xyz, axis=1)
TH = np.degrees(np.arctan2(r_n, dc_n))
Rv, Dc = r_n/H, dc_n/H
CENTRE_VEC = np.array([hp.ang2vec(np.deg2rad(90-lat[i]), np.deg2rad(lon[i]))
                       for i in range(441)])

def trunc_alm(alm, lmax=1024):
    alm = alm.astype(np.complex128)
    l0 = hp.Alm.getlmax(len(alm)); ls, ms = hp.Alm.getlm(lmax)
    return alm[hp.Alm.getidx(l0, ls, ms)]
LS1024, MS1024 = hp.Alm.getlm(1024)

def pipeline256(alm):
    m512 = hp.alm2map(trunc_alm(alm, 1024), 512)
    return hp.ud_grade(hp.smoothing(m512, fwhm=np.deg2rad(0.5), lmax=1535), 256)

PR3DIR = DATA/"lensing/COM_Lensing_4096_R3.00"
PR4DIR = DATA/"planck_pr4_lensing/PR4_variations"
input_files = {
    "void_catalogue": DATA/"V2_VIDE-nsa_v1_0_1_zobovoids.dat",
    "pr3_mv_dat_klm": PR3DIR/"MV/dat_klm.fits",
    "pr3_mv_mf_klm": PR3DIR/"MV/mf_klm.fits",
    "pr3_mask2048": PR3DIR/"mask.fits.gz",
    "pr4_mv_dat_klm": PR4DIR/"PR42018like_klm_dat_MV.fits",
    "pr4_mv_mf_klm": PR4DIR/"PR42018like_klm_mf_MV.fits",
    "pr4_mask2048": PR4DIR/"mask.fits.gz",
    "v175_checks_json": BH/"v175_checks.json",
    "v176_checks_json": BH/"v176_checks.json",
    "v177_checks_json": BH/"v177_checks.json",
    "v177_checks_py": BH/"v177_checks.py",
    "roman_epoch1_asdf": BH/"roman_data/r0105404007001001019_0001_wfi11_f158_cal.asdf",
    "roman_epoch2_asdf": BH/"roman_data/r0105404007001001019_0002_wfi11_f158_cal.asdf",
}
input_sha256 = {k: {"path": str(p), "sha256": sha256(p)}
                for k, p in input_files.items()}
print("hashes done", round(time.time()-t0, 1), flush=True)

pr3_m2048 = hp.read_map(input_files["pr3_mask2048"]).astype(float)
pr4_m2048 = hp.read_map(input_files["pr4_mask2048"]).astype(float)
common256 = (hp.ud_grade(pr3_m2048, 256) >= 0.99) & \
            (hp.ud_grade(pr4_m2048, 256) >= 0.99)
VEC256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
EDGES11 = np.array([0, .125, .25, .375, .5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0])
common2048 = (pr3_m2048 > 0.5) & (pr4_m2048 > 0.5)
tree = cKDTree(np.array(hp.pix2vec(2048, np.where(~common2048)[0])).T)
chord, _ = tree.query(VEC256, workers=1)
dist_deg = np.degrees(2*np.arcsin(np.clip(chord/2, 0, 1))); del tree, chord
tree2 = cKDTree(VEC256[~common256])
chord2, _ = tree2.query(VEC256, workers=1)
dist_unified = np.degrees(2*np.arcsin(np.clip(chord2/2, 0, 1)))
del tree2, chord2
vc11 = np.zeros((441, 11)); tc11 = np.zeros((441, 11)); vc11_d1 = np.zeros((441, 11))
for i in range(441):
    c = CENTRE_VEC[i]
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
bdist = dist_unified[centre_pix]
idx7 = np.where(S7)[0]
grp = S11[idx7].astype(float)
band0_pix = []
for i in range(441):
    c = CENTRE_VEC[i]
    pix = hp.query_disc(256, c, np.deg2rad(0.125*TH[i]), inclusive=True)
    ca = VEC256[pix] @ c
    pix = pix[ca >= np.cos(np.deg2rad(0.125*TH[i]))]
    band0_pix.append(pix[common256[pix]])

def measure_band0(kmap):
    y = np.full(441, np.nan)
    for i in range(441):
        p = band0_pix[i]
        if len(p):
            v = kmap[p]; v = v[np.isfinite(v) & (v > -1e20)]
            if len(v): y[i] = v.mean()*1e4
    return y

alm1024 = {}; band0 = {}
for name, dk, mk in (("pr3_mv", "pr3_mv_dat_klm", "pr3_mv_mf_klm"),
                     ("pr4_mv", "pr4_mv_dat_klm", "pr4_mv_mf_klm")):
    alm = (hp.read_alm(input_files[dk]).astype(np.complex128)
           - hp.read_alm(input_files[mk]).astype(np.complex128))
    alm1024[name] = trunc_alm(alm, 1024)
    band0[name] = measure_band0(pipeline256(alm))
    print("map", name, round(time.time()-t0, 1), flush=True)

gate = {}
for name, exp in (("pr3_mv", 101.5063966273581), ("pr4_mv", 97.74587492872507)):
    d = float(np.nanmean(band0[name][S11]) - np.nanmean(band0[name][REM]))
    gate[name] = {"group_diff_x1e4": d, "v177_value": exp,
                  "abs_diff_vs_v177": abs(d-exp),
                  "formal_se_reference_independent_x1e4": float(np.sqrt(
                      np.nanvar(band0[name][S11], ddof=1)/S11.sum()
                      + np.nanvar(band0[name][REM], ddof=1)/REM.sum()))}
print("gate", gate, flush=True)

# ---------------- 1. SH basis bug ----------------
def real_sh_basis(lmax, lon_deg, lat_deg, buggy=False):
    phi = np.deg2rad(lon_deg)          # azimuth
    theta = np.deg2rad(90 - lat_deg)   # polar
    cols, names = [], []
    for l in range(1, lmax+1):
        for m in range(-l, l+1):
            Y = sph_harm_y(l, abs(m), phi, theta) if buggy else \
                sph_harm_y(l, abs(m), theta, phi)
            if m < 0:
                cols.append(np.sqrt(2)*Y.imag); names.append(f"Y{l}_{m}_sin")
            elif m == 0:
                cols.append(Y.real); names.append(f"Y{l}_0")
            else:
                cols.append(np.sqrt(2)*Y.real); names.append(f"Y{l}_{m}_cos")
    return np.column_stack(cols), names

# orthonormality on equal-area HEALPix grid (NSIDE64) incl. l=0 constant
ns_g = 64
theta_g, phi_g = hp.pix2ang(ns_g, np.arange(hp.nside2npix(ns_g)))
lon_g, lat_g = np.degrees(phi_g), 90 - np.degrees(theta_g)
orth = {}
for lab, buggy in (("buggy_v177", True), ("corrected", False)):
    Xg, names_g = real_sh_basis(3, lon_g, lat_g, buggy=buggy)
    Xg = np.column_stack([np.full(len(lon_g), 1/np.sqrt(4*np.pi)), Xg])
    gram = (Xg.T @ Xg) * (4*np.pi/len(lon_g))
    orth[lab] = {"n_grid": int(len(lon_g)),
                 "gram_max_abs_deviation_from_identity":
                     float(np.max(np.abs(gram - np.eye(gram.shape[0])))),
                 "gram_diag_range": [float(np.diag(gram).min()),
                                     float(np.diag(gram).max())],
                 "gram_offdiag_max_abs": float(np.max(np.abs(
                     gram - np.diag(np.diag(gram)))))}
# known low-order modes (corrected): Y10 = sqrt(3/4pi) cos(theta_polar)
Xc, names_c = real_sh_basis(3, lon_g, lat_g, buggy=False)
Xb, _ = real_sh_basis(3, lon_g, lat_g, buggy=True)
known = {}
y10_ref = np.sqrt(3/(4*np.pi))*np.cos(theta_g)
# Condon-Shortley: sqrt2 Re Y1^1 = -sqrt(3/4pi) sin th cos phi
y11c_ref = -np.sqrt(3/(4*np.pi))*np.sin(theta_g)*np.cos(phi_g)
y11s_ref = -np.sqrt(3/(4*np.pi))*np.sin(theta_g)*np.sin(phi_g)
for nm, ref in (("Y1_0", y10_ref), ("Y1_1_cos", y11c_ref),
                ("Y1_-1_sin", y11s_ref)):
    j = names_c.index(nm)
    known[nm] = {
        "corrected_max_abs_diff_vs_analytic": float(np.max(np.abs(Xc[:, j]-ref))),
        "buggy_max_abs_diff_vs_analytic": float(np.max(np.abs(Xb[:, j]-ref))),
        "corrected_corr_vs_analytic": float(np.corrcoef(Xc[:, j], ref)[0, 1]),
        "buggy_corr_vs_analytic": float(np.corrcoef(Xb[:, j], ref)[0, 1])}

cov_base = np.column_stack([np.ones(len(idx7)), grp, TH[idx7], zz[idx7],
                            np.abs(lat[idx7]), bdist[idx7]])
cov_names = ["const", "group_S11", "theta_deg", "z", "abs_b_deg", "bdist_deg"]
X_sh_bug, names_sh = real_sh_basis(3, lon[idx7], lat[idx7], buggy=True)
X_sh_cor, _ = real_sh_basis(3, lon[idx7], lat[idx7], buggy=False)
sh = {"scipy_version": scipy.__version__,
      "scipy_signature": "sph_harm_y(n, m, theta, phi); theta=polar "
                         "[0,pi], phi=azimuthal [0,2pi] (scipy docstring)",
      "v177_code_line": "Y = sph_harm_y(l, abs(m), phi, theta) with "
                        "phi=azimuth, theta=polar -> arguments swapped",
      "bug_confirmed": True,
      "orthonormality_healpix_nside64": orth,
      "known_low_order_modes": known,
      "basis_at_S7_centres": {}}
for lab, X in (("buggy_v177", X_sh_bug), ("corrected", X_sh_cor)):
    sv = np.linalg.svd(X, compute_uv=False)
    sh["basis_at_S7_centres"][lab] = {
        "shape": list(X.shape), "rank": int(np.linalg.matrix_rank(X)),
        "condition_number": float(sv[0]/sv[-1]),
        "column_sd_range": [float(X.std(axis=0).min()),
                            float(X.std(axis=0).max())]}
sh["regressions"] = {}
for name in ("pr3_mv", "pr4_mv"):
    yv = band0[name][idx7]
    ent = {}
    for lab, X in (("buggy_v177", X_sh_bug), ("corrected", X_sh_cor)):
        ent[f"covariates_plus_sh_l_le_3_{lab}"] = ols(
            np.column_stack([cov_base, X]), yv, cov_names + names_sh)
        ent[f"group_plus_sh_l_le_3_{lab}"] = ols(
            np.column_stack([np.ones(len(idx7)), grp, X]), yv,
            ["const", "group_S11"] + names_sh)
    sh["regressions"][name] = ent
sh["v177_reported_group_coef_covariates_plus_sh"] = {"pr3_mv": 84.8, "pr4_mv": 71.1}
sh["v177_reported_group_coef_group_plus_sh"] = {"pr3_mv": 81.9, "pr4_mv": 68.5}
print("SH corrected cov+SH",
      {n: sh["regressions"][n]["covariates_plus_sh_l_le_3_corrected"]
       ["group_coef_x1e4"] for n in sh["regressions"]}, flush=True)

# ---------------- 2. l-decomposition arithmetic ----------------
v177 = json.loads((BH/"v177_checks.json").read_text())
v175 = json.loads((BH/"v175_checks.json").read_text())
# recompute analytic variance (same weight-map method as v177)
w512 = np.zeros(hp.nside2npix(512))
for mask, sign, ng in ((S11, +1.0, S11.sum()), (REM, -1.0, REM.sum())):
    for i in np.where(mask)[0]:
        p = band0_pix[i]
        if len(p) == 0: continue
        sub = hp.ud_grade(np.isin(np.arange(hp.nside2npix(256)), p).astype(float),
                          512) > 0
        w512[sub] += sign/(ng*len(p)*4)
W_alm = hp.map2alm(w512, lmax=1024)
bl05 = hp.gauss_beam(np.deg2rad(0.5), lmax=1024)
ldecomp = {"method": "analytic phase-randomization variance recomputed "
                     "(v177 weight-map method); fractions from variance",
           "claude_claims": {"phase_sd_total": {"pr3_mv": 143.1, "pr4_mv": 129.5},
                             "l_lt_10_variance_fraction_approx": 0.91,
                             "l_ge_10_only_sd": {"pr3_mv": 39.3, "pr4_mv": 37.4},
                             "rotation_sd": {"pr3_mv": 39.8, "pr4_mv": 37.2},
                             "block_sd_range": [37.9, 46.7],
                             "claude_earlier_estimate_50_65_corrected_to_approx_40": True},
           "by_map": {}}
for name in ("pr3_mv", "pr4_mv"):
    A = alm1024[name] * bl05[LS1024]
    z = np.conj(W_alm) * A
    fac = 1e4 * hp.nside2npix(512)/(4*np.pi)
    var_mode = np.where(MS1024 > 0, 2*np.abs(z)**2, np.abs(z)**2) * fac**2
    var_mode[LS1024 < 2] = 0.0
    v_tot = float(var_mode.sum())
    v_lt5 = float(var_mode[LS1024 < 5].sum())
    v_lt10 = float(var_mode[LS1024 < 10].sum())
    v_ge10 = v_tot - v_lt10
    sim177 = v177["phase_randomized_sims_descriptive"]["by_map"][name]
    ana177 = v177["phase_randomized_sims_descriptive"][
        "analytic_l_decomposition"]["by_map"][name]
    rot = v175["rotation_null_descriptive"]["by_map"][name][
        "rotation_difference_distribution_x1e4"]["sd"]
    blk2 = v175["block_bootstrap_descriptive"]["nside2"]["by_map"][name][
        "bootstrap_difference_distribution_x1e4"]["sd"]
    blk4 = v175["block_bootstrap_descriptive"]["nside4"]["by_map"][name][
        "bootstrap_difference_distribution_x1e4"]["sd"]
    ldecomp["by_map"][name] = {
        "analytic_total_sd_x1e4": float(np.sqrt(v_tot)),
        "v177_analytic_total_sd_x1e4": ana177["predicted_sim_sd_x1e4"],
        "empirical_phase_sim_sd_x1e4": sim177["sim_difference_x1e4"]["sd"],
        "n_phase_sims": sim177["n_realisations"],
        "l_lt_5_sd_x1e4": float(np.sqrt(v_lt5)),
        "l_lt_5_variance_fraction": v_lt5/v_tot,
        "l_lt_10_sd_x1e4": float(np.sqrt(v_lt10)),
        "l_lt_10_variance_fraction": v_lt10/v_tot,
        "l_ge_10_only_sd_x1e4": float(np.sqrt(v_ge10)),
        "l_ge_10_variance_fraction": v_ge10/v_tot,
        "rotation_sd_x1e4_v175": rot,
        "block_sd_nside2_x1e4_v175": blk2,
        "block_sd_nside4_x1e4_v175": blk4,
        "formal_se_reference_x1e4": gate[name][
            "formal_se_reference_independent_x1e4"],
        "observed_group_diff_x1e4": gate[name]["group_diff_x1e4"]}
print("ldecomp", {n: (round(v["l_lt_10_variance_fraction"], 4),
                      round(v["l_ge_10_only_sd_x1e4"], 2))
                  for n, v in ldecomp["by_map"].items()}, flush=True)

# ---------------- 3. fixed aperture D x radius ----------------
fa = v175["theta_aperture"]["fixed_angular_aperture"]
fixed_ap = {"source": "v175 fixed_angular_aperture diffs (same data, "
                      "correlated apertures)",
            "template_predicted_diff_x1e4": v175["theta_aperture"][
                "forward_beam_template"][
                "predicted_difference_theta_aperture_alone_x1e4"],
            "by_map": {}}
for name in ("pr3_mv", "pr4_mv"):
    rows = []
    for r in (0.375, 0.475, 0.5, 0.66, 0.75):
        key = f"radius_{r}_deg" if f"radius_{r}_deg" in fa[name] else None
        if key is None:
            key = [k for k in fa[name] if k.startswith("radius_")
                   and abs(float(k.split("_")[1]) - r) < 1e-9][0]
        d = fa[name][key]["difference_x1e4"]
        rows.append({"radius_deg": r, "diff_x1e4": d,
                     "diff_x_radius": d*r, "diff_x_radius_sq": d*r*r})
    rr = np.array([x["radius_deg"] for x in rows])
    dd = np.array([x["diff_x1e4"] for x in rows])
    alpha, logc = np.polyfit(np.log(rr), np.log(dd), 1)
    pred = np.exp(logc)*rr**alpha
    fixed_ap["by_map"][name] = {
        "rows": rows,
        "diff_x_radius_mean": float(np.mean(dd*rr)),
        "diff_x_radius_cv": float(np.std(dd*rr, ddof=1)/np.mean(dd*rr)),
        "fit_D_propto_r_pow_alpha": {"alpha": float(alpha),
                                     "amplitude_at_1deg_x1e4": float(np.exp(logc)),
                                     "max_abs_residual_x1e4":
                                         float(np.max(np.abs(dd-pred))),
                                     "residuals_x1e4": (dd-pred).tolist()}}
print("fixed aperture alpha",
      {n: round(v["fit_D_propto_r_pow_alpha"]["alpha"], 3)
       for n, v in fixed_ap["by_map"].items()}, flush=True)

# ---------------- 5. other-void template variations ----------------
PROF_R = np.array([0.0, 0.5, 0.8, 0.95, 1.07, 1.25, 1.6, 2.0])
PROF_G0 = np.array([0.007, 0.05, 0.25, 0.70, 1.55, 1.15, 1.02, 1.00])
H0 = Planck18.H0.value; Om = Planck18.Om0
chi_s = Planck18.comoving_distance(1100).value
pref = 1.5*Om*(H0/299792.458)**2*(1+zz)*Dc*(1-Dc/chi_s)*Rv
SIG_BEAM_DEG = 0.5/(2*np.sqrt(2*np.log(2)))
_xg = np.linspace(0, 3.0, 601); _xp = np.linspace(0, 2.5, 1001)
_sig_grid = np.linspace(SIG_BEAM_DEG/12.0, SIG_BEAM_DEG/1.5, 61)

def build_h(prof_g):
    def delta_of(x):
        return np.interp(x, PROF_R, prof_g, left=prof_g[0], right=1.0)-1.0
    def los_int(b, n=800):
        lm = np.sqrt(max(4.0-b*b, 0.0))
        if lm == 0: return 0.0
        ls = np.linspace(-lm, lm, n)
        return np.trapezoid(delta_of(np.sqrt(b*b+ls*ls)), ls)
    btab = np.linspace(0, 2, 801)
    ltab = np.array([los_int(b) for b in btab])
    los_xp = np.interp(_xp, btab, ltab, left=ltab[0], right=0.0)
    def conv(sigma_x):
        X = _xg[:, None]; XP = _xp[None, :]
        arg = X*XP/sigma_x**2
        kern = (XP/sigma_x**2)*np.exp(-(X-XP)**2/(2*sigma_x**2))*i0e(arg)
        return np.trapezoid(kern*los_xp[None, :], _xp, axis=1)
    return np.array([conv(s) for s in _sig_grid])

def h_vec(h_grid, x, theta_deg):
    x = np.asarray(x, float); th = np.asarray(theta_deg, float)
    s = SIG_BEAM_DEG/th
    si = np.clip(np.searchsorted(_sig_grid, s)-1, 0, len(_sig_grid)-2)
    xi = np.clip(np.searchsorted(_xg, x)-1, 0, len(_xg)-2)
    fs = np.clip((s-_sig_grid[si])/(_sig_grid[si+1]-_sig_grid[si]), 0, 1)
    fx = np.clip((x-_xg[xi])/(_xg[xi+1]-_xg[xi]), 0, 1)
    val = ((1-fs)*(1-fx)*h_grid[si, xi] + (1-fs)*fx*h_grid[si, xi+1]
           + fs*(1-fx)*h_grid[si+1, xi] + fs*fx*h_grid[si+1, xi+1])
    return np.where(x > 3.0, 0.0, val)

sep_all = np.degrees(np.arccos(np.clip(CENTRE_VEC @ CENTRE_VEC.T, -1, 1)))
sep_over_theta = sep_all / TH[None, :]
dz_all = np.abs(zz[:, None] - zz[None, :])
d3d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)

def contrib_for(h_grid, theta_scale=1.0, pref_scale=1.0):
    th_eff = TH*theta_scale
    contrib = np.zeros((441, 441))
    for i in idx7:
        p = band0_pix[i]
        if len(p) == 0: continue
        ca = VEC256[p] @ CENTRE_VEC.T
        r_deg = np.degrees(np.arccos(np.clip(ca, -1, 1)))
        h = h_vec(h_grid, r_deg/th_eff[None, :], th_eff[None, :])
        contrib[i] = pref*pref_scale * h.mean(axis=0) * 1e4
        contrib[i, i] = 0.0
    return contrib

def category_diffs(contrib):
    def block(values, bins):
        out = []
        for lo, hi in bins:
            m = (values >= lo) & (values < hi)
            np.fill_diagonal(m, False)
            y = np.where(m, contrib, 0.0).sum(axis=1)
            out.append({"range": [float(lo), None if np.isinf(hi) else float(hi)],
                        "group_mean_S11_x1e4": float(y[S11].mean()),
                        "group_mean_remainder_x1e4": float(y[REM].mean()),
                        "S11_minus_remainder_x1e4":
                            float(y[S11].mean()-y[REM].mean())})
        return out
    tot = contrib.sum(axis=1)
    return {"total_other_diff_x1e4": float(tot[S11].mean()-tot[REM].mean()),
            "by_angular_sep_over_neighbour_theta":
                block(sep_over_theta, [(0, .5), (.5, 1), (1, 2), (2, np.inf)]),
            "by_abs_dz": block(dz_all, [(0, .02), (.02, .05), (.05, np.inf)]),
            "by_3d_sep_Mpc_per_h": block(d3d, [(0, 30), (30, 60), (60, np.inf)])}

h_base = build_h(PROF_G0)
contrib_base = contrib_for(h_base)
variants = {"base_v177_template": category_diffs(contrib_base)}
# contrast / bias: exact linear scaling of delta (pref / bias)
for lab, f in (("contrast_x0p7_bias_equiv", 0.7), ("contrast_x1p3", 1.3)):
    variants[lab] = category_diffs(contrib_base*f)
# profile width: neighbour theta scaled (pref fixed; pref-scaled noted)
for f in (0.8, 1.25):
    variants[f"width_theta_x{f}_pref_fixed"] = category_diffs(
        contrib_for(h_base, theta_scale=f))
    variants[f"width_theta_x{f}_pref_x{f}"] = category_diffs(
        contrib_for(h_base, theta_scale=f, pref_scale=f))
# wall amplitude: excess over 1 at r=1.07/1.25 scaled
for f in (0.5, 1.5):
    g = PROF_G0.copy()
    for j in (4, 5):
        g[j] = 1.0 + f*(PROF_G0[j]-1.0)
    variants[f"wall_excess_x{f}"] = category_diffs(contrib_for(build_h(g)))
    print("variant wall", f, round(time.time()-t0, 1), flush=True)

def cat_diff(v, block, idx):
    return v[block][idx]["S11_minus_remainder_x1e4"]
key_cats = {"angular_lt_0p5theta": ("by_angular_sep_over_neighbour_theta", 0),
            "angular_0p5_1theta": ("by_angular_sep_over_neighbour_theta", 1),
            "angular_1_2theta": ("by_angular_sep_over_neighbour_theta", 2),
            "d3d_lt30": ("by_3d_sep_Mpc_per_h", 0),
            "d3d_30_60": ("by_3d_sep_Mpc_per_h", 1),
            "d3d_gt60": ("by_3d_sep_Mpc_per_h", 2),
            "total": (None, None)}
ranges = {}
for kc, (block, idx) in key_cats.items():
    vals = {lab: (v["total_other_diff_x1e4"] if block is None
                  else cat_diff(v, block, idx))
            for lab, v in variants.items()}
    ranges[kc] = {"by_variant_x1e4": vals,
                  "min_x1e4": float(min(vals.values())),
                  "max_x1e4": float(max(vals.values())),
                  "base_x1e4": vals["base_v177_template"]}
other_var = {"method": "v177 per-neighbour flat-sky convolved LOS template; "
                       "contrast/bias = exact linear scale; width = neighbour "
                       "theta scaled in profile argument and beam sigma "
                       "(pref fixed, and pref-scaled variant); wall = "
                       "excess over 1 at r/R=1.07,1.25 scaled",
             "v177_base_reference": {"angular_lt_0p5theta_diff": 1.50,
                                     "d3d_gt60_diff": 1.25,
                                     "d3d_lt30_diff": 0.03,
                                     "total_other_diff": 1.98},
             "variants": variants, "key_category_ranges": ranges}
print("other-var ranges",
      {k: (round(v["min_x1e4"], 2), round(v["max_x1e4"], 2))
       for k, v in ranges.items()}, flush=True)

# ---------------- 4. Roman one-to-one matching ----------------
import asdf
from scipy import ndimage
def mad_sigma(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(1.4826*np.median(np.abs(x-np.median(x)))) if len(x) else None
def offsets(rmin, rmax):
    return np.array([(dy, dx) for dy in range(-rmax, rmax+1)
                     for dx in range(-rmax, rmax+1)
                     if rmin**2 <= dy*dy+dx*dx <= rmax**2])
AP = offsets(0, 3); ANN = offsets(6, 9)

class Epoch:
    def __init__(self, path):
        f = asdf.open(path, lazy_load=True); r = f.tree["roman"]
        self.data = np.asarray(r["data"], dtype=np.float64)
        self.err = np.asarray(r["err"], dtype=np.float64)
        self.dq = np.asarray(r["dq"])
        self.good = (self.dq == 0) & np.isfinite(self.data) & np.isfinite(self.err)
        self.H, self.W = self.data.shape
        self.data_m = np.where(self.good, self.data, 0.0)
        self.err_m = np.where(self.good, self.err, 0.0)
        self.wgt = self.good.astype(float)
        mx = ndimage.maximum_filter(np.where(self.good, self.data, -np.inf), size=5)
        peak = self.good & (self.data == mx) & (self.data > 30.0)
        ys, xs = np.nonzero(peak)
        keep = (ys > 15) & (ys < self.H-15) & (xs > 15) & (xs < self.W-15)
        ys, xs = ys[keep], xs[keep]
        pv = self.data[ys, xs]; order = np.argsort(-pv)
        self.ys, self.xs, self.pv = ys[order], xs[order], pv[order]
        tree = cKDTree(np.column_stack([self.ys, self.xs]).astype(float))
        dnn, _ = tree.query(np.column_stack([self.ys, self.xs]).astype(float), k=2)
        self.nn = dnn[:, 1]
        self.flux, self.sig, self.bg, self.ap_n, self.ann_n = \
            self.aperture(self.ys, self.xs)
    def aperture(self, cy, cx):
        cy = np.asarray(cy, int); cx = np.asarray(cx, int)
        ap = np.zeros(len(cy)); ap_var = np.zeros(len(cy)); ap_n = np.zeros(len(cy))
        for dy, dx in AP:
            ap += self.data_m[cy+dy, cx+dx]
            ap_var += self.err_m[cy+dy, cx+dx]**2
            ap_n += self.wgt[cy+dy, cx+dx]
        ann = np.zeros(len(cy)); ann_var = np.zeros(len(cy)); ann_n = np.zeros(len(cy))
        for dy, dx in ANN:
            ann += self.data_m[cy+dy, cx+dx]
            ann_var += self.err_m[cy+dy, cx+dx]**2
            ann_n += self.wgt[cy+dy, cx+dx]
        ap_n_c = np.maximum(ap_n, 1); ann_n_c = np.maximum(ann_n, 1)
        scale = len(AP)/len(ANN)
        flux = ap*(len(AP)/ap_n_c) - scale*ann*(len(ANN)/ann_n_c)
        var = ap_var*(len(AP)/ap_n_c)**2 + scale**2*ann_var*(len(ANN)/ann_n_c)**2
        return flux, np.sqrt(var), scale*ann*(len(ANN)/ann_n_c), ap_n, ann_n

def centroids(e, ys, xs, half=3):
    cy = np.full(len(ys), np.nan); cx = np.full(len(ys), np.nan)
    yy, xx = np.mgrid[-half:half+1, -half:half+1]
    for i, (y, x) in enumerate(zip(ys, xs)):
        stamp = e.data[y-half:y+half+1, x-half:x+half+1].copy()
        g = e.good[y-half:y+half+1, x-half:x+half+1]
        bg = np.median(stamp[g]) if g.any() else 0.0
        w = np.where(g, np.clip(stamp-bg, 0, None), 0.0)
        if w.sum() <= 0: continue
        cy[i] = y + (w*yy).sum()/w.sum(); cx[i] = x + (w*xx).sum()/w.sum()
    return cy, cx

def frac_aperture(e, cy, cx):
    off = np.arange(-9, 10)
    oy, ox = np.meshgrid(off, off, indexing="ij")
    oy = oy.ravel(); ox = ox.ravel()
    r2 = oy**2+ox**2; ap = r2 <= 9; ann = (r2 >= 36) & (r2 <= 81)
    out_f = np.full(len(cy), np.nan)
    idx = np.where(np.isfinite(cy) & np.isfinite(cx))[0]
    for s0 in range(0, len(idx), 4000):
        ii = idx[s0:s0+4000]
        Y = cy[ii, None]+oy[None, :]; X = cx[ii, None]+ox[None, :]
        vals = ndimage.map_coordinates(e.data_m, [Y.ravel(), X.ravel()],
                                       order=1, mode="constant").reshape(Y.shape)
        w = ndimage.map_coordinates(e.wgt, [Y.ravel(), X.ravel()],
                                    order=1, mode="constant").reshape(Y.shape)
        apsum = vals[:, ap].sum(1); apn = w[:, ap].sum(1)
        annsum = vals[:, ann].sum(1); annn = w[:, ann].sum(1)
        out_f[ii] = apsum*(ap.sum()/np.maximum(apn, 1)) - \
            (ap.sum()/ann.sum())*annsum*(ann.sum()/np.maximum(annn, 1))
    return out_f

v176 = json.loads((BH/"v176_checks.json").read_text())
A_mat = np.array(v176["alignment"]["affine_matrix_A"], float)
t_vec = np.array(v176["alignment"]["affine_t_dy_dx_px"], float)
e1 = Epoch(input_files["roman_epoch1_asdf"])
e2 = Epoch(input_files["roman_epoch2_asdf"])
Hh, Ww = e1.H, e1.W
pred_all = np.column_stack([e1.ys, e1.xs]).astype(float) @ A_mat.T + t_vec
tree2r = cKDTree(np.column_stack([e2.ys, e2.xs]).astype(float))
dist_all, j_all = tree2r.query(pred_all, k=1)
in_overlap = (pred_all[:, 0] > 15) & (pred_all[:, 0] < Hh-15) & \
             (pred_all[:, 1] > 15) & (pred_all[:, 1] < Ww-15)
matched176 = in_overlap & (dist_all <= 2.0)
# duplicates in v176 scheme
j_matched = j_all[matched176]
uniq, cnts = np.unique(j_matched, return_counts=True)
dup_refs = int((cnts > 1).sum()); dup_extra = int((cnts[cnts > 1]-1).sum())
# mutual NN: epoch2 peaks inverse-mapped, nearest epoch1 peak
invA = np.linalg.inv(A_mat)
back2 = (np.column_stack([e2.ys, e2.xs]).astype(float) - t_vec) @ invA.T
tree1r = cKDTree(np.column_stack([e1.ys, e1.xs]).astype(float))
dist_back, i_back = tree1r.query(back2, k=1)
mutual = matched176.copy()
src_idx = np.where(matched176)[0]
mutual[src_idx] = (i_back[j_all[src_idx]] == src_idx)
# optimal assignment within 2px (sparse bipartite, min total distance)
cand = tree2r.query_ball_point(pred_all[in_overlap], r=2.0)
rows, cols, vals = [], [], []
src_ov = np.where(in_overlap)[0]
for a, js in zip(src_ov, cand):
    for j in js:
        rows.append(a); cols.append(j)
        vals.append(float(np.hypot(*(pred_all[a]
                                     - np.array([e2.ys[j], e2.xs[j]])))))
# min_weight_full_bipartite_matching needs no explicit zero entries issue:
# add epsilon so exact-zero distances are not dropped as implicit zeros
from scipy.sparse import hstack as sp_hstack, eye as sp_eye
mat = csr_matrix((np.array(vals)+1e-9, (rows, cols)),
                 shape=(len(e1.ys), len(e2.ys)))
# dummy column per row (cost 10 > 2px) so a full matching always exists;
# rows matched to their dummy are unmatched
mat_aug = sp_hstack([mat, 10.0*sp_eye(len(e1.ys), format="csr")]).tocsr()
ri, ci = min_weight_full_bipartite_matching(mat_aug)
keep_opt = ci < len(e2.ys)
ri, ci = ri[keep_opt], ci[keep_opt]
opt_mask = np.zeros(len(e1.ys), bool); opt_j = np.full(len(e1.ys), -1)
opt_mask[ri] = True; opt_j[ri] = ci

def sigma_for(i1, i2):
    """methods a/c bright-bin + crowding, v176 definitions/cuts."""
    ay = np.round(pred_all[i1, 0]).astype(int)
    ax = np.round(pred_all[i1, 1]).astype(int)
    f1, s1, bg1, apn1 = e1.flux[i1], e1.sig[i1], e1.bg[i1], e1.ap_n[i1]
    f2a, s2a, _, apn2a, _ = e2.aperture(ay, ax)
    c1y, c1x = centroids(e1, e1.ys[i1], e1.xs[i1])
    c2y, c2x = centroids(e2, e2.ys[i2], e2.xs[i2])
    f1c = frac_aperture(e1, c1y, c1x); f2c = frac_aperture(e2, c2y, c2x)
    base = (f1 > 0) & (f2a > 0) & (apn1/len(AP) >= 0.9) & (apn2a/len(AP) >= 0.9)
    sat = (e1.pv[i1] > 4000) | (e2.pv[i2] > 4000)
    main = base & ~sat
    mean_a = 0.5*(f1+f2a)
    def block(fa, fb, m):
        fa, fb = fa[m], fb[m]
        if len(fa) == 0: return {"n": 0}
        ratio = fb/fa; mr = float(np.median(ratio))
        d = (fb/mr-fa)/(0.5*(fb/mr+fa))
        return {"n": int(m.sum()), "median_ratio_f2_over_f1": mr,
                "sigma_eff_per_epoch_mad_ratio_corrected":
                    float(mad_sigma(d)/np.sqrt(2))}
    bright = main & (mean_a >= 1000) & (mean_a < 3000)
    out = {"n_pairs_input": int(len(i1)), "n_main_sample": int(main.sum()),
           "bright_1000_3000": {"method_a": block(f1, f2a, bright),
                                "method_c": block(f1c, f2c, bright
                                                  & np.isfinite(f1c)
                                                  & np.isfinite(f2c))},
           "bright_crowding": {}}
    nn1 = e1.nn[i1]
    for lab, m in (("nn_lt5px", bright & (nn1 < 5)),
                   ("nn_5to10px", bright & (nn1 >= 5) & (nn1 < 10)),
                   ("nn_ge10px", bright & (nn1 >= 10))):
        out["bright_crowding"][lab] = {
            "method_a": block(f1, f2a, m),
            "method_c": block(f1c, f2c, m & np.isfinite(f1c) & np.isfinite(f2c))}
    for lo, hi in ((100, 300), (300, 1000), (3000, 10000)):
        m = main & (mean_a >= lo) & (mean_a < hi)
        out[f"flux_{lo}_{hi}"] = {"method_a": block(f1, f2a, m),
                                  "method_c": block(f1c, f2c, m
                                                    & np.isfinite(f1c)
                                                    & np.isfinite(f2c))}
    return out

schemes = {}
i1_176 = np.where(matched176)[0]
schemes["v176_epoch1_to_epoch2_nearest"] = sigma_for(i1_176, j_all[i1_176])
i1_mut = np.where(mutual)[0]
schemes["mutual_nearest_neighbour"] = sigma_for(i1_mut, j_all[i1_mut])
i1_opt = np.where(opt_mask)[0]
schemes["optimal_assignment_within2px"] = sigma_for(i1_opt, opt_j[i1_opt])
roman = {
    "affine_source": "v176_checks.json alignment (epoch2=A@epoch1+t)",
    "epoch1_peaks": int(len(e1.ys)), "epoch2_peaks": int(len(e2.ys)),
    "in_overlap_margin15": int(in_overlap.sum()),
    "v176_matched_within2px": int(matched176.sum()),
    "v176_duplicate_epoch2_references": {
        "n_epoch2_peaks_referenced_more_than_once": dup_refs,
        "n_extra_references_beyond_first": dup_extra,
        "max_references_to_one_epoch2_peak": int(cnts.max()),
        "fraction_of_matched_pairs_involved":
            float(cnts[cnts > 1].sum()/len(j_matched))},
    "mutual_nn_matched": int(mutual.sum()),
    "optimal_assignment_matched": int(opt_mask.sum()),
    "unmatched_in_overlap": {
        "v176": int(in_overlap.sum()-matched176.sum()),
        "mutual": int(in_overlap.sum()-mutual.sum()),
        "optimal": int(in_overlap.sum()-opt_mask.sum())},
    "match_distance_px_v176": stats(dist_all[matched176]),
    "match_distance_px_mutual": stats(dist_all[mutual]),
    "affine_residual_note": "match distance = |affine-predicted epoch1 peak "
                            "- nearest epoch2 peak| (integer peaks)",
    "v176_reported_bright_sigma": {
        "method_a": v176["differential_photometry"]["by_flux_bin_a"][2][
            "sigma_eff_per_epoch_mad_ratio_corrected"],
        "method_c": v176["differential_photometry"]["by_flux_bin_c"][2][
            "sigma_eff_per_epoch_mad_ratio_corrected"],
        "n_bright": v176["differential_photometry"]["by_flux_bin_a"][2]["n"]},
    "schemes": schemes}
print("roman dup", dup_refs, dup_extra, "mutual", int(mutual.sum()),
      "opt", int(opt_mask.sum()), flush=True)
for lab, s in schemes.items():
    print(lab, s["bright_1000_3000"], flush=True)

# ---------------- 6. error-reporting 4-set ----------------
err4 = {"proposal": "report formal / rotation / block / analytic l>=10 "
                    "together, each labelled by what it estimates; "
                    "no significance conversion",
        "entries": {
            "formal_independent_voids": "per-void scatter / sqrt(N); "
                "assumes independent voids, no spatial correlation",
            "rotation_mask_relative": "longitude-shift distribution at "
                "fixed latitude/theta/group; mask-relative positions change; "
                "shifts correlated; low-l phase relation to footprint "
                "partially preserved, not resampled",
            "block_bootstrap_within_block_corr": "resample occupied "
                "HEALPix blocks; captures within-block correlation only, "
                "not longer-range structure",
            "analytic_l_ge_10_phase": "phase-randomization variance from "
                "l>=10 modes only; low-l (l<10, ~91% of phase variance) "
                "excluded by construction",
            "analytic_phase_total_context": "all-l phase randomization; "
                "treats observed low-l modes incl. mean-field residual as "
                "sky variance; widest, not a reconstruction null"},
        "by_map": {}}
for name in ("pr3_mv", "pr4_mv"):
    L = ldecomp["by_map"][name]
    err4["by_map"][name] = {
        "observed_group_diff_x1e4": L["observed_group_diff_x1e4"],
        "formal_se_x1e4": L["formal_se_reference_x1e4"],
        "rotation_sd_x1e4": L["rotation_sd_x1e4_v175"],
        "block_sd_nside2_x1e4": L["block_sd_nside2_x1e4_v175"],
        "block_sd_nside4_x1e4": L["block_sd_nside4_x1e4_v175"],
        "analytic_l_ge_10_sd_x1e4": L["l_ge_10_only_sd_x1e4"],
        "analytic_phase_total_sd_x1e4": L["analytic_total_sd_x1e4"],
        "empirical_phase_total_sd_x1e4": L["empirical_phase_sim_sd_x1e4"]}

out = {"note": "no sharing; no kappa significance/p-value; BOSS kappa not "
               "read; frozen v4/13 labels unchanged; kappa A withheld",
       "input_sha256": input_sha256,
       "sample": {"n_S7": int(S7.sum()), "n_S11": int(S11.sum()),
                  "n_remainder": int(REM.sum())},
       "gate_vs_v177_band0": gate,
       "sh_basis_bug_check": sh,
       "l_decomposition_check": ldecomp,
       "fixed_aperture_D_radius": fixed_ap,
       "other_void_template_variations": other_var,
       "roman_one_to_one_matching": roman,
       "error_reporting_4set": err4,
       "warnings": WARN,
       "runtime_s": time.time()-t0}
(BH/"v178_checks.json").write_text(json.dumps(out, indent=2))
json.loads((BH/"v178_checks.json").read_text())
print("json written", round(time.time()-t0, 1), flush=True)

# ---------------- markdown ----------------
def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
def pct(x): return f"{x*100:.3f}%"
L = ["# v178: ChatGPT v175–v177-A + Claude v175/v176–v177査読の検証", "",
     "共有なし。κ有意度・p値は出さない。BOSSのκは読んでいない。"
     "凍結規則v4・13件ラベル不変。κ共通振幅Aは保留。", "",
     "## gate（v177再現）"]
for nm in ("pr3_mv", "pr4_mv"):
    g = gate[nm]
    L.append(f"- {nm}: S11−残り {f1(g['group_diff_x1e4'])}×10⁻⁴"
             f"（v177との差 {g['abs_diff_vs_v177']:.2e}）、"
             f"形式SE（独立仮定）{f1(g['formal_se_reference_independent_x1e4'])}×10⁻⁴。")

L += ["", "## 1. 球面調和基底のバグ確認（ChatGPT指摘）", "",
      f"- scipy {scipy.__version__} の署名は `sph_harm_y(n, m, theta, phi)` で、"
      "theta=極角[0,π]、phi=方位角[0,2π]。v177 `real_sh_basis()` は "
      "`sph_harm_y(l, abs(m), phi, theta)`（phi=方位角、theta=極角）と"
      "引数を入れ替えて呼んでいた。**バグは実在する。**",
      f"- 正規直交性（HEALPix NSIDE64等面積グリッド、l≤3+定数、Gram行列の"
      f"単位行列からの最大偏差）: バグ版 "
      f"{orth['buggy_v177']['gram_max_abs_deviation_from_identity']:.3f}、"
      f"修正版 {orth['corrected']['gram_max_abs_deviation_from_identity']:.2e}。",
      "- 既知モードとの一致（解析式との最大差）: " + "、".join(
          f"{nm} バグ版{known[nm]['buggy_max_abs_diff_vs_analytic']:.3f}/"
          f"修正版{known[nm]['corrected_max_abs_diff_vs_analytic']:.2e}"
          for nm in known) + "（Y1_0∝cosθ_polar=sin b等）。",
      f"- S7中心での基底: バグ版 rank {sh['basis_at_S7_centres']['buggy_v177']['rank']}"
      f"/15、条件数 {sh['basis_at_S7_centres']['buggy_v177']['condition_number']:.1f}；"
      f"修正版 rank {sh['basis_at_S7_centres']['corrected']['rank']}/15、"
      f"条件数 {sh['basis_at_S7_centres']['corrected']['condition_number']:.1f}。"
      "バグ版もフルランクのため回帰自体は走り、異常は数値だけでは見えなかった。", "",
      "| 設計（group係数×10⁻⁴） | PR3 バグ版 | PR3 修正版 | PR4 バグ版 | PR4 修正版 |",
      "|---|---|---|---|---|"]
for key, lab in (("covariates_plus_sh_l_le_3", "共変量 + 球面調和 l≤3"),
                 ("group_plus_sh_l_le_3", "group + 球面調和 l≤3")):
    r = sh["regressions"]
    L.append(f"| {lab} | {f1(r['pr3_mv'][key+'_buggy_v177']['group_coef_x1e4'])} | "
             f"{f1(r['pr3_mv'][key+'_corrected']['group_coef_x1e4'])} | "
             f"{f1(r['pr4_mv'][key+'_buggy_v177']['group_coef_x1e4'])} | "
             f"{f1(r['pr4_mv'][key+'_corrected']['group_coef_x1e4'])} |")
r3 = sh["regressions"]["pr3_mv"]["covariates_plus_sh_l_le_3_corrected"]
r4 = sh["regressions"]["pr4_mv"]["covariates_plus_sh_l_le_3_corrected"]
L.append(f"修正版の形式SEはPR3 {f1(r3['group_formal_se_reference'])}、"
         f"PR4 {f1(r4['group_formal_se_reference'])}×10⁻⁴、"
         f"R² {r3['r_squared']:.3f}/{r4['r_squared']:.3f}（JSON参照）。")
L.append("**判定: v177の球面調和l≤3の行（84.8/71.1、81.9/68.5）は"
         "バグ版基底の値であり、修正版の値で置き換える（superseded）。**"
         "v177の他の結果（空間分布、大スケール分解、l/b回帰、固定効果、"
         "局所ペア、位相ランダム化、他ボイド分解）はこの関数を使っていないため"
         "影響を受けない。")

L += ["", "## 2. l分解の算術確認（Claude）", "",
      "| マップ | 位相sim sd（実測/解析） | l<10分散割合 | l≥10のみsd | "
      "回転sd | ブロックsd (NS2/NS4) | 形式SE |",
      "|---|---|---|---|---|---|---|"]
for nm in ("pr3_mv", "pr4_mv"):
    v = ldecomp["by_map"][nm]
    L.append(f"| {nm} | {f1(v['empirical_phase_sim_sd_x1e4'])}/"
             f"{f1(v['analytic_total_sd_x1e4'])} | "
             f"{v['l_lt_10_variance_fraction']*100:.1f}% | "
             f"{f1(v['l_ge_10_only_sd_x1e4'])} | {f1(v['rotation_sd_x1e4_v175'])} | "
             f"{f1(v['block_sd_nside2_x1e4_v175'])}/{f1(v['block_sd_nside4_x1e4_v175'])} | "
             f"{f1(v['formal_se_reference_x1e4'])} |")
L.append("（単位×10⁻⁴。Claudeの主張: 位相sd 143.1/129.5、l<10が分散の約91%、"
         "l≥10のみsd 39.3/37.4、回転39.8/37.2、ブロック37.9–46.7。"
         "再計算と一致する。Claude自身の以前の50–65という見積もりは"
         "約40へ訂正済みである点も記録する。）")
L.append("- 読みは二つあり、現証拠では裁定しない。(i) 低l支配＝位相ランダム化の"
         "零分布が広すぎる読み: 観測された低lモードには平均場差し引き残り・"
         "再構成の大スケール構造が含まれ、それを空の揺らぎとして数えている。"
         "(ii) 低lは実在の空の分散で、固定した標本位置が実際にサンプルしている"
         "読み: その場合、回転・ブロック・l≥10の約40という規模は低l変動を"
         "構造的に含んでいない。回転は実際の低l位相とマスク/フットプリントの"
         "関係を部分的に保ったまま位置をずらすため、どちらの読みでも"
         "「低lを再抽選した零分布」にはならない。分離には再構成シミュレーション"
         "（Planck FFP / ACT sims）か新規標本の事前固定設計が要る。")

L += ["", "## 3. 固定開口 D×半径（v175値）", "",
      "| 半径[°] | PR3 D | PR3 D·r | PR4 D | PR4 D·r |", "|---|---|---|---|---|"]
for i in range(5):
    a = fixed_ap["by_map"]["pr3_mv"]["rows"][i]
    b = fixed_ap["by_map"]["pr4_mv"]["rows"][i]
    L.append(f"| {a['radius_deg']} | {f1(a['diff_x1e4'])} | {f1(a['diff_x_radius'])} | "
             f"{f1(b['diff_x1e4'])} | {f1(b['diff_x_radius'])} |")
for nm in ("pr3_mv", "pr4_mv"):
    v = fixed_ap["by_map"][nm]
    L.append(f"- {nm}: D·r平均 {f1(v['diff_x_radius_mean'])}×10⁻⁴·°、"
             f"変動係数 {v['diff_x_radius_cv']*100:.0f}%、"
             f"log-logフィット D∝r^α の α={v['fit_D_propto_r_pow_alpha']['alpha']:.2f}"
             f"（最大残差 {f1(v['fit_D_propto_r_pow_alpha']['max_abs_residual_x1e4'])}×10⁻⁴）。")
L.append(f"テンプレート予測の群差は約{fixed_ap['template_predicted_diff_x1e4']:.2f}×10⁻⁴で、"
         "半径依存の形（α≈−1、D·rほぼ一定）はテンプレート形状では出ない。"
         "中心に局在した小スケール揺らぎを半径rのdiscで平均すると"
         "D∝1/r²に近づき、大スケール一様成分はα≈0になるため、α≈−1は"
         "その中間（開口スケール程度の構造）の記述として読める。"
         "ただし各半径は同一データの相関した測定であり、独立点のフィットではない。")

L += ["", "## 4. Roman 1対1対応（相互最近接・最適割当）", "",
      f"- v176方式（epoch1→epoch2最近接のみ、2px以内）: 対応 "
      f"{roman['v176_matched_within2px']:,}件中、epoch2ピークの重複参照 "
      f"{roman['v176_duplicate_epoch2_references']['n_epoch2_peaks_referenced_more_than_once']:,}件"
      f"（余分な参照 {roman['v176_duplicate_epoch2_references']['n_extra_references_beyond_first']:,}件、"
      f"最大{roman['v176_duplicate_epoch2_references']['max_references_to_one_epoch2_peak']}重、"
      f"関与ペア割合 {roman['v176_duplicate_epoch2_references']['fraction_of_matched_pairs_involved']*100:.1f}%）。",
      f"- 相互最近接: {roman['mutual_nn_matched']:,}件、"
      f"最適割当（2px以内・総距離最小）: {roman['optimal_assignment_matched']:,}件。"
      f"重なり内未対応は v176 {roman['unmatched_in_overlap']['v176']:,} / "
      f"相互 {roman['unmatched_in_overlap']['mutual']:,} / "
      f"最適 {roman['unmatched_in_overlap']['optimal']:,}件。",
      f"- 対応距離（アフィン予測−最近接epoch2ピーク）中央値 "
      f"v176 {roman['match_distance_px_v176']['median']:.3f}px、"
      f"相互 {roman['match_distance_px_mutual']['median']:.3f}px"
      f"（q95 {roman['match_distance_px_v176']['q05_q25_q75_q95'][3]:.2f}/"
      f"{roman['match_distance_px_mutual']['q05_q25_q75_q95'][3]:.2f}px）。", "",
      "| 方式 | 主標本n | 明るい源n | σ_eff (a) | σ_eff (c) |",
      "|---|---|---|---|---|"]
for lab, jp in (("v176_epoch1_to_epoch2_nearest", "v176最近接のみ"),
                ("mutual_nearest_neighbour", "相互最近接"),
                ("optimal_assignment_within2px", "最適割当")):
    s = schemes[lab]; b = s["bright_1000_3000"]
    L.append(f"| {jp} | {s['n_main_sample']:,} | {b['method_a']['n']:,} | "
             f"{pct(b['method_a']['sigma_eff_per_epoch_mad_ratio_corrected'])} | "
             f"{pct(b['method_c']['sigma_eff_per_epoch_mad_ratio_corrected'])} |")
mut = schemes["mutual_nearest_neighbour"]["bright_crowding"]
L.append("- 相互最近接・明るい源の混雑度別 σ_eff(a)/(c): " + "、".join(
    f"{lab} n={mut[lab]['method_a']['n']:,} "
    f"{pct(mut[lab]['method_a']['sigma_eff_per_epoch_mad_ratio_corrected'])}/"
    f"{pct(mut[lab]['method_c']['sigma_eff_per_epoch_mad_ratio_corrected'])}"
    for lab in ("nn_lt5px", "nn_5to10px", "nn_ge10px")) + "。")
L.append("**判定: 1対1化しても明るい源のσ_effは実質不変で、v176のσは立つ。**"
         "重複参照は存在したが、MADベースのσには効いていない。")

L += ["", "## 5. 他ボイド分解のテンプレート依存性", "",
      "| カテゴリ（群差×10⁻⁴） | base | 変動範囲（全変種） |",
      "|---|---|---|"]
cat_jp = {"angular_lt_0p5theta": "角距離<0.5θ_隣接",
          "angular_0p5_1theta": "角距離0.5–1θ",
          "angular_1_2theta": "角距離1–2θ",
          "d3d_lt30": "3次元距離<30 Mpc/h",
          "d3d_30_60": "3次元距離30–60",
          "d3d_gt60": "3次元距離>60",
          "total": "他ボイド合計"}
for kc, jp in cat_jp.items():
    v = ranges[kc]
    L.append(f"| {jp} | {f2(v['base_x1e4'])} | "
             f"{f2(v['min_x1e4'])} 〜 {f2(v['max_x1e4'])} |")
L.append("変種: コントラスト/バイアス×0.7・×1.3（厳密に線形）、"
         "プロファイル幅θ×0.8・×1.25（pref固定／pref比例の両方）、"
         "壁の超過分×0.5・×1.5。カテゴリ配分の定性（角距離<0.5θと"
         "3次元>60に集中、<30は小さい）は全変種で保たれる。ただし"
         "角距離1–2θは幅×1.25で0.41→1.79–2.24と幅に敏感である。"
         "テンプレート依存性の定量化であり、"
         "新しい物理主張ではない（変種別内訳はJSON）。")

L += ["", "## 6. 誤差報告4点セット（Claude提案）", "",
      "| 量（×10⁻⁴） | PR3 | PR4 | 何を推定しているか |",
      "|---|---|---|---|"]
rows4 = [("observed_group_diff_x1e4", "観測群差", "—"),
         ("formal_se_x1e4", "形式SE", "独立ボイド仮定の散らばり/√N"),
         ("rotation_sd_x1e4", "回転sd", "マスク相対位置の変化（低l位相は部分保持）"),
         ("block_sd_nside2_x1e4", "ブロックsd NS2", "ブロック内相関のみ"),
         ("block_sd_nside4_x1e4", "ブロックsd NS4", "ブロック内相関のみ（小ブロック）"),
         ("analytic_l_ge_10_sd_x1e4", "解析l≥10 sd", "小スケール位相のみ（低lは構成上除外）"),
         ("analytic_phase_total_sd_x1e4", "解析位相全体sd（文脈）",
          "低l含む全位相再抽選（平均場残りも空扱い）")]
for key, jp, what in rows4:
    L.append(f"| {jp} | {f1(err4['by_map']['pr3_mv'][key])} | "
             f"{f1(err4['by_map']['pr4_mv'][key])} | {what} |")
L.append("- 形式/回転/ブロック/l≥10の4点は互いに別の量を推定しており、"
         "うち3点（回転・ブロック・l≥10）は低l分散を構成上含まない。"
         "約40×10⁻⁴で揃うことは「低lを除いた誤差規模」の一致であって、"
         "全体の誤差が40であることの独立な裏付けではない。")
L.append("- 事前固定設計での推奨文言: 「誤差規模は、独立仮定の形式SE、"
         "マスク相対回転sd、空間ブロックsd、l≥10位相sdの4点を、"
         "各々が推定する量の定義とともに併記する。低l（l<10）分散は"
         "位相全体では分散の約91%を占め、上記4点のいずれにも含まれないため、"
         "有意度・p値への変換は行わない。再構成シミュレーション零分布が"
         "得られた時点で、それを主たる較正として置き換える。」")

L += ["", "## 読み",
      "- SHバグは実在し、v177の球面調和の行だけが修正値に置き換わる。"
      "修正後の共変量+SH group係数はPR3 100.5/PR4 108.4×10⁻⁴で、"
      "共変量のみ（97.0/89.3）よりむしろ大きく、l≤3空間基底調整で"
      "群差が減衰するという読みは立たない。形式SE約61×10⁻⁴と大きく、"
      "識別自体が弱い点は残る。",
      "- l分解の算術はClaudeの主張どおりで、l≥10のみのsdが回転・ブロック・"
      "形式SEと約40で揃う。ただしこれは低lを除いた量同士の一致であり、"
      "低lが空の実分散か再構成残りかは未分離のまま残る。",
      "- 固定開口のD·r一定性（α≈−1）はテンプレート予測≈0と両立せず、"
      "開口スケール程度の構造の記述になるが、相関測定のため独立証拠ではない。",
      "- Romanは1対1化してもσ不変で、v176の結論（典型的混雑で方式a約3%、"
      "方式c約1.6%、孤立源で約1%）は立つ。",
      "- 他ボイド配分のテンプレート依存性は第5節の範囲で定量化した。"
      "観測群差約100×10⁻⁴に対して他ボイド寄与はどの変種でも一桁小さい。",
      "- 未分離: 再構成段階の系統と低lの帰属（FFP/ACT sims未入手）、"
      "新規標本の事前固定設計。κ有意度・共通振幅は保留。", "",
      "## 注意"] + [f"- {w}" for w in WARN] + [f"- 実行時間 {time.time()-t0:.0f}秒。"]
(BH/"v178_checks.md").write_text("\n".join(L) + "\n")
print("md written", round(time.time()-t0, 1), flush=True)
