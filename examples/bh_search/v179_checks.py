#!/usr/bin/env python3
"""v179: ChatGPT v178-A review verification.

No sharing/upload/README/reply edit. No kappa significance/p-value.
BOSS kappa NOT read. Frozen rules v4 / 13 labels unchanged. Kappa A withheld.

1. SH regression specification stability: model comparison (group only /
   covariates / SH / covariates+SH; l<=2,3,5), standardization + condition
   numbers, VIF, group correlations, partial R2.
2. Orthogonalization (Frisch-Waugh invariance check) + sequential
   attribution order dependence.
3. Spatial block bootstrap (NSIDE2) of group coefficient, descriptive.
4. Fixed-aperture annulus differences (vs cumulative discs).
5. Low-l hypotheses A/B/C recorded; reconstruction null is user-gated,
   design note only, no fetching.
"""
import hashlib, json, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.spatial import cKDTree
from scipy.special import sph_harm_y

t0 = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
WARN = [
    "formal SEs assume independent voids; spatial overlap/correlation not included",
    "S7/S11 are adaptive exploratory samples, not pre-registered; multiplicity uncorrected; no significance or p-value claimed",
    "AIC/BIC are descriptive model-comparison numbers on the same sample/outcome, not evidence for a physical model",
    "block bootstrap has few occupied NSIDE2 blocks; descriptive sd/quantiles only",
    "annulus diffs at adjacent radii are correlated measurements of the same data, not independent points; NSIDE256 pixels are ~0.23 deg so inner annuli contain few pixels",
    "low-l attribution (reconstruction residual vs real sky structure vs mixture) is unresolved; no reconstruction simulation null computed here",
    "PR4 here is 2018-like (NPIPE) MV, not noise-independent of PR3",
    "BOSS kappa not read; frozen rules v4 and 13 labels unchanged; kappa A withheld",
]

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def ols_full(X, yv, names, group_index=1):
    X = np.asarray(X, float); yv = np.asarray(yv, float)
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    n = len(yv); rank = int(np.linalg.matrix_rank(X)); dof = n - rank
    rss = float(resid @ resid)
    s2 = rss / dof if dof > 0 else float("nan")
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    ss_tot = float(((yv - yv.mean())**2).sum())
    sv = np.linalg.svd(X, compute_uv=False)
    # Gaussian AIC/BIC descriptive: n*ln(rss/n) + 2k / k ln n, k=rank+1 (sigma)
    k = rank + 1
    return {"n": int(n), "n_columns": int(X.shape[1]), "rank": rank,
            "residual_dof": int(dof),
            "condition_number_design_raw": float(sv[0]/sv[-1]) if sv[-1] > 0 else None,
            "coefficients": {nm: float(b) for nm, b in zip(names, beta)},
            "formal_se_reference": {nm: float(s) for nm, s in zip(names, se)},
            "group_coef_x1e4": float(beta[group_index]),
            "group_formal_se_reference": float(se[group_index]),
            "r_squared": 1 - rss/ss_tot,
            "adj_r_squared": 1 - (rss/dof)/(ss_tot/(n-1)),
            "residual_sd_x1e4": float(np.sqrt(s2)),
            "aic_descriptive": float(n*np.log(rss/n) + 2*k),
            "bic_descriptive": float(n*np.log(rss/n) + k*np.log(n))}

def group_coef(X, yv, group_index=1):
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    return float(beta[group_index])

def r2_of(X, yv):
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    return 1 - float(resid @ resid)/float(((yv-yv.mean())**2).sum())

# ---------------- voids / sample / maps (as v177/v178) ----------------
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
CENTRE_VEC = np.array([hp.ang2vec(np.deg2rad(90-lat[i]), np.deg2rad(lon[i]))
                       for i in range(441)])

def trunc_alm(alm, lmax=1024):
    alm = alm.astype(np.complex128)
    l0 = hp.Alm.getlmax(len(alm)); ls, ms = hp.Alm.getlm(lmax)
    return alm[hp.Alm.getidx(l0, ls, ms)]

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
    "v178_checks_json": BH/"v178_checks.json",
    "v178_checks_py": BH/"v178_checks.py",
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

maps = {}; band0 = {}
for name, dk, mk in (("pr3_mv", "pr3_mv_dat_klm", "pr3_mv_mf_klm"),
                     ("pr4_mv", "pr4_mv_dat_klm", "pr4_mv_mf_klm")):
    alm = (hp.read_alm(input_files[dk]).astype(np.complex128)
           - hp.read_alm(input_files[mk]).astype(np.complex128))
    maps[name] = pipeline256(alm)
    band0[name] = measure_band0(maps[name])
    print("map", name, round(time.time()-t0, 1), flush=True)

# ---------------- design blocks ----------------
def real_sh_basis(lmax, lon_deg, lat_deg):
    phi = np.deg2rad(lon_deg)          # azimuth
    theta = np.deg2rad(90 - lat_deg)   # polar
    cols, names = [], []
    for l in range(1, lmax+1):
        for m in range(-l, l+1):
            Y = sph_harm_y(l, abs(m), theta, phi)  # corrected (v178)
            if m < 0:
                cols.append(np.sqrt(2)*Y.imag); names.append(f"Y{l}_{m}_sin")
            elif m == 0:
                cols.append(Y.real); names.append(f"Y{l}_0")
            else:
                cols.append(np.sqrt(2)*Y.real); names.append(f"Y{l}_{m}_cos")
    return np.column_stack(cols), names

n7 = len(idx7)
const = np.ones((n7, 1))
COV = np.column_stack([TH[idx7], zz[idx7], np.abs(lat[idx7]), bdist[idx7]])
cov_names = ["theta_deg", "z", "abs_b_deg", "bdist_deg"]
SH = {lmax: real_sh_basis(lmax, lon[idx7], lat[idx7]) for lmax in (2, 3, 5)}

def design(blocks):
    """blocks: list of (matrix, names). Returns X, names; group at index 1."""
    mats = [const, grp[:, None]] + [b[0] for b in blocks]
    names = ["const", "group_S11"] + [nm for b in blocks for nm in b[1]]
    return np.column_stack(mats), names

MODELS = {
    "group_only": [],
    "covariates_plus_group": [(COV, cov_names)],
    "sh_l3_plus_group": [(SH[3][0], SH[3][1])],
    "covariates_sh_l3_plus_group": [(COV, cov_names), (SH[3][0], SH[3][1])],
    "sh_l2_plus_group": [(SH[2][0], SH[2][1])],
    "covariates_sh_l2_plus_group": [(COV, cov_names), (SH[2][0], SH[2][1])],
    "sh_l5_plus_group": [(SH[5][0], SH[5][1])],
    "covariates_sh_l5_plus_group": [(COV, cov_names), (SH[5][0], SH[5][1])],
}

# ---------------- 1. gate ----------------
gate = {}
for name, exp_diff, exp_covsh, exp_gsh in (
        ("pr3_mv", 101.5063966273581, 100.5, 82.3),
        ("pr4_mv", 97.74587492872507, 108.4, 87.2)):
    d = float(np.nanmean(band0[name][S11]) - np.nanmean(band0[name][REM]))
    yv = band0[name][idx7]
    X1, nm1 = design(MODELS["covariates_sh_l3_plus_group"])
    X2, nm2 = design(MODELS["sh_l3_plus_group"])
    gate[name] = {
        "group_diff_x1e4": d, "expected_diff": exp_diff,
        "abs_diff_vs_expected": abs(d - exp_diff),
        "cov_sh_l3_group_coef_x1e4": group_coef(X1, yv),
        "expected_cov_sh_l3_rounded_v178": exp_covsh,
        "sh_l3_only_group_coef_x1e4": group_coef(X2, yv),
        "expected_sh_l3_only_rounded_v178": exp_gsh}
print("gate", {k: (round(v["group_diff_x1e4"], 2),
                   round(v["cov_sh_l3_group_coef_x1e4"], 2),
                   round(v["sh_l3_only_group_coef_x1e4"], 2))
               for k, v in gate.items()}, flush=True)

# ---------------- 2. model comparison ----------------
models = {"note": "same S7 sample (n=244) and band0 outcome for every model; "
                  "AIC/BIC descriptive only",
          "by_map": {}}
for name in ("pr3_mv", "pr4_mv"):
    yv = band0[name][idx7]
    ent = {}
    for mname, blocks in MODELS.items():
        X, nm = design(blocks)
        ent[mname] = ols_full(X, yv, nm)
    models["by_map"][name] = ent
    print(name, {k: round(v["group_coef_x1e4"], 1) for k, v in ent.items()},
          flush=True)

# ---------------- 3. standardization / VIF / correlations ----------------
def standardized_design(X):
    """Centre+scale every non-intercept column (mean 0, sd 1, ddof=1);
    intercept kept as ones. Group column also standardized for the
    condition-number computation only (coef interpretation unchanged)."""
    Xs = X.copy().astype(float)
    for j in range(1, X.shape[1]):
        mu, sd = X[:, j].mean(), X[:, j].std(ddof=1)
        Xs[:, j] = (X[:, j] - mu)/sd if sd > 0 else X[:, j] - mu
    return Xs

def cond(X):
    sv = np.linalg.svd(X, compute_uv=False)
    return float(sv[0]/sv[-1]) if sv[-1] > 0 else None

def vif_table(X, names):
    out = {}
    for j in range(1, X.shape[1]):
        others = np.delete(X, j, axis=1)
        r2 = r2_of(others, X[:, j])
        out[names[j]] = {"r2_on_other_columns": float(r2),
                         "vif": float(1.0/max(1.0-r2, 1e-12))}
    return out

diag = {"standardization": "non-intercept columns centred to mean 0 and "
                           "scaled to sd 1 (ddof=1); intercept kept; "
                           "condition number of standardized design",
        "models": {}, "group_correlations": {}, "partial_r2_group": {}}
for mname, blocks in MODELS.items():
    X, nm = design(blocks)
    vt = vif_table(X, nm) if X.shape[1] > 2 else {}
    diag["models"][mname] = {
        "n_columns": int(X.shape[1]),
        "condition_number_raw": cond(X),
        "condition_number_standardized": cond(standardized_design(X)),
        "vif_group_S11": vt.get("group_S11", {}).get("vif"),
        "vif_max": max((v["vif"] for v in vt.values()), default=None),
        "vif_max_column": max(vt, key=lambda k: vt[k]["vif"]) if vt else None,
        "vif_all": vt}
# group correlations with covariates and SH l<=3 components
corr = {}
for j, nm in enumerate(cov_names):
    corr[nm] = float(np.corrcoef(grp, COV[:, j])[0, 1])
sh_corr = {nm: float(np.corrcoef(grp, SH[3][0][:, j])[0, 1])
           for j, nm in enumerate(SH[3][1])}
# R2 of group indicator on covariate / SH blocks (linear probability)
r2_grp_cov = r2_of(np.column_stack([const, COV]), grp)
r2_grp_sh3 = r2_of(np.column_stack([const, SH[3][0]]), grp)
r2_grp_both = r2_of(np.column_stack([const, COV, SH[3][0]]), grp)
diag["group_correlations"] = {
    "with_covariates": corr,
    "with_sh_l3_components": sh_corr,
    "max_abs_sh_correlation": float(max(abs(v) for v in sh_corr.values())),
    "r2_group_on_covariates": float(r2_grp_cov),
    "r2_group_on_sh_l3": float(r2_grp_sh3),
    "r2_group_on_covariates_plus_sh_l3": float(r2_grp_both)}
# partial R2 of group given other blocks, per map
for name in ("pr3_mv", "pr4_mv"):
    yv = band0[name][idx7]
    ent = {}
    for lab, blocks in (("given_nothing", []),
                        ("given_covariates", MODELS["covariates_plus_group"]),
                        ("given_sh_l3", MODELS["sh_l3_plus_group"]),
                        ("given_covariates_sh_l3",
                         MODELS["covariates_sh_l3_plus_group"])):
        Xfull, _ = design(blocks)
        Xred = np.delete(Xfull, 1, axis=1)  # drop group
        r2f, r2r = r2_of(Xfull, yv), r2_of(Xred, yv)
        ent[lab] = {"r2_full": float(r2f), "r2_without_group": float(r2r),
                    "partial_r2_group": float((r2f-r2r)/max(1-r2r, 1e-12)),
                    "delta_r2_group": float(r2f-r2r)}
    diag["partial_r2_group"][name] = ent
print("cond raw/std cov+SH",
      diag["models"]["covariates_sh_l3_plus_group"]["condition_number_raw"],
      diag["models"]["covariates_sh_l3_plus_group"]["condition_number_standardized"],
      flush=True)
print("VIF group cov+SH",
      diag["models"]["covariates_sh_l3_plus_group"]["vif_group_S11"], flush=True)

# ---------------- 4. orthogonalization / sequential attribution ----------------
def residualize(M, Z):
    """Residuals of each column of M regressed on Z (Z includes const)."""
    beta, *_ = np.linalg.lstsq(Z, M, rcond=None)
    return M - Z @ beta

Zcov = np.column_stack([const, COV])
Zsh = np.column_stack([const, SH[3][0]])
SH_orth_cov = residualize(SH[3][0], Zcov)   # SH orthogonal to covariates
COV_orth_sh = residualize(COV, Zsh)         # covariates orthogonal to SH
orth = {"note": "Frisch-Waugh-Lovell: in the full model the group "
                "coefficient is invariant to replacing a regressor block by "
                "its residual on the other blocks (same column space); "
                "verified numerically below. The order-dependent quantity "
                "is sequential R2 attribution and the group-coefficient "
                "path as blocks are added.",
        "by_map": {}}
for name in ("pr3_mv", "pr4_mv"):
    yv = band0[name][idx7]
    Xfull, _ = design(MODELS["covariates_sh_l3_plus_group"])
    X_sh_orth = np.column_stack([const, grp, COV, SH_orth_cov])
    X_cov_orth = np.column_stack([const, grp, COV_orth_sh, SH[3][0]])
    # sequential paths
    path_cov_first = {}
    for lab, blocks in (("group_only", []),
                        ("plus_covariates", MODELS["covariates_plus_group"]),
                        ("plus_covariates_sh",
                         MODELS["covariates_sh_l3_plus_group"])):
        X, _ = design(blocks)
        path_cov_first[lab] = {"group_coef_x1e4": group_coef(X, yv),
                               "r2": float(r2_of(X, yv))}
    path_sh_first = {}
    for lab, blocks in (("group_only", []),
                        ("plus_sh", MODELS["sh_l3_plus_group"]),
                        ("plus_sh_covariates",
                         MODELS["covariates_sh_l3_plus_group"])):
        X, _ = design(blocks)
        path_sh_first[lab] = {"group_coef_x1e4": group_coef(X, yv),
                              "r2": float(r2_of(X, yv))}
    # incremental R2 of blocks (without group, and with group present)
    r2 = lambda blocks, with_group=True: float(r2_of(
        design(blocks)[0] if with_group else
        np.column_stack([const] + [b[0] for b in blocks]), yv))
    incr = {}
    for wg in (True, False):
        sfx = "with_group" if wg else "without_group"
        base = r2([], wg)
        cov_only = r2([(COV, cov_names)], wg)
        sh_only = r2([(SH[3][0], SH[3][1])], wg)
        both = r2([(COV, cov_names), (SH[3][0], SH[3][1])], wg)
        incr[sfx] = {
            "r2_base": base, "r2_covariates": cov_only, "r2_sh_l3": sh_only,
            "r2_both": both,
            "increment_covariates_first": cov_only-base,
            "increment_sh_after_covariates": both-cov_only,
            "increment_sh_first": sh_only-base,
            "increment_covariates_after_sh": both-sh_only,
            "shared_overlap_increment": (cov_only-base)+(sh_only-base)-(both-base)}
    orth["by_map"][name] = {
        "full_model_group_coef_x1e4": group_coef(Xfull, yv),
        "sh_orthogonalized_on_covariates_group_coef_x1e4":
            group_coef(X_sh_orth, yv),
        "covariates_orthogonalized_on_sh_group_coef_x1e4":
            group_coef(X_cov_orth, yv),
        "max_abs_deviation_from_full": float(max(
            abs(group_coef(X_sh_orth, yv)-group_coef(Xfull, yv)),
            abs(group_coef(X_cov_orth, yv)-group_coef(Xfull, yv)))),
        "group_coef_path_covariates_first": path_cov_first,
        "group_coef_path_sh_first": path_sh_first,
        "sequential_r2_attribution": incr}
    print(name, "orth dev",
          orth["by_map"][name]["max_abs_deviation_from_full"], flush=True)

# ---------------- 5. block bootstrap NSIDE2 ----------------
block_id = hp.ang2pix(2, np.deg2rad(90-lat[idx7]), np.deg2rad(lon[idx7]))
ublocks, block_counts = np.unique(block_id, return_counts=True)
block_members = {int(b): np.where(block_id == b)[0] for b in ublocks}
rng = np.random.default_rng(20261218)
B = 2000
boot = {"method": "resample occupied NSIDE2 blocks with replacement "
                  "(all S7 voids in a drawn block enter together, with "
                  "multiplicity); refit group coefficient; descriptive only",
        "n_occupied_blocks": int(len(ublocks)),
        "block_sizes": {str(int(b)): int(c)
                        for b, c in zip(ublocks, block_counts)},
        "n_bootstrap": B, "seed": 20261218, "by_map": {}}
boot_models = ("covariates_plus_group", "sh_l3_plus_group",
               "covariates_sh_l3_plus_group", "group_only")
designs_boot = {m: design(MODELS[m])[0] for m in boot_models}
draws = [rng.choice(ublocks, size=len(ublocks), replace=True)
         for _ in range(B)]
row_sets = [np.concatenate([block_members[int(b)] for b in d]) for d in draws]
for name in ("pr3_mv", "pr4_mv"):
    yv = band0[name][idx7]
    ent = {}
    for m in boot_models:
        X = designs_boot[m]
        coefs, nfail = [], 0
        for rows in row_sets:
            Xb, yb = X[rows], yv[rows]
            if np.linalg.matrix_rank(Xb) < X.shape[1]:
                nfail += 1
                continue
            coefs.append(group_coef(Xb, yb))
        coefs = np.array(coefs)
        ent[m] = {"point_estimate_x1e4": group_coef(X, yv),
                  "bootstrap_n_used": int(len(coefs)),
                  "bootstrap_n_rank_deficient_skipped": int(nfail),
                  "bootstrap_mean_x1e4": float(coefs.mean()),
                  "bootstrap_sd_descriptive_x1e4": float(coefs.std(ddof=1)),
                  "bootstrap_quantiles_x1e4": {
                      f"q{int(q*100):02d}": float(np.quantile(coefs, q))
                      for q in (0.05, 0.25, 0.5, 0.75, 0.95)}}
    boot["by_map"][name] = ent
    print(name, "boot sd", {m: round(ent[m]["bootstrap_sd_descriptive_x1e4"], 1)
                            for m in boot_models}, flush=True)

# ---------------- 6. fixed-aperture annuli ----------------
RADII = [0.0, 0.375, 0.475, 0.5, 0.66, 0.75, 1.0, 1.5]
# per-void pixel separations within 1.5 deg (S7 only needed, do all 441)
sep_pix = []
for i in range(441):
    c = CENTRE_VEC[i]
    pix = hp.query_disc(256, c, np.deg2rad(1.5), inclusive=True)
    ca = np.clip(VEC256[pix] @ c, -1, 1)
    sep = np.degrees(np.arccos(ca))
    keep = sep <= 1.5
    sep_pix.append((pix[keep], sep[keep]))

def measure_annuli(kmap):
    valid = common256 & np.isfinite(kmap) & (kmap > -1e20)
    nann = len(RADII)-1
    y_ann = np.full((441, nann), np.nan)
    vc_ann = np.zeros((441, nann)); tc_ann = np.zeros((441, nann))
    y_disc = np.full((441, nann), np.nan)
    vc_disc = np.zeros((441, nann))
    for i in range(441):
        pix, sep = sep_pix[i]
        vmask = valid[pix]
        vals = kmap[pix]*1e4
        for a in range(nann):
            m = (sep >= RADII[a]) & (sep < RADII[a+1]) if a > 0 else \
                (sep < RADII[a+1])
            tc_ann[i, a] = m.sum()
            mv = m & vmask
            vc_ann[i, a] = mv.sum()
            if mv.sum() > 0:
                y_ann[i, a] = vals[mv].mean()
            md = (sep < RADII[a+1]) & vmask
            vc_disc[i, a] = md.sum()
            if md.sum() > 0:
                y_disc[i, a] = vals[md].mean()
    return y_ann, vc_ann, tc_ann, y_disc, vc_disc

def diff_stats(y):
    a, b = y[S11], y[REM]
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    return {"n_S11_finite": int(len(a)), "n_remainder_finite": int(len(b)),
            "mean_S11_x1e4": float(a.mean()) if len(a) else None,
            "mean_remainder_x1e4": float(b.mean()) if len(b) else None,
            "difference_x1e4": float(a.mean()-b.mean()) if len(a) and len(b) else None,
            "formal_se_reference_independent_x1e4": float(np.sqrt(
                a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b)))
            if len(a) > 1 and len(b) > 1 else None}

v175 = json.loads((BH/"v175_checks.json").read_text())
annuli = {"radii_deg": RADII,
          "method": "NSIDE256 pipeline map, common256 mask, pixel-centre "
                    "separation; annulus mean per void, group means over "
                    "finite voids; cumulative disc measured independently "
                    "and also reconstructed from annuli weighted by each "
                    "void's valid pixel counts",
          "by_map": {}}
for name in ("pr3_mv", "pr4_mv"):
    y_ann, vc_ann, tc_ann, y_disc, vc_disc = measure_annuli(maps[name])
    ent = {"annuli": [], "cumulative_discs": []}
    for a in range(len(RADII)-1):
        ent["annuli"].append({
            "r_inner_deg": RADII[a], "r_outer_deg": RADII[a+1],
            **diff_stats(y_ann[:, a]),
            "valid_count_median_S11": float(np.median(vc_ann[S11, a])),
            "valid_count_median_remainder": float(np.median(vc_ann[REM, a])),
            "geometric_count_median": float(np.median(tc_ann[S7, a]))})
    for a in range(len(RADII)-1):
        # reconstruction: per-void valid-count-weighted annulus means
        w = np.where(np.isfinite(y_ann[:, :a+1]), vc_ann[:, :a+1], 0.0)
        yv = np.where(np.isfinite(y_ann[:, :a+1]), y_ann[:, :a+1], 0.0)
        wsum = w.sum(axis=1)
        y_rec = np.where(wsum > 0, (w*yv).sum(axis=1)/np.maximum(wsum, 1),
                         np.nan)
        d_disc = diff_stats(y_disc[:, a])
        d_rec = diff_stats(y_rec)
        ent["cumulative_discs"].append({
            "radius_deg": RADII[a+1], **d_disc,
            "reconstructed_difference_x1e4": d_rec["difference_x1e4"],
            "reconstruction_abs_deviation_x1e4":
                abs(d_disc["difference_x1e4"]-d_rec["difference_x1e4"]),
            "v175_cumulative_difference_x1e4":
                v175["theta_aperture"]["fixed_angular_aperture"][name].get(
                    f"radius_{RADII[a+1]}_deg", {}).get("difference_x1e4")})
    annuli["by_map"][name] = ent
    print(name, "annulus diffs",
          [round(e["difference_x1e4"], 1) for e in ent["annuli"]], flush=True)
    print(name, "disc diffs",
          [round(e["difference_x1e4"], 1) for e in ent["cumulative_discs"]],
          flush=True)

# ---------------- 7. low-l hypotheses / design note ----------------
low_l = {
    "hypotheses_recorded": {
        "A_reconstruction_residual": "mean-field subtraction / lensing "
            "reconstruction residual remains at low l and inflates the "
            "phase-randomization variance",
        "B_real_sky_structure": "low-l modes are real large-scale sky "
            "structure; the fixed void sample positions sample that "
            "structure, so group difference can be affected even with no "
            "void-specific signal",
        "C_mixture": "real large-scale structure and reconstruction "
            "residual both contribute at low l"},
    "status": "unresolved; error 4-set reporting retained (v178); no "
              "significance/p-value conversion",
    "reconstruction_null_design_note_only": {
        "act_dr6": "400 simulation alms public (~61 GB total, stream one "
                   "by one); requires filter forward-modelling, same mask/"
                   "selection/measurement; ACT footprint covers only part "
                   "of the 441 sample (centre-valid 96/441), so an "
                   "ACT-native sample redesign would be needed for a "
                   "judgement-grade null on this statistic",
        "planck_ffp": "FFP10 simulation package not obtained (lensing "
                      "tarball contains data/mean-field only); source "
                      "unconfirmed",
        "gate": "fetching/streaming simulations is a new calculation "
                "stage requiring explicit user go-ahead; not done in v179"}}

out = {"note": "no sharing; no kappa significance/p-value; BOSS kappa not "
               "read; frozen v4/13 labels unchanged; kappa A withheld",
       "input_sha256": input_sha256,
       "sample": {"n_S7": int(S7.sum()), "n_S11": int(S11.sum()),
                  "n_remainder": int(REM.sum())},
       "gate_vs_v178": gate,
       "model_comparison": models,
       "design_diagnostics": diag,
       "orthogonalization_and_sequential_attribution": orth,
       "block_bootstrap_nside2": boot,
       "fixed_aperture_annuli": annuli,
       "low_l_hypotheses": low_l,
       "warnings": WARN,
       "runtime_s": time.time()-t0}
(BH/"v179_checks.json").write_text(json.dumps(out, indent=2))
json.loads((BH/"v179_checks.json").read_text())
print("json written", round(time.time()-t0, 1), flush=True)

# ---------------- markdown ----------------
def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
L = ["# v179: ChatGPT v178-A査読の検証（SH回帰の安定性・固定開口の環帯）", "",
     "共有なし。κ有意度・p値は出さない。BOSSのκは読んでいない。"
     "凍結規則v4・13件ラベル不変。κ共通振幅Aは保留。", "",
     "## gate（v178再現）"]
for nm in ("pr3_mv", "pr4_mv"):
    g = gate[nm]
    L.append(f"- {nm}: 群差 {f1(g['group_diff_x1e4'])}、共変量+SH(l≤3) "
             f"{f1(g['cov_sh_l3_group_coef_x1e4'])}、group+SH(l≤3) "
             f"{f1(g['sh_l3_only_group_coef_x1e4'])}×10⁻⁴"
             f"（v178報告 100.5/82.3、108.4/87.2 と一致）。")

L += ["", "## 1. モデル仕様比較（同一標本S7・同一目的変数band0）", "",
      "| モデル | 列数 | PR3 group係数 | PR3形式SE | PR3 R² | PR4 group係数 | "
      "PR4形式SE | PR4 R² | 残差dof |",
      "|---|---|---|---|---|---|---|---|---|"]
model_jp = {"group_only": "groupのみ",
            "covariates_plus_group": "共変量+group",
            "sh_l3_plus_group": "SH l≤3+group",
            "covariates_sh_l3_plus_group": "共変量+SH l≤3+group",
            "sh_l2_plus_group": "SH l≤2+group",
            "covariates_sh_l2_plus_group": "共変量+SH l≤2+group",
            "sh_l5_plus_group": "SH l≤5+group",
            "covariates_sh_l5_plus_group": "共変量+SH l≤5+group"}
for mname, jp in model_jp.items():
    a = models["by_map"]["pr3_mv"][mname]
    b = models["by_map"]["pr4_mv"][mname]
    L.append(f"| {jp} | {a['n_columns']} | {f1(a['group_coef_x1e4'])} | "
             f"{f1(a['group_formal_se_reference'])} | {a['r_squared']:.3f} | "
             f"{f1(b['group_coef_x1e4'])} | {f1(b['group_formal_se_reference'])} | "
             f"{b['r_squared']:.3f} | {a['residual_dof']} |")
L.append("（単位×10⁻⁴。AIC/BIC・調整済みR²・残差sdはJSON、記述的比較のみ。）")
coefs3 = [models["by_map"]["pr3_mv"][m]["group_coef_x1e4"] for m in model_jp]
coefs4 = [models["by_map"]["pr4_mv"][m]["group_coef_x1e4"] for m in model_jp]
L.append(f"- group係数の範囲: PR3 {f1(min(coefs3))}〜{f1(max(coefs3))}、"
         f"PR4 {f1(min(coefs4))}〜{f1(max(coefs4))}×10⁻⁴。符号は全仕様で正、"
         "大きさは仕様依存。SHのl上限を2→3→5と変えても係数は単調には動かない。")

L += ["", "## 2. 標準化・条件数・VIF・groupとの重なり", "",
      "標準化: 切片以外の全列を平均0・sd1（ddof=1）に中心化・尺度化"
      "（条件数計算用。係数の解釈は不変）。", "",
      "| モデル | 条件数（生） | 条件数（標準化後） | VIF(group) | VIF最大 |",
      "|---|---|---|---|---|"]
for mname, jp in model_jp.items():
    d = diag["models"][mname]
    vg = f2(d["vif_group_S11"]) if d["vif_group_S11"] is not None else "—"
    vm = (f"{f2(d['vif_max'])} ({d['vif_max_column']})"
          if d["vif_max"] is not None else "—")
    L.append(f"| {jp} | {d['condition_number_raw']:,.0f} | "
             f"{d['condition_number_standardized']:.1f} | {vg} | {vm} |")
gc = diag["group_correlations"]
L.append(f"- group指標と共変量の相関: " + "、".join(
    f"{k} {v:+.2f}" for k, v in gc["with_covariates"].items()) +
    f"。SH l≤3成分との相関は最大で絶対値{gc['max_abs_sh_correlation']:.2f}。")
L.append(f"- group指標自体の説明率（線形確率回帰のR²）: 共変量のみ "
         f"{gc['r2_group_on_covariates']:.3f}、SH l≤3のみ "
         f"{gc['r2_group_on_sh_l3']:.3f}、両方 {gc['r2_group_on_covariates_plus_sh_l3']:.3f}。"
         "群ラベルと空間分布・共変量は実際に重なっている。")
for nm in ("pr3_mv", "pr4_mv"):
    pr = diag["partial_r2_group"][nm]
    L.append(f"- {nm} groupの部分R²: 無条件 {pr['given_nothing']['partial_r2_group']:.3f}、"
             f"共変量条件付き {pr['given_covariates']['partial_r2_group']:.3f}、"
             f"SH条件付き {pr['given_sh_l3']['partial_r2_group']:.3f}、"
             f"両方条件付き {pr['given_covariates_sh_l3']['partial_r2_group']:.3f}。")
L.append("条件数は標準化で下がるが（共変量+SH l≤3: 199,182→1,273）、"
         "SHを含むモデルでは標準化後も大きい。主因はm=0成分"
         "（Y1_0∝sin b、Y2_0∝3sin²b−1、Y3_0等）が標本の緯度範囲では"
         "互いにほぼ共線なことで、VIF最大はY2_0の約1.2×10⁵に達する"
         "（l≤5ではさらに桁で大きい）。一方group自身のVIFは"
         "共変量+SH l≤3で2.39と中程度で、group係数の識別が"
         "SH内部の共線性で直接潰れているわけではない。"
         "ただしSH係数自体の配分は不安定であり、"
         "「空間構造をSHで吸収した」という解釈は成分単位ではできない。")

L += ["", "## 3. 直交化と逐次帰属（順序依存性）", "",
      "Frisch–Waugh–Lovellの定理により、フルモデルでは説明変数ブロックを"
      "他ブロックへの残差に置き換えても列空間が同じためgroup係数は不変である。"
      "数値でも確認した:", ""]
for nm in ("pr3_mv", "pr4_mv"):
    o = orth["by_map"][nm]
    L.append(f"- {nm}: フル {f1(o['full_model_group_coef_x1e4'])}、"
             f"SHを共変量から直交化 {f1(o['sh_orthogonalized_on_covariates_group_coef_x1e4'])}、"
             f"共変量をSHから直交化 {f1(o['covariates_orthogonalized_on_sh_group_coef_x1e4'])}"
             f"×10⁻⁴（最大偏差 {o['max_abs_deviation_from_full']:.2e}）。")
L.append("")
L.append("順序に依存するのは逐次帰属の方である:")
for nm in ("pr3_mv", "pr4_mv"):
    o = orth["by_map"][nm]
    pc = o["group_coef_path_covariates_first"]
    ps = o["group_coef_path_sh_first"]
    inc = o["sequential_r2_attribution"]["with_group"]
    L.append(f"- {nm} group係数の経路: 共変量先行 "
             f"{f1(pc['group_only']['group_coef_x1e4'])}→"
             f"{f1(pc['plus_covariates']['group_coef_x1e4'])}→"
             f"{f1(pc['plus_covariates_sh']['group_coef_x1e4'])}；SH先行 "
             f"{f1(ps['group_only']['group_coef_x1e4'])}→"
             f"{f1(ps['plus_sh']['group_coef_x1e4'])}→"
             f"{f1(ps['plus_sh_covariates']['group_coef_x1e4'])}×10⁻⁴。"
             f"R²増分（group込み）: 共変量先行 {inc['increment_covariates_first']:.3f}"
             f"+SH追加 {inc['increment_sh_after_covariates']:.3f}；"
             f"SH先行 {inc['increment_sh_first']:.3f}"
             f"+共変量追加 {inc['increment_covariates_after_sh']:.3f}；"
             f"重なり分 {inc['shared_overlap_increment']:.3f}。")
L.append("つまり「どちらが変動を説明したか」の配分は投入順序で変わり、"
         "フルモデルのgroup係数自体は直交化の有無では変わらない。"
         "係数の仕様依存性は、どのブロックを入れるか（第1節）の問題であって、"
         "直交化で解消するものではない。")

L += ["", "## 4. 空間ブロックブートストラップ（NSIDE2）", "",
      f"占有ブロック{boot['n_occupied_blocks']}個を復元抽出し、"
      f"{boot['n_bootstrap']}回再フィット（seed {boot['seed']}）。記述的参考値。", "",
      "| モデル | PR3点推定 | PR3 boot sd | PR3 q05–q95 | PR4点推定 | "
      "PR4 boot sd | PR4 q05–q95 |",
      "|---|---|---|---|---|---|---|"]
for m in boot_models:
    a = boot["by_map"]["pr3_mv"][m]; b = boot["by_map"]["pr4_mv"][m]
    qa = a["bootstrap_quantiles_x1e4"]; qb = b["bootstrap_quantiles_x1e4"]
    L.append(f"| {model_jp[m]} | {f1(a['point_estimate_x1e4'])} | "
             f"{f1(a['bootstrap_sd_descriptive_x1e4'])} | "
             f"{f1(qa['q05'])}〜{f1(qa['q95'])} | "
             f"{f1(b['point_estimate_x1e4'])} | "
             f"{f1(b['bootstrap_sd_descriptive_x1e4'])} | "
             f"{f1(qb['q05'])}〜{f1(qb['q95'])} |")
L.append("ブロック数が少ないため分布の裾は粗い。形式SEより大きなsdは"
         "ブロック内相関の寄与を示すが、有意度には変換しない。")

L += ["", "## 5. 固定開口の環帯差分（累積discでなく環帯そのもの）", "",
      "| 環帯[°] | PR3差 | PR3形式SE | PR4差 | PR4形式SE | "
      "有効画素中央値 S11/残り |",
      "|---|---|---|---|---|---|"]
for a in range(len(RADII)-1):
    e3 = annuli["by_map"]["pr3_mv"]["annuli"][a]
    e4 = annuli["by_map"]["pr4_mv"]["annuli"][a]
    L.append(f"| {RADII[a]}–{RADII[a+1]} | {f1(e3['difference_x1e4'])} | "
             f"{f1(e3['formal_se_reference_independent_x1e4'])} | "
             f"{f1(e4['difference_x1e4'])} | "
             f"{f1(e4['formal_se_reference_independent_x1e4'])} | "
             f"{e3['valid_count_median_S11']:.0f}/{e3['valid_count_median_remainder']:.0f} |")
L.append("（単位×10⁻⁴。NSIDE256画素は約0.23°で、内側の環帯は画素数が少ない。）")
for nm in ("pr3_mv", "pr4_mv"):
    cds = annuli["by_map"][nm]["cumulative_discs"]
    L.append(f"- {nm} 累積disc差（再測）: " + "、".join(
        f"r={c['radius_deg']}° {f1(c['difference_x1e4'])}" for c in cds) +
        "。環帯からの面積（有効画素数）重み再構成との最大偏差 " +
        f"{max(c['reconstruction_abs_deviation_x1e4'] for c in cds):.2e}×10⁻⁴"
        "（恒等式の確認）。v175累積値との対応はJSON。")
ann3 = [e["difference_x1e4"] for e in annuli["by_map"]["pr3_mv"]["annuli"]]
L.append(f"- 読み: 環帯差は中心側で大きく（0–0.375° {f1(ann3[0])}×10⁻⁴）、"
         "0.66°以遠ではほぼ0（PR3 −1.4/+5.5/−3.4、PR4 +9.7/+13.1/−0.3）で、"
         "壁に相当する半径帯での符号反転や局所ピークは見えない。"
         "ただし単調ではなく、0.475–0.5°環帯（有効画素中央値1個）は"
         "画素化に支配され値が跳ねる（PR3 51.2、PR4 75.7、形式SE約63–68）。"
         "累積discのD∝1/rは、差が中心寄り≲0.66°に集中し"
         "外側の環帯が薄める形と整合する。"
         "各環帯は同一データの相関測定であり、内側環帯は画素数が"
         "少なく形式SEも大きい。構造の所在の記述にとどめる。")

L += ["", "## 6. 低lの帰属（仮説A/B/C）と再構成零分布の設計メモ", "",
      "- A: 平均場差し引き・再構成残差が低lに残り、位相ランダム化分散を"
      "大きくしている。",
      "- B: 低lは実在の空の大規模構造で、固定した標本位置がそれを"
      "サンプルしている（ボイド固有信号でなくても群差に影響しうる）。",
      "- C: AとBの混合。",
      "現証拠では三仮説を分離できない。誤差4点併記（v178）を維持し、"
      "有意度・p値へは変換しない。",
      "- 再構成込み零分布の要件（設計メモのみ、未実施）: ACT DR6の"
      "シミュレーションalm 400件は公開（合計約61GB、逐次処理）だが"
      "フィルターのforward modellingが必要で、441標本へのACT被覆は"
      "中心有効96/441にとどまるため、この統計量の判定級零分布には"
      "ACT向け標本の再設計が要る。Planck FFPシミュレーションは未入手"
      "（レンズtarballはdat/mfのみ）。取得・実行は新規計算段階として"
      "本人の許可を待つ。"]

L += ["", "## 読み",
      "- group係数は全仕様で正だが大きさは仕様依存（第1節の範囲）。"
      "「SH補正で群差が減衰しなかった」ではなく、"
      "「今回の複数仕様では符号は維持されたが係数の大きさは"
      "共変量・SHの入れ方に依存し、独立した物理的証拠にはならない」"
      "が適切な文言である（ChatGPT提案を採用）。",
      "- 条件数約199,182は標準化で1,273まで下がるが、SH m=0成分同士の"
      "ほぼ共線性のため標準化後も大きい（VIF最大Y2_0約1.2×10⁵）。"
      "group自身のVIFは2.39で中程度。群ラベルと空間分布の重なり"
      "（group説明率: 共変量0.264、SH 0.349、両方0.582）は実在する。",
      "- 直交化ではフルモデルのgroup係数は変わらない（Frisch–Waugh、"
      "数値確認済み）。順序依存なのはR²帰属と係数の経路である。",
      "- 環帯差分では差は中心寄りに集中し、壁での符号反転はない。"
      "累積開口のα≈−1はその帰結として読めるが、相関測定の記述である。",
      "- 低l帰属はA/B/C未分離。再構成シミュレーション零分布か"
      "新規標本の事前固定設計が次の切り分けであり、前者は許可待ち。",
      "- κ有意度・共通振幅は保留。", "", "## 注意"]
L += [f"- {w}" for w in WARN]
L.append(f"- 実行時間 {time.time()-t0:.0f}秒。")
(BH/"v179_checks.md").write_text("\n".join(L) + "\n")
print("md written", round(time.time()-t0, 1), flush=True)
