#!/usr/bin/env python3
"""v177: ChatGPT v175-A review verification.

Hypothesis under test: the S11-remainder innermost-band (band0) group
difference (~101.5e-4 PR3) may arise from sample selection x large-scale
kappa structure / sky position, not void physics.

No sharing/upload. No kappa significance / p-value claims (all
distributions descriptive only; multiplicity uncorrected; S7/S11 are
adaptive exploratory samples, not pre-registered). Frozen rules v4 and
13 labels unchanged. BOSS kappa NOT read.

Definitions fixed before running (reuse v173/v175):
- Sample S7=244 / S11=120 / remainder=124 exactly as v170/v172/v173,
  common256 mask (ud_grade mask2048 >=0.99 for PR3 and PR4, finite).
- Pipeline map: alm(dat-mf) truncated lmax1024 -> alm2map NSIDE512 ->
  0.5deg FWHM smoothing (lmax1535) -> ud_grade NSIDE256.
- Band0 = disc radius 0.125*theta, pixel-centre assignment, mean over
  common256-valid pixels. All kappa values reported x1e4.
- Large-scale maps: alm(dat-mf,lmax1024) x Gaussian beam window of total
  FWHM 2/5/10 deg -> alm2map512 -> ud256 (harmonic smoothing; validated
  against map-space smoothing pipeline on the real maps, difference
  reported). High-pass = pipeline256 - large-scale256.
- Phase-randomized sims: |alm| preserved per mode (lmax1024, dat-mf),
  random phases for m>0, random sign for m=0 (l>=2; l<2 kept), beam
  window 0.5deg -> alm2map512 -> ud256 -> same common256 band0 pixel
  lists at fixed S7 positions/groups. PR3 200 realisations seed
  20261218, PR4 100 seed 20261219. Descriptive only: sims contain no
  reconstruction mean-field / mask-coupled noise; the preserved |alm|
  spectrum includes signal+noise+mean-field-subtracted structure.
- Other-void decomposition: flat-sky Gaussian-convolved LOS template
  (v175 self operator, extended radial grid) evaluated at actual valid
  band0 pixel offsets for every neighbour; categories by angular
  separation / neighbour theta, |dz|, 3D comoving separation (catalogue
  xyz, Mpc/h). Category sums validated against v175 other component
  (total simultaneous injection minus flat-sky self).
"""
import hashlib, json, time
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.cosmology import Planck18
from scipy.spatial import cKDTree
from scipy.special import i0e, sph_harm_y
from scipy.stats import ks_2samp

t0 = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
H = 0.674
WARN = [
    "formal SEs assume independent voids; spatial overlap/correlation not included",
    "S7/S11 are adaptive exploratory samples, not pre-registered; multiplicity uncorrected; no significance or p-value claimed",
    "large-scale component estimated from the same map (includes signal and noise); high-pass subtraction can remove real signal as well as background",
    "phase-randomized sims preserve |alm| of dat-mf (signal+noise+mean-field-subtracted structure) and contain no reconstruction mean-field or mask-coupled noise; not a reconstruction simulation null",
    "spatial fixed-effect / harmonic regressions are descriptive adjustments; overfitting and group-block collinearity possible, see reported rank/dof",
    "matched-pair balance must be checked before reading paired differences as adjusted evidence",
    "other-void decomposition assumes the v173 template shape/amplitude (A=1); category split is template-dependent",
    "PR4 here is 2018-like (NPIPE) MV, not noise-independent of PR3 and not the main GMV product",
    "BOSS kappa not read; frozen rules v4 and 13 labels unchanged",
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

def smd(va, vb):
    va = np.asarray(va, float); vb = np.asarray(vb, float)
    pooled = np.sqrt((va.var(ddof=1) + vb.var(ddof=1)) / 2)
    return float((va.mean() - vb.mean()) / pooled) if pooled > 0 else None

def ols(X, yv, names, group_index=1):
    X = np.asarray(X, float); yv = np.asarray(yv, float)
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    rank = int(np.linalg.matrix_rank(X))
    dof = len(yv) - rank
    s2 = float(resid @ resid / dof) if dof > 0 else float("nan")
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    ss_tot = float(((yv - yv.mean())**2).sum())
    return {"n": int(len(yv)), "n_columns": int(X.shape[1]), "rank": rank,
            "residual_dof": int(dof),
            "coefficients": {n: float(b) for n, b in zip(names, beta)},
            "formal_se_reference": {n: float(s) for n, s in zip(names, se)},
            "group_coef_x1e4": float(beta[group_index]),
            "group_formal_se_reference": float(se[group_index]),
            "group_coef_over_formal_se_descriptive":
                float(beta[group_index]/se[group_index]) if se[group_index] > 0 else None,
            "r_squared": 1 - float(resid @ resid)/ss_tot,
            "residual_sd_x1e4": float(np.sqrt(s2))}

# ---------------- voids (441, as v173/v175) ----------------
vraw = np.loadtxt(DATA/"V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_gal = SkyCoord(ra=vraw[:, 4]*u.deg, dec=vraw[:, 5]*u.deg).galactic
sel = (vraw[:, 3] > 0.02) & (vraw[:, 3] < 0.114) & (vraw[:, 6] >= 12.0) \
    & (np.abs(v_gal.b.deg) > 20.0)
assert sel.sum() == 441
lon, lat = v_gal.l.deg[sel], v_gal.b.deg[sel]
ra_v, dec_v = vraw[sel, 4], vraw[sel, 5]
zz, r_n = vraw[sel, 3], vraw[sel, 6]
xyz = vraw[sel, 0:3]  # Mpc/h (v171/v172)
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

def beamwin256(alm1024, fwhm_deg):
    bl = hp.gauss_beam(np.deg2rad(fwhm_deg), lmax=1024)
    return hp.ud_grade(hp.alm2map(alm1024 * bl[LS1024], 512), 256)

def smooth_ud256(m512):
    return hp.ud_grade(hp.smoothing(m512, fwhm=np.deg2rad(0.5), lmax=1535), 256)

# ---------------- input files / hashes ----------------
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
}
input_sha256 = {k: {"path": str(p), "sha256": sha256(p)} for k, p in input_files.items()}
print("hashes done", round(time.time()-t0, 1), flush=True)

pr3_m2048 = hp.read_map(input_files["pr3_mask2048"]).astype(float)
pr4_m2048 = hp.read_map(input_files["pr4_mask2048"]).astype(float)
common256 = (hp.ud_grade(pr3_m2048, 256) >= 0.99) & (hp.ud_grade(pr4_m2048, 256) >= 0.99)
VEC256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
VEC512 = np.array(hp.pix2vec(512, np.arange(hp.nside2npix(512)))).T

EDGES11 = np.array([0, .125, .25, .375, .5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0])
common2048 = (pr3_m2048 > 0.5) & (pr4_m2048 > 0.5)
tree = cKDTree(np.array(hp.pix2vec(2048, np.where(~common2048)[0])).T)
chord, _ = tree.query(VEC256, workers=1)
dist_deg = np.degrees(2*np.arcsin(np.clip(chord/2, 0, 1))); del tree, chord
tree2 = cKDTree(VEC256[~common256])
chord2, _ = tree2.query(VEC256, workers=1)
dist_unified = np.degrees(2*np.arcsin(np.clip(chord2/2, 0, 1))); del tree2, chord2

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
print("sample gate ok", round(time.time()-t0, 1), flush=True)

# band0 valid pixel lists (fixed; reused for real maps, sims, injection)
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
            v = kmap[p]
            v = v[np.isfinite(v) & (v > -1e20)]
            if len(v): y[i] = v.mean()*1e4
    return y

def group_entry(y):
    return {"group_mean_x1e4": {g: stats(y[m]) for g, m in groups.items()},
            "S11_minus_remainder": diff_entry(y, S11, REM)}

# ---------------- maps + gate ----------------
alm1024 = {}; maps = {}; band0 = {}
for name, dk, mk in (("pr3_mv", "pr3_mv_dat_klm", "pr3_mv_mf_klm"),
                     ("pr4_mv", "pr4_mv_dat_klm", "pr4_mv_mf_klm")):
    alm = (hp.read_alm(input_files[dk]).astype(np.complex128)
           - hp.read_alm(input_files[mk]).astype(np.complex128))
    alm1024[name] = trunc_alm(alm, 1024)
    maps[name] = pipeline256(alm)
    band0[name] = measure_band0(maps[name])
    print("map", name, round(time.time()-t0, 1), flush=True)

gate = {}
for name, exp in (("pr3_mv", (196.7, 248.2, 146.7)), ("pr4_mv", (187.0, 236.7, 139.0))):
    got = [float(np.nanmean(band0[name][m])) for m in (S7, S11, REM)]
    gate[name] = {"got_S7_S11_remainder_x1e4": got, "v173_rounded": list(exp),
                  "max_abs_diff_vs_rounded": float(np.max(np.abs(np.array(got)-exp))),
                  "S11_minus_remainder": diff_entry(band0[name], S11, REM)}
y3, y4 = band0["pr3_mv"], band0["pr4_mv"]
print("gate", gate["pr3_mv"]["got_S7_S11_remainder_x1e4"],
      gate["pr4_mv"]["got_S7_S11_remainder_x1e4"], flush=True)

# beam-window vs pipeline validation (0.5deg)
beamval = {}
for name in ("pr3_mv", "pr4_mv"):
    kb = beamwin256(alm1024[name], 0.5)
    yb = measure_band0(kb)
    beamval[name] = {
        "map_rms_diff_x1e4": float(np.sqrt(np.mean((maps[name]-kb)**2))*1e4),
        "map_rms_pipeline_x1e4": float(np.sqrt(np.mean(maps[name]**2))*1e4),
        "band0_group_diff_pipeline_x1e4": diff_entry(band0[name], S11, REM)["difference_x1e4"],
        "band0_group_diff_beamwin_x1e4": diff_entry(yb, S11, REM)["difference_x1e4"],
        "band0_per_void_max_abs_diff_S7_x1e4":
            float(np.nanmax(np.abs(band0[name][S7]-yb[S7])))}
print("beam validation", beamval, flush=True)

# ---------------- 2. spatial distribution ----------------
def ang_sep_deg(vec_a, vec_b):
    return np.degrees(np.arccos(np.clip(vec_a @ vec_b.T, -1, 1)))

spatial = {"variables": {}}
var_defs = {"ra_deg": ra_v, "dec_deg": dec_v, "gal_l_deg": lon, "gal_b_deg": lat,
            "abs_b_deg": np.abs(lat), "z": zz, "theta_deg": TH,
            "boundary_distance_unified256_deg": bdist,
            "radius_Mpc_per_h": r_n, "dc_Mpc_per_h": dc_n}
for vn, v in var_defs.items():
    spatial["variables"][vn] = {
        "S11": stats(v[S11]), "remainder": stats(v[REM]),
        "standardized_mean_difference_S11_minus_remainder": smd(v[S11], v[REM]),
        "ks_statistic_descriptive": float(ks_2samp(v[S11], v[REM]).statistic)}
# unit-vector components (wrap-free position balance)
for j, cn in enumerate(("unit_x", "unit_y", "unit_z")):
    v = CENTRE_VEC[:, j]
    spatial["variables"][cn] = {
        "S11": stats(v[S11]), "remainder": stats(v[REM]),
        "standardized_mean_difference_S11_minus_remainder": smd(v[S11], v[REM]),
        "ks_statistic_descriptive": float(ks_2samp(v[S11], v[REM]).statistic)}
for ns in (1, 2):
    pix = hp.ang2pix(ns, np.deg2rad(90-lat), np.deg2rad(lon))
    occ = {}
    for p in sorted(set(pix[S7].tolist())):
        occ[str(int(p))] = {"n_S7": int(((pix == p) & S7).sum()),
                            "n_S11": int(((pix == p) & S11).sum()),
                            "n_remainder": int(((pix == p) & REM).sum())}
    both = sum(1 for v in occ.values() if v["n_S11"] > 0 and v["n_remainder"] > 0)
    spatial[f"healpix_nside{ns}_occupancy"] = {
        "n_blocks_total": int(hp.nside2npix(ns)), "n_blocks_occupied_S7": len(occ),
        "n_blocks_with_both_groups": int(both),
        "n_blocks_S11_only": int(sum(1 for v in occ.values()
                                     if v["n_S11"] > 0 and v["n_remainder"] == 0)),
        "n_blocks_remainder_only": int(sum(1 for v in occ.values()
                                           if v["n_remainder"] > 0 and v["n_S11"] == 0)),
        "blocks": occ}
# nearest-neighbour separations
def nn_sep(mask_a, mask_b, exclude_self=False):
    va, vb = CENTRE_VEC[mask_a], CENTRE_VEC[mask_b]
    d = ang_sep_deg(va, vb)
    if exclude_self:
        np.fill_diagonal(d, np.inf)
    return d.min(axis=1)
spatial["nearest_neighbour_separation_deg"] = {
    "S11_to_remainder": stats(nn_sep(S11, REM)),
    "remainder_to_S11": stats(nn_sep(REM, S11)),
    "S11_to_S11_excl_self": stats(nn_sep(S11, S11, True)),
    "remainder_to_remainder_excl_self": stats(nn_sep(REM, REM, True)),
    "S7_to_S7_excl_self": stats(nn_sep(S7, S7, True))}
print("spatial done", round(time.time()-t0, 1), flush=True)

# ---------------- 3. large-scale decomposition ----------------
cov_base = np.column_stack([np.ones(len(idx7)), grp, TH[idx7], zz[idx7],
                            np.abs(lat[idx7]), bdist[idx7]])
cov_names = ["const", "group_S11", "theta_deg", "z", "abs_b_deg", "bdist_deg"]
base_reg = {nm: ols(cov_base, band0[nm][idx7], cov_names)
            for nm in ("pr3_mv", "pr4_mv")}
largescale = {"method": "alm(dat-mf,lmax1024) x Gaussian beam window total "
                        "FWHM -> alm2map512 -> ud256; high-pass = pipeline256 "
                        "- large-scale256; centre value = map at centre pixel; "
                        "disc value = band0 measurement of large-scale map",
              "beam_window_validation_0p5deg": beamval,
              "covariate_regression_reference_v175": base_reg,
              "by_map": {}}
for name in ("pr3_mv", "pr4_mv"):
    ent = {}
    for fwhm in (2.0, 5.0, 10.0):
        kls = beamwin256(alm1024[name], fwhm)
        y_ls_disc = measure_band0(kls)
        y_ls_centre = kls[centre_pix]*1e4
        y_hp = measure_band0(maps[name] - kls)
        reg_c = ols(np.column_stack([cov_base, y_ls_centre[idx7]]),
                    band0[name][idx7], cov_names + ["largescale_centre_x1e4"])
        reg_d = ols(np.column_stack([cov_base, y_ls_disc[idx7]]),
                    band0[name][idx7], cov_names + ["largescale_disc_x1e4"])
        reg_g = ols(np.column_stack([np.ones(len(idx7)), grp, y_ls_centre[idx7]]),
                    band0[name][idx7], ["const", "group_S11", "largescale_centre_x1e4"])
        ent[f"fwhm_{fwhm:g}deg"] = {
            "largescale_disc_band0": group_entry(y_ls_disc),
            "largescale_centre_value": group_entry(y_ls_centre),
            "highpass_band0": group_entry(y_hp),
            "regression_group_plus_covariates_plus_largescale_centre": reg_c,
            "regression_group_plus_covariates_plus_largescale_disc": reg_d,
            "regression_group_plus_largescale_centre_only": reg_g,
            "corr_band0_vs_largescale_centre_S7":
                float(np.corrcoef(band0[name][idx7], y_ls_centre[idx7])[0, 1]),
            "corr_band0_vs_largescale_disc_S7":
                float(np.corrcoef(band0[name][idx7], y_ls_disc[idx7])[0, 1])}
    largescale["by_map"][name] = ent
    print("largescale", name, round(time.time()-t0, 1), flush=True)

# ---------------- 4. spatial-basis regression ----------------
def real_sh_basis(lmax, lon_deg, lat_deg):
    """Real spherical harmonics l=1..lmax at centres (no constant)."""
    phi = np.deg2rad(lon_deg)          # azimuth
    theta = np.deg2rad(90 - lat_deg)   # polar
    cols, names = [], []
    for l in range(1, lmax+1):
        for m in range(-l, l+1):
            Y = sph_harm_y(l, abs(m), phi, theta)
            if m < 0:
                cols.append(np.sqrt(2)*Y.imag); names.append(f"Y{l}_{m}_sin")
            elif m == 0:
                cols.append(Y.real); names.append(f"Y{l}_0")
            else:
                cols.append(np.sqrt(2)*Y.real); names.append(f"Y{l}_{m}_cos")
    return np.column_stack(cols), names

spatial_reg = {"reference_covariate_only": base_reg, "by_map": {}}
# (a) l/b linear+quadratic (l centred, scaled by 10deg for conditioning)
lc = (lon[idx7] - np.median(lon[idx7]))/10.0
bc = lat[idx7]/10.0
X_lb = np.column_stack([lc, bc, lc**2, lc*bc, bc**2])
names_lb = ["l_c10", "b10", "l_c10_sq", "l_c10_b10", "b10_sq"]
# (b) SH l<=3
X_sh, names_sh = real_sh_basis(3, lon[idx7], lat[idx7])
for name in ("pr3_mv", "pr4_mv"):
    yv = band0[name][idx7]
    ent = {}
    ent["covariates_plus_lb_linear_quadratic"] = ols(
        np.column_stack([cov_base, X_lb]), yv, cov_names + names_lb)
    ent["group_plus_lb_linear_quadratic_no_covariates"] = ols(
        np.column_stack([np.ones(len(idx7)), grp, X_lb]), yv,
        ["const", "group_S11"] + names_lb)
    ent["covariates_plus_sh_l_le_3"] = ols(
        np.column_stack([cov_base, X_sh]), yv, cov_names + names_sh)
    ent["group_plus_sh_l_le_3_no_covariates"] = ols(
        np.column_stack([np.ones(len(idx7)), grp, X_sh]), yv,
        ["const", "group_S11"] + names_sh)
    # (c) block fixed effects
    for ns in (1, 2):
        pix = hp.ang2pix(ns, np.deg2rad(90-lat[idx7]), np.deg2rad(lon[idx7]))
        blocks = sorted(set(pix.tolist()))
        D = np.column_stack([(pix == b).astype(float) for b in blocks])
        dnames = [f"block{ns}_{b}" for b in blocks]
        n_both = sum(1 for b in blocks
                     if ((pix == b) & (grp == 1)).any() and ((pix == b) & (grp == 0)).any())
        ent[f"covariates_plus_healpix_nside{ns}_fixed_effects"] = {
            "n_blocks_occupied": len(blocks), "n_blocks_both_groups": int(n_both),
            "note": "block dummies replace const (covariate design without const); "
                    "group identified from within-block variation only",
            "fit": ols(np.column_stack([D, grp, TH[idx7], zz[idx7],
                                        np.abs(lat[idx7]), bdist[idx7]]),
                       yv, dnames + ["group_S11", "theta_deg", "z",
                                     "abs_b_deg", "bdist_deg"],
                       group_index=len(blocks))}
        ent[f"group_plus_healpix_nside{ns}_fixed_effects_no_covariates"] = {
            "n_blocks_occupied": len(blocks), "n_blocks_both_groups": int(n_both),
            "fit": ols(np.column_stack([D, grp]), yv, dnames + ["group_S11"],
                       group_index=len(blocks))}
    spatial_reg["by_map"][name] = ent
print("spatial regression done", round(time.time()-t0, 1), flush=True)

# ---------------- 5. local-pair comparison ----------------
i11 = np.where(S11)[0]; irem = np.where(REM)[0]
SEP = ang_sep_deg(CENTRE_VEC[i11], CENTRE_VEC[irem])  # 120 x 124 deg
bal_vars = {"theta_deg": TH, "z": zz, "abs_b_deg": np.abs(lat),
            "boundary_distance_unified256_deg": bdist,
            "gal_l_deg": lon, "gal_b_deg": lat, "ra_deg": ra_v, "dec_deg": dec_v}
for j, cn in enumerate(("unit_x", "unit_y", "unit_z")):
    bal_vars[cn] = CENTRE_VEC[:, j]

def balance(sel_a, sel_b):
    return {cn: {"mean_S11": float(v[sel_a].mean()),
                 "mean_remainder": float(v[sel_b].mean()),
                 "standardized_mean_difference": smd(v[sel_a], v[sel_b])}
            for cn, v in bal_vars.items()}

def greedy_pairs(cost):
    order = np.argsort(cost, axis=None)
    used_a, used_b, pairs = set(), set(), []
    for flat in order:
        a, b = divmod(int(flat), cost.shape[1])
        if a in used_a or b in used_b: continue
        used_a.add(a); used_b.add(b); pairs.append((a, b))
        if len(pairs) == min(cost.shape): break
    return np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])

sd_th, sd_z = TH[idx7].std(ddof=1), zz[idx7].std(ddof=1)
cost_pos = SEP.copy()
cost_pos_thz = np.sqrt((SEP/5.0)**2
                       + ((TH[i11][:, None]-TH[irem][None, :])/sd_th)**2
                       + ((zz[i11][:, None]-zz[irem][None, :])/sd_z)**2)
local_pairs = {"method": "global greedy NN without replacement; position-only "
                         "cost = angular separation deg; position+theta/z cost "
                         "= sqrt((sep/5deg)^2 + (dtheta/sd_theta)^2 + (dz/sd_z)^2)",
               "balance_before": balance(i11, irem), "variants": {}}
for vlab, cost in (("position_only", cost_pos),
                   ("position_theta_z", cost_pos_thz)):
    pa, pb = greedy_pairs(cost)
    seps = SEP[pa, pb]
    bal_after = balance(i11[pa], irem[pb])
    ent = {"n_pairs": int(len(pa)),
           "pair_separation_deg": stats(seps),
           "balance_after": bal_after,
           "balance_improved_abs_smd": {
               cn: bool(abs(bal_after[cn]["standardized_mean_difference"])
                        < abs(local_pairs["balance_before"][cn]
                              ["standardized_mean_difference"]))
               for cn in bal_vars},
           "by_map": {}}
    for nm, y in (("pr3_mv", y3), ("pr4_mv", y4)):
        pdiff = y[i11[pa]] - y[irem[pb]]
        bins = []
        for lo, hi in ((0, 5), (5, 10), (10, 20), (20, np.inf)):
            m = (seps >= lo) & (seps < hi)
            bins.append({"separation_deg_range": [lo, None if np.isinf(hi) else hi],
                         "n_pairs": int(m.sum()),
                         "paired_difference_x1e4": stats(pdiff[m]) if m.sum() else None})
        ent["by_map"][nm] = {
            "paired_difference_x1e4": stats(pdiff),
            "mean_paired_difference_x1e4": float(pdiff.mean()),
            "median_paired_difference_x1e4": float(np.median(pdiff)),
            "formal_se_reference_paired":
                float(pdiff.std(ddof=1)/np.sqrt(len(pdiff))),
            "by_separation_bin": bins,
            "corr_paired_difference_vs_separation":
                float(np.corrcoef(seps, pdiff)[0, 1])}
    local_pairs["variants"][vlab] = ent
print("local pairs done", round(time.time()-t0, 1), flush=True)

# ---------------- 6. phase-randomized sims ----------------
def phase_randomized(alm, rng):
    out = alm.copy()
    m_pos = (MS1024 > 0) & (LS1024 >= 2)
    phases = rng.uniform(0, 2*np.pi, m_pos.sum())
    out[m_pos] = np.abs(alm[m_pos]) * np.exp(1j*phases)
    m_zero = (MS1024 == 0) & (LS1024 >= 2)
    signs = rng.choice([-1.0, 1.0], size=m_zero.sum())
    out[m_zero] = np.abs(alm[m_zero]) * signs  # a_l0 real
    return out

sims = {"method": "phase-randomized dat-mf alm (lmax1024): |alm| preserved "
                  "per mode, random phases m>0, random sign m=0, l>=2; l<2 "
                  "kept; beam window 0.5deg FWHM -> alm2map512 -> ud256; "
                  "same common256 band0 pixel lists, fixed S7 positions/groups",
        "by_map": {}}
for name, nsim, seed in (("pr3_mv", 200, 20261218), ("pr4_mv", 100, 20261219)):
    rng = np.random.default_rng(seed)
    alm = alm1024[name]
    diffs = np.empty(nsim); mean11 = np.empty(nsim); meanrem = np.empty(nsim)
    pervoid_sd = np.empty(nsim); map_sd = np.empty(nsim)
    for s in range(nsim):
        k = beamwin256(phase_randomized(alm, rng), 0.5)
        y = measure_band0(k)
        diffs[s] = np.nanmean(y[S11]) - np.nanmean(y[REM])
        mean11[s] = np.nanmean(y[S11]); meanrem[s] = np.nanmean(y[REM])
        pervoid_sd[s] = np.nanstd(y[idx7], ddof=1)
        map_sd[s] = k[common256].std()*1e4
    obs = diff_entry(band0[name], S11, REM)["difference_x1e4"]
    sims["by_map"][name] = {
        "n_realisations": nsim, "seed": seed,
        "observed_difference_x1e4": obs,
        "sim_difference_x1e4": stats(diffs),
        "sim_group_mean_S11_x1e4": stats(mean11),
        "sim_group_mean_remainder_x1e4": stats(meanrem),
        "fraction_abs_sim_diff_ge_abs_observed_descriptive":
            float(np.mean(np.abs(diffs) >= abs(obs))),
        "observed_rank_among_sims_descriptive":
            int((diffs < obs).sum()),
        "per_void_band0_sd_S7_x1e4": {"real": float(np.nanstd(band0[name][idx7], ddof=1)),
                                      "sim": stats(pervoid_sd)},
        "map_sd_common256_x1e4": {"real_pipeline": float(maps[name][common256].std()*1e4),
                                  "sim": stats(map_sd)},
        "note": "descriptive distribution only; not a p-value or significance; "
                "sims lack reconstruction mean-field/mask-coupled noise"}
    print("sims", name, nsim, "sd", float(diffs.std(ddof=1)),
          round(time.time()-t0, 1), flush=True)

# analytic l-decomposition of phase-randomization variance:
# diff = 1e4 * sum_pix w_pix kappa_pix (NSIDE512 weight map; each
# NSIDE256 band0 pixel split into 4 sub-pixels with weight/4)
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
sims["analytic_l_decomposition"] = {
    "method": "diff as linear functional of alm (NSIDE512 weight map, "
              "beam window 0.5deg); phase-randomization variance per mode: "
              "2|W_lm a_lm|^2 (m>0), |W_l0 a_l0|^2 (m=0), l>=2; "
              "ud_grade pixel-window differences neglected, validated "
              "against real diff and empirical sim sd",
    "by_map": {}}
for name in ("pr3_mv", "pr4_mv"):
    A = alm1024[name] * bl05[LS1024]
    z = np.conj(W_alm) * A
    # sum_pix w*kappa = (Npix/4pi) * sum_lm conj(W_lm) A_lm (Parseval)
    fac = 1e4 * hp.nside2npix(512)/(4*np.pi)
    pred_diff = fac * float(z[MS1024 == 0].real.sum()
                            + 2*z[MS1024 > 0].real.sum())
    var_mode = np.where(MS1024 > 0, 2*np.abs(z)**2, np.abs(z)**2) * fac**2
    var_mode[LS1024 < 2] = 0.0
    bins = [(2, 5), (5, 10), (10, 20), (20, 50), (50, 100), (100, 200),
            (200, 500), (500, 1025)]
    rows = []
    cum = 0.0
    for lo, hi in bins:
        v = float(var_mode[(LS1024 >= lo) & (LS1024 < hi)].sum())
        cum += v
        rows.append({"l_range": [lo, hi], "variance_x1e8": v,
                     "sd_contribution_x1e4": float(np.sqrt(v)),
                     "cumulative_sd_x1e4": float(np.sqrt(cum))})
    sims["analytic_l_decomposition"]["by_map"][name] = {
        "predicted_real_difference_x1e4": pred_diff,
        "observed_difference_x1e4":
            sims["by_map"][name]["observed_difference_x1e4"],
        "predicted_sim_sd_x1e4": float(np.sqrt(var_mode.sum())),
        "empirical_sim_sd_x1e4": sims["by_map"][name]["sim_difference_x1e4"]["sd"],
        "by_l_bin": rows}
    print("analytic l decomp", name, pred_diff,
          float(np.sqrt(var_mode.sum())), flush=True)

# ---------------- 7. other-void decomposition ----------------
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

SIG_BEAM_DEG = 0.5/(2*np.sqrt(2*np.log(2)))
_xg = np.linspace(0, 3.0, 601)
_xp = np.linspace(0, 2.5, 1001)
_los_xp = los_fast(_xp)
def conv_profile(sigma_x):
    X = _xg[:, None]; XP = _xp[None, :]
    arg = X*XP/sigma_x**2
    kern = (XP/sigma_x**2)*np.exp(-(X-XP)**2/(2*sigma_x**2))*i0e(arg)
    return np.trapezoid(kern*_los_xp[None, :], _xp, axis=1)
_sig_grid = np.linspace(SIG_BEAM_DEG/12.0, SIG_BEAM_DEG/1.5, 61)
_h_grid = np.array([conv_profile(s) for s in _sig_grid])
def h_vec(x, theta_deg):
    """Vectorised flat-sky convolved LOS profile; x,theta broadcastable."""
    x = np.asarray(x, float); th = np.asarray(theta_deg, float)
    s = SIG_BEAM_DEG/th
    si = np.clip(np.searchsorted(_sig_grid, s)-1, 0, len(_sig_grid)-2)
    xi = np.clip(np.searchsorted(_xg, x)-1, 0, len(_xg)-2)
    fs = np.clip((s-_sig_grid[si])/(_sig_grid[si+1]-_sig_grid[si]), 0, 1)
    fx = np.clip((x-_xg[xi])/(_xg[xi+1]-_xg[xi]), 0, 1)
    val = ((1-fs)*(1-fx)*_h_grid[si, xi] + (1-fs)*fx*_h_grid[si, xi+1]
           + fs*(1-fx)*_h_grid[si+1, xi] + fs*fx*_h_grid[si+1, xi+1])
    return np.where(x > 3.0, 0.0, val)

# total simultaneous injection + self (v175) for validation
inj512 = np.zeros(hp.nside2npix(512))
for k in range(441):
    pix = hp.query_disc(512, CENTRE_VEC[k], np.deg2rad(2*TH[k]), inclusive=True)
    x = np.degrees(np.arccos(np.clip(VEC512[pix] @ CENTRE_VEC[k], -1, 1)))/TH[k]
    inj512[pix] += pref[k]*los_fast(x)
total_y = measure_band0(smooth_ud256(inj512))
self_y = np.full(441, np.nan)
for i in range(441):
    p = band0_pix[i]
    if len(p) == 0: continue
    r_deg = np.degrees(np.arccos(np.clip(VEC256[p] @ CENTRE_VEC[i], -1, 1)))
    self_y[i] = pref[i]*np.mean(h_vec(r_deg/TH[i], TH[i]))*1e4
other_y = total_y - self_y

# per-neighbour contributions to S7 targets: contrib[i,j] x1e4, j != i
contrib = np.zeros((441, 441))
for i in idx7:
    p = band0_pix[i]
    if len(p) == 0: continue
    ca = VEC256[p] @ CENTRE_VEC.T            # n_pix x 441
    r_deg = np.degrees(np.arccos(np.clip(ca, -1, 1)))
    h = h_vec(r_deg/TH[None, :], TH[None, :])
    contrib[i] = pref * h.mean(axis=0) * 1e4
    contrib[i, i] = 0.0
other_cat_total = contrib.sum(axis=1)
sep_all = ang_sep_deg(CENTRE_VEC, CENTRE_VEC)          # target x neighbour deg
sep_over_theta = sep_all / TH[None, :]
dz_all = np.abs(zz[:, None] - zz[None, :])
d3d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)  # Mpc/h

def category_block(values, bins):
    rows = []
    for lo, hi in bins:
        m = (values >= lo) & (values < hi)
        np.fill_diagonal(m, False)
        y = np.where(m, contrib, 0.0).sum(axis=1)
        rows.append({
            "range": [float(lo), None if np.isinf(hi) else float(hi)],
            "mean_neighbour_count": {g: float(m[mask].sum(axis=1).mean())
                                     for g, mask in groups.items()},
            "group_mean_contribution_x1e4":
                {g: float(y[mask].mean()) for g, mask in groups.items()},
            "S11_minus_remainder_x1e4":
                float(y[S11].mean() - y[REM].mean())})
    return rows

other_decomp = {
    "method": "per-neighbour flat-sky Gaussian-convolved LOS template "
              "(A=1, pref_j included) averaged over target's actual valid "
              "band0 pixels; categories over all 440 neighbours",
    "validation_vs_v175_other": {
        "v175_other_group_mean_x1e4": {"S11": -0.87, "remainder": -2.86,
                                       "S11_minus_remainder": 1.98},
        "recomputed_total_minus_self_group_mean_x1e4": {
            g: float(np.nanmean(other_y[mask])) for g, mask in groups.items()},
        "recomputed_total_minus_self_diff_x1e4":
            float(np.nanmean(other_y[S11]) - np.nanmean(other_y[REM])),
        "category_sum_group_mean_x1e4": {
            g: float(other_cat_total[mask].mean()) for g, mask in groups.items()},
        "category_sum_diff_x1e4":
            float(other_cat_total[S11].mean() - other_cat_total[REM].mean()),
        "per_void_category_sum_minus_other_S7_x1e4":
            stats(other_cat_total[idx7] - other_y[idx7])},
    "by_angular_separation_over_neighbour_theta":
        category_block(sep_over_theta,
                       [(0, 0.5), (0.5, 1), (1, 2), (2, np.inf)]),
    "by_abs_dz": category_block(dz_all, [(0, 0.02), (0.02, 0.05), (0.05, np.inf)]),
    "by_3d_separation_Mpc_per_h":
        category_block(d3d, [(0, 30), (30, 60), (60, np.inf)]),
    "note": "template A=1 assumption; angular-overlap categories mix "
            "projection and physical association unless dz/3D splits agree"}
print("other decomp done", round(time.time()-t0, 1), flush=True)

out = {"note": "no sharing; no kappa significance/p-value; frozen v4/13 labels "
               "unchanged; BOSS kappa not read",
       "input_sha256": input_sha256,
       "sample": {"n_S7": int(S7.sum()), "n_S11": int(S11.sum()),
                  "n_remainder": int(REM.sum())},
       "gate_vs_v173_band0": gate,
       "spatial_distribution": spatial,
       "large_scale_decomposition": largescale,
       "spatial_basis_regression": spatial_reg,
       "local_pair_comparison": local_pairs,
       "phase_randomized_sims_descriptive": sims,
       "other_void_decomposition": other_decomp,
       "warnings": WARN,
       "runtime_s": time.time()-t0}
(BH/"v177_checks.json").write_text(json.dumps(out, indent=2))

# ---------------- markdown ----------------
def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
L = ["# v177: ChatGPT v175-A査読の検証（選択×大スケール構造・空の位置）", "",
     "共有なし。κ有意度・p値は出さない（分布は記述的参考値、多重性未補正、"
     "S7/S11は適応的探索標本）。凍結規則v4・13件ラベル不変。BOSSのκは読んでいない。", "",
     "## 1. gate（v173/v175再現）"]
for nm in ("pr3_mv", "pr4_mv"):
    g = gate[nm]
    L.append(f"- {nm}: band0平均 S7/S11/残り = "
             f"{f1(g['got_S7_S11_remainder_x1e4'][0])}/"
             f"{f1(g['got_S7_S11_remainder_x1e4'][1])}/"
             f"{f1(g['got_S7_S11_remainder_x1e4'][2])}×10⁻⁴、"
             f"S11−残り {f1(g['S11_minus_remainder']['difference_x1e4'])}×10⁻⁴。")
L += ["", "## 2. 空間分布（S11 vs 残り）", "",
      "| 変数 | S11中央値 | 残り中央値 | 標準化平均差 | KS統計量（記述） |",
      "|---|---|---|---|---|"]
for vn in ("ra_deg", "dec_deg", "gal_l_deg", "gal_b_deg", "abs_b_deg", "z",
           "theta_deg", "boundary_distance_unified256_deg"):
    v = spatial["variables"][vn]
    L.append(f"| {vn} | {f2(v['S11']['median'])} | {f2(v['remainder']['median'])} | "
             f"{v['standardized_mean_difference_S11_minus_remainder']:+.2f} | "
             f"{v['ks_statistic_descriptive']:.2f} |")
for ns in (1, 2):
    o = spatial[f"healpix_nside{ns}_occupancy"]
    L.append(f"- HEALPix NSIDE{ns}: S7占有{o['n_blocks_occupied_S7']}ブロック、"
             f"両群あり{o['n_blocks_with_both_groups']}、S11のみ{o['n_blocks_S11_only']}、"
             f"残りのみ{o['n_blocks_remainder_only']}。")
nn = spatial["nearest_neighbour_separation_deg"]
L.append(f"- 最近接角距離中央値: S11→残り {f2(nn['S11_to_remainder']['median'])}°、"
         f"残り→S11 {f2(nn['remainder_to_S11']['median'])}°、"
         f"S11内 {f2(nn['S11_to_S11_excl_self']['median'])}°、"
         f"残り内 {f2(nn['remainder_to_remainder_excl_self']['median'])}°。")

L += ["", "## 3. 大スケール分解（同一マップから推定、信号も含む）", "",
      f"ビーム窓方式の検証（0.5°）: PR3 band0群差 pipeline "
      f"{f1(beamval['pr3_mv']['band0_group_diff_pipeline_x1e4'])} vs beamwin "
      f"{f1(beamval['pr3_mv']['band0_group_diff_beamwin_x1e4'])}×10⁻⁴"
      f"（マップRMS差 {beamval['pr3_mv']['map_rms_diff_x1e4']:.3f}×10⁻⁴）。", "",
      "| マップ | FWHM | 大スケールdisc差 | 大スケール中心差 | high-pass差 | "
      "調整後group係数（中心値投入） |", "|---|---|---|---|---|---|"]
for nm in ("pr3_mv", "pr4_mv"):
    for fwhm in (2.0, 5.0, 10.0):
        e = largescale["by_map"][nm][f"fwhm_{fwhm:g}deg"]
        L.append(f"| {nm} | {fwhm:g}° | "
                 f"{f1(e['largescale_disc_band0']['S11_minus_remainder']['difference_x1e4'])} | "
                 f"{f1(e['largescale_centre_value']['S11_minus_remainder']['difference_x1e4'])} | "
                 f"{f1(e['highpass_band0']['S11_minus_remainder']['difference_x1e4'])} | "
                 f"{f1(e['regression_group_plus_covariates_plus_largescale_centre']['group_coef_x1e4'])} |")
L.append(f"（単位×10⁻⁴。共変量のみ調整のgroup係数はPR3 "
         f"{f1(base_reg['pr3_mv']['group_coef_x1e4'])}、PR4 "
         f"{f1(base_reg['pr4_mv']['group_coef_x1e4'])}。）")

L += ["", "## 4. 空間基底回帰（group係数、×10⁻⁴）", "",
      "| 設計 | PR3 | PR4 |", "|---|---|---|"]
designs = [("covariates_plus_lb_linear_quadratic", "共変量 + l/b線形・二次"),
           ("group_plus_lb_linear_quadratic_no_covariates", "group + l/b線形・二次"),
           ("covariates_plus_sh_l_le_3", "共変量 + 球面調和 l≤3"),
           ("group_plus_sh_l_le_3_no_covariates", "group + 球面調和 l≤3")]
for key, lab in designs:
    L.append(f"| {lab} | {f1(spatial_reg['by_map']['pr3_mv'][key]['group_coef_x1e4'])} | "
             f"{f1(spatial_reg['by_map']['pr4_mv'][key]['group_coef_x1e4'])} |")
for ns in (1, 2):
    for suf, lab in (("covariates_plus", "共変量 + "), ("group_plus", "group + ")):
        key = (f"covariates_plus_healpix_nside{ns}_fixed_effects" if suf.startswith("cov")
               else f"group_plus_healpix_nside{ns}_fixed_effects_no_covariates")
        e3 = spatial_reg["by_map"]["pr3_mv"][key]
        e4 = spatial_reg["by_map"]["pr4_mv"][key]
        L.append(f"| {lab}HEALPix NSIDE{ns}固定効果"
                 f"（{e3['n_blocks_occupied']}ブロック、両群{e3['n_blocks_both_groups']}、"
                 f"残差dof {e3['fit']['residual_dof']}） | "
                 f"{f1(e3['fit']['group_coef_x1e4'])} | {f1(e4['fit']['group_coef_x1e4'])} |")
L.append("形式SE・R²・rankはJSON。固定効果はブロック内変動のみでgroupを識別し、"
         "過適合・共線性の留保つき。")

L += ["", "## 5. 局所ペア比較"]
for vlab, lab in (("position_only", "位置のみ"), ("position_theta_z", "位置+θ/z")):
    e = local_pairs["variants"][vlab]
    imp = e["balance_improved_abs_smd"]
    L.append(f"- {lab}: {e['n_pairs']}ペア、角距離中央値 "
             f"{f2(e['pair_separation_deg']['median'])}°"
             f"（範囲 {f2(e['pair_separation_deg']['min'])}–"
             f"{f2(e['pair_separation_deg']['max'])}°）。"
             f"ペア差平均 PR3 {f1(e['by_map']['pr3_mv']['mean_paired_difference_x1e4'])}、"
             f"PR4 {f1(e['by_map']['pr4_mv']['mean_paired_difference_x1e4'])}×10⁻⁴、"
             f"中央値 PR3 {f1(e['by_map']['pr3_mv']['median_paired_difference_x1e4'])}×10⁻⁴。")
    smd_before = {cn: local_pairs["balance_before"][cn]
                  ["standardized_mean_difference"] for cn in
                  ("theta_deg", "z", "abs_b_deg",
                   "boundary_distance_unified256_deg", "gal_l_deg", "gal_b_deg")}
    smd_after = {cn: e["balance_after"][cn]["standardized_mean_difference"]
                 for cn in smd_before}
    L.append("  標準化平均差 前→後: " + "; ".join(
        f"{cn} {smd_before[cn]:+.2f}→{smd_after[cn]:+.2f}" for cn in smd_before) + "。")
    not_imp = [cn for cn, ok in imp.items() if not ok]
    L.append(f"  バランスが改善しなかった変数: {not_imp if not_imp else 'なし'}。"
             "改善していない比較は調整済みの証拠として扱わない。")
    bins = e["by_map"]["pr3_mv"]["by_separation_bin"]
    L.append("  PR3ペア差（角距離別）: " + "; ".join(
        f"{b['separation_deg_range']}° n={b['n_pairs']}"
        + (f" 平均{f1(b['paired_difference_x1e4']['mean'])}" if b["n_pairs"] else "")
        for b in bins) + "×10⁻⁴。")

L += ["", "## 6. 位相ランダム化シミュレーション（記述のみ）"]
for nm in ("pr3_mv", "pr4_mv"):
    s = sims["by_map"][nm]
    d = s["sim_difference_x1e4"]
    L.append(f"- {nm}: {s['n_realisations']}回、群差分布 平均{f1(d['mean'])}、"
             f"sd {f1(d['sd'])}、範囲[{f1(d['min'])}, {f1(d['max'])}]×10⁻⁴。"
             f"観測{f1(s['observed_difference_x1e4'])}×10⁻⁴、"
             f"|sim差|≥|観測|の割合（記述）"
             f"{s['fraction_abs_sim_diff_ge_abs_observed_descriptive']:.3f}。"
             f"per-void band0 sd 実測{f1(s['per_void_band0_sd_S7_x1e4']['real'])} vs "
             f"sim中央値{f1(s['per_void_band0_sd_S7_x1e4']['sim']['median'])}×10⁻⁴。")
for nm in ("pr3_mv", "pr4_mv"):
    a = sims["analytic_l_decomposition"]["by_map"][nm]
    L.append(f"- {nm} 解析的l分解: 予測sim sd {f1(a['predicted_sim_sd_x1e4'])}"
             f"（実測sim sd {f1(a['empirical_sim_sd_x1e4'])}）、"
             f"実差の再現 {f1(a['predicted_real_difference_x1e4'])}×10⁻⁴。l別累積sd: "
             + "; ".join(f"l<{r['l_range'][1]}: {f1(r['cumulative_sd_x1e4'])}"
                         for r in a["by_l_bin"]) + "×10⁻⁴。")
L.append("位相ランダム化は|alm|（信号+雑音+平均場差し引き後の構造）を保存し、"
         "再構成の平均場・マスク結合雑音を含まない。p値・σには変換しない。"
         "v175の回転sd 39.8、ブロックsd 37.9–46.7×10⁻⁴と比較する。")

L += ["", "## 7. 他ボイド寄与の分解（A=1テンプレート）"]
val = other_decomp["validation_vs_v175_other"]
L.append(f"- 検証: カテゴリ合計の群平均 S11 "
         f"{f2(val['category_sum_group_mean_x1e4']['S11'])}、残り "
         f"{f2(val['category_sum_group_mean_x1e4']['remainder'])}、差 "
         f"{f2(val['category_sum_diff_x1e4'])}×10⁻⁴"
         f"（v175他成分 −0.87/−2.86/差+1.98、再計算total−self差 "
         f"{f2(val['recomputed_total_minus_self_diff_x1e4'])}）。")
for key, lab in (("by_angular_separation_over_neighbour_theta",
                  "角距離/隣接θ"),
                 ("by_abs_dz", "|Δz|"),
                 ("by_3d_separation_Mpc_per_h", "3次元距離[Mpc/h]")):
    L.append(f"- {lab}: " + "; ".join(
        f"{r['range']}: S11 {f2(r['group_mean_contribution_x1e4']['S11'])} / "
        f"残り {f2(r['group_mean_contribution_x1e4']['remainder'])} / "
        f"差 {f2(r['S11_minus_remainder_x1e4'])}"
        for r in other_decomp[key]) + "×10⁻⁴。")

# 読み: data-driven summary
hp3 = {fwhm: largescale["by_map"]["pr3_mv"][f"fwhm_{fwhm:g}deg"]
       ["highpass_band0"]["S11_minus_remainder"]["difference_x1e4"]
       for fwhm in (2.0, 5.0, 10.0)}
adj3 = {fwhm: largescale["by_map"]["pr3_mv"][f"fwhm_{fwhm:g}deg"]
        ["regression_group_plus_covariates_plus_largescale_centre"]["group_coef_x1e4"]
        for fwhm in (2.0, 5.0, 10.0)}
sh3 = spatial_reg["by_map"]["pr3_mv"]["covariates_plus_sh_l_le_3"]["group_coef_x1e4"]
fe1 = spatial_reg["by_map"]["pr3_mv"][
    "covariates_plus_healpix_nside1_fixed_effects"]["fit"]["group_coef_x1e4"]
fe2 = spatial_reg["by_map"]["pr3_mv"][
    "covariates_plus_healpix_nside2_fixed_effects"]["fit"]["group_coef_x1e4"]
sim_sd3 = sims["by_map"]["pr3_mv"]["sim_difference_x1e4"]["sd"]
pair_pos = local_pairs["variants"]["position_only"]["by_map"]["pr3_mv"][
    "mean_paired_difference_x1e4"]
L += ["", "## 読み",
      f"- 大スケール差し引き（PR3 high-pass差）: FWHM2° {f1(hp3[2.0])}、"
      f"5° {f1(hp3[5.0])}、10° {f1(hp3[10.0])}×10⁻⁴（観測101.5）。"
      f"大スケール中心値を回帰投入したgroup係数は {f1(adj3[2.0])}/"
      f"{f1(adj3[5.0])}/{f1(adj3[10.0])}×10⁻⁴（共変量のみ97.0）。"
      "ただし大スケール成分は同一マップから推定され信号自体も含むため、"
      "減衰があっても背景由来とは断定できず、減衰がなくても"
      "選択×大スケール構造を排除できない。",
      f"- 空間基底調整（PR3 group係数）: 球面調和l≤3投入 {f1(sh3)}、"
      f"NSIDE1固定効果 {f1(fe1)}、NSIDE2固定効果 {f1(fe2)}×10⁻⁴。"
      "固定効果はブロック内比較であり、ブロック数・残差dof・"
      "単一群ブロックの分だけ識別が弱くなる（JSON参照）。",
      f"- 位置のみ局所ペアのPR3ペア差平均は {f1(pair_pos)}×10⁻⁴。"
      "バランス改善の有無は第5節の標準化平均差で判定し、"
      "改善していない変数については調整済みとは言わない。",
      f"- 位相ランダム化simの群差sdはPR3 {f1(sim_sd3)}×10⁻⁴で、"
      "v175回転sd 39.8・ブロックsd 37.9–46.7×10⁻⁴より大きい。"
      "解析的l分解（第6節）で、どのl帯がこのsdを支配するかを見る。"
      "低l支配なら、群差は大スケール構造の位相に対する"
      "標本位置の当たり方で大きく動く量であり、回転・ブロック較正は"
      "その変動を捉えきれていないことになる。ただし位相ランダム化は"
      "再構成由来の大スケール構造（平均場差し引き後の残り）まで"
      "空の揺らぎとして扱うため、真のκシミュレーション零分布より"
      "広い可能性がある。観測差の位置は記述にとどめ、有意度には変換しない。",
      "- 他ボイド寄与のカテゴリ分解はA=1テンプレート前提で、"
      "角距離・|Δz|・3次元距離のどの軸に差が集中するかで、"
      "投影重なりと物理的近傍のどちらに近いかを読む（第7節）。"
      "テンプレート形状・振幅が違えば配分も変わる。",
      "- 未分離のまま残るもの: 再構成段階の系統（Planck FFPシミュレーション"
      "未入手、ACT 400 sims未取得・フィルター未forward）、"
      "新規標本での事前固定設計による確認。κ有意度・共通振幅は保留。",
      "", "## 注意"] + [f"- {w}" for w in WARN] + \
     [f"- 実行時間 {time.time()-t0:.0f}秒。"]
(BH/"v177_checks.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
print("DONE", round(time.time()-t0, 1))
