#!/usr/bin/env python3
"""v172: Claude/ChatGPT v170-v171 review verification.

No sharing. No kappa significance (formal SEs / ratios are descriptive
reference values only). Frozen rules v4 and 13 labels unchanged.
BOSS kappa is NOT read (catalogue geometry + masks only).

Pre-declared definitions (fixed before running):
A. NSA centre-band boundary-distance dependence.
   - 441 voids, maps/mask/boundary distance identical to v170:
     alm(dat-mf, lmax1024) -> NSIDE512 -> 0.5deg smoothing -> ud256;
     common256 = finite both & PR3 cov>=0.99 & PR4 cov>=0.99;
     boundary distance = distance from NSIDE256 pixel centre to nearest
     invalid NSIDE2048 common-mask centre (v169/v170 definition).
   - S7 (n=244) / S11 (n=120) exactly as v170 qual7/qual11.
     Remainder = S7 minus S11 (S11 subset check asserted).
   - Centre band = band0 (0-0.125 theta); sensitivity = pixel-count
     weighted 0-0.5 theta (bands0-3). Per-void band means over
     common256 pixels, pixel-centre assignment (v170).
   - Claude's remainder arithmetic assumed a common control centre;
     v170 diffs used different qualifying control subsets, so implied
     control centres are recovered per subset and both variants shown.
   - Regression is exploratory/descriptive (selection into S11 is
     coverage-based and therefore boundary-distance dependent by
     construction); multiplicity not corrected, no significance claim.
B. Sensitivity-method separation (assumed scenario formulas, labelled
   as such; not a conclusion basis). w_p=(1+z)(1-Dc/chi_s)Reff^p,
   p=0,1,2; literature anchor Raghunathan+2020 via v168: N=7378,
   z=0.55, Reff=41 Mpc/h, matched sigma_A=0.21. Methods kept separate:
   median-anchor self-consistent / count-scaling from all1228 /
   Fisher sum(w^2) self-consistent / v171 hybrid (labelled, not
   adopted) / equal-weight count anchor. Simple-stack range =
   matched x assumed inefficiency 1.5-2.0 (unmeasured).
C. Planck/ACT common ID sets, geometry only. Planck sets recomputed
   at NSIDE256 (v171 definition, gate vs v171 counts) and NSIDE512
   convergence; ACT sets from v169 NSIDE4096 IDs (253/56/200).
"""
import hashlib, json, time
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

t0 = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
H = 0.674
EDGES = np.array([0, .125, .25, .375, .5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0])

def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def stats(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    n = len(x)
    return {"n": int(n), "mean": float(x.mean()),
            "sd": float(x.std(ddof=1)) if n > 1 else None,
            "formal_se_mean_reference": float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else None,
            "median": float(np.median(x)),
            "q10_q90": [float(np.quantile(x, .1)), float(np.quantile(x, .9))],
            "trim10_mean": float(np.sort(x)[int(.1*n):n-int(.1*n)].mean()) if n >= 10 else None}

def ols(y, X, names):
    X = np.column_stack([np.ones(len(y))] + X)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = float(resid @ resid / dof)
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    ss = float(((y - y.mean()) ** 2).sum())
    return {"n": int(len(y)), "terms": ["const"] + names,
            "coef": beta.tolist(), "formal_se_reference": se.tolist(),
            "coef_over_formal_se_descriptive": (beta / se).tolist(),
            "r2": float(1 - resid @ resid / ss), "resid_sd": float(np.sqrt(s2))}

# cosmology (v171): flat LCDM Om=0.315, Dc in Mpc/h
zzg = np.concatenate([np.linspace(0, 2, 40001), np.linspace(2, 1100, 20001)[1:]])
Ez = np.sqrt(0.315 * (1 + zzg) ** 3 + 0.685)
Dc_grid = 2997.92458 * np.concatenate([[0], np.cumsum(
    0.5 * (1 / Ez[1:] + 1 / Ez[:-1]) * np.diff(zzg))])
def dc_of(z): return np.interp(z, zzg, Dc_grid)
chi_s = float(dc_of(1100.0))

# ================= A. NSA centre band vs boundary distance =================
vraw = np.loadtxt(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_gal_all = SkyCoord(ra=vraw[:, 4] * u.deg, dec=vraw[:, 5] * u.deg).galactic
sel = (vraw[:, 3] > 0.02) & (vraw[:, 3] < 0.114) & (vraw[:, 6] >= 12.0) \
    & (np.abs(v_gal_all.b.deg) > 20.0)
assert sel.sum() == 441
lon, lat = v_gal_all.l.deg[sel], v_gal_all.b.deg[sel]
z_n, r_n = vraw[sel, 3], vraw[sel, 6]
dc_n = np.linalg.norm(vraw[sel, 0:3], axis=1)
TH = np.degrees(np.arctan2(r_n, dc_n))

def trunc_alm(alm, lmax=1024):
    alm = alm.astype(np.complex128)
    lmax0 = hp.Alm.getlmax(len(alm)); ls, ms = hp.Alm.getlm(lmax)
    return alm[hp.Alm.getidx(lmax0, ls, ms)]

def kappa256(alm):
    m512 = hp.alm2map(trunc_alm(alm), 512)
    sm = hp.smoothing(m512, fwhm=np.deg2rad(0.5), lmax=1535)
    return np.ascontiguousarray(hp.ud_grade(sm, 256), dtype=np.float64)

pr3_alm = (hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits").astype(np.complex128)
           - hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits").astype(np.complex128))
pr4_alm = (hp.read_alm(DATA / "planck_pr4_lensing/PR4_variations/PR42018like_klm_dat_MV.fits").astype(np.complex128)
           - hp.read_alm(DATA / "planck_pr4_lensing/PR4_variations/PR42018like_klm_mf_MV.fits").astype(np.complex128))
kmaps = {"planck_pr3_mv": kappa256(pr3_alm),
         "planck_pr4_2018like_mv": kappa256(pr4_alm)}
del pr3_alm, pr4_alm

pr3_m2048 = hp.read_map(DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz").astype(float)
pr4_m2048 = hp.read_map(DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz").astype(float)
common2048 = (pr3_m2048 > 0.5) & (pr4_m2048 > 0.5)
finite_both = np.ones(hp.nside2npix(256), bool)
for k in kmaps.values():
    finite_both &= np.isfinite(k) & (k > -1e20)
common256 = finite_both & (hp.ud_grade(pr3_m2048, 256) >= 0.99) \
    & (hp.ud_grade(pr4_m2048, 256) >= 0.99)
tree = cKDTree(np.array(hp.pix2vec(2048, np.where(~common2048)[0])).T)
vec256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
chord, _ = tree.query(vec256, workers=4)
dist_deg = np.degrees(2 * np.arcsin(np.clip(chord / 2, 0, 1)))
del tree, chord, common2048, pr3_m2048, pr4_m2048
print("A maps/mask/dist", round(time.time() - t0, 1), flush=True)

# per-void band measurement (common pixels; counts for common and d>1)
bm = {m: np.full((441, 11), np.nan) for m in kmaps}
vc = np.zeros((441, 11)); vc_d1 = np.zeros((441, 11)); tc = np.zeros((441, 11))
for i in range(441):
    c = hp.ang2vec(np.deg2rad(90 - lat[i]), np.deg2rad(lon[i]))
    pix = hp.query_disc(256, c, np.deg2rad(min(7 * TH[i], 179.0)), inclusive=True)
    ca = vec256[pix] @ c
    ec = np.cos(np.deg2rad(EDGES[1:] * TH[i]))
    band = np.searchsorted(-ec, -ca)
    ok = band < 11
    pix, band = pix[ok], band[ok]
    tc[i] = np.bincount(band, minlength=11)
    cm = common256[pix]
    vc[i] = np.bincount(band[cm], minlength=11)
    vc_d1[i] = np.bincount(band[cm & (dist_deg[pix] > 1.0)], minlength=11)
    for mname, k in kmaps.items():
        s = np.bincount(band[cm], weights=k[pix[cm]], minlength=11)
        nz = vc[i] > 0
        bm[mname][i, nz] = s[nz] / vc[i, nz]
cov = vc / np.maximum(tc, 1)
centre_pix = hp.ang2pix(256, np.deg2rad(90 - lat), np.deg2rad(lon))
centre_valid = common256[centre_pix]
complete_d1 = (vc_d1 > 0).all(axis=1)
S7 = centre_valid & (cov[:, :7].min(1) >= 0.90) & complete_d1
S11 = centre_valid & (cov.min(1) >= 0.90) & complete_d1
assert S7.sum() == 244 and S11.sum() == 120, (S7.sum(), S11.sum())
assert (S11 <= S7).all()  # S11 subset of S7
REM = S7 & ~S11
assert REM.sum() == 124
d_centre = dist_deg[centre_pix]
print("A measured S7/S11/rem", S7.sum(), S11.sum(), REM.sum(),
      round(time.time() - t0, 1), flush=True)

v170 = json.loads((BH / "v170_checks.json").read_text())
fixed170 = v170["part2_fixed_sample"]["fixed_subsets"]
groups = {"S7": S7, "S11": S11, "remainder_S7_minus_S11": REM,
          "centre_valid404": centre_valid}
partA = {"definitions": "S7/S11 as v170 qual7/qual11; remainder=S7-S11; "
                        "centre band=band0 0-0.125theta, common256 pixels",
         "n": {g: int(m.sum()) for g, m in groups.items()},
         "s11_subset_of_s7": True,
         "group_properties": {}, "band_means_x1e4": {},
         "claude_arithmetic_check": {}, "regression_exploratory": {},
         "boundary_distance_bins_S7": {}}
for g, m in groups.items():
    partA["group_properties"][g] = {
        "boundary_dist_centre_deg": stats(d_centre[m]),
        "theta_deg": stats(TH[m]), "z": stats(z_n[m]),
        "radius_mpc_h": stats(r_n[m]), "abs_b_deg": stats(np.abs(lat[m])),
        "min_cov_bands0_6": stats(cov[m, :7].min(1)),
        "min_cov_all11": stats(cov[m].min(1))}
for mname in kmaps:
    y0 = bm[mname][:, 0] * 1e4
    # 0-0.5theta pixel-weighted
    w04 = vc[:, :4]
    y04 = np.nansum(bm[mname][:, :4] * w04, axis=1) / np.maximum(w04.sum(1), 1) * 1e4
    entry = {}
    for g, m in groups.items():
        entry[g] = {"band0": stats(y0[m]), "bands0_3_weighted": stats(y04[m]),
                    "band_means_0_3": [float(np.nanmean(bm[mname][m, b]) * 1e4)
                                       for b in range(4)]}
    dmean = float(y0[S11].mean() - y0[REM].mean())
    se_d = float(np.sqrt(y0[S11].var(ddof=1) / S11.sum()
                         + y0[REM].var(ddof=1) / REM.sum()))
    entry["S11_minus_remainder_band0"] = {
        "difference_x1e4": dmean, "formal_se_reference_independent": se_d,
        "difference_over_formal_se_descriptive": dmean / se_d,
        "median_difference_x1e4": float(np.median(y0[S11]) - np.median(y0[REM]))}
    partA["band_means_x1e4"][mname] = entry
    # Claude arithmetic: implied control centres from v170 diffs
    for cname in fixed170["S7_primary"][mname]:
        d7 = fixed170["S7_primary"][mname][cname]["variants"]["common"]["diff_x1e4"][0]
        d11 = fixed170["S11_secondary"][mname][cname]["variants"]["common"]["diff_x1e4"][0]
        ctrl7 = float(y0[S7].mean() - d7)
        ctrl11 = float(y0[S11].mean() - d11)
        partA["claude_arithmetic_check"][f"{mname}|{cname}"] = {
            "v170_diff_band0_S7": d7, "v170_diff_band0_S11": d11,
            "claude_remainder_formula_244d7_minus_120d11_over_124":
                float((244 * d7 - 120 * d11) / 124),
            "implied_control_centre_from_S7_x1e4": ctrl7,
            "implied_control_centre_from_S11_x1e4": ctrl11,
            "remainder_diff_vs_S7_control_x1e4": float(y0[REM].mean() - ctrl7),
            "remainder_diff_vs_S11_control_x1e4": float(y0[REM].mean() - ctrl11),
            "gate_real_mean_reproduction": {
                "S7_mean_x1e4": float(y0[S7].mean()),
                "S11_mean_x1e4": float(y0[S11].mean())}}
    # regression (exploratory) within S7 and centre-valid
    for gname, m in (("S7", S7), ("centre_valid404", centre_valid)):
        y = y0[m]; d = d_centre[m]
        models = {
            "d_only": ols(y, [d], ["d_centre_deg"]),
            "inv1pd_only": ols(y, [1 / (1 + d)], ["1/(1+d)"]),
            "d_absb_theta": ols(y, [d, np.abs(lat[m]), TH[m]],
                                ["d_centre_deg", "abs_b_deg", "theta_deg"]),
            "galactic": ols(y, [np.sin(np.deg2rad(lon[m])),
                                np.cos(np.deg2rad(lon[m])), lat[m]],
                            ["sin_l", "cos_l", "b_deg"])}
        if gname == "S7":
            s11i = S11[m].astype(float)
            models["s11_only"] = ols(y, [s11i], ["in_S11"])
            models["s11_d_absb_theta"] = ols(
                y, [s11i, d, np.abs(lat[m]), TH[m]],
                ["in_S11", "d_centre_deg", "abs_b_deg", "theta_deg"])
        rho, _ = spearmanr(d, y)
        models["spearman_d_vs_band0"] = float(rho)
        partA["regression_exploratory"][f"{mname}|{gname}"] = models
    bins = [0, 0.5, 1, 2, 4, np.inf]
    rows = []
    for lo_, hi_ in zip(bins[:-1], bins[1:]):
        m = S7 & (d_centre >= lo_) & (d_centre < hi_)
        rows.append({"d_range_deg": [lo_, None if np.isinf(hi_) else hi_],
                     "n": int(m.sum()),
                     "band0": stats(y0[m]) if m.sum() else None,
                     "frac_in_S11": float(S11[m].mean()) if m.sum() else None})
    partA["boundary_distance_bins_S7"][mname] = rows
# leave-one-out influence on S11-remainder difference (PR3)
y0 = bm["planck_pr3_mv"][:, 0] * 1e4
base = y0[S11].mean() - y0[REM].mean()
loo = []
for i in np.where(S7)[0]:
    a = y0[S11 & (np.arange(441) != i)]; b = y0[REM & (np.arange(441) != i)]
    loo.append(a.mean() - b.mean())
partA["loo_influence_pr3_band0_difference"] = {
    "base": float(base), "loo_min": float(np.min(loo)),
    "loo_max": float(np.max(loo))}

# ================= B/C. BOSS geometry, sensitivity, common IDs =================
mrt = DATA / "boss_voids/mao2017_mrt.txt"
rows = []
for line in mrt.read_text().splitlines():
    p = line.split()
    if len(p) == 14 and p[0] in ("CMASS", "LOWZ"):
        rows.append(p)
assert len(rows) == 1228
sample = np.array([p[0] + " " + p[1] for p in rows])
bid = np.array([int(p[2]) for p in rows])
ra = np.array([float(p[3]) for p in rows]); dec = np.array([float(p[4]) for p in rows])
z_b = np.array([float(p[5]) for p in rows]); r_b = np.array([float(p[8]) for p in rows])
dc_b = dc_of(z_b); theta_b = np.degrees(np.arctan(r_b / dc_b))
eff_b = 1 - dc_b / chi_s
gal_b = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).galactic
glon, glat = gal_b.l.deg, gal_b.b.deg

def boss_coverage(nside):
    pr3c = hp.ud_grade(hp.read_map(
        DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz").astype(float), nside)
    pr4c = hp.ud_grade(hp.read_map(
        DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz").astype(float), nside)
    valid = (pr3c >= 0.99) & (pr4c >= 0.99)
    vec = np.array(hp.pix2vec(nside, np.arange(hp.nside2npix(nside)))).T
    cov_ = np.zeros((1228, 11)); tcnt = np.zeros((1228, 11))
    for i in range(1228):
        c = hp.ang2vec(np.deg2rad(90 - glat[i]), np.deg2rad(glon[i]))
        pix = hp.query_disc(nside, c, np.deg2rad(min(7 * theta_b[i], 179.0)),
                            inclusive=True)
        ca = vec[pix] @ c
        ec = np.cos(np.deg2rad(EDGES[1:] * theta_b[i]))
        band = np.searchsorted(-ec, -ca)
        ok = band < 11
        pix, band = pix[ok], band[ok]
        tcnt[i] = np.bincount(band, minlength=11)
        vc_ = np.bincount(band[valid[pix]], minlength=11)
        cov_[i] = vc_ / np.maximum(tcnt[i], 1)
    centre = valid[hp.ang2pix(nside, np.deg2rad(90 - glat), np.deg2rad(glon))]
    return cov_, tcnt, centre, float(valid.mean())

cov256, tcnt256, centre256, fsky256 = boss_coverage(256)
print("C boss cov256", round(time.time() - t0, 1), flush=True)
cov512, tcnt512, centre512, fsky512 = boss_coverage(512)
print("C boss cov512", round(time.time() - t0, 1), flush=True)

v169 = json.loads((BH / "v169_checks.json").read_text())["partB_boss4096"]
key = {(s, i): k for k, (s, i) in enumerate(zip(sample, bid))}
def mask_from_ids(idlist):
    m = np.zeros(1228, bool)
    for e in idlist:
        m[key[(e["sample"], e["id"])]] = True
    return m

sets = {
    "all1228": np.ones(1228, bool),
    "cmass": np.array([s.startswith("CMASS") for s in sample]),
    "lowz": np.array([s.startswith("LOWZ") for s in sample]),
    "planck_centre_valid256": centre256,
    "planck_bands0_6_ge_0p9_256": cov256[:, :7].min(1) >= 0.9,
    "planck_all11_ge_0p9_256": cov256.min(1) >= 0.9,
    "planck_bands0_6_ge_0p9_512": cov512[:, :7].min(1) >= 0.9,
    "planck_all11_ge_0p9_512": cov512.min(1) >= 0.9,
    "act_bands0_6_ge_0p9_4096": mask_from_ids(v169["ids_bands0_6_ge_0p9"]),
    "act_all11_ge_0p9_4096": mask_from_ids(v169["ids_all11_ge_0p9"]),
    "act_all11_ge_0p5_4096": mask_from_ids(v169["ids_all11_ge_0p5"]),
}
# terciles by Reff
qs = np.quantile(r_b, [1/3, 2/3])
sets["reff_tercile_0"] = r_b <= qs[0]
sets["reff_tercile_1"] = (r_b > qs[0]) & (r_b <= qs[1])
sets["reff_tercile_2"] = r_b > qs[1]
# intersections (main)
inter_pairs = [("planck_bands0_6_ge_0p9_256", "act_bands0_6_ge_0p9_4096"),
               ("planck_all11_ge_0p9_256", "act_all11_ge_0p9_4096"),
               ("planck_bands0_6_ge_0p9_256", "act_all11_ge_0p9_4096"),
               ("planck_all11_ge_0p9_256", "act_bands0_6_ge_0p9_4096"),
               ("planck_centre_valid256", "act_bands0_6_ge_0p9_4096"),
               ("planck_bands0_6_ge_0p9_512", "act_bands0_6_ge_0p9_4096")]
for a, b in inter_pairs:
    sets[f"{a}__AND__{b}"] = sets[a] & sets[b]

def id_list(m):
    return [{"sample": sample[i], "id": int(bid[i])}
            for i in np.where(m)[0]]

partC = {"gate_vs_v171": {
             "centre_valid256": int(centre256.sum()),
             "bands0_6_ge_0p9_256": int(sets["planck_bands0_6_ge_0p9_256"].sum()),
             "all11_ge_0p9_256": int(sets["planck_all11_ge_0p9_256"].sum()),
             "expected_v171": [1136, 673, 436]},
         "fsky": {"256": fsky256, "512": fsky512},
         "planck512_convergence": {
             "centre_valid512": int(centre512.sum()),
             "bands0_6_ge_0p9_512": int(sets["planck_bands0_6_ge_0p9_512"].sum()),
             "all11_ge_0p9_512": int(sets["planck_all11_ge_0p9_512"].sum()),
             "overlap_256_512_bands0_6": int(
                 (sets["planck_bands0_6_ge_0p9_256"]
                  & sets["planck_bands0_6_ge_0p9_512"]).sum()),
             "overlap_256_512_all11": int(
                 (sets["planck_all11_ge_0p9_256"]
                  & sets["planck_all11_ge_0p9_512"]).sum()),
             "band_pixel_count_median_256": np.median(tcnt256, axis=0).tolist(),
             "band_pixel_count_median_512": np.median(tcnt512, axis=0).tolist(),
             "mean_band_coverage_256": cov256.mean(0).tolist(),
             "mean_band_coverage_512": cov512.mean(0).tolist()},
         "sets": {}, "intersections": {}}
assert partC["gate_vs_v171"]["centre_valid256"] == 1136
assert partC["gate_vs_v171"]["bands0_6_ge_0p9_256"] == 673
assert partC["gate_vs_v171"]["all11_ge_0p9_256"] == 436
for name, m in sets.items():
    partC["sets"][name] = {"n": int(m.sum()),
                           "reff_median": float(np.median(r_b[m])),
                           "z_median": float(np.median(z_b[m]))}
for a, b in inter_pairs:
    m = sets[a] & sets[b]
    partC["intersections"][f"{a} AND {b}"] = {
        "n_intersection": int(m.sum()), "n_a": int(sets[a].sum()),
        "n_b": int(sets[b].sum()),
        "n_a_only": int((sets[a] & ~sets[b]).sum()),
        "n_b_only": int((sets[b] & ~sets[a]).sum()),
        "jaccard": float(m.sum() / (sets[a] | sets[b]).sum()),
        "ids": id_list(m)}

# ---- sensitivity methods, separated ----
dc_lit = float(dc_of(0.55)); eff_lit = 1 - dc_lit / chi_s
def weights(p):
    return (1 + z_b) * eff_b * r_b ** p, 1.55 * eff_lit * 41.0 ** p

def sigma_methods(m, p):
    w, w_lit = weights(p)
    w_all, _ = weights(p)
    n = int(m.sum())
    median_self = 0.21 * np.sqrt(7378 / n) * w_lit / np.median(w[m])
    median_all = 0.21 * np.sqrt(7378 / 1228) * w_lit / np.median(w_all)
    count_scaling = median_all * np.sqrt(1228 / n)
    fisher_self = 0.21 * np.sqrt(7378 * w_lit ** 2 / (w[m] ** 2).sum())
    hybrid = median_all / np.sqrt((w[m] ** 2).sum() / (w_all ** 2).sum())
    equal = 0.21 * np.sqrt(7378 / n)
    out = {}
    for name, val in (("median_anchor_self_consistent", median_self),
                      ("count_scaling_from_all1228_median_anchor", count_scaling),
                      ("fisher_sum_w2_self_consistent", fisher_self),
                      ("v171_hybrid_median_base_wfisher_ratio_NOT_ADOPTED", hybrid),
                      ("equal_weight_count_anchor", equal)):
        out[name] = {"matched_sigma_A": float(val),
                     "simple_stack_assumed_ineff_1p5_2p0":
                         [float(val * 1.5), float(val * 2.0)]}
    return out

sens_sets = ["all1228", "cmass", "lowz", "reff_tercile_0", "reff_tercile_1",
             "reff_tercile_2", "planck_centre_valid256",
             "planck_bands0_6_ge_0p9_256", "planck_all11_ge_0p9_256",
             "act_bands0_6_ge_0p9_4096", "act_all11_ge_0p9_4096",
             "act_all11_ge_0p5_4096",
             "planck_bands0_6_ge_0p9_256__AND__act_bands0_6_ge_0p9_4096",
             "planck_all11_ge_0p9_256__AND__act_all11_ge_0p9_4096"]
partB = {"anchor": "Raghunathan+2020 via v168: N=7378 z=0.55 Reff=41 "
                    "matched sigma_A=0.21; assumed scenario formulas",
         "chi_s_mpc_h": chi_s, "eff_lit": float(eff_lit),
         "by_set_and_p": {}, "concentration_p2": {}}
for name in sens_sets:
    partB["by_set_and_p"][name] = {
        "n": int(sets[name].sum()),
        **{f"p={p}": sigma_methods(sets[name], p) for p in (0, 1, 2)}}
w2, w_lit2 = weights(2)
order = np.argsort(-w2)
for frac in (0.01, 0.05, 0.10):
    k = int(round(frac * 1228))
    partB["concentration_p2"][f"top_{frac}"] = {
        "n_top": k, "share_sum_w2": float((w2[order[:k]] ** 2).sum()
                                          / (w2 ** 2).sum())}
big = r_b > 100
partB["concentration_p2"]["reff_gt_100"] = {
    "n": int(big.sum()), "share_sum_w2": float((w2[big] ** 2).sum()
                                                / (w2 ** 2).sum())}
for label, keep in (("exclude_top12", np.ones(1228, bool)),
                    ("exclude_reff_gt_100", ~big)):
    if label == "exclude_top12":
        keep[order[:12]] = False
    partB["concentration_p2"][label] = {
        "n_kept": int(keep.sum()),
        "fisher_self_matched_sigma_A_p2":
            float(0.21 * np.sqrt(7378 * w_lit2 ** 2 / (w2[keep] ** 2).sum())),
        "median_self_matched_sigma_A_p2":
            float(0.21 * np.sqrt(7378 / keep.sum()) * w_lit2
                  / np.median(w2[keep]))}
for q in (0.90, 0.95, 0.99):
    cap = float(np.quantile(r_b, q))
    wc = (1 + z_b) * eff_b * np.minimum(r_b, cap) ** 2
    partB["concentration_p2"][f"winsorize_reff_q{q}"] = {
        "cap_mpc_h": cap,
        "fisher_self_matched_sigma_A_p2":
            float(0.21 * np.sqrt(7378 * w_lit2 ** 2 / (wc ** 2).sum()))}

# ================= D. Claude additional review adjudication =================
# D1: current A value = common-mask (v164), not unmasked (v162/pre-v164)
v164 = json.loads((BH / "v164_checks.json").read_text())
a_vals = {"current": [], "separated": [], "separated_completecase_aux": []}
for mname, mm in v164["variants"]["common_t0p99"]["maps"].items():
    for cname, cc in mm["controls"].items():
        sh = cc["shapes"]["original_v158"]
        for cov_name, vals in sh.items():
            a = vals["A_plus_const"]["all11"]["A"]
            a_vals["separated_completecase_aux" if cov_name.endswith("_aux")
                   else "separated" if "separated" in cov_name else "current"].append(a)
a_all = a_vals["current"] + a_vals["separated"]
# D2: S7/S11 delta-A difference vs sample variation (same band count)
delta_cmp = {}
for mname in kmaps:
    for cname in fixed170["S7_primary"][mname]:
        for variant in ("d_gt_0p5", "d_gt_1p0"):
            for lab in ("A7", "A11"):
                e7 = fixed170["S7_primary"][mname][cname]["paired_delta_vs_common"][variant][lab]
                e11 = fixed170["S11_secondary"][mname][cname]["paired_delta_vs_common"][variant][lab]
                # nested samples: independent-SE is an upper-bound-style
                # reference only (shared voids/controls correlate them)
                se_ind = float(np.hypot(e7["delta_A_paired_formal_se_reference"],
                                        e11["delta_A_paired_formal_se_reference"]))
                delta_cmp[f"{mname}|{cname}|{variant}|{lab}"] = {
                    "delta_A_S7": e7["delta_A"], "delta_A_S11": e11["delta_A"],
                    "difference_S7_minus_S11": float(e7["delta_A"] - e11["delta_A"]),
                    "formal_se_independent_reference": se_ind,
                    "difference_over_se_descriptive":
                        float((e7["delta_A"] - e11["delta_A"]) / se_ind)}
# D3: centre-band sign difference with error inflation (post-hoc)
infl = {}
for mname in kmaps:
    d = partA["band_means_x1e4"][mname]["S11_minus_remainder_band0"]
    infl[mname] = {
        "difference_x1e4": d["difference_x1e4"],
        "ratio_no_inflation": d["difference_over_formal_se_descriptive"],
        "ratio_inflation_1p2": d["difference_over_formal_se_descriptive"] / 1.2,
        "ratio_inflation_1p35": d["difference_over_formal_se_descriptive"] / 1.35,
        "ratio_inflation_1p5": d["difference_over_formal_se_descriptive"] / 1.5}
# D5: ACT253 discrimination A=1 vs A=2.8 (Planck-equivalent sigma;
# ACT noise factor unmeasured, so these are optimistic)
act253 = partB["by_set_and_p"]["act_bands0_6_ge_0p9_4096"]["p=2"]
disc = {}
for meth, e in act253.items():
    lo, hi = e["simple_stack_assumed_ineff_1p5_2p0"]
    disc[meth] = {"sigma_A_simple_range": [lo, hi],
                  "separation_1p8_over_sigma_range": [1.8 / hi, 1.8 / lo]}
planck673 = partB["by_set_and_p"]["planck_bands0_6_ge_0p9_256"]["p=2"]
disc_planck = {}
for meth, e in planck673.items():
    lo, hi = e["simple_stack_assumed_ineff_1p5_2p0"]
    disc_planck[meth] = {"sigma_A_simple_range": [lo, hi],
                         "separation_1p8_over_sigma_range": [1.8 / hi, 1.8 / lo]}
partD = {
    "D1_current_A_common_mask_v164": {
        "A_plus_const_all11_current_range": [float(min(a_vals["current"])),
                                             float(max(a_vals["current"]))],
        "A_plus_const_all11_separated_range": [float(min(a_vals["separated"])),
                                               float(max(a_vals["separated"]))],
        "overall_range": [float(min(a_all)), float(max(a_all))],
        "separated_completecase_aux_range": [float(min(a_vals["separated_completecase_aux"])), float(max(a_vals["separated_completecase_aux"]))],
        "adjudication": "adopted: common-mask A 2.25-3.47 is the current "
                        "value; pre-v164 unmasked A (~3.4-4.8) contains "
                        "mask-exterior leakage and must not be quoted as "
                        "current"},
    "D2_v162_p_claim": {
        "adjudication": "Claude withdrawal recorded/adopted: rotation-null "
                        "z/p from unmasked values is superseded by v164 "
                        "common-mask correction; no p/z significance is "
                        "claimed in v172 (ratios are descriptive only)"},
    "D3_S7_S11_delta_A_difference": {
        "comparisons_same_band_count": delta_cmp,
        "adjudication": "S7 vs S11 delta-A differences are within "
                        "sample-variation scale (nested samples, formal "
                        "SEs are reference only); not evidence of a "
                        "boundary effect difference between samples"},
    "D4_centre_band_sign_difference_posthoc": {
        "inflation_scenarios": infl,
        "adjudication": "post-hoc split (not pre-registered); with "
                        "1.2-1.5x error inflation the descriptive ratio "
                        "is ~1.7-2.1, consistent with Claude ~1.9; "
                        "multiplicity uncorrected, no significance claim"},
    "D5_covariate_adjusted_regression_primary_proposal": {
        "adjudication": "adopted as proposal for the NEXT pre-fixed "
                        "design (cannot retroactively become primary for "
                        "already-seen NSA data): per-void band value ~ "
                        "boundary distance + |b| + theta (+ galactic "
                        "terms), specification fixed before reading the "
                        "next sample's kappa",
        "current_S7_adjusted_coefficients_in_partA": True},
    "D6_ACT253_contradiction_only": {
        "discrimination_A1_vs_A2p8_ACT253_planck_equivalent": disc,
        "discrimination_A1_vs_A2p8_Planck673": disc_planck,
        "adjudication": "adopted: ACT253 separation is at most ~1.9 in "
                        "the most optimistic method and typically ~1; "
                        "ACT noise factor unmeasured makes it weaker. "
                        "ACT253 is a contradiction/consistency check, "
                        "not an independent discrimination of A=1 vs 2.8",
        "proposed_judgement_sentence_not_yet_adopted":
            "ACT253 (bands0-6>=90%, 4096 IDs): if the ACT A interval "
            "(pre-fixed method/covariance) excludes the Planck673 A "
            "central value by the pre-fixed margin, record "
            "'inconsistent with Planck673'; otherwise record "
            "'not inconsistent (contradiction check only; no "
            "independent A=1 vs A~2.8 discrimination claimed)'. "
            "Margin/method to be fixed before reading BOSS kappa."}}

# ================= E. ChatGPT additional review =================
# E1: radius column unit, separately from xyz
axes = np.array([np.linalg.norm(vraw[:, 7:10], axis=1),
                 np.linalg.norm(vraw[:, 10:13], axis=1),
                 np.linalg.norm(vraw[:, 13:16], axis=1)]).T
geom_axis = np.prod(axes, axis=1) ** (1 / 3)
radius_ratio = vraw[:, 6] / geom_axis
# E2: chi_s with radiation
Or = 4.15e-5 / H ** 2  # photons+neutrinos, Omega_r h^2=4.15e-5 assumed
zz2 = np.concatenate([np.linspace(0, 2, 40001),
                      np.linspace(2, 1100, 200001)[1:]])
Ez_rad = np.sqrt(0.315 * (1 + zz2) ** 3 + (0.685 - Or) + Or * (1 + zz2) ** 4)
chi_s_rad = float(2997.92458 * np.trapezoid(1 / Ez_rad, zz2))
eff_b_rad = 1 - dc_b / chi_s_rad
eff_lit_rad = 1 - dc_lit / chi_s_rad
w_rad = (1 + z_b) * eff_b_rad * r_b ** 2
w_lit_rad = 1.55 * eff_lit_rad * 41.0 ** 2
sigma_median_rad = float(0.21 * np.sqrt(7378 / 1228) * w_lit_rad
                         / np.median(w_rad))
sigma_median_norad = float(partB["by_set_and_p"]["all1228"]["p=2"]
                           ["median_anchor_self_consistent"]["matched_sigma_A"])
# E4: environment E_i geometric diagnostic (NSA; v156 Gaussian W)
vec_void = np.atleast_2d(np.array(hp.ang2vec(np.deg2rad(90 - lat), np.deg2rad(lon))))
if vec_void.shape == (3, 441):
    vec_void = vec_void.T
assert vec_void.shape == (441, 3), vec_void.shape
cossep = np.clip(vec_void @ vec_void.T, -1, 1)
sep_deg = np.degrees(np.arccos(cossep))
ratio_mat = sep_deg / TH[None, :]  # sep / theta_j
np.fill_diagonal(ratio_mat, np.inf)
E_i = np.exp(-0.5 * ratio_mat ** 2).sum(axis=1)
r_env = ratio_mat.min(axis=1)
env = {"definition": "E_i=sum_{j!=i} exp(-0.5*(sep_ij/theta_j)^2) "
                     "(v156 Gaussian); r_env=min_j sep_ij/theta_j; "
                     "geometric diagnostic only, exploratory",
       "by_group": {}, "regression_S7_band0": {}}
for g, m in groups.items():
    env["by_group"][g] = {"E_i": stats(E_i[m]), "r_env": stats(r_env[m])}
for mname in kmaps:
    y = bm[mname][S7, 0] * 1e4
    env["regression_S7_band0"][mname] = {
        "E_only": ols(y, [E_i[S7]], ["E_i"]),
        "s11_E_d_absb_theta": ols(
            y, [S11[S7].astype(float), E_i[S7], d_centre[S7],
                np.abs(lat[S7]), TH[S7]],
            ["in_S11", "E_i", "d_centre_deg", "abs_b_deg", "theta_deg"]),
        "spearman_E_vs_band0": float(spearmanr(E_i[S7], y)[0])}
partE = {
    "E1_radius_column_unit_separate": {
        "radius_over_geometric_mean_axis_norms": stats(radius_ratio),
        "source_record": "void_validation/results.md: Rv=10.0-53.1 "
                         "h^-1 Mpc, xyz [h^-1 Mpc] (Douglass+2023 / "
                         "Zenodo 6081273 catalogue)",
        "adjudication": "radius column confirmed separately: radius "
                        "equals geometric mean of ellipsoid axis norms "
                        "(ratio=1), i.e. same length unit as catalogue "
                        "coordinates (Mpc/h); not inferred from xyz alone"},
    "E2_chi_s_radiation": {
        "chi_s_no_radiation_mpc_h": chi_s,
        "chi_s_with_radiation_mpc_h": chi_s_rad,
        "omega_r_assumed": float(Or),
        "relative_change": float(chi_s_rad / chi_s - 1),
        "eff_boss_median_no_rad": float(np.median(eff_b)),
        "eff_boss_median_rad": float(np.median(eff_b_rad)),
        "sigma_A_median_anchor_all1228_no_rad": sigma_median_norad,
        "sigma_A_median_anchor_all1228_rad": sigma_median_rad,
        "adjudication": "radiation-included chi_s is ~0.5% smaller; "
                        "efficiency/sigma_A change is negligible "
                        "(<0.1%); adopt radiation-included chi_s in "
                        "future pre-fixed designs for correctness"},
    "E3_adaptive_design_wording": {
        "adjudication": "adopted: v170 S7/S11 adaptive design and v172 "
                        "regressions are exploratory diagnostics, NOT "
                        "pre-registration; specification was chosen "
                        "after seeing v169 results. Pre-registration "
                        "language applies only to designs fixed before "
                        "reading the relevant kappa (e.g. BOSS sample/"
                        "method fixation)"},
    "E4_environment_Ei_geometric_diagnostic": env}

OUT = {"note": "Claude/ChatGPT v170-v171 review verification; no sharing; "
               "no kappa significance; frozen v4/labels unchanged; "
               "BOSS kappa not read",
       "input_sha256": {"boss_mrt": sha256(mrt),
                        "v170_json": sha256(BH / "v170_checks.json"),
                        "v171_json": sha256(BH / "v171_checks.json"),
                        "v169_json": sha256(BH / "v169_checks.json")},
       "partA_nsa_centre_boundary": partA,
       "partB_sensitivity_method_separation": partB,
       "partC_planck_act_common_ids": partC,
       "partD_claude_additional_review": partD,
       "partE_chatgpt_additional_review": partE,
       "warnings": [
           "A: S11 selection is coverage-based; boundary-distance "
           "association is partly by construction, exploratory only",
           "A: formal SEs assume per-void independence; aperture "
           "overlap/spatial correlation not included",
           "B: all sigma_A are assumed-scenario values (anchor, "
           "inefficiency 1.5-2.0, void overlap/covariance excluded); "
           "methods must not be merged into one adopted error",
           "B: ACT-set sigma are Planck-equivalent; ACT noise factor "
           "unmeasured",
           "C: geometry only; sample fixation is the user's decision, "
           "before reading BOSS kappa"]}
(BH / "v172_checks.json").write_text(json.dumps(OUT, indent=1))

# ================= report =================
def rng(v): return f"{v[0]:.2f}–{v[1]:.2f}"
L = ["# v172: Claude・ChatGPT v170–v171査読の検証",
     "",
     "共有なし。κ有意度は出さない（形式SE・比は記述的参考値）。"
     "凍結規則v4・13件ラベル不変。BOSSのκは読んでいない。",
     "",
     "## A. 中心帯負の境界距離依存（NSA、S7/S11差）",
     f"- S11（120件）はS7（244件）の部分集合で、残りは124件（assert確認）。"
     f"中心からの境界距離中央値: S11 "
     f"{partA['group_properties']['S11']['boundary_dist_centre_deg']['median']:.2f}°、"
     f"残り124件 "
     f"{partA['group_properties']['remainder_S7_minus_S11']['boundary_dist_centre_deg']['median']:.2f}°、"
     f"S7 {partA['group_properties']['S7']['boundary_dist_centre_deg']['median']:.2f}°。"
     "S11は被覆率で選ばれているため、この差自体は構成上当然の面がある。"]
for mname in kmaps:
    e = partA["band_means_x1e4"][mname]
    d = e["S11_minus_remainder_band0"]
    L.append(
        f"- {mname} 最内帯（0–0.125θ）実測平均×10⁻⁴: S7 "
        f"{e['S7']['band0']['mean']:.1f}、S11 {e['S11']['band0']['mean']:.1f}、"
        f"残り124件 {e['remainder_S7_minus_S11']['band0']['mean']:.1f}。"
        f"S11−残り = {d['difference_x1e4']:.1f}（形式SE "
        f"{d['formal_se_reference_independent']:.1f}、比 "
        f"{d['difference_over_formal_se_descriptive']:.2f}、記述的）。"
        f"中央値差 {d['median_difference_x1e4']:.1f}。")
for k, v in partA["claude_arithmetic_check"].items():
    L.append(
        f"- Claude算術（{k}）: (244·diffS7−120·diffS11)/124 = "
        f"{v['claude_remainder_formula_244d7_minus_120d11_over_124']:.1f}×10⁻⁴。"
        f"ただしv170の対照中心は標本ごとに違い（S7由来 "
        f"{v['implied_control_centre_from_S7_x1e4']:.1f}、S11由来 "
        f"{v['implied_control_centre_from_S11_x1e4']:.1f}）、共通対照の仮定は"
        f"厳密には成り立たない。残り124件のdiffはS7対照基準 "
        f"{v['remainder_diff_vs_S7_control_x1e4']:.1f}、S11対照基準 "
        f"{v['remainder_diff_vs_S11_control_x1e4']:.1f}×10⁻⁴。")
for mname in kmaps:
    r = partA["regression_exploratory"][f"{mname}|S7"]
    L.append(
        f"- 回帰（探索的、{mname}、S7内、最内帯）: 境界距離のみ係数 "
        f"{r['d_only']['coef'][1]:.2f}×10⁻⁴/°（形式SE "
        f"{r['d_only']['formal_se_reference'][1]:.2f}、R²={r['d_only']['r2']:.3f}）、"
        f"Spearman ρ={r['spearman_d_vs_band0']:.3f}。"
        f"S11指示変数のみ {r['s11_only']['coef'][1]:.1f}×10⁻⁴"
        f"（R²={r['s11_only']['r2']:.3f}）、距離・|b|・θ同時投入では"
        f"S11係数 {r['s11_d_absb_theta']['coef'][1]:.1f}、距離係数 "
        f"{r['s11_d_absb_theta']['coef'][2]:.2f}×10⁻⁴/°"
        f"（R²={r['s11_d_absb_theta']['r2']:.3f}）。")
L += [f"- leave-one-out（PR3、最内帯S11−残り）: "
      f"{partA['loo_influence_pr3_band0_difference']['loo_min']:.1f}〜"
      f"{partA['loo_influence_pr3_band0_difference']['loo_max']:.1f}×10⁻⁴で、"
      "単一ボイド支配ではない。",
      "- 読み: 最内帯の負はS11（全帯被覆の内側標本）には無く、"
      "残り124件に集中する形は再現する。ただしS11選択は被覆率＝"
      "境界距離と構成上結び付いており、境界漏れ・標本構成・実構造"
      "サンプリングの分離にはならない。人工信号の直接漏れ試験が次の判別手段。",
      "",
      "## B. 感度換算の方式分離・R^p比較（BOSS κ未参照、シナリオ値）",
      "方式を混ぜずに分離した（matched σ_A、単純スタックは非効率"
      "1.5–2.0倍の仮定込み）。v171のw-Fisher列は中央値錨の基準誤差に"
      "Σw²比を掛けた混成であり、採用しない。",
      "",
      "| 標本 | n | 中央値錨・自己整合 | 件数換算 | Fisher Σw²・自己整合 | "
      "v171混成（不採用） | 等重み |",
      "|---|---|---|---|---|---|---|"]
for name in sens_sets:
    e = partB["by_set_and_p"][name]["p=2"]
    L.append(
        f"| {name} | {partB['by_set_and_p'][name]['n']} | "
        f"{rng(e['median_anchor_self_consistent']['simple_stack_assumed_ineff_1p5_2p0'])} | "
        f"{rng(e['count_scaling_from_all1228_median_anchor']['simple_stack_assumed_ineff_1p5_2p0'])} | "
        f"{rng(e['fisher_sum_w2_self_consistent']['simple_stack_assumed_ineff_1p5_2p0'])} | "
        f"{rng(e['v171_hybrid_median_base_wfisher_ratio_NOT_ADOPTED']['simple_stack_assumed_ineff_1p5_2p0'])} | "
        f"{rng(e['equal_weight_count_anchor']['simple_stack_assumed_ineff_1p5_2p0'])} |")
L += ["", "R^p比較（単純スタック仮定込み σ_A、中央値錨／Fisher自己整合）:",
      "", "| 標本 | p=0 | p=1 | p=2 |", "|---|---|---|---|"]
for name in ("all1228", "cmass", "lowz", "reff_tercile_0", "reff_tercile_2",
             "planck_bands0_6_ge_0p9_256", "act_bands0_6_ge_0p9_4096"):
    cells = []
    for p in (0, 1, 2):
        e = partB["by_set_and_p"][name][f"p={p}"]
        cells.append(
            rng(e["median_anchor_self_consistent"]["simple_stack_assumed_ineff_1p5_2p0"])
            + " / " + rng(e["fisher_sum_w2_self_consistent"]["simple_stack_assumed_ineff_1p5_2p0"]))
    L.append(f"| {name} | " + " | ".join(cells) + " |")
c = partB["concentration_p2"]
L += ["",
      f"- 集中（p=2）: 上位12件がΣw²の{c['top_0.01']['share_sum_w2']:.0%}、"
      f"上位123件が{c['top_0.1']['share_sum_w2']:.0%}、Reff>100の"
      f"{c['reff_gt_100']['n']}件が{c['reff_gt_100']['share_sum_w2']:.0%}。"
      f"Fisher自己整合matched σ_Aは全件 "
      f"{partB['by_set_and_p']['all1228']['p=2']['fisher_sum_w2_self_consistent']['matched_sigma_A']:.3f}、"
      f"上位12件除外で{c['exclude_top12']['fisher_self_matched_sigma_A_p2']:.3f}、"
      f"Reff>100除外で{c['exclude_reff_gt_100']['fisher_self_matched_sigma_A_p2']:.3f}、"
      f"q99 winsorizeで{c['winsorize_reff_q0.99']['fisher_self_matched_sigma_A_p2']:.3f}。"
      "Fisher方式は裾の仮定（信号∝Reff²が大半径でも成立）に強く依存し、"
      "中央値錨・等重みと桁が違う。どれか一つを確定誤差にしない。",
      "",
      "## C. Planck/ACT共通ID集合（幾何のみ）",
      f"- Planck NSIDE256再計算はv171と一致（中心有効"
      f"{partC['gate_vs_v171']['centre_valid256']}、帯0–6≥90% "
      f"{partC['gate_vs_v171']['bands0_6_ge_0p9_256']}、全11帯≥90% "
      f"{partC['gate_vs_v171']['all11_ge_0p9_256']}）。"
      f"NSIDE512では帯0–6≥90% "
      f"{partC['planck512_convergence']['bands0_6_ge_0p9_512']}件"
      f"（256との重なり{partC['planck512_convergence']['overlap_256_512_bands0_6']}）、"
      f"全11帯≥90% {partC['planck512_convergence']['all11_ge_0p9_512']}件"
      f"（重なり{partC['planck512_convergence']['overlap_256_512_all11']}）。",
      "", "| 共通集合 | 共通 | Aのみ | Bのみ | Jaccard |", "|---|---|---|---|---|"]
for k, v in partC["intersections"].items():
    L.append(f"| {k} | {v['n_intersection']} | {v['n_a_only']} | "
             f"{v['n_b_only']} | {v['jaccard']:.3f} |")
L += ["", "共通ID一覧はJSONに保存。Planck 673件とACT 253件は別マスクの"
      "選択集合であり、同一視しない。標本の最終固定は本人の判断待ちで、"
      "BOSSのκを開く前に行う。",
      "",
      "## D. Claude追加査読の裁定",
      f"- 現行値は共通マスク後A {partD['D1_current_A_common_mask_v164']['overall_range'][0]:.2f}–"
      f"{partD['D1_current_A_common_mask_v164']['overall_range'][1]:.2f}"
      f"（current {partD['D1_current_A_common_mask_v164']['A_plus_const_all11_current_range'][0]:.2f}–"
      f"{partD['D1_current_A_common_mask_v164']['A_plus_const_all11_current_range'][1]:.2f}、"
      f"separated {partD['D1_current_A_common_mask_v164']['A_plus_const_all11_separated_range'][0]:.2f}–"
      f"{partD['D1_current_A_common_mask_v164']['A_plus_const_all11_separated_range'][1]:.2f}、v164再計算）。"
      "マスク前Aは現行値として引用しない。",
      "- v162のp主張は撤回として記録する。回転零分布のz/pはマスク前値に"
      "基づき、v164で置き換えられた。v172でも有意度は出さない。",
      "- S7/S11のΔA差（同一帯数で比較、JSON Part D）は標本変動の規模と"
      "区別できない。入れ子標本であり形式SEは参考値。",
      "- 中心帯符号差は後付け分割。誤差膨らみ1.2–1.5倍で記述的比は"
      "約1.7–2.1（Claudeの約1.9と整合）。多重性未補正、有意度とは言わない。",
      "- 共変量調整回帰は次標本の事前固定設計の主解析候補として採用する"
      "（既に見たNSAデータに遡って主解析にはしない）。",
      "- ACT253は矛盾確認に限る。A=1と2.8の分離は最も楽観的な方式でも"
      "約1.9、通常約1以下で、ACT雑音係数未実測のため実際はさらに弱い。"
      "判定文案はJSON Part Dに保存（未採用、固定は本人の判断・κ参照前）。",
      "",
      "## E. ChatGPT追加査読の裁定",
      f"- 半径列単位を別途確認: radius／楕円体軸ノルム幾何平均の中央値 "
      f"{partE['E1_radius_column_unit_separate']['radius_over_geometric_mean_axis_norms']['median']:.4f}で、"
      "半径は座標と同じ長さ単位（Mpc/h）。出典記録でもRvはh⁻¹Mpc。"
      "xyzからの推論だけではない。",
      f"- χs放射込み: {partE['E2_chi_s_radiation']['chi_s_no_radiation_mpc_h']:.0f}→"
      f"{partE['E2_chi_s_radiation']['chi_s_with_radiation_mpc_h']:.0f} Mpc/h"
      f"（{partE['E2_chi_s_radiation']['relative_change']:.2%}）。"
      f"σ_A中央値錨は{partE['E2_chi_s_radiation']['sigma_A_median_anchor_all1228_no_rad']:.3f}→"
      f"{partE['E2_chi_s_radiation']['sigma_A_median_anchor_all1228_rad']:.3f}で影響は無視できる。"
      "今後の事前固定では放射込みを採用する。",
      "- 適応設計は事前登録と呼ばず、探索的診断とする（v170 S7/S11・"
      "v172回帰とも）。事前登録の語はκ参照前に固定した設計に限る。",
      f"- 環境量E_i幾何診断（探索的）: E_i中央値 S11 "
      f"{env['by_group']['S11']['E_i']['median']:.2f}、残り124件 "
      f"{env['by_group']['remainder_S7_minus_S11']['E_i']['median']:.2f}、S7 "
      f"{env['by_group']['S7']['E_i']['median']:.2f}。"
      f"PR3最内帯とのSpearman ρ={env['regression_S7_band0']['planck_pr3_mv']['spearman_E_vs_band0']:.3f}。"
      "E_i・r_envの群別分布と調整回帰はJSON Part Eに保存。次設計では"
      "幾何診断として事前に定義して入れるか決める。",
      "",
      "## 注意",
      "- 形式SEはボイド独立仮定で、開口重なり・空間相関を含まない。",
      "- σ_Aは全てシナリオ値（文献錨・非効率仮定・重なり未算入）。"
      "ACT標本のσ_AはPlanck相当で、ACT雑音係数は未実測。",
      "- κ有意度・共通振幅は保留。凍結規則v4・13件ラベル不変。"]
(BH / "v172_checks.md").write_text("\n".join(L) + "\n")
print("done", round(time.time() - t0, 1))
for mname in kmaps:
    e = partA["band_means_x1e4"][mname]
    print(mname, "S7/S11/rem band0",
          [round(e[g]["band0"]["mean"], 1) for g in
           ("S7", "S11", "remainder_S7_minus_S11")],
          "diff", round(e["S11_minus_remainder_band0"]["difference_x1e4"], 1),
          "se", round(e["S11_minus_remainder_band0"]["formal_se_reference_independent"], 1))
for k, v in partC["intersections"].items():
    print(k, v["n_intersection"], v["n_a_only"], v["n_b_only"])
for name in ("all1228", "planck_bands0_6_ge_0p9_256", "act_bands0_6_ge_0p9_4096"):
    e = partB["by_set_and_p"][name]["p=2"]
    print(name, {k: round(v["matched_sigma_A"], 3) for k, v in e.items()})
