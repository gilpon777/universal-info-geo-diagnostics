#!/usr/bin/env python3
"""v185: Claude v178 review verification.

1. l-decomposition arithmetic (shares, denominator correction, sd error).
2. Disc-average low-l window W_l(r) exact.
3. D(r)=c+b/r GLS fit with analytic phase-randomization covariance
   across radii (weight-map method, as v177/v178).
4. z(r) and annulus z, descriptive only.
5. Observed low-l contribution to group diff (l-filtered maps).
No BOSS/ACT kappa. No significance/p-value. Frozen v4/13 unchanged.
"""
import hashlib, json, time
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.special import eval_legendre

t0 = time.time()
BH = Path.home()/"workspace/bh_search"
DATA = Path.home()/"workspace/info_geo_diag/void_validation/data"
H = 0.674

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# ---- voids / sample (as v177) ----
vraw = np.loadtxt(DATA/"V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_gal = SkyCoord(ra=vraw[:, 4]*u.deg, dec=vraw[:, 5]*u.deg).galactic
sel = (vraw[:, 3] > 0.02) & (vraw[:, 3] < 0.114) & (vraw[:, 6] >= 12.0) \
    & (np.abs(v_gal.b.deg) > 20.0)
assert sel.sum() == 441
lon, lat = v_gal.l.deg[sel], v_gal.b.deg[sel]
r_n = vraw[sel, 6]; xyz = vraw[sel, 0:3]
dc_n = np.linalg.norm(xyz, axis=1)
TH = np.degrees(np.arctan2(r_n, dc_n))
CENTRE_VEC = np.array([hp.ang2vec(np.deg2rad(90-lat[i]), np.deg2rad(lon[i]))
                       for i in range(441)])

def trunc_alm(alm, lmax=1024):
    alm = alm.astype(np.complex128)
    l0 = hp.Alm.getlmax(len(alm)); ls, ms = hp.Alm.getlm(lmax)
    return alm[hp.Alm.getidx(l0, ls, ms)]

LS, MS = hp.Alm.getlm(1024)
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
    "v175_json": BH/"v175_checks.json", "v177_json": BH/"v177_checks.json",
    "v178_json": BH/"v178_checks.json", "v179_json": BH/"v179_checks.json",
}
input_sha256 = {k: {"path": str(p), "sha256": sha256(p)}
                for k, p in input_files.items()}

pr3_m = hp.read_map(input_files["pr3_mask2048"]).astype(float)
pr4_m = hp.read_map(input_files["pr4_mask2048"]).astype(float)
common256 = (hp.ud_grade(pr3_m, 256) >= 0.99) & (hp.ud_grade(pr4_m, 256) >= 0.99)
VEC256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T

# sample definition needs boundary distance (v177): replicate
from scipy.spatial import cKDTree
common2048 = (pr3_m > 0.5) & (pr4_m > 0.5)
tree = cKDTree(np.array(hp.pix2vec(2048, np.where(~common2048)[0])).T)
chord, _ = tree.query(VEC256, workers=1)
dist_deg = np.degrees(2*np.arcsin(np.clip(chord/2, 0, 1))); del tree, chord
EDGES11 = np.array([0, .125, .25, .375, .5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0])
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
print("sample gate ok", round(time.time()-t0, 1), flush=True)

alm1024 = {}
for name, dk, mk in (("pr3_mv", "pr3_mv_dat_klm", "pr3_mv_mf_klm"),
                     ("pr4_mv", "pr4_mv_dat_klm", "pr4_mv_mf_klm")):
    alm = (hp.read_alm(input_files[dk]).astype(np.complex128)
           - hp.read_alm(input_files[mk]).astype(np.complex128))
    alm1024[name] = trunc_alm(alm, 1024)
bl05 = hp.gauss_beam(np.deg2rad(0.5), lmax=1024)

def beamwin256(alm1024_in, lmask=None):
    a = alm1024_in * bl05[LS]
    if lmask is not None:
        a = np.where(lmask, a, 0.0)
    return hp.ud_grade(hp.alm2map(a, 512), 256)

# ---- pixel lists: band0, fixed discs, annuli ----
RADII = [0.375, 0.475, 0.5, 0.66, 0.75]
ANNULI = [(0.0, 0.375), (0.375, 0.475), (0.475, 0.5), (0.5, 0.66),
          (0.66, 0.75), (0.75, 1.0), (1.0, 1.5)]
def pix_list(r_in, r_out):
    out = []
    for i in range(441):
        c = CENTRE_VEC[i]
        pix = hp.query_disc(256, c, np.deg2rad(r_out), inclusive=True)
        ca = VEC256[pix] @ c
        keep = ca >= np.cos(np.deg2rad(r_out))
        if r_in > 0:
            keep &= ca < np.cos(np.deg2rad(r_in))
        out.append(pix[keep & common256[pix]])
    return out

band0_pix = []
for i in range(441):
    c = CENTRE_VEC[i]
    pix = hp.query_disc(256, c, np.deg2rad(0.125*TH[i]), inclusive=True)
    ca = VEC256[pix] @ c
    pix = pix[ca >= np.cos(np.deg2rad(0.125*TH[i]))]
    band0_pix.append(pix[common256[pix]])

disc_pix = {r: pix_list(0.0, r) for r in RADII}
ann_pix = {a: pix_list(*a) for a in ANNULI}

def measure(plists, kmap):
    y = np.full(441, np.nan)
    for i, p in enumerate(plists):
        if len(p):
            v = kmap[p]; v = v[np.isfinite(v) & (v > -1e20)]
            if len(v): y[i] = v.mean()*1e4
    return y

def gdiff(y):
    return float(np.nanmean(y[S11]) - np.nanmean(y[REM]))

# ---- weight maps (512) for analytic covariance ----
PARENT512 = hp.ud_grade(np.arange(hp.nside2npix(256), dtype=float), 512).astype(int)
def weight_alm(plists):
    # group mean over finite voids, as v179
    w = np.zeros(hp.nside2npix(512))
    for mask, sign in ((S11, +1.0), (REM, -1.0)):
        idx = [i for i in np.where(mask)[0] if len(plists[i])]
        for i in idx:
            p = plists[i]
            lut = np.zeros(hp.nside2npix(256), bool); lut[p] = True
            w[lut[PARENT512]] += sign/(len(idx)*len(p)*4)
    return hp.map2alm(w, lmax=1024)

print("building weight alms", round(time.time()-t0, 1), flush=True)
W = {"band0": weight_alm(band0_pix)}
for r in RADII: W[f"disc{r}"] = weight_alm(disc_pix[r])
for a in ANNULI: W[f"ann{a[0]}-{a[1]}"] = weight_alm(ann_pix[a])
FAC = 1e4 * hp.nside2npix(512)/(4*np.pi)

def analytic_cov(name, keys, lmin=2, lmax=None):
    A = alm1024[name] * bl05[LS]
    Z = np.array([np.conj(W[k]) * A for k in keys])  # (nkey, nalm)
    selm = (LS >= lmin) & ((LS <= lmax) if lmax is not None else True)
    Z = Z[:, selm]; ms = MS[selm]
    cov = np.zeros((len(keys), len(keys)))
    pos = ms > 0
    cov += 2*np.real(Z[:, pos] @ np.conj(Z[:, pos]).T)
    cov += np.real(Z[:, ~pos] @ Z[:, ~pos].T)
    return cov * FAC**2

# gate: band0 analytic sd vs v178
v178 = json.loads((BH/"v178_checks.json").read_text())
gate = {}
for name in ("pr3_mv", "pr4_mv"):
    sd = float(np.sqrt(analytic_cov(name, ["band0"])[0, 0]))
    ref = v178["l_decomposition_check"]["by_map"][name]["analytic_total_sd_x1e4"]
    gate[name] = {"analytic_band0_sd": sd, "v178": ref, "rel_diff": sd/ref-1}
print("gate", gate, flush=True)

# ---- 1. arithmetic ----
arith = {}
for name in ("pr3_mv", "pr4_mv"):
    d = v178["l_decomposition_check"]["by_map"][name]
    tot_a = d["analytic_total_sd_x1e4"]; tot_s = d["empirical_phase_sim_sd_x1e4"]
    n = d["n_phase_sims"]
    v_lt5 = d["l_lt_5_sd_x1e4"]**2; v_lt10 = d["l_lt_10_sd_x1e4"]**2
    arith[name] = {
        "variance_shares_of_analytic_total": {
            "l_lt_5": v_lt5/tot_a**2,
            "l_5_to_9": (v_lt10-v_lt5)/tot_a**2,
            "l_ge_10": 1-v_lt10/tot_a**2},
        "l_lt_10_share_of_analytic_total": v_lt10/tot_a**2,
        "l_lt_10_variance_over_empirical_sim_variance": v_lt10/tot_s**2,
        "analytic_total_sd": tot_a, "empirical_sim_sd": tot_s, "n_sims": n,
        "sim_sd_relative_standard_error_gaussian_approx": 1/np.sqrt(2*(n-1)),
        "sim_minus_analytic_over_sd_of_sd_approx":
            (tot_s-tot_a)/(tot_a/np.sqrt(2*(n-1))),
        "note": "91.6% is share of analytic variance (135.8^2); ratio to "
                "empirical sim variance (143.1^2) is a different quantity "
                "(~82.6% PR3), not 92.5% — see MD discussion. Claude's "
                "92.5% appears to rescale share by (143.1/135.8) approx "
                "linearly; variance ratio rescales by square."}
print("arith", arith, flush=True)

# ---- 2. disc window ----
def disc_window(l, r_deg):
    if l == 0: return 1.0
    x = np.cos(np.deg2rad(r_deg))
    return float((eval_legendre(l-1, x)-eval_legendre(l+1, x))/((2*l+1)*(1-x)))

window = {"definition": "W_l(r) = disc-average of P_l(cos theta) = "
                        "[P_{l-1}(x)-P_{l+1}(x)]/[(2l+1)(1-x)], x=cos r; "
                        "response of disc mean to a spherical-harmonic mode "
                        "relative to centre value (before 0.5deg beam)",
          "by_radius": {}}
for r in RADII:
    ws = {l: disc_window(l, r) for l in range(0, 21)}
    window["by_radius"][str(r)] = {
        "W_l_0_to_20": ws,
        "min_W_l_le_9": min(ws[l] for l in range(10)),
        "W_9": ws[9], "W_5": ws[5]}
# with beam: relative l<=9 vs l=0
window["beam_bl_l_le_9"] = {int(l): float(bl05[l]) for l in range(10)}

# ---- 3/4. D(r), covariance, GLS fit, z ----
v179 = json.loads((BH/"v179_checks.json").read_text())
results = {}
for name in ("pr3_mv", "pr4_mv"):
    kmap = beamwin256(alm1024[name])
    D = np.array([gdiff(measure(disc_pix[r], kmap)) for r in RADII])
    keys = [f"disc{r}" for r in RADII]
    cov_all = analytic_cov(name, keys)
    cov_hi = analytic_cov(name, keys, lmin=10)
    cov_lo = analytic_cov(name, keys, lmin=2, lmax=9)
    sd_all = np.sqrt(np.diag(cov_all)); sd_hi = np.sqrt(np.diag(cov_hi))
    sd_lo = np.sqrt(np.diag(cov_lo))
    X = np.column_stack([np.ones(len(RADII)), 1/np.array(RADII)])
    fits = {}
    for lab, C in (("full_phase_cov", cov_all), ("l_ge_10_cov", cov_hi),
                   ("ols_identity", np.eye(len(RADII)))):
        Ci = np.linalg.inv(C)
        beta = np.linalg.inv(X.T @ Ci @ X) @ (X.T @ Ci @ D)
        bcov = np.linalg.inv(X.T @ Ci @ X)
        resid = D - X @ beta
        fits[lab] = {"c_x1e4": float(beta[0]), "b_x1e4_deg": float(beta[1]),
                     "se_c": float(np.sqrt(bcov[0, 0])),
                     "se_b": float(np.sqrt(bcov[1, 1])),
                     "corr_c_b": float(bcov[0, 1]/np.sqrt(bcov[0, 0]*bcov[1, 1])),
                     "residuals_x1e4": resid.tolist(),
                     "chi2_descriptive": float(resid @ Ci @ resid),
                     "dof": len(RADII)-2}
    # annuli
    akeys = [f"ann{a[0]}-{a[1]}" for a in ANNULI]
    Dann = np.array([gdiff(measure(ann_pix[a], kmap)) for a in ANNULI])
    acov = analytic_cov(name, akeys); acov_hi = analytic_cov(name, akeys, lmin=10)
    asd = np.sqrt(np.diag(acov)); asd_hi = np.sqrt(np.diag(acov_hi))
    # observed l-filtered contributions
    obs_l = {}
    for lab, lm in (("l_lt_5", LS < 5), ("l_5_to_9", (LS >= 5) & (LS < 10)),
                    ("l_lt_10", (LS >= 2) & (LS < 10)), ("l_ge_10", LS >= 10),
                    ("l_lt_2", LS < 2)):
        km = beamwin256(alm1024[name], lm)
        obs_l[lab] = {"band0_diff_x1e4": gdiff(measure(band0_pix, km)),
                      "disc_diff_x1e4": {str(r): gdiff(measure(disc_pix[r], km))
                                         for r in RADII}}
    results[name] = {
        "D_disc_x1e4": D.tolist(), "radii_deg": RADII,
        "sd_null_full_phase_x1e4": sd_all.tolist(),
        "sd_null_l_ge_10_x1e4": sd_hi.tolist(),
        "sd_null_l_lt_10_x1e4": sd_lo.tolist(),
        "z_full_descriptive": (D/sd_all).tolist(),
        "z_l_ge_10_descriptive": (D/sd_hi).tolist(),
        "corr_matrix_full": (cov_all/np.outer(sd_all, sd_all)).tolist(),
        "fits_D_eq_c_plus_b_over_r": fits,
        "annuli": {"edges_deg": ANNULI, "diff_x1e4": Dann.tolist(),
                   "sd_null_full_x1e4": asd.tolist(),
                   "sd_null_l_ge_10_x1e4": asd_hi.tolist(),
                   "z_full_descriptive": (Dann/asd).tolist(),
                   "z_l_ge_10_descriptive": (Dann/asd_hi).tolist()},
        "observed_l_filtered_contributions": obs_l,
        "band0_diff_beamwin_x1e4": gdiff(measure(band0_pix, kmap)),
    }
    print(name, "D", np.round(D, 1), "sd", np.round(sd_all, 1),
          "sd_hi", np.round(sd_hi, 1), "fit_full c,b",
          round(fits["full_phase_cov"]["c_x1e4"], 1),
          round(fits["full_phase_cov"]["b_x1e4_deg"], 1),
          "se_c", round(fits["full_phase_cov"]["se_c"], 1), flush=True)

out = {"note": "v185 Claude v178 review verification; descriptive only, "
               "no significance/p-value; BOSS/ACT kappa untouched",
       "input_sha256": input_sha256, "gate_band0_analytic_sd": gate,
       "l_arithmetic": arith, "disc_window": window, "by_map": results,
       "warnings": [
           "z values are descriptive ratios under phase-randomization null "
           "(preserves |alm| incl. reconstruction residuals); not significance",
           "radii/annuli are correlated measurements of same data; "
           "multiplicity uncorrected; S11/remainder adaptive exploratory split",
           "analytic covariance assumes phase randomization of dat-mf alm; "
           "reconstruction systematics with radius dependence not separated",
           "beamwin256 (harmonic 0.5deg) vs pipeline256 smoothing differ "
           "slightly; D values may differ from v175 by <~1 x1e-4",
           "annulus 0.475-0.5deg median 1 valid pixel; pixelisation-dominated"],
       "runtime_s": time.time()-t0}
(BH/"v185_checks.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print("json written", round(time.time()-t0, 1))

# ---- MD ----
def f1(x): return f"{x:.1f}"
lines = ["# v185: Claude v178査読の検証", "",
         "記述的検証のみ。有意度・p値は出さない。BOSS/ACT κ未読。凍結v4・13件不変。", "",
         "## 1. l分解の算術", ""]
for name in ("pr3_mv", "pr4_mv"):
    a = arith[name]; s = a["variance_shares_of_analytic_total"]
    lines.append(f"- {name}: 分散割合 l<5 {s['l_lt_5']*100:.1f}% / "
                 f"5≤l<10 {s['l_5_to_9']*100:.1f}% / l≥10 {s['l_ge_10']*100:.1f}%"
                 f"（解析全体sd {a['analytic_total_sd']:.1f} に対する割合）。"
                 f"l<10割合は解析分散比 {a['l_lt_10_share_of_analytic_total']*100:.1f}%、"
                 f"実測sim分散（{a['empirical_sim_sd']:.1f}²）比では "
                 f"{a['l_lt_10_variance_over_empirical_sim_variance']*100:.1f}%。"
                 f"sim sdの相対推定誤差≈{a['sim_sd_relative_standard_error_gaussian_approx']*100:.1f}%"
                 f"（n={a['n_sims']}）、解析との差はその約"
                 f"{abs(a['sim_minus_analytic_over_sd_of_sd_approx']):.1f}σ相当。")
lines += ["", "注: Claudeの「143.1に対して約92.5%」は分散比としては再現しない"
          "（正しくは上記のとおり実測sim分散比で約83%）。91.6%は解析分散に対する割合として正しい。", "",
          "## 2. 円盤平均の低l窓", "",
          window["definition"], ""]
for r in RADII:
    w = window["by_radius"][str(r)]
    lines.append(f"- r={r}°: min W_l (l≤9) = {w['min_W_l_le_9']:.5f}、W_9={w['W_9']:.5f}")
lines += ["", "## 3. D(r)=c+b/r フィットと z(r)（記述）", ""]
for name in ("pr3_mv", "pr4_mv"):
    R = results[name]
    lines.append(f"### {name}")
    lines.append("| r[deg] | D | sd(全体) | sd(l≥10) | z(全体) | z(l≥10) |")
    lines.append("|---|---|---|---|---|---|")
    for i, r in enumerate(RADII):
        lines.append(f"| {r} | {R['D_disc_x1e4'][i]:.1f} | "
                     f"{R['sd_null_full_phase_x1e4'][i]:.1f} | "
                     f"{R['sd_null_l_ge_10_x1e4'][i]:.1f} | "
                     f"{R['z_full_descriptive'][i]:.2f} | "
                     f"{R['z_l_ge_10_descriptive'][i]:.2f} |")
    for lab, ft in R["fits_D_eq_c_plus_b_over_r"].items():
        lines.append(f"- {lab}: c={ft['c_x1e4']:.1f}±{ft['se_c']:.1f}、"
                     f"b={ft['b_x1e4_deg']:.1f}±{ft['se_b']:.1f} ×10⁻⁴"
                     f"（χ²記述 {ft['chi2_descriptive']:.1f}/dof{ft['dof']}、"
                     f"残差最大 {max(abs(x) for x in ft['residuals_x1e4']):.1f}）")
    ann = R["annuli"]
    lines.append("- 環帯 z(全体)/z(l≥10): " + "; ".join(
        f"{a[0]}–{a[1]}° {ann['diff_x1e4'][i]:.1f} "
        f"({ann['z_full_descriptive'][i]:.2f}/{ann['z_l_ge_10_descriptive'][i]:.2f})"
        for i, a in enumerate(ANNULI)))
    ol = R["observed_l_filtered_contributions"]
    lines.append("- 観測されたl成分の寄与（band0群差）: " + "; ".join(
        f"{k} {v['band0_diff_x1e4']:.1f}" for k, v in ol.items()) + " ×10⁻⁴")
    lines.append("")
lines += ["## 読み", "",
          "- 低l窓は全半径でほぼ1であり、低l成分は半径依存をほぼ持たない。"
          "観測D(r)の半径依存（c+b/rのb成分）は低lでは説明できず、"
          "観測された低l寄与自体も小さい（上記）。",
          "- ただしcの不確かさは大きく（全体共分散で±127–135、l≥10共分散でも±36–37；"
          "OLSのc≈0/13は相関を無視した値）、"
          "「主体が高l」と言えるのは半径依存部分についてであり、"
          "半径に依らない成分の帰属は未分離。再構成系統が半径依存を持てば同じ形を作りうる。",
          "- α≈−1は零分布sdの1/r的振る舞いでも出るため、識別力はz(r)・環帯zの側にある"
          "（いずれも記述値、多重性未補正）。",
          "- 誤差報告には「零分布の低l幅」と「観測された低l寄与」を併記する。", "",
          "## 注意", ""] + [f"- {w}" for w in out["warnings"]] + \
         [f"- 実行時間 {out['runtime_s']:.0f}秒。"]
(BH/"v185_checks.md").write_text("\n".join(lines)+"\n")
print("md written")
