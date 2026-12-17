#!/usr/bin/env python3
"""v171: ChatGPT v168-169 review verification.

No sharing. No kappa significance. Frozen v4/labels unchanged.
BOSS kappa not read (geometry/mask only).

Checks:
1. NSA catalogue length unit: catalogue |xyz| vs comoving distance Dc(z)
   in Mpc and Mpc/h. Determines whether v168 (raw = Mpc/h) or a /H
   correction is right, and what v169 Rv=v_rad/H means.
2. Weight with lensing efficiency: w'=(1+z)(1-Dc/chi_s)R^2 for BOSS,
   NSA, literature anchor (z=0.55, R=41), same cosmology throughout
   (flat LCDM Om=0.315, h=0.674; chi_s from same integral to z=1100).
   Recompute median/RMS ratios, white-noise sigma_A, lit-anchor sigma_A.
3. BOSS all-1228 Planck PR3/PR4 common-mask (v164 common_t0p99,
   NSIDE256 galactic) band coverage, geometry only.
4. ACT subsets at v169 4096 IDs (253/56, also 410/200): sensitivity
   table with old and new weights.
"""
import hashlib, json
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u

BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
H = 0.674
EDGES = np.array([0, .125, .25, .375, .5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0])

# cosmology: flat LCDM Om=0.315, Dc in Mpc/h (c/H0 = 2997.92458 Mpc/h)
zz = np.concatenate([np.linspace(0, 2, 40001),
                     np.linspace(2, 1100, 20001)[1:]])
Ez = np.sqrt(0.315 * (1 + zz) ** 3 + 0.685)
Dc_grid = 2997.92458 * np.concatenate([[0], np.cumsum(
    0.5 * (1 / Ez[1:] + 1 / Ez[:-1]) * np.diff(zz))])
def dc_of(z): return np.interp(z, zz, Dc_grid)
chi_s = float(dc_of(1100.0))  # Mpc/h, same cosmology

# ---------- BOSS ----------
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
w_b_old = (1 + z_b) * r_b ** 2
w_b = (1 + z_b) * eff_b * r_b ** 2

# ---------- NSA 441 + unit determination ----------
vraw = np.loadtxt(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
dc_cat_all = np.linalg.norm(vraw[:, 0:3], axis=1)
ratio_mpch = dc_cat_all / dc_of(vraw[:, 3])          # =1 if raw is Mpc/h
ratio_mpc = dc_cat_all / (dc_of(vraw[:, 3]) / H)     # =1 if raw is Mpc
v_gal = SkyCoord(ra=vraw[:, 4] * u.deg, dec=vraw[:, 5] * u.deg).galactic
sel = (vraw[:, 3] > 0.02) & (vraw[:, 3] < 0.114) & (vraw[:, 6] >= 12.0) \
    & (np.abs(v_gal.b.deg) > 20.0)
assert sel.sum() == 441
z_n = vraw[sel, 3]; r_n = vraw[sel, 6]; dc_n = dc_cat_all[sel]
eff_n = 1 - dc_n / chi_s
w_n_old = (1 + z_n) * r_n ** 2
w_n = (1 + z_n) * eff_n * r_n ** 2

def ratios(wb, wn):
    return {"median_ratio": float(np.median(wb) / np.median(wn)),
            "rms_ratio": float(np.sqrt((wb**2).mean() / (wn**2).mean())),
            "fisher_ratio_all1228_over_nsa441":
                float(np.sqrt((wb**2).sum()) / np.sqrt((wn**2).sum()))}

depth = [((1 - 0.30) / b) / (1 - 0.007) for b in (2.2, 1.8)]
SIG = 1.5
white_old = SIG / ratios(w_b_old, w_n_old)["fisher_ratio_all1228_over_nsa441"]
white_new = SIG / ratios(w_b, w_n)["fisher_ratio_all1228_over_nsa441"]

# literature anchor with/without efficiency (same cosmology)
dc_lit = float(dc_of(0.55)); eff_lit = 1 - dc_lit / chi_s
w_lit_old = 1.55 * 41.0 ** 2
w_lit = 1.55 * eff_lit * 41.0 ** 2
def lit_sigma(wb, wlit):
    r = np.sqrt(1228 / 7378) * np.median(wb) / wlit
    matched = 0.21 / r
    return {"fisher_ratio_median_weight_approx": float(r),
            "matched_sigma_A": float(matched),
            "simple_stack_sigma_A_assumed_ineff_1p5_2p0":
                [float(matched * 1.5), float(matched * 2.0)]}
lit_old, lit_new = lit_sigma(w_b_old, w_lit_old), lit_sigma(w_b, w_lit)
adopted = lit_new["simple_stack_sigma_A_assumed_ineff_1p5_2p0"]

# ---------- Planck common mask coverage for BOSS (geometry only) ----------
pr3 = hp.ud_grade(hp.read_map(DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz").astype(float), 256)
pr4 = hp.ud_grade(hp.read_map(DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz").astype(float), 256)
valid = (pr3 >= 0.99) & (pr4 >= 0.99)  # v164 common_t0p99 (finite_both omitted: geometry)
gal = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).galactic
glon, glat = gal.l.deg, gal.b.deg
vec = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
cov = np.zeros((1228, 11)); tcnt = np.zeros((1228, 11))
for i in range(1228):
    c = hp.ang2vec(np.deg2rad(90 - glat[i]), np.deg2rad(glon[i]))
    pix = hp.query_disc(256, c, np.deg2rad(EDGES[-1] * theta_b[i]), inclusive=True)
    ca = vec[pix] @ c
    ec = np.cos(np.deg2rad(EDGES[1:] * theta_b[i]))
    band = np.searchsorted(-ec, -ca)
    for b in range(11):
        m = band == b
        tcnt[i, b] = m.sum()
        cov[i, b] = valid[pix[m]].mean() if m.any() else 0.0
centre_valid = valid[hp.ang2pix(256, np.deg2rad(90 - glat), np.deg2rad(glon))]
planck = {
    "mask": "v164 common_t0p99: NSIDE256 galactic, PR3 cov>=0.99 AND PR4 cov>=0.99",
    "fsky_valid256": float(valid.mean()),
    "n_centre_valid": int(centre_valid.sum()),
    "n_bands0_3_ge_0p9": int((cov[:, :4].min(1) >= .9).sum()),
    "n_bands0_6_ge_0p9": int((cov[:, :7].min(1) >= .9).sum()),
    "n_all11_ge_0p9": int((cov.min(1) >= .9).sum()),
    "n_all11_ge_0p5": int((cov.min(1) >= .5).sum()),
    "mean_band_coverage": cov.mean(0).tolist(),
    "median_band_coverage": np.median(cov, axis=0).tolist(),
    "per_void_coverage": cov.tolist(),
    "per_void_sample": sample.tolist(), "per_void_id": bid.tolist(),
}

# ---------- ACT subsets from v169 4096 IDs ----------
v169 = json.loads((BH / "v169_checks.json").read_text())["partB_boss4096"]
key = {(s, i): k for k, (s, i) in enumerate(zip(sample, bid))}
def mask_from_ids(idlist):
    m = np.zeros(1228, bool)
    for e in idlist: m[key[(e["sample"], e["id"])]] = True
    return m
act_masks = {
    "act_bands0_6_ge_0p9_4096": mask_from_ids(v169["ids_bands0_6_ge_0p9"]),
    "act_all11_ge_0p9_4096": mask_from_ids(v169["ids_all11_ge_0p9"]),
    "act_all11_ge_0p5_4096": mask_from_ids(v169["ids_all11_ge_0p5"]),
}
# centre-valid 410: from per-void coverage centre band>0 is not centre-valid;
# use v169 count only (IDs not stored); recompute not needed for table
def subset(name, m):
    fr_new = np.sqrt((w_b[m]**2).sum()) / np.sqrt((w_b**2).sum())
    fr_old = np.sqrt((w_b_old[m]**2).sum()) / np.sqrt((w_b_old**2).sum())
    return {"name": name, "n": int(m.sum()),
            "reff_median": float(np.median(r_b[m])),
            "z_median": float(np.median(z_b[m])),
            "sigma_A_count_scaling": [adopted[0] * np.sqrt(1228 / m.sum()),
                                      adopted[1] * np.sqrt(1228 / m.sum())],
            "sigma_A_wfisher_new": [adopted[0] / fr_new, adopted[1] / fr_new],
            "sigma_A_wfisher_old_weight": [adopted[0] / fr_old, adopted[1] / fr_old],
            "w_fisher_ratio_vs_all_new": float(fr_new)}
subs = [subset("all1228", np.ones(1228, bool))] + \
       [subset(k, m) for k, m in act_masks.items()] + \
       [subset("planck_bands0_6_ge_0p9", cov[:, :7].min(1) >= .9),
        subset("planck_all11_ge_0p9", cov.min(1) >= .9)]
assert subs[1]["n"] == 253 and subs[2]["n"] == 56 and subs[3]["n"] == 200

out = {
    "note": "ChatGPT v168-169 review verification; no kappa read (BOSS); "
            "no significance; frozen v4/labels unchanged; not shared",
    "nsa_unit": {
        "catalogue_dc_over_Dc_Mpc_h_median": float(np.median(ratio_mpch)),
        "catalogue_dc_over_Dc_Mpc_h_q10_q90":
            [float(np.quantile(ratio_mpch, .1)), float(np.quantile(ratio_mpch, .9))],
        "catalogue_dc_over_Dc_Mpc_median": float(np.median(ratio_mpc)),
        "conclusion": "raw xyz/radius are Mpc/h (ratio to Dc[Mpc/h]=1.000); "
                      "v168 raw-as-Mpc/h is correct, no 1/H^2 correction; "
                      "v169 Rv=v_rad/H converts Mpc/h -> Mpc for template "
                      "prefactor with Dc in Mpc and chi_s in Mpc"},
    "chi_s_Mpc_h_same_cosmology": chi_s,
    "efficiency_1_minus_Dc_chis": {
        "boss_median": float(np.median(eff_b)), "nsa_median": float(np.median(eff_n)),
        "lit_z0p55": float(eff_lit)},
    "weight_old_1pz_R2": ratios(w_b_old, w_n_old),
    "weight_new_with_efficiency": ratios(w_b, w_n),
    "depth_bias_factor_range": depth,
    "white_noise_sigma_A_all1228_anchor1p5": {"old": float(white_old),
                                               "new": float(white_new)},
    "white_depth_corrected_new": [float(white_new / depth[1]),
                                  float(white_new / depth[0])],
    "lit_anchor": {"old": lit_old, "new": lit_new},
    "planck_common_mask_boss": planck,
    "subsets": subs,
    "warnings": [
        "sigma_A ranges remain scenario values: median-weight lit anchor, "
        "assumed inefficiency 1.5-2.0, void overlap/covariance not included",
        "ACT subset sigma are Planck-equivalent; ACT noise factor unmeasured",
        "Planck coverage at NSIDE256 pixel-centre (v164 definition); "
        "inner bands have few pixels for small theta"],
}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))

r_old, r_new = out["weight_old_1pz_R2"], out["weight_new_with_efficiency"]
lines = [
    "# v171: ChatGPT v168–v169査読の検証（κ未参照・BOSS κ未参照）",
    "",
    "凍結規則v4・13件ラベル不変。共有なし。κ有意度は出さない。",
    "",
    "## 1. NSA単位：v168が正しく、補正は不要",
    f"- カタログ |xyz| / Dc(z)[Mpc/h] 中央値 = {np.median(ratio_mpch):.4f}"
    f"（q10–q90 {np.quantile(ratio_mpch,.1):.4f}–{np.quantile(ratio_mpch,.9):.4f}）。"
    f"|xyz| / Dc[Mpc] 中央値 = {np.median(ratio_mpc):.4f} ≈ h。",
    "- つまり生の xyz・radius は **Mpc/h**。v168の生値=Mpc/hは正しく、",
    "  ChatGPTの条件付き概算（σ_A 0.045→0.099等）は適用されない。",
    "- v169の Rv=v_rad/H は Mpc/h→Mpc 変換で、Dc・χsもMpcに揃えた",
    "  テンプレート前因子用。単位の不整合はない。",
    "",
    "## 2. レンズ効率 (1−Dc/χs) を入れた重み",
    f"- 効率中央値: BOSS {np.median(eff_b):.3f}、NSA {np.median(eff_n):.3f}、"
    f"文献(z=0.55) {eff_lit:.3f}（χs={chi_s:.0f} Mpc/h、同一宇宙論）。",
    f"- 中央値比 BOSS/NSA: {r_old['median_ratio']:.1f} → {r_new['median_ratio']:.1f}倍、"
    f"RMS比: {r_old['rms_ratio']:.1f} → {r_new['rms_ratio']:.1f}倍。",
    f"- 白色雑音σ_A（全1228、錨1.5）: {white_old:.3f} → {white_new:.3f}"
    f"（深さ補正後 {white_new/depth[1]:.2f}–{white_new/depth[0]:.2f}）。依然シナリオ値。",
    f"- 文献錨σ_A（単純スタック仮定込み）: "
    f"{lit_old['simple_stack_sigma_A_assumed_ineff_1p5_2p0'][0]:.2f}–"
    f"{lit_old['simple_stack_sigma_A_assumed_ineff_1p5_2p0'][1]:.2f} → "
    f"**{adopted[0]:.2f}–{adopted[1]:.2f}**。効率はBOSS・文献の両方に入るため変化は小さい。",
    "",
    "## 3. BOSS全1228件のPlanck共通マスク被覆（幾何のみ）",
    f"- 中心有効 {planck['n_centre_valid']}/1228、帯0–3≥90% {planck['n_bands0_3_ge_0p9']}件、"
    f"帯0–6≥90% {planck['n_bands0_6_ge_0p9']}件、全11帯≥90% {planck['n_all11_ge_0p9']}件、"
    f"全11帯≥50% {planck['n_all11_ge_0p5']}件（fsky={planck['fsky_valid256']:.3f}）。",
    f"- 帯平均被覆: 中心 {cov.mean(0)[0]:.2f} → 遠方 {cov.mean(0)[-1]:.2f}。",
    "「Planck全1228件」は被覆率込みで読む必要がある（中心有効は上記）。",
    "",
    "## 4. 部分集合の感度（Planck相当、新重み・文献錨）",
    "| 標本 | n | Reff中央値 | σ_A件数換算 | σ_A w-Fisher |",
    "|---|---|---|---|---|",
]
for s in subs:
    lines.append(f"| {s['name']} | {s['n']} | {s['reff_median']:.1f} | "
                 f"{s['sigma_A_count_scaling'][0]:.2f}–{s['sigma_A_count_scaling'][1]:.2f} | "
                 f"{s['sigma_A_wfisher_new'][0]:.2f}–{s['sigma_A_wfisher_new'][1]:.2f} |")
lines += ["", "ACT 253/56はv169の4096確定IDで再計算済み。σ_Aは依然、",
          "中央値重み文献錨＋非効率仮定＋重なり未算入のシナリオ値。"]
Path(__file__).with_suffix(".md").write_text("\n".join(lines) + "\n")
print("unit ratio Mpch", np.median(ratio_mpch), "Mpc", np.median(ratio_mpc))
print("eff boss/nsa/lit", np.median(eff_b), np.median(eff_n), eff_lit)
print("ratios old", r_old); print("ratios new", r_new)
print("white", white_old, white_new, "lit", lit_old, lit_new)
print("planck", {k: planck[k] for k in planck if k.startswith("n_")},
      "fsky", planck["fsky_valid256"], "mean cov", np.round(cov.mean(0), 3))
for s in subs: print(s["name"], s["n"], [round(x, 2) for x in s["sigma_A_count_scaling"]],
                     [round(x, 2) for x in s["sigma_A_wfisher_new"]])
