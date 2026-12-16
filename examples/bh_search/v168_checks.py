#!/usr/bin/env python3
"""v168: BOSS quality-cut void sensitivity recalculation from Reff and z.

Responds to Claude v163 review: per-void S/N and sigma_A from actual
Reff/z distributions. No kappa values are read (geometry/mask only for
ACT subsets). No sharing. No kappa significance. Frozen rules v4 and
13 labels unchanged.

Formulae (existing, v127/v151 template prefactor; Claude v163 scaling):
  signal prefactor per void  P = (1+z) * Dc * (1-Dc/chi_s) * R
  white-noise disc/band noise sigma ~ 1/theta ~ Dc/R
  => per-void S/N weight     w = (1+z) * R^2   (Dc cancels)
Depth/bias correction scenario: central galaxy density g_BOSS=0.30
(Mao et al. 2017 abstract) vs NSA profile centre g=0.007 (v127 PROF_G),
matter contrast ~(g-1)/b, b_BOSS=1.8-2.2, b_NSA=1 (template value).
Literature anchor: Raghunathan et al. 2020, 7378 CMASS voids,
median rv=41 Mpc/h, z=0.55, matched-filter sigma_A=0.21 (Planck 2018).
"""
import hashlib, json
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.cosmology import Planck18

BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
H = 0.674
EDGES = [0, .125, .25, .375, .5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0]

# ---------- BOSS quality-cut catalogue ----------
mrt = DATA / "boss_voids/mao2017_mrt.txt"
rows = []
for line in mrt.read_text().splitlines():
    p = line.split()
    if len(p) == 14 and p[0] in ("CMASS", "LOWZ"):
        rows.append(p)
assert len(rows) == 1228
sample = np.array([p[0] + " " + p[1] for p in rows])
ra = np.array([float(p[3]) for p in rows]); dec = np.array([float(p[4]) for p in rows])
z_b = np.array([float(p[5]) for p in rows]); r_b = np.array([float(p[8]) for p in rows])
delmin = np.array([float(p[10]) for p in rows])

zz = np.linspace(0, 1.0, 20001)
Ez = np.sqrt(0.315 * (1 + zz) ** 3 + 0.685)
Dc_grid = 2997.92458 * np.concatenate([[0], np.cumsum(
    0.5 * (1 / Ez[1:] + 1 / Ez[:-1]) * np.diff(zz))])  # Mpc/h
dc_b = np.interp(z_b, zz, Dc_grid)
chi_s = Planck18.comoving_distance(1100).value * H  # Mpc/h
theta_b = np.degrees(np.arctan(r_b / dc_b))
w_b = (1 + z_b) * r_b ** 2
pref_b = (1 + z_b) * dc_b * (1 - dc_b / chi_s) * r_b

# ---------- NSA 441 (existing selection, v127/v151) ----------
vraw = np.loadtxt(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_gal = SkyCoord(ra=vraw[:, 4] * u.deg, dec=vraw[:, 5] * u.deg).galactic
sel = (vraw[:, 3] > 0.02) & (vraw[:, 3] < 0.114) & (vraw[:, 6] >= 12.0) \
    & (np.abs(v_gal.b.deg) > 20.0)
z_n = vraw[sel, 3]; r_n = vraw[sel, 6]           # Mpc/h
dc_n = np.linalg.norm(vraw[sel, 0:3], axis=1)    # Mpc/h
theta_n = np.degrees(np.arctan(r_n / dc_n))
w_n = (1 + z_n) * r_n ** 2
pref_n = (1 + z_n) * dc_n * (1 - dc_n / chi_s) * r_n
assert sel.sum() == 441

# ---------- ACT subsets (geometry only, v163 mask definition) ----------
valid = np.load(DATA / "act_dr6_lensing_v1/"
                "mask_act_dr6_baseline_nside256_equatorial.npz"
                )["frac_ge_0p99"] >= 0.99
vec = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
cov = np.zeros((len(rows), 11))
for i in range(len(rows)):
    c = hp.ang2vec(np.deg2rad(90 - dec[i]), np.deg2rad(ra[i]))
    pix = hp.query_disc(256, c, np.deg2rad(EDGES[-1] * theta_b[i]),
                        inclusive=True)
    cosang = vec[pix] @ c
    ec = np.cos(np.deg2rad(np.array(EDGES[1:]) * theta_b[i]))
    band = np.searchsorted(-ec, -cosang)
    for b in range(11):
        m = band == b
        cov[i, b] = valid[pix[m]].mean() if m.any() else 0.0
centre_valid = valid[hp.ang2pix(256, np.deg2rad(90 - dec), np.deg2rad(ra))]

def dist(x):
    return {"median": float(np.median(x)),
            "q10": float(np.quantile(x, .1)), "q90": float(np.quantile(x, .9)),
            "mean": float(x.mean())}

SIGMA_NSA = 1.5  # Claude anchor; v164 separated formal SE ~1.44
fisher_nsa = np.sqrt((w_n ** 2).sum())

def subset(name, mask):
    fr = np.sqrt((w_b[mask] ** 2).sum()) / np.sqrt((w_b ** 2).sum())
    return {"name": name, "n": int(mask.sum()),
            "z": dist(z_b[mask]), "reff_mpc_h": dist(r_b[mask]),
            "theta_deg": dist(theta_b[mask]),
            "w_fisher_ratio_vs_all1228": float(fr),
            "sigma_A_naive_white_anchor_nsa1p5":
                float(SIGMA_NSA * fisher_nsa / np.sqrt((w_b[mask] ** 2).sum())),
            "sigma_A_count_scaling_from_all_range": None}  # filled below

subs = [subset("all1228", np.ones(len(rows), bool)),
        subset("act_centre_valid", centre_valid),
        subset("act_bands0_6_cov_ge_0p9_nside256", cov[:, :7].min(1) >= .9),
        subset("act_all11_cov_ge_0p9_nside256", cov.min(1) >= .9),
        subset("cmass_only", np.array([s.startswith("CMASS") for s in sample])),
        subset("lowz_only", np.array([s.startswith("LOWZ") for s in sample]))]
assert subs[1]["n"] == 408 and subs[2]["n"] == 243 and subs[3]["n"] == 51

# depth/bias correction factor range
depth_factors = [((1 - 0.30) / b) / ((1 - 0.007) / 1.0) for b in (2.2, 1.8)]
# literature anchor scaling (median-weight approximation, same depth)
w_lit = (1 + 0.55) * 41.0 ** 2
lit_ratio = np.sqrt(1228 / 7378) * (np.median(w_b) / w_lit)
sigma_lit_matched = 0.21 / lit_ratio
ineff = (1.5, 2.0)  # assumed simple-stack vs matched-filter penalty
sigma_all_adopted = (sigma_lit_matched * ineff[0],
                     sigma_lit_matched * ineff[1])
for s in subs:
    s["sigma_A_depth_bias_corrected_white_range"] = [
        s["sigma_A_naive_white_anchor_nsa1p5"] / depth_factors[1],
        s["sigma_A_naive_white_anchor_nsa1p5"] / depth_factors[0]]
    s["sigma_A_count_scaling_from_all_range"] = [
        float(sigma_all_adopted[0] * np.sqrt(1228 / s["n"])),
        float(sigma_all_adopted[1] * np.sqrt(1228 / s["n"]))]
    s["sigma_A_wfisher_scaling_from_all_range"] = [
        float(sigma_all_adopted[0] / s["w_fisher_ratio_vs_all1228"]),
        float(sigma_all_adopted[1] / s["w_fisher_ratio_vs_all1228"])]

# overlap geometry (3D centre separations)
xyz = np.stack([dc_b * np.cos(np.deg2rad(dec)) * np.cos(np.deg2rad(ra)),
                dc_b * np.cos(np.deg2rad(dec)) * np.sin(np.deg2rad(ra)),
                dc_b * np.sin(np.deg2rad(dec))], axis=1)
nn = np.zeros(len(rows), int)
for i in range(len(rows)):
    d = np.linalg.norm(xyz - xyz[i], axis=1); d[i] = 1e18
    nn[i] = int(np.sum(d < r_b[i] + r_b))

out = {
    "note": "sensitivity forecast only; no kappa read; no significance; "
            "frozen v4/labels unchanged; not shared",
    "catalogue_sha256": hashlib.sha256(mrt.read_bytes()).hexdigest(),
    "boss_all1228": {"z": dist(z_b), "reff_mpc_h": dist(r_b),
                     "theta_deg": dist(theta_b), "delmin": dist(delmin),
                     "by_sample_n": {s: int((sample == s).sum())
                                     for s in sorted(set(sample))}},
    "nsa441": {"z": dist(z_n), "reff_mpc_h": dist(r_n),
               "theta_deg": dist(theta_n)},
    "per_void_weight_w_eq_1pz_R2": {
        "median_ratio_boss_over_nsa": float(np.median(w_b) / np.median(w_n)),
        "rms_ratio_boss_over_nsa": float(np.sqrt((w_b**2).mean() /
                                                 (w_n**2).mean())),
        "depth_bias_factor_range_b1p8_2p2": depth_factors,
        "median_ratio_depth_corrected_range": [
            float(np.median(w_b) / np.median(w_n) * depth_factors[0]),
            float(np.median(w_b) / np.median(w_n) * depth_factors[1])],
        "rms_ratio_depth_corrected_range": [
            float(np.sqrt((w_b**2).mean() / (w_n**2).mean())
                  * depth_factors[0]),
            float(np.sqrt((w_b**2).mean() / (w_n**2).mean())
                  * depth_factors[1])]},
    "signal_prefactor_ratio_median_boss_over_nsa":
        float(np.median(pref_b) / np.median(pref_n)),
    "subsets": subs,
    "literature_anchor": {
        "source": "Raghunathan et al. 2020 (arXiv:1911.08475): 7378 CMASS "
                  "voids, median rv=41 Mpc/h, z=0.55, Planck 2018 "
                  "matched-filter sigma_A=0.21",
        "fisher_ratio_boss1228_over_lit_median_weight_approx":
            float(lit_ratio),
        "sigma_A_matched_filter_equivalent": float(sigma_lit_matched),
        "assumed_simple_stack_inefficiency_factor": list(ineff),
        "sigma_A_planck_all1228_adopted_range": list(sigma_all_adopted)},
    "overlap": {"neighbours_within_Ri_plus_Rj_median": float(np.median(nn)),
                "mean": float(nn.mean()),
                "frac_with_at_least_one": float(np.mean(nn > 0))},
    "warnings": [
        "white-noise w=(1+z)R^2 scaling anchored to NSA sigma_A=1.5 gives "
        "sigma_A~0.045 for all 1228: not credible (correlated kappa noise, "
        "profile shape/depth, background degeneracy, estimator, overlap)",
        "depth correction uses central densities only; volume-mean profile "
        "shape for BOSS quality voids is not yet built",
        "ACT sigma ranges are Planck-equivalent; ACT reconstruction-noise "
        "factor not included (not yet measured)",
        "A normalisation differs by template; NSA masked A (v164: "
        "2.25-3.47) is not the pre-mask ~4 and is not directly the BOSS "
        "A=1 target unless both templates are LCDM-normalised"],
}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))

a = subs[0]
lines = [
    "# v168: BOSS品質カット版の感度再計算（Reff・z実分布、κ未参照）",
    "",
    "凍結規則v4・13件ラベル不変。共有なし。κ有意度は出さない。",
    "Claude v163査読（1個あたりS/Nとσ_Aの再計算）への検証。",
    "",
    "## 実分布",
    f"- BOSS 1,228件: z中央値{np.median(z_b):.3f}、Reff中央値"
    f"{np.median(r_b):.1f} Mpc/h（q10–q90 "
    f"{np.quantile(r_b,.1):.1f}–{np.quantile(r_b,.9):.1f}）、"
    f"θ中央値{np.median(theta_b):.2f}°、delmin中央値{np.median(delmin):.3f}。",
    f"- NSA 441件: z中央値{np.median(z_n):.3f}、半径中央値"
    f"{np.median(r_n):.1f} Mpc/h、θ中央値{np.median(theta_n):.2f}°。",
    "Claudeの仮定（BOSS半径30–50、NSA約19）より実Reffは大きい。",
    "",
    "## 1個あたりS/N（白色雑音換算 w=(1+z)R²）",
    f"- 中央値比 BOSS/NSA = {np.median(w_b)/np.median(w_n):.1f}倍、"
    f"RMS比 = {np.sqrt((w_b**2).mean()/(w_n**2).mean()):.1f}倍。",
    f"- 中心密度（BOSS g≈0.30、NSAプロファイル中心g=0.007）と"
    f"バイアス（b=1.8–2.2 vs 1）で補正すると中央値比 "
    f"{out['per_void_weight_w_eq_1pz_R2']['median_ratio_depth_corrected_range'][0]:.1f}–"
    f"{out['per_void_weight_w_eq_1pz_R2']['median_ratio_depth_corrected_range'][1]:.1f}倍、"
    f"RMS比 {out['per_void_weight_w_eq_1pz_R2']['rms_ratio_depth_corrected_range'][0]:.1f}–"
    f"{out['per_void_weight_w_eq_1pz_R2']['rms_ratio_depth_corrected_range'][1]:.1f}倍。",
    "Claudeの1.6–4.4倍は方向として正しく、実Reffではむしろ上側。",
    f"- 信号前因子 (1+z)Dc(1-Dc/χs)R の中央値比は"
    f"{np.median(pref_b)/np.median(pref_n):.1f}倍（深さ補正前）。",
    "",
    "## σ_A：単純換算は破れる",
    f"- NSA σ_A=1.5を錨に白色雑音換算すると全1,228件で"
    f"σ_A={a['sigma_A_naive_white_anchor_nsa1p5']:.3f}、深さ補正後でも"
    f"{a['sigma_A_depth_bias_corrected_white_range'][0]:.2f}–"
    f"{a['sigma_A_depth_bias_corrected_white_range'][1]:.2f}。これは過大評価で、"
    "相関するκ雑音・プロファイル形状・背景縮退・推定量の非効率・"
    "ボイド重なり（77%が他ボイドと球重なり）を含んでいない。",
    f"- 文献錨（Raghunathan+2020: CMASS 7,378件、中央値rv=41 Mpc/h、"
    f"z=0.55、Planck matched-filter σ_A=0.21）から中央値重みで換算すると、"
    f"全1,228件のmatched-filter相当 σ_A={sigma_lit_matched:.2f}。"
    f"単純スタックの非効率1.5–2.0倍（仮定）を入れると "
    f"**σ_A≈{sigma_all_adopted[0]:.2f}–{sigma_all_adopted[1]:.2f}**（Planck、全件）。",
    "Claudeの0.2–0.6は下端が楽観的だが、桁としては妥当。",
    "",
    "## 部分集合（Planck相当、ACT雑音係数は未算入）",
    "| 標本 | n | Reff中央値 | σ_A（件数換算） | σ_A（w-Fisher換算） |",
    "|---|---|---|---|---|",
]
for s in subs:
    lines.append(
        f"| {s['name']} | {s['n']} | {s['reff_mpc_h']['median']:.1f} | "
        f"{s['sigma_A_count_scaling_from_all_range'][0]:.2f}–"
        f"{s['sigma_A_count_scaling_from_all_range'][1]:.2f} | "
        f"{s['sigma_A_wfisher_scaling_from_all_range'][0]:.2f}–"
        f"{s['sigma_A_wfisher_scaling_from_all_range'][1]:.2f} |")
lines += [
    "",
    "ACT中心有効408件はReff中央値が小さく、w-Fisher換算では全件の"
    "30%しか感度を持たない。件数換算とw換算の間が現実的な幅で、"
    "ACT再構成雑音の改善係数は未実測（シミュレーションで測る）。",
    "ClaudeのACT σ_A 0.4–1.0は楽観側。",
    "",
    "## 読み方",
    "- 「441件より少ないので感度不足」というv163の読みは修正すべきで、"
    "Planck全1,228件はσ_A≈0.5前後が見込める独立標本になり得る。",
    "- ただしNSAのA≈4はマスク前値。v164共通マスク後は2.25–3.47で、"
    "再現目標はこちら。テンプレート規格化が揃わない限りAの数値比較はできない。",
    "- 主解析Planck全件＋ACT独立確認というClaude提案は感度面でも支持できる。",
    "  設計固定（テンプレート再構築・対照・推定量）がκを開く前の前提。",
]
Path(__file__).with_suffix(".md").write_text("\n".join(lines) + "\n")
print("boss z/Reff/theta median", np.median(z_b), np.median(r_b),
      np.median(theta_b))
print("nsa z/R/theta median", np.median(z_n), np.median(r_n),
      np.median(theta_n))
print("w median ratio", np.median(w_b) / np.median(w_n),
      "rms ratio", np.sqrt((w_b**2).mean() / (w_n**2).mean()))
for s in subs:
    print(s["name"], s["n"], "naive", round(
        s["sigma_A_naive_white_anchor_nsa1p5"], 3),
        "count", [round(x, 2) for x in
                  s["sigma_A_count_scaling_from_all_range"]],
        "wfisher", [round(x, 2) for x in
                    s["sigma_A_wfisher_scaling_from_all_range"]])
print("sigma lit matched", sigma_lit_matched, "adopted", sigma_all_adopted)
