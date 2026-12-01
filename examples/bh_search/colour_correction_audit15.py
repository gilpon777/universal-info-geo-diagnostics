#!/usr/bin/env python3
"""監査 v15（ChatGPT 第34回への対応、2026-12-01 Muse）。

(1) 段型の最大値を高密度格子と境界極限で再計算する。
(2) Pecaut & Mamajek / Mamajek EEM 公式表（2022.04.16 版）の
    G0V〜M6V の行（質量・絶対等級・BP-RP・G-RP、Gaia DR2 色）を取り込み、
    質量→絶対等級と絶対等級→色を同一系列で補間する実測系列モデルで
    最大値を再探索する。従来の概略軌跡との比較表も作る。
出典: https://www.pas.rochester.edu/~emamajek/EEM_dwarf_UBVIJHK_colors_Teff.txt
      (Version 2022.04.16、2026-12-01 に取得して該当行を転記)
実行: python3 colour_correction_audit15.py
"""
import json, math
import numpy as np
import dr4_apply_rules_v4 as rules
import ms_locus

LOG = []
def log(s):
    LOG.append(s); print(s)

# --- P&M / EEM 公式表 2022.04.16 の行 (SpT, Msun, M_G, Bp-Rp, G-Rp) ---
PM = [
    ("G0V", 1.06, 4.325, 0.784, 0.439), ("G2V", 1.00, 4.635, 0.823, 0.459),
    ("G5V", 0.98, 4.801, 0.850, 0.473), ("G8V", 0.94, 5.098, 0.900, 0.499),
    ("G9V", 0.90, 5.34, 0.950, 0.524),
    ("K0V", 0.88, 5.553, 0.983, 0.56), ("K1V", 0.86, 5.65, 1.01, 0.56),
    ("K2V", 0.82, 5.83, 1.10, 0.62), ("K3V", 0.78, 6.20, 1.21, 0.66),
    ("K4V", 0.73, 6.53, 1.34, 0.70), ("K5V", 0.70, 6.83, 1.43, 0.74),
    ("K6V", 0.69, 7.02, 1.53, 0.79), ("K7V", 0.64, 7.57, 1.70, 0.86),
    ("K8V", 0.62, 7.74, 1.73, 0.88), ("K9V", 0.59, 8.03, 1.79, 0.90),
    ("M0V", 0.57, 8.16, 1.84, 0.92), ("M0.5V", 0.54, 8.44, 1.97, 0.97),
    ("M1V", 0.50, 8.82, 2.09, 1.00), ("M1.5V", 0.47, 8.98, 2.13, 1.02),
    ("M2V", 0.44, 9.29, 2.23, 1.06), ("M2.5V", 0.40, 9.67, 2.39, 1.10),
    ("M3V", 0.37, 10.05, 2.50, 1.13), ("M3.5V", 0.27, 10.87, 2.78, 1.19),
    ("M4V", 0.23, 11.21, 2.94, 1.24), ("M4.5V", 0.184, 12.04, 3.16, 1.28),
    ("M5V", 0.162, 12.45, 3.35, 1.33), ("M5.5V", 0.123, 13.35, 3.71, 1.38),
    ("M6V", 0.102, 14.26, 4.16, 1.43),
]
PM_M = np.array([r[1] for r in PM]); PM_G = np.array([r[2] for r in PM])
PM_C = np.array([r[3] for r in PM]); PM_GRP = np.array([r[4] for r in PM])
def pm_mg(m):
    return np.interp(np.log10(m), np.log10(PM_M[::-1]), PM_G[::-1])
def pm_colour(mg):
    return np.interp(mg, PM_G, PM_C)
def pm_gamma(mg):
    return np.interp(mg, PM_G, PM_GRP) / np.interp(mg, PM_G, PM_C)

R_E_AG = 0.55
M1 = 0.88
mg1_pm = float(pm_mg(np.array([M1]))[0]); c1_pm = float(pm_colour(np.array([mg1_pm]))[0])
log(f"empirical series: primary M_G = {mg1_pm:.3f}, colour = {c1_pm:.3f} (K0V row)")

# --- 実測系列モデル（γ 走査） ---
Q = np.append(np.arange(PM_M.min() / M1, 1.0, 0.00001), 1.0)
MG2 = pm_mg(Q * M1)
C2 = pm_colour(MG2)
FG1 = 10 ** (-0.4 * mg1_pm); FG2 = 10 ** (-0.4 * MG2)
CREF = pm_colour(-2.5 * np.log10(FG1 + FG2))
def scan_empirical(gamma_mode):
    best = (None, -1.0, None)
    gammas = np.round(np.arange(0.40, 0.6001, 0.01), 2) if gamma_mode == "scan" else [None]
    for gamma in gammas:
        if gamma is None:  # 天体ごとの γ（表の G-Rp/Bp-Rp）
            g1 = float(pm_gamma(np.array([mg1_pm]))[0]); g2 = pm_gamma(MG2)
            bp = FG1 * 10 ** (-0.4 * (1 - g1) * c1_pm) + FG2 * 10 ** (-0.4 * (1 - g2) * C2)
            rp = FG1 * 10 ** (0.4 * g1 * c1_pm) + FG2 * 10 ** (0.4 * g2 * C2)
        else:
            bp = FG1 * 10 ** (-0.4 * (1 - gamma) * c1_pm) + FG2 * 10 ** (-0.4 * (1 - gamma) * C2)
            rp = FG1 * 10 ** (0.4 * gamma * c1_pm) + FG2 * 10 ** (0.4 * gamma * C2)
        e = -2.5 * np.log10(bp / rp) - CREF
        i = int(np.argmax(e))
        if e[i] > best[1]:
            best = (float(Q[i]), float(e[i]), gamma)
    return best
bq, bE, bg = scan_empirical("scan")
E_q1_pm = c1_pm - float(pm_colour(np.array([mg1_pm - 2.5 * math.log10(2)]))[0])
log(f"empirical (gamma scan): E(q=1) = {E_q1_pm:.5f} (A_G {E_q1_pm / R_E_AG:.5f}); "
    f"max E = {bE:.5f} (A_G {bE / R_E_AG:.5f}) at q={bq:.5f} gamma={bg}")
pq, pE, _ = scan_empirical("per-star")
log(f"empirical (per-star gamma): max E = {pE:.5f} (A_G {pE / R_E_AG:.5f}) at q={pq:.5f}")

# --- 段型（旧軌跡モデル）: 高密度格子と境界極限 ---
ANCH_M = np.array(rules.ANCH_M); ANCH_G = np.array(rules.ANCH_G)
def mg_old(m):
    return np.interp(np.log10(m), np.log10(ANCH_M), ANCH_G)
mg1_old = float(mg_old(np.array([M1]))[0]); c1_old = ms_locus.ms_colour(mg1_old)
Q_C = float(10 ** np.interp(8.4, ANCH_G[::-1], np.log10(ANCH_M[::-1]))) / M1
def e_old(q, gamma, c2_val):
    mg2 = float(mg_old(np.array([q * M1]))[0])
    def fluxes(mg, c):
        fg = 10 ** (-0.4 * mg)
        return fg * 10 ** (-0.4 * (1 - gamma) * c), fg * 10 ** (0.4 * gamma * c)
    bp1, rp1 = fluxes(mg1_old, c1_old); bp2, rp2 = fluxes(mg2, c2_val)
    c_bl = -2.5 * math.log10((bp1 + bp2) / (rp1 + rp2))
    mg_bl = -2.5 * math.log10(10 ** (-0.4 * mg1_old) + 10 ** (-0.4 * mg2))
    col = ms_locus.ms_colour(mg_bl) if mg_bl <= 8.4 else c2_val
    return c_bl - col
# 境界極限: q → Q_C の直前（伴星は M_G=8.4、色は段の 4.0）
E_lim = e_old(Q_C, 0.60, 4.0)
log(f"step shape: boundary q_c = {Q_C:.6f}; left-limit E = {E_lim:.5f} (A_G {E_lim / R_E_AG:.5f})")

# --- 旧軌跡と実測系列の食い違い ---
disc = []
for g in (4.8, 5.35, 6.0, 7.0, 8.4):
    disc.append({"M_G": g, "old_locus_colour": ms_locus.ms_colour(g),
                 "PM_series_colour": float(pm_colour(np.array([g]))[0]) if g >= PM_G.min() else None})
    log(f"M_G={g}: old locus {disc[-1]['old_locus_colour']:.3f} vs PM series {disc[-1]['PM_series_colour']}")

def sanitize(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    return x

result = {"source": "Pecaut & Mamajek / Mamajek EEM table, version 2022.04.16 (Gaia DR2 colours), rows K0V-M6V transcribed 2026-12-01",
          "empirical_model": {"E_at_q1": E_q1_pm, "AG_at_q1": E_q1_pm / R_E_AG,
                              "max_E_gamma_scan": bE, "max_AG_gamma_scan": bE / R_E_AG,
                              "at_q": bq, "at_gamma": bg,
                              "max_E_per_star_gamma": pE, "max_AG_per_star_gamma": pE / R_E_AG,
                              "at_q_per_star": pq},
          "step_shape_boundary": {"q_c": Q_C, "left_limit_E": E_lim, "left_limit_AG": E_lim / R_E_AG,
                                  "note": "段型の上限は格子最大値ではなく境界での左極限"},
          "locus_discrepancy": disc,
          "comparison": {"old_model": "最大値 0.263 等（等質量）、軌跡は概略値で赤側が実測より青い",
                         "empirical_model": f"最大値 {bE / R_E_AG:.5f} 等（q={bq:.3f}）、等質量では {E_q1_pm / R_E_AG:.5f} 等",
                         "conclusion": "実測系列でも色の経路は 2.6713 等に遠く届かない。ただし最大値の位置と大きさは入力軌跡に依存する"},
          "frozen_judge_note": "凍結判定器の dcolour 入力は旧軌跡で計算済みであり、本監査では変更しない。"
                               "軌跡の差は v5 の修正候補として記録する"}
with open("colour_correction_audit15.json", "w") as fp:
    json.dump(sanitize(result), fp, ensure_ascii=False, indent=1, allow_nan=False)
json.load(open("colour_correction_audit15.json"),
          parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
log("saved: colour_correction_audit15.json (strict JSON verified)")
open("colour_correction_audit15_log.txt", "w").write("\n".join(LOG) + "\n")
print("saved: colour_correction_audit15_log.txt")
