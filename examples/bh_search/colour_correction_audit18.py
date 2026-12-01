#!/usr/bin/env python3
"""監査 v18（ChatGPT 第37回への対応、2026-12-01 Muse）。

(1) γ の校正範囲を両側で扱う: 実測関係は色 0.784〜4.16。
    範囲外は実測関数では NaN を返し、外挿は別関数（端点固定/直線）として
    名前つきで記録する。#12 の主星の色 0.60 は下限外 — γ1 の両変種で計算。
(2) 必要色の解を分類する: 探索前に交差数を数え、
    FOUND / NO_ROOT_IN_RANGE / MULTIPLE_ROOTS を区別し、
    解が色 4.16 を超える場合は校正範囲外依存の印を付ける。
(3) γ 仮定ごとに、根拠と適用範囲を記録する。
実行: python3 colour_correction_audit18.py
"""
import json, math
import numpy as np

LOG = []
def log(s):
    LOG.append(s); print(s)

PM_G = np.array([4.325, 4.635, 4.801, 5.098, 5.34, 5.553, 5.65, 5.83, 6.20, 6.53,
                 6.83, 7.02, 7.57, 7.74, 8.03, 8.16, 8.44, 8.82, 8.98, 9.29, 9.67,
                 10.05, 10.87, 11.21, 12.04, 12.45, 13.35, 14.26])
PM_C = np.array([0.784, 0.823, 0.850, 0.900, 0.950, 0.983, 1.01, 1.10, 1.21, 1.34,
                 1.43, 1.53, 1.70, 1.73, 1.79, 1.84, 1.97, 2.09, 2.13, 2.23, 2.39,
                 2.50, 2.78, 2.94, 3.16, 3.35, 3.71, 4.16])
PM_GRP = np.array([0.439, 0.459, 0.473, 0.499, 0.524, 0.56, 0.56, 0.62, 0.66, 0.70,
                   0.74, 0.79, 0.86, 0.88, 0.90, 0.92, 0.97, 1.00, 1.02, 1.06, 1.10,
                   1.13, 1.19, 1.24, 1.28, 1.33, 1.38, 1.43])
GAM = PM_GRP / PM_C
C_MIN, C_MAX = float(PM_C.min()), float(PM_C.max())

def locus_c(mg):
    return np.interp(mg, PM_G, PM_C)

def gamma_empirical(c):
    """校正範囲内のみ。範囲外は NaN。"""
    if c < C_MIN or c > C_MAX:
        return float("nan")
    return float(np.interp(c, PM_C, GAM))

def gamma_endpoint(c):
    return float(np.interp(c, PM_C, GAM))  # 端点固定（外挿シナリオ）

def gamma_linear_extra(c):
    if C_MIN <= c <= C_MAX:
        return gamma_empirical(c)
    if c < C_MIN:
        slope = (GAM[1] - GAM[0]) / (PM_C[1] - PM_C[0])
        return float(GAM[0] + slope * (c - PM_C[0]))
    slope = (GAM[-1] - GAM[-2]) / (PM_C[-1] - PM_C[-2])
    return float(GAM[-1] + slope * (c - PM_C[-1]))

R_E_AG = 0.55
E_TARGET = 2.6713 * R_E_AG
C_LO, C_HI = 0.5, 12.0

def e_val(mg1, c1, g1, mg2, c2, g2):
    fg1, fg2 = 10 ** (-0.4 * mg1), 10 ** (-0.4 * mg2)
    bp = fg1 * 10 ** (-0.4 * (1 - g1) * c1) + fg2 * 10 ** (-0.4 * (1 - g2) * c2)
    rp = fg1 * 10 ** (0.4 * g1 * c1) + fg2 * 10 ** (0.4 * g2 * c2)
    c_bl = -2.5 * math.log10(bp / rp)
    mg_bl = -2.5 * math.log10(fg1 + fg2)
    return c_bl - float(locus_c(np.array([mg_bl]))[0])

def solve_required(mg1, c1, g1, mg2, g2fun):
    grid = np.arange(C_LO, C_HI + 1e-9, 0.01)
    vals = np.array([e_val(mg1, c1, g1, mg2, c, g2fun(c)) for c in grid]) - E_TARGET
    crossings = [i for i in range(len(grid) - 1) if vals[i] == 0 or vals[i] * vals[i + 1] < 0]
    if not crossings:
        return {"status": "NO_ROOT_IN_RANGE", "value": None}
    roots = []
    for i in crossings:
        lo, hi = grid[i], grid[i + 1]
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if (e_val(mg1, c1, g1, mg2, lo, g2fun(lo)) - E_TARGET) * \
               (e_val(mg1, c1, g1, mg2, mid, g2fun(mid)) - E_TARGET) <= 0:
                hi = mid
            else:
                lo = mid
        roots.append(round(0.5 * (lo + hi), 2))
    status = "FOUND" if len(roots) == 1 else "MULTIPLE_ROOTS"
    return {"status": status, "value": roots[0] if len(roots) == 1 else roots,
            "depends_on_gamma_extrapolation": bool(roots and min(roots) > C_MAX)}

SCEN = {
    "endpoint-clamp": (gamma_endpoint, "範囲外は端点の γ で代用する外挿シナリオ。実測の裏づけなし"),
    "linear-extrapolation": (gamma_linear_extra, "端の2点の傾きで直線外挿するシナリオ。実測の裏づけなし"),
    "fixed-0.25": (lambda c: 0.25, "感度仮定。特定のスペクトル型への対応は未検証"),
    "fixed-0.35": (lambda c: 0.35, "感度仮定。同上"),
    "fixed-0.45": (lambda c: 0.45, "感度仮定。同上"),
    "fixed-0.60": (lambda c: 0.60, "感度仮定。同上"),
}
G1_A = gamma_empirical(0.983)
G1_B_CLAMP = gamma_endpoint(0.60)
G1_B_LIN = gamma_linear_extra(0.60)
log(f"gamma1 case A (colour 0.983, in range) = {G1_A:.5f}")
log(f"gamma1 case B (colour 0.60, BELOW range): endpoint = {G1_B_CLAMP:.5f}, linear = {G1_B_LIN:.5f}")

cases = {"A_K0V": (5.553, 0.983, G1_A, "主星の色は校正範囲内"),
         "B_12_endpoint": (5.74, 0.60, G1_B_CLAMP, "主星の色 0.60 は校正範囲外。γ1 は端点固定（外挿）"),
         "B_12_linear": (5.74, 0.60, G1_B_LIN, "主星の色 0.60 は校正範囲外。γ1 は直線外挿")}
out = {}
for name, (mg1, c1, g1, note) in cases.items():
    out[name] = {"note": note}
    for mg2 in (6.0, 7.0, 8.0):
        row = {sc: solve_required(mg1, c1, g1, mg2, fn) for sc, (fn, _) in SCEN.items()}
        out[name][str(mg2)] = row
        log(f"{name} M_G2={mg2}: " + ", ".join(f"{sc}={r['status']}{'' if r['value'] is None else r['value']}" for sc, r in row.items()))

def sanitize(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    return x

result = {"required_colour_classified": out,
          "gamma_calibration_range": [C_MIN, C_MAX],
          "gamma1_values": {"A": G1_A, "B_endpoint": G1_B_CLAMP, "B_linear": G1_B_LIN},
          "scenario_provenance": {k: v[1] for k, v in SCEN.items()},
          "status_meanings": {"FOUND": "探索範囲 [0.5, 12.0] 内で解を確認",
                              "NO_ROOT_IN_RANGE": "探索範囲内に解がない（物理的に解が存在しない、ではない）",
                              "MULTIPLE_ROOTS": "複数の解が存在",
                              "depends_on_gamma_extrapolation": "解の色が 4.16 を超え、γ の外挿仮定に依存"},
          "conclusion": "現在の玩具モデルの仮定では、実測主系列上の伴星だけで目標値を説明することは難しい。"
                        "「伴星では説明できない」という物理的結論には進まない（帯域別減光と同時フィットの"
                        "経路が未検証のため）",
          "next_stage": "観測量ベースの探索を主経路とし、帯域別減光と単独星/連星の同時比較、"
                        "系列の散らばりの分布としての導入は DR4 実データ側で行う"}
with open("colour_correction_audit18.json", "w") as fp:
    json.dump(sanitize(result), fp, ensure_ascii=False, indent=1, allow_nan=False)
json.load(open("colour_correction_audit18.json"),
          parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
log("saved: colour_correction_audit18.json (strict JSON verified)")
open("colour_correction_audit18_log.txt", "w").write("\n".join(LOG) + "\n")
print("saved: colour_correction_audit18_log.txt")
