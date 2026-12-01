#!/usr/bin/env python3
"""監査 v19（ChatGPT 第38回への対応、2026-12-01 Muse）。

(1) γ の物理的許容範囲 (0, 1) を導入する。直線外挿は色 ≈9.63 で
    γ=0 を割り、12 では γ ≈ −0.148（独立検証と一致するか確認）。
    許容範囲を外れるシナリオ領域は UNPHYSICAL_SCENARIO として分類し、
    解なしの根拠に使わない。
(2) 結果の信頼性を分類する: OBSERVED_CALIBRATION / ASSUMPTION_DEPENDENT /
    UNCONSTRAINED / UNPHYSICAL_SCENARIO / NO_ROOT_IN_RANGE。
    固定 γ は解の色によらず ASSUMPTION_DEPENDENT。
(3) 根の検出を強化する: 0.001 刻みの格子＋接点（符号変化のない近接）の
    検出＋交差区間の細分化。検出の限界（分解能と接点許容差）も記録する。
実行: python3 colour_correction_audit19.py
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
G_LO, G_HI = 0.0, 1.0  # γ の物理的許容範囲（両色差が正の恒星では 0<γ<1）

def locus_c(mg):
    return np.interp(mg, PM_G, PM_C)
def gamma_endpoint(c):
    return float(np.interp(c, PM_C, GAM))
def gamma_linear(c):
    if C_MIN <= c <= C_MAX:
        return float(np.interp(c, PM_C, GAM))
    if c < C_MIN:
        s = (GAM[1] - GAM[0]) / (PM_C[1] - PM_C[0])
        return float(GAM[0] + s * (c - PM_C[0]))
    s = (GAM[-1] - GAM[-2]) / (PM_C[-1] - PM_C[-2])
    return float(GAM[-1] + s * (c - PM_C[-1]))

g12 = gamma_linear(12.0)
slope_red = (GAM[-1] - GAM[-2]) / (PM_C[-1] - PM_C[-2])
c_zero = C_MAX - GAM[-1] / slope_red
log(f"linear gamma(12) = {g12:.5f}; gamma hits 0 at colour {c_zero:.2f}")

R_E_AG = 0.55
E_TARGET = 2.6713 * R_E_AG
C_LO, C_HI = 0.5, 12.0
TANGENT_TOL = 0.005

def e_val(mg1, c1, g1, mg2, c2, g2):
    fg1, fg2 = 10 ** (-0.4 * mg1), 10 ** (-0.4 * mg2)
    bp = fg1 * 10 ** (-0.4 * (1 - g1) * c1) + fg2 * 10 ** (-0.4 * (1 - g2) * c2)
    rp = fg1 * 10 ** (0.4 * g1 * c1) + fg2 * 10 ** (0.4 * g2 * c2)
    c_bl = -2.5 * math.log10(bp / rp)
    mg_bl = -2.5 * math.log10(fg1 + fg2)
    return c_bl - float(locus_c(np.array([mg_bl]))[0])

def solve(mg1, c1, g1, mg2, g2fun, provenance):
    grid = np.arange(C_LO, C_HI + 1e-9, 0.001)
    gvals = np.array([g2fun(c) for c in grid])
    unphys = ~((gvals > G_LO) & (gvals < G_HI))
    vals = np.array([e_val(mg1, c1, g1, mg2, c, g) for c, g in zip(grid, gvals)]) - E_TARGET
    vals[unphys] = np.nan
    ok = ~np.isnan(vals)
    idx = np.where(ok)[0]
    roots = []
    for a, b in zip(idx[:-1], idx[1:]):
        if b == a + 1 and vals[a] * vals[b] < 0:
            lo, hi = grid[a], grid[b]
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if (e_val(mg1, c1, g1, mg2, lo, g2fun(lo)) - E_TARGET) * \
                   (e_val(mg1, c1, g1, mg2, mid, g2fun(mid)) - E_TARGET) <= 0:
                    hi = mid
                else:
                    lo = mid
            roots.append(round(0.5 * (lo + hi), 2))
    tangent = bool(ok.any() and np.nanmin(np.abs(vals)) < TANGENT_TOL and not roots)
    if unphys.any() and provenance == "linear-extrapolation":
        reliability = "UNPHYSICAL_SCENARIO"
    elif provenance == "empirical-endpoint" and roots and min(roots) > C_MAX:
        reliability = "UNCONSTRAINED"
    elif provenance == "empirical-endpoint":
        reliability = "ASSUMPTION_DEPENDENT"
    else:
        reliability = "ASSUMPTION_DEPENDENT"
    status = ("MULTIPLE_ROOTS" if len(roots) > 1 else
              "FOUND" if roots else "NO_ROOT_IN_RANGE")
    return {"status": status, "value": roots if roots else None,
            "reliability": reliability, "gamma_provenance": provenance,
            "tangent_suspect": tangent,
            "unphysical_colour_fraction": round(float(unphys.mean()), 3)}

SCEN = {"empirical-endpoint": gamma_endpoint,
        "linear-extrapolation": gamma_linear,
        "fixed-0.25": lambda c: 0.25, "fixed-0.35": lambda c: 0.35,
        "fixed-0.45": lambda c: 0.45, "fixed-0.60": lambda c: 0.60}
G1_A = float(np.interp(0.983, PM_C, GAM))
cases = {"A_K0V": (5.553, 0.983, G1_A), "B_12_endpoint": (5.74, 0.60, gamma_endpoint(0.60))}
out = {}
for name, (mg1, c1, g1) in cases.items():
    out[name] = {}
    for mg2 in (6.0, 7.0):
        row = {sc: solve(mg1, c1, g1, mg2, fn, sc) for sc, fn in SCEN.items()}
        out[name][str(mg2)] = row
        log(f"{name} M_G2={mg2}: " + ", ".join(
            f"{sc}={r['status']}{'' if r['value'] is None else r['value']}[{r['reliability']}]"
            for sc, r in row.items()))

def sanitize(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    return x

result = {"classified_results": out,
          "gamma_at_12_linear": g12, "gamma_zero_crossing_colour": round(c_zero, 2),
          "gamma_physical_range": [G_LO, G_HI],
          "gamma_range_basis": "γ=(G−RP)/(BP−RP)。対象の色域では両色差とも正で、"
                               "G−RP < BP−RP（BP−G>0）のため 0<γ<1。実測系列では 0.34〜0.57",
          "reliability_classes": {
              "OBSERVED_CALIBRATION": "実測校正範囲内の関係のみで得た結果（本監査の必要色には現れない。"
                                      "目標到達には色 4.16 超が要るため）",
              "ASSUMPTION_DEPENDENT": "固定 γ や外挿など、仮定に依存する結果",
              "UNCONSTRAINED": "校正範囲外に依存し、現在の資料では拘束できない",
              "UNPHYSICAL_SCENARIO": "シナリオが γ の物理的許容範囲を外れた",
              "NO_ROOT_IN_RANGE": "指定探索範囲内に解がない（状態であって信頼性分類とは別軸）"},
          "root_detection": {"grid_step": 0.001, "tangent_tolerance": TANGENT_TOL,
                             "limit": "格子分解能より狭い構造と許容差未満の接点は検出できない。"
                                      "完全な検出の証明ではない"},
          "note": "直線外挿シナリオの『解なし』は、色 9.63 超で γ が負になる非物理領域を含むため、"
                  "物理的な解なしの根拠には使わない"}
with open("colour_correction_audit19.json", "w") as fp:
    json.dump(sanitize(result), fp, ensure_ascii=False, indent=1, allow_nan=False)
json.load(open("colour_correction_audit19.json"),
          parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
log("saved: colour_correction_audit19.json (strict JSON verified)")
open("colour_correction_audit19_log.txt", "w").write("\n".join(LOG) + "\n")
print("saved: colour_correction_audit19_log.txt")
