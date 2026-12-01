#!/usr/bin/env python3
"""監査 v17（ChatGPT 第35・36回への対応、2026-12-01 Muse）。

監査 v16 の2つの問題を直す:
(1) 必要色の計算で、色 4.16（実測 γ 関係の上限）を超えた領域の γ を
    端点固定で代用していた。必要色を γ の外挿仮定ごとに表にする。
(2) 目標値 E_target = 2.6713 × 0.55 は、玩具モデル内の換算規約で
    作った量であり、GSP-Phot の A_G と物理的に同一視しない。
    主星も K0V 代表値と #12 の実測由来の値（GSP 減光補正後の
    絶対等級 5.74・色 0.60）を区別して両方で計算する。
実行: python3 colour_correction_audit17.py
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
def locus_c(mg):
    return np.interp(mg, PM_G, PM_C)
def gamma_empirical(c):
    return np.interp(c, PM_C, PM_GRP / PM_C)  # 色 4.16 超は端点固定（外挿）

R_E_AG = 0.55
E_TARGET = 2.6713 * R_E_AG  # モデル内の換算規約による目標値（assumed）

def e_val(mg1, c1, g1, mg2, c2, g2):
    fg1, fg2 = 10 ** (-0.4 * mg1), 10 ** (-0.4 * mg2)
    bp = fg1 * 10 ** (-0.4 * (1 - g1) * c1) + fg2 * 10 ** (-0.4 * (1 - g2) * c2)
    rp = fg1 * 10 ** (0.4 * g1 * c1) + fg2 * 10 ** (0.4 * g2 * c2)
    c_bl = -2.5 * math.log10(bp / rp)
    mg_bl = -2.5 * math.log10(fg1 + fg2)
    return c_bl - float(locus_c(np.array([mg_bl]))[0])

def required_c2(mg1, c1, g1, mg2, gamma_mode):
    def g2(c):
        return float(gamma_empirical(np.array([c]))[0]) if gamma_mode == "empirical-clamped" else gamma_mode
    lo, hi = 0.5, 12.0
    if e_val(mg1, c1, g1, mg2, hi, g2(hi)) < E_TARGET:
        return None
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if e_val(mg1, c1, g1, mg2, mid, g2(mid)) >= E_TARGET:
            hi = mid
        else:
            lo = mid
    return round(0.5 * (lo + hi), 2)

GAMMA_MODES = ["empirical-clamped", 0.25, 0.35, 0.45, 0.60]
cases = {
    "A_K0V_representative": {"mg1": 5.553, "c1": 0.983,
                             "g1": float(gamma_empirical(np.array([0.983]))[0]),
                             "note": "P&M 系列の K0V 行（代表値）。#12 の実測ではない"},
    "B_12_GSP_dereddened": {"mg1": 5.74, "c1": 0.60,
                            "g1": float(gamma_empirical(np.array([0.60]))[0]),
                            "note": "#12 の実測（絶対等級 8.41・色 2.105）に GSP の減光補正を"
                                    "適用した主星。減光補正自体が争点である点に注意"},
}
out = {}
for name, cs in cases.items():
    out[name] = {}
    for mg2 in (6.0, 7.0, 8.0, 9.0, 10.0):
        row = {str(gm): required_c2(cs["mg1"], cs["c1"], cs["g1"], mg2, gm) for gm in GAMMA_MODES}
        out[name][str(mg2)] = row
        log(f"{name} M_G2={mg2}: {row}")

def sanitize(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    return x

result = {"required_colour_by_gamma_assumption": out,
          "cases": {k: v["note"] for k, v in cases.items()},
          "gamma_validity": "実測の γ 関係は色 4.16 まで。必要色が 4.16 を超える領域では、"
                            "γ の外挿仮定に結果が依存し、確定値ではない（未拘束領域）",
          "target_definition": "目標 E = 2.6713 × 0.55 は玩具モデル内の換算規約（assumed）で作った量。"
                               "GSP-Phot の A_G（単一星フィットの減光パラメータ）と色超過 E は"
                               "別の物理量であり、本監査は両者の同一視をしない",
          "conclusion": "モデル内の規約と γ 仮定の範囲では、必要色は実測軌跡から大きく外れる。"
                        "ただし『連星の色合成では GSP の 2.6713 等を説明できない』と確定させるには"
                        "同時フィットの経路の検証が別途必要であり、本監査の結論はモデル内に限定する",
          "unverified": ["帯域別の実際の減光法則を用いた合成", "GSP-Phot の単一星フィットと連星モデルの差",
                         "実測系列の散らばり（分布としての扱い）", "#12 の主星の減光補正前の素性"]}
with open("colour_correction_audit17.json", "w") as fp:
    json.dump(sanitize(result), fp, ensure_ascii=False, indent=1, allow_nan=False)
json.load(open("colour_correction_audit17.json"),
          parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
log("saved: colour_correction_audit17.json (strict JSON verified)")
open("colour_correction_audit17_log.txt", "w").write("\n".join(LOG) + "\n")
print("saved: colour_correction_audit17_log.txt")
