#!/usr/bin/env python3
"""監査 v16（ChatGPT 第35回補足への対応、2026-12-01 Muse）。

探索段階では質量を入力にしない「観測量ベース」の経路を追加する。
伴星を（絶対等級, 色）の平面上で走査し、
  (a) 実測軌跡の上での最大値（監査 v15 と一致するはず）
  (b) #12 の GSP 値を説明するのに必要な伴星の色を明るさごとに解く
  (c) 軌跡＋散らばり余裕の範囲での最大値
を記録する。入力は observed / derived / assumed / unknown に分類する。
軌跡データは監査 v15 と同じ P&M 公式表（2022.04.16）の転記。
実行: python3 colour_correction_audit16.py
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
def gamma_of_colour(c):
    """色から γ=(G-RP)/(BP-RP) を実測系列の関係で引く（derived）。"""
    return np.interp(c, PM_C, PM_GRP / PM_C)

R_E_AG = 0.55  # assumed（換算係数）
MG1, C1 = 5.553, 0.983  # observed 系列上の主星（K0V 行）
G1 = float(gamma_of_colour(np.array([C1]))[0])
FG1 = 10 ** (-0.4 * MG1)
E_TARGET = 2.6713 * R_E_AG  # #12 の GSP 値を E に換算したもの（derived）

def e_plane(mg2, c2):
    g2 = gamma_of_colour(np.asarray(c2, dtype=float))
    fg2 = 10 ** (-0.4 * np.asarray(mg2, dtype=float))
    bp = FG1 * 10 ** (-0.4 * (1 - G1) * C1) + fg2 * 10 ** (-0.4 * (1 - g2) * c2)
    rp = FG1 * 10 ** (0.4 * G1 * C1) + fg2 * 10 ** (0.4 * g2 * c2)
    c_bl = -2.5 * np.log10(bp / rp)
    mg_bl = -2.5 * np.log10(FG1 + fg2)
    return c_bl - locus_c(mg_bl)

# (a) 軌跡上: c2 = locus_c(mg2)
mg2_grid = np.arange(MG1, 14.2601, 0.01)
e_locus = e_plane(mg2_grid, locus_c(mg2_grid))
i = int(np.argmax(e_locus))
log(f"(a) on-locus max E = {e_locus[i]:.5f} (A_G {e_locus[i] / R_E_AG:.5f}) at M_G2 = {mg2_grid[i]:.2f}")

# (b) #12 を説明するのに必要な色: mg2 ごとに c2 を二分法で解く
def required_c2(mg2):
    lo, hi = 0.5, 12.0
    if e_plane(np.array([mg2]), np.array([hi]))[0] < E_TARGET:
        return None
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if e_plane(np.array([mg2]), np.array([mid]))[0] >= E_TARGET:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)
req = {}
for mg2 in (6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0):
    rc = required_c2(mg2)
    req[str(mg2)] = rc
    log(f"(b) M_G2={mg2}: required colour = {rc if rc is None else round(rc, 2)} "
        f"(locus colour there = {float(locus_c(np.array([mg2]))[0]):.2f})")

# (c) 軌跡 + 0.3 等の散らばり余裕まで許した最大値
e_band = e_plane(mg2_grid, locus_c(mg2_grid) + 0.30)
j = int(np.argmax(e_band))
log(f"(c) locus+0.30 band max E = {e_band[j]:.5f} (A_G {e_band[j] / R_E_AG:.5f}) at M_G2 = {mg2_grid[j]:.2f}")

def sanitize(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    return x

result = {"input_classification": {
              "observed": "主星の絶対等級 5.553 と色 0.983（P&M 系列の K0V 行＝実測系列上の値）、軌跡そのもの",
              "derived": "γ（表の G-RP と BP-RP の比から色ごとに引く）、#12 の目標 E（2.6713 × 0.55）",
              "assumed": "換算係数 0.55、散らばり余裕 0.30 等",
              "unknown": "実際の伴星の有無と、その絶対等級・色（探索対象）"},
          "on_locus_max": {"E": float(e_locus[i]), "AG": float(e_locus[i] / R_E_AG), "at_M_G2": float(mg2_grid[i])},
          "required_colour_for_target": req,
          "band_max_locus_plus_0.30": {"E": float(e_band[j]), "AG": float(e_band[j] / R_E_AG), "at_M_G2": float(mg2_grid[j])},
          "reading": "観測量ベースでは、結論は「軌跡の上にいる伴星では最大で約 0.31 等」という形ではなく、"
                     "「#12 を説明するには、明るさごとにこれだけの色の伴星が必要で、それは実測軌跡から"
                     "大きく外れている」という形で述べられる。質量はどちらの形にも現れない"}
with open("colour_correction_audit16.json", "w") as fp:
    json.dump(sanitize(result), fp, ensure_ascii=False, indent=1, allow_nan=False)
json.load(open("colour_correction_audit16.json"),
          parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
log("saved: colour_correction_audit16.json (strict JSON verified)")
open("colour_correction_audit16_log.txt", "w").write("\n".join(LOG) + "\n")
print("saved: colour_correction_audit16_log.txt")
