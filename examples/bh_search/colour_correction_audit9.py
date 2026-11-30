#!/usr/bin/env python3
"""監査 v9（ChatGPT 第28回・最終確認への対応、2026-12-01 Muse）。

監査 v8 の仕上げ: q の走査格子に q=1.0 を明示的に追加し、
格子走査の最大値・q=1 の解析値・両者の差を別々に記録する。
γ は5点の走査であり、連続範囲の最大値の証明ではないこと、
q=1 での γ 非依存性は解析的に示せることを区別して記録する。
これをもって #12 玩具モデルは確定版とする（定義・定義域・数値・限界を明示）。
実行: python3 colour_correction_audit9.py（ログは colour_correction_audit9_log.txt）
"""
import json, math
import numpy as np
import dr4_apply_rules_v4 as rules
import colour_correction_audit5 as a5

LOG = []
def log(s):
    LOG.append(s); print(s)

ANCH_M = np.array(rules.ANCH_M); ANCH_G = np.array(rules.ANCH_G)
def mg_of_m(m):
    return float(np.interp(np.log10(m), np.log10(ANCH_M), ANCH_G))
def ms_colour(mg):
    return a5.tab.ms_colour(mg)

M1_12, R_E_AG = 0.88, 0.55
Q_MIN = float(ANCH_M.min() / M1_12)
def e_apparent(q, gamma):
    m2 = q * M1_12
    mg1, mg2 = mg_of_m(M1_12), mg_of_m(m2)
    c1, c2 = ms_colour(mg1), ms_colour(mg2)
    def fluxes(mg, c):
        fg = 10 ** (-0.4 * mg)
        return fg * 10 ** (-0.4 * (1 - gamma) * c), fg * 10 ** (0.4 * gamma * c)
    bp1, rp1 = fluxes(mg1, c1); bp2, rp2 = fluxes(mg2, c2)
    c_bl = -2.5 * math.log10((bp1 + bp2) / (rp1 + rp2))
    mg_bl = -2.5 * math.log10(10 ** (-0.4 * mg1) + 10 ** (-0.4 * mg2))
    return c_bl - ms_colour(mg_bl)

mg1 = mg_of_m(M1_12); c1 = ms_colour(mg1)
e_analytic = c1 - ms_colour(mg1 - 2.5 * math.log10(2))
q_grid = np.append(np.arange(Q_MIN, 1.0, 0.0005), 1.0)
rows = []
for gamma in (0.40, 0.45, 0.50, 0.55, 0.60):
    vals = [(float(q), e_apparent(float(q), gamma)) for q in q_grid]
    gq, gv = max(vals, key=lambda t: t[1])
    rows.append({"gamma": gamma, "grid_max_E": gv, "grid_max_at_q": gq,
                 "analytic_E_q1": e_analytic, "difference": gv - e_analytic,
                 "numeric_E_at_q1": e_apparent(1.0, gamma)})
    log(f"gamma={gamma}: grid max E={gv:.5f} at q={gq:.4f} | analytic {e_analytic:.5f} | diff {gv - e_analytic:+.2e}")
log(f"analytic A_G = {e_analytic / R_E_AG:.5f}")

def sanitize(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    return x

result = {"status": "確定版（定義・定義域・数値・限界を明示）",
          "domain": {"q_min": Q_MIN, "q_max": 1.0, "primary_Msun": M1_12,
                     "anchor_mass_min_Msun": float(ANCH_M.min())},
          "grid": {"q_step": 0.0005, "q1_included_explicitly": True, "n_points": int(len(q_grid))},
          "gamma_scan": {"values": [0.40, 0.45, 0.50, 0.55, 0.60],
                         "note": "5点の走査であり、γ の連続範囲に対する最大値の証明ではない"},
          "gamma_independence_at_q1": "q=1 では2星が同質量・同色で合成色が主星の色に一致するため、"
                                      "E は γ を含まない式で書ける（解析的に確認）",
          "analytic_E_q1": e_analytic, "analytic_AG_q1": e_analytic / R_E_AG,
          "rows": rows,
          "limits": "簡易モデル（主系列軌跡と代表係数 γ）による見かけの減光換算値。"
                    "Gaia の透過曲線・恒星スペクトル・GSP-Phot の同時フィットは再現していない"}
with open("colour_correction_audit9.json", "w") as fp:
    json.dump(sanitize(result), fp, ensure_ascii=False, indent=1, allow_nan=False)
json.load(open("colour_correction_audit9.json"),
          parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
log("saved: colour_correction_audit9.json (strict JSON verified)")
open("colour_correction_audit9_log.txt", "w").write("\n".join(LOG) + "\n")
print("saved: colour_correction_audit9_log.txt")
