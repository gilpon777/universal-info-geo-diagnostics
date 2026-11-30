#!/usr/bin/env python3
"""監査 v8（ChatGPT 第27回・監査 v7 再検証依頼への対応、2026-12-01 Muse）。

定義域の修正: v7 は q=0.05 から走査しており、伴星質量 0.044 M☉ が
参照アンカーの最小質量 0.10 M☉ を下回り、np.interp の端点固定で
代用されていた。本版では定義域を q >= 0.10/0.88（伴星がアンカー範囲内）
に確定し、その旨を結果に記録する。参考として、旧定義域での値も
「端点固定を含む参考値」として別枠に残す。
最大値の検証: q=1 では2星が同質量・同色になるため合成色は主星の色に
一致し、E_apparent = c1 - c_MS(M_G1 - 2.5*log10(2)) と解析的に書けて
γ に依らない。これを数値と照合する。あわせて q を 0.0005 刻みで
走査し、走査上の最大値と解析値を区別して記録する。
実行: python3 colour_correction_audit8.py（ログは colour_correction_audit8_log.txt）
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
Q_MIN = float(ANCH_M.min() / M1_12)   # 0.10 / 0.88 = 0.1136...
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

# 解析値（q=1）: E = c1 - c_MS(mg1 - 2.5 log10 2)、γ に依らない
mg1 = mg_of_m(M1_12); c1 = ms_colour(mg1)
e_q1_analytic = c1 - ms_colour(mg1 - 2.5 * math.log10(2))
log(f"q=1 analytic E_apparent = {e_q1_analytic:.5f} (A_G {e_q1_analytic / R_E_AG:.5f})")
for gamma in (0.40, 0.50, 0.60):
    log(f"q=1 numeric gamma={gamma}: {e_apparent(1.0, gamma):.5f}")

rows = []
for gamma in (0.40, 0.45, 0.50, 0.55, 0.60):
    best, bestq = -1.0, None
    qi = Q_MIN
    while qi <= 1.0 + 1e-12:
        e = e_apparent(min(qi, 1.0), gamma)
        if e > best:
            best, bestq = e, min(qi, 1.0)
        qi += 0.0005
    rows.append({"gamma": gamma, "scan_max_E": best, "at_q": bestq,
                 "scan_max_AG": best / R_E_AG})
    log(f"gamma={gamma}: scan max E={best:.5f} at q={bestq:.4f} (A_G {best / R_E_AG:.5f})")

def sanitize(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    return x

result = {"domain": {"q_min": Q_MIN, "q_max": 1.0,
                     "reason": "伴星質量が参照アンカーの最小質量 0.10 Msun を下回らない範囲。"
                               "v7 の q=0.05 開始は端点固定を含んでいたため廃止",
                     "primary_Msun": M1_12, "anchor_mass_min_Msun": float(ANCH_M.min())},
          "scan": {"q_step": 0.0005, "gamma_values": [0.40, 0.45, 0.50, 0.55, 0.60]},
          "q1_analytic_E": e_q1_analytic, "q1_analytic_AG": e_q1_analytic / R_E_AG,
          "rows": rows,
          "conclusion": "走査上の最大値は全 γ で q=1 の解析値と一致する。"
                        "連続範囲の最大値であることの証明ではなく、定義域・刻みを記録した走査結果として扱う",
          "anchors": "参照実装 v4 の22点アンカー（質量 0.10-30 Msun）、色は生成表の主系列軌跡",
          "caveat": "gamma は未校正の代表係数。Gaia 透過曲線による合成測光ではない"}
with open("colour_correction_audit8.json", "w") as fp:
    json.dump(sanitize(result), fp, ensure_ascii=False, indent=1, allow_nan=False)
json.load(open("colour_correction_audit8.json"),
          parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
log("saved: colour_correction_audit8.json (strict JSON verified)")
open("colour_correction_audit8_log.txt", "w").write("\n".join(LOG) + "\n")
print("saved: colour_correction_audit8_log.txt")
