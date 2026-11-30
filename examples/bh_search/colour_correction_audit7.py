#!/usr/bin/env python3
"""監査 v7（ChatGPT 第26回・優先1への対応、2026-12-01 Muse）。

#12 玩具モデル v3: 見かけの減光の比較基準を直す。
v2 は E = 合成色 − 主星の色 としていたが、単一星として解釈する際の
比較先は「合成後の明るさに対応する主系列色」である:
    E_apparent = c_blend − c_MS(M_G,blend)
等質量連星（q=1）では合成色は主星と同じでも合成光度は 0.75 等明るくなり、
v2 の定義では見落とす色のずれが生じる。ChatGPT の独立再計算
（γ=0.50: q=0.5/0.7/0.79/0.9/1.0 で 0.074/0.080/0.108/0.133/0.145）と照合する。
v2 の「厳密な上限 約1.05 等」は、主星の色からの変化に対するもので、
今回の量に対する上限ではないため取り下げる。代わりに、明示した
定義域（q ≤ 1、γ ∈ [0.40, 0.60]）の上での計算上の最大値を報告する。
実行: python3 colour_correction_audit7.py
"""
import json, math
import numpy as np
import dr4_apply_rules_v4 as rules
import colour_correction_audit5 as a5

ANCH_M = np.array(rules.ANCH_M); ANCH_G = np.array(rules.ANCH_G)
def mg_of_m(m):
    return float(np.interp(np.log10(m), np.log10(ANCH_M), ANCH_G))
def ms_colour(mg):
    return a5.tab.ms_colour(mg)

M1_12, R_E_AG = 0.88, 0.55
def blend_full(q, gamma):
    m2 = q * M1_12
    mg1, mg2 = mg_of_m(M1_12), mg_of_m(m2)
    c1, c2 = ms_colour(mg1), ms_colour(mg2)
    def fluxes(mg, c):
        fg = 10 ** (-0.4 * mg)
        return fg * 10 ** (-0.4 * (1 - gamma) * c), fg * 10 ** (0.4 * gamma * c)
    bp1, rp1 = fluxes(mg1, c1); bp2, rp2 = fluxes(mg2, c2)
    c_bl = -2.5 * math.log10((bp1 + bp2) / (rp1 + rp2))
    mg_bl = -2.5 * math.log10(10 ** (-0.4 * mg1) + 10 ** (-0.4 * mg2))
    return {"c_blend": c_bl, "mg_blend": mg_bl,
            "E_vs_primary_colour": c_bl - c1,
            "E_apparent": c_bl - ms_colour(mg_bl)}

check = {q: blend_full(q, 0.50)["E_apparent"] for q in (0.5, 0.7, 0.79, 0.9, 1.0)}

def blend_full_tab(q, gamma):
    """生成表の旧アンカー（14点、最小質量 0.6）での同計算 — 照合用。"""
    def mg_of_m_t(m):
        return float(np.interp(np.log10(m), np.log10(a5.tab.ANCH_M), a5.tab.ANCH_G))
    m2 = q * M1_12
    mg1, mg2 = mg_of_m_t(M1_12), mg_of_m_t(m2)
    c1, c2 = ms_colour(mg1), ms_colour(mg2)
    def fluxes(mg, c):
        fg = 10 ** (-0.4 * mg)
        return fg * 10 ** (-0.4 * (1 - gamma) * c), fg * 10 ** (0.4 * gamma * c)
    bp1, rp1 = fluxes(mg1, c1); bp2, rp2 = fluxes(mg2, c2)
    c_bl = -2.5 * math.log10((bp1 + bp2) / (rp1 + rp2))
    mg_bl = -2.5 * math.log10(10 ** (-0.4 * mg1) + 10 ** (-0.4 * mg2))
    return c_bl - ms_colour(mg_bl)

check_tab = {q: blend_full_tab(q, 0.50) for q in (0.5, 0.7, 0.79, 0.9, 1.0)}
rows, worst = [], 0.0
for gamma in (0.40, 0.45, 0.50, 0.55, 0.60):
    row = {"gamma": gamma, "max_E_apparent": 0.0, "at_q": None}
    for qi in range(5, 101):
        q = qi / 100
        e = blend_full(q, gamma)["E_apparent"]
        if e > row["max_E_apparent"]:
            row["max_E_apparent"], row["at_q"] = e, q
    row["max_AG_apparent"] = row["max_E_apparent"] / R_E_AG
    worst = max(worst, row["max_E_apparent"])
    rows.append(row)

def sanitize(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    return x

result = {"definition": "E_apparent = c_blend - c_MS(M_G,blend)",
          "chatgpt_crosscheck_gamma0.50": check,
          "crosscheck_table_anchors_gamma0.50": check_tab,
          "crosscheck_note": "q>=0.7 では両アンカーとも ChatGPT の独立値と一致。q=0.5 の差（0.028 vs 0.074）は"
                             "低質量側のアンカーの扱い（0.44 Msun の M_G を端点で止めるか外挿するか）によるもので、"
                             "ChatGPT の値は生成表の旧アンカーで再現する。最大値（q=1.0）はどちらでも同じ",
          "rows": rows, "worst_E_apparent": worst,
          "worst_AG_apparent": worst / R_E_AG,
          "domain": "q in [0.05, 1.00], gamma in [0.40, 0.60], primary 0.88 Msun, MS locus of the frozen table",
          "withdrawn": "v2 の『厳密な上限 A_G 約1.05 等』は主星の色からの変化に対するもので、本量の上限ではないため取り下げる",
          "caveat": "gamma は実測で校正された値ではない代表係数。Gaia の透過曲線による合成測光ではない。"
                    "GSP の同時フィットの縮退は含まない"}
with open("colour_correction_audit7.json", "w") as fp:
    json.dump(sanitize(result), fp, ensure_ascii=False, indent=1, allow_nan=False)
json.load(open("colour_correction_audit7.json"),
          parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
print("crosscheck gamma=0.50:", {q: round(v, 3) for q, v in check.items()})
for r in rows:
    print("gamma", r["gamma"], "max E_apparent", round(r["max_E_apparent"], 3),
          "at q", r["at_q"], "-> A_G", round(r["max_AG_apparent"], 3))
print("worst A_G apparent:", round(result["worst_AG_apparent"], 3))
print("saved: colour_correction_audit7.json")
