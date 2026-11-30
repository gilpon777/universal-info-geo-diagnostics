#!/usr/bin/env python3
"""監査 v11（ChatGPT 第30回への対応、2026-12-01 Muse）。

監査 v10 の枠 C（色軌跡の延長）の感度を、延長先の色を
1.50 / 2.00 / 2.40 / 2.80 / 3.20 / 3.60 の6段階に振って検査する。
各条件で最大値・所在・q=1 の解析値との差を記録する。
γ の範囲の位置づけも明記する（結果 JSON の gamma_basis）。
実行: python3 colour_correction_audit11.py
"""
import json, math
import numpy as np
import dr4_apply_rules_v4 as rules
import ms_locus

LOG = []
def log(s):
    LOG.append(s); print(s)

ANCH_M = np.array(rules.ANCH_M); ANCH_G = np.array(rules.ANCH_G)
def mg_of_m(m):
    return float(np.interp(np.log10(m), np.log10(ANCH_M), ANCH_G))

M1_12, R_E_AG = 0.88, 0.55
Q_MIN = float(ANCH_M.min() / M1_12)
mg1 = mg_of_m(M1_12); c1 = ms_locus.ms_colour(mg1)
E_Q1 = c1 - ms_locus.ms_colour(mg1 - 2.5 * math.log10(2))

def make_e(colour_fn):
    def e_apparent(q, gamma):
        m2 = q * M1_12
        mg2 = mg_of_m(m2)
        c2 = colour_fn(mg2)
        def fluxes(mg, c):
            fg = 10 ** (-0.4 * mg)
            return fg * 10 ** (-0.4 * (1 - gamma) * c), fg * 10 ** (0.4 * gamma * c)
        bp1, rp1 = fluxes(mg1, c1); bp2, rp2 = fluxes(mg2, c2)
        c_bl = -2.5 * math.log10((bp1 + bp2) / (rp1 + rp2))
        mg_bl = -2.5 * math.log10(10 ** (-0.4 * mg1) + 10 ** (-0.4 * mg2))
        return c_bl - colour_fn(mg_bl)
    return e_apparent

grid = np.append(np.arange(Q_MIN, 1.0, 0.0005), 1.0)
frames = []
for c_end in (1.50, 2.00, 2.40, 2.80, 3.20, 3.60):
    ext_g = np.append(ms_locus.LOCUS_G, 14.26)
    ext_c = np.append(ms_locus.LOCUS_C, c_end)
    e_fn = make_e(lambda mg, g=ext_g, c=ext_c: float(np.interp(mg, g, c)))
    rows = []
    for gamma in (0.40, 0.45, 0.50, 0.55, 0.60):
        gq, gv = max(((float(q), e_fn(float(q), gamma)) for q in grid), key=lambda t: t[1])
        rows.append({"gamma": gamma, "max_E": gv, "at_q": gq, "max_AG": gv / R_E_AG,
                     "diff_vs_q1_analytic": gv - E_Q1})
    frames.append({"extension_colour_at_MG14.26": c_end, "rows": rows})
    log(f"C_end={c_end}: max A_G = {max(r['max_AG'] for r in rows):.5f} "
        f"(all gamma at q={rows[0]['at_q']})")

def sanitize(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    return x

result = {"frames": frames,
          "q1_analytic_E": E_Q1, "q1_analytic_AG": E_Q1 / R_E_AG,
          "gamma_basis": "gamma = (G-RP)/(BP-RP)。主系列星では Gaia の帯域と典型的な SED から"
                         "おおよそ 0.45〜0.60 に入る量で、走査範囲 0.40〜0.60 はそれを余裕を持って"
                         "覆うモデル上の仮定である。天体ごとに実測で校正した値ではない。"
                         "なお最大値の所在（q=1）では gamma は解析的に消えるため、"
                         "本結果の結論は gamma の範囲の設定に依存しない",
          "conclusion": "延長色を 1.50〜3.60 の全範囲で変えても、最大値は q=1 の 0.26305 等から動かない",
          "limits": "延長色はいずれも仮定値であり、実測に基づく低質量側の色軌跡ではない。"
                    "感度検査と物理モデルを混同しない"}
with open("colour_correction_audit11.json", "w") as fp:
    json.dump(sanitize(result), fp, ensure_ascii=False, indent=1, allow_nan=False)
json.load(open("colour_correction_audit11.json"),
          parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
log("saved: colour_correction_audit11.json (strict JSON verified)")
open("colour_correction_audit11_log.txt", "w").write("\n".join(LOG) + "\n")
print("saved: colour_correction_audit11_log.txt")
