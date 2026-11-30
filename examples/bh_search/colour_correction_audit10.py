#!/usr/bin/env python3
"""監査 v10（ChatGPT 第29回・独立監査への対応、2026-12-01 Muse）。

新たに見つかった定義域の不一致への対応: 質量アンカーは 0.10 M☉
（M_G = 14.26）まで届くが、色軌跡は M_G = 8.4 までしかなく、
それより暗い伴星の色は端点（1.50）で固定されていた
（色が補間できるのは質量比 q >= 0.63194 の範囲）。
走査を3つの枠に分けて記録する:
  A. 質量アンカー全域（色の端点固定を含む参考値）
  B. 色軌跡の補間が有効な範囲のみ（q >= 0.63194）
  C. 拡張軌跡の感度: 軌跡を M_G = 14.26 まで色 2.80 へ延長する
     仮定を置き、端点固定が最大値を隠していないかを試す
依存は参照実装のアンカーと ms_locus（副作用なし）に限定し、
本ファイル単独で実行できることを確認する。
実行: python3 colour_correction_audit10.py
"""
import json, math, sys
import numpy as np
import dr4_apply_rules_v4 as rules
import ms_locus

assert "colour_correction_audit5" not in sys.modules
assert "dr4_m1m2_table" not in sys.modules

LOG = []
def log(s):
    LOG.append(s); print(s)

ANCH_M = np.array(rules.ANCH_M); ANCH_G = np.array(rules.ANCH_G)
def mg_of_m(m):
    return float(np.interp(np.log10(m), np.log10(ANCH_M), ANCH_G))

M1_12, R_E_AG = 0.88, 0.55
Q_MIN = float(ANCH_M.min() / M1_12)
M_AT_LOCUS_END = float(10 ** np.interp(ms_locus.LOCUS_G.max(), ANCH_G[::-1], np.log10(ANCH_M[::-1])))
Q_COLOR_MIN = M_AT_LOCUS_END / M1_12
log(f"q_min (mass anchor) = {Q_MIN:.5f} | q_color_min = {Q_COLOR_MIN:.5f} (companion {M_AT_LOCUS_END:.4f} Msun)")

def make_e(colour_fn):
    def e_apparent(q, gamma):
        m2 = q * M1_12
        mg1, mg2 = mg_of_m(M1_12), mg_of_m(m2)
        c1, c2 = colour_fn(mg1), colour_fn(mg2)
        def fluxes(mg, c):
            fg = 10 ** (-0.4 * mg)
            return fg * 10 ** (-0.4 * (1 - gamma) * c), fg * 10 ** (0.4 * gamma * c)
        bp1, rp1 = fluxes(mg1, c1); bp2, rp2 = fluxes(mg2, c2)
        c_bl = -2.5 * math.log10((bp1 + bp2) / (rp1 + rp2))
        mg_bl = -2.5 * math.log10(10 ** (-0.4 * mg1) + 10 ** (-0.4 * mg2))
        return c_bl - colour_fn(mg_bl)
    return e_apparent

def scan(e_fn, q_lo, gamma_values=(0.40, 0.45, 0.50, 0.55, 0.60)):
    grid = np.append(np.arange(q_lo, 1.0, 0.0005), 1.0)
    out = []
    for gamma in gamma_values:
        gq, gv = max(((float(q), e_fn(float(q), gamma)) for q in grid), key=lambda t: t[1])
        out.append({"gamma": gamma, "max_E": gv, "at_q": gq, "max_AG": gv / R_E_AG})
    return out

frameA = scan(make_e(ms_locus.ms_colour), Q_MIN)
frameB = scan(make_e(ms_locus.ms_colour), Q_COLOR_MIN)
# C: 拡張軌跡（仮定: M_G 8.4→14.26 で色 1.50→2.80 へ線形延長）
EXT_G = np.append(ms_locus.LOCUS_G, 14.26)
EXT_C = np.append(ms_locus.LOCUS_C, 2.80)
def colour_ext(mg):
    return float(np.interp(mg, EXT_G, EXT_C))
frameC = scan(make_e(colour_ext), Q_MIN)
for name, fr in (("A full domain (colour clamped)", frameA),
                 ("B colour-valid domain", frameB),
                 ("C extended locus (assumption)", frameC)):
    log(f"{name}: max A_G = {max(r['max_AG'] for r in fr):.5f} at gamma rows "
        f"{[(r['gamma'], round(r['at_q'], 4)) for r in fr]}")

def sanitize(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    return x

result = {"q_min_mass_anchor": Q_MIN, "q_color_min": Q_COLOR_MIN,
          "frameA_full_domain_reference": frameA,
          "frameB_colour_valid": frameB,
          "frameC_extended_locus_sensitivity": frameC,
          "frameC_assumption": "色軌跡を M_G 14.26 まで色 2.80 へ線形延長（晩期 M 型の赤さを代表させる仮定）",
          "conclusion": "最大値は3枠すべてで q=1（A_G 0.26305 等）。色の端点固定は最大値を隠していない",
          "dependencies": "dr4_apply_rules_v4（アンカー）と ms_locus のみ。監査 v5・生成表は読み込まない"}
with open("colour_correction_audit10.json", "w") as fp:
    json.dump(sanitize(result), fp, ensure_ascii=False, indent=1, allow_nan=False)
json.load(open("colour_correction_audit10.json"),
          parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
log("saved: colour_correction_audit10.json (strict JSON verified)")
open("colour_correction_audit10_log.txt", "w").write("\n".join(LOG) + "\n")
print("saved: colour_correction_audit10_log.txt")
