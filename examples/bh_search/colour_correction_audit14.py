#!/usr/bin/env python3
"""監査 v14（ChatGPT 第33回への対応、2026-12-01 Muse）。

「連続なら最大値は動かない」という一般化への反例（滑らかなシグモイド型、
終端色 4.0 で最大値が等質量を離れる）を再現し、シグモイド族全体と
最悪形状（段型）を走査する。結論は観測で拘束された軌跡の範囲に限定し直す。
実行: python3 colour_correction_audit14.py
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
    return np.interp(np.log10(m), np.log10(ANCH_M), ANCH_G)

M1_12, R_E_AG = 0.88, 0.55
Q_MIN = float(ANCH_M.min() / M1_12)
mg1 = float(mg_of_m(np.array([M1_12]))[0]); c1 = ms_locus.ms_colour(mg1)
E_Q1 = c1 - ms_locus.ms_colour(mg1 - 2.5 * math.log10(2))
G_LO, G_HI = float(ms_locus.LOCUS_G.max()), 14.26
log(f"E(q=1) = {E_Q1:.8f}")

Q = np.append(np.arange(Q_MIN, 1.0, 0.0005), 1.0)
GAMMAS = np.round(np.arange(0.40, 0.6001, 0.01), 2)
MG2 = mg_of_m(Q * M1_12)
FG1 = 10 ** (-0.4 * mg1)

def max_e(colour_fn):
    c2 = colour_fn(MG2)
    mg_bl = -2.5 * np.log10(FG1 + 10 ** (-0.4 * MG2))
    c_ref = colour_fn(mg_bl)
    fg2 = 10 ** (-0.4 * MG2)
    best = (None, -1.0, None)
    for gamma in GAMMAS:
        bp = FG1 * 10 ** (-0.4 * (1 - gamma) * c1) + fg2 * 10 ** (-0.4 * (1 - gamma) * c2)
        rp = FG1 * 10 ** (0.4 * gamma * c1) + fg2 * 10 ** (0.4 * gamma * c2)
        e = -2.5 * np.log10(bp / rp) - c_ref
        i = int(np.argmax(e))
        if e[i] > best[1]:
            best = (float(Q[i]), float(e[i]), float(gamma))
    return best

def sigmoid_colour(c_end, x0, k):
    def sig(x):
        return 1.0 / (1.0 + np.exp(-k * (x - x0)))
    s_lo, s_hi = sig(np.array([0.0]))[0], sig(np.array([1.0]))[0]
    def colour(mg):
        mg = np.asarray(mg, dtype=float)
        base = np.interp(mg, ms_locus.LOCUS_G, ms_locus.LOCUS_C)
        x = np.clip((mg - G_LO) / (G_HI - G_LO), 0.0, 1.0)
        s = (sig(x) - s_lo) / (s_hi - s_lo)
        ext = ms_locus.LOCUS_C[-1] + (c_end - ms_locus.LOCUS_C[-1]) * s
        return np.where(mg <= G_LO, base, ext)
    return colour

family = []
for x0 in (0.05, 0.10, 0.15, 0.20, 0.30, 0.50):
    for k in (8, 15, 25, 40):
        gq, gv, gg = max_e(sigmoid_colour(4.0, x0, k))
        family.append({"x0": x0, "k": k, "max_E": gv, "max_AG": gv / R_E_AG,
                       "at_q": gq, "at_gamma": gg, "excess_over_q1": gv - E_Q1})
        log(f"sigmoid x0={x0} k={k}: max A_G = {gv / R_E_AG:.5f} at q={gq:.4f} gamma={gg} "
            f"(excess {gv - E_Q1:+.5f})")
best = max(family, key=lambda r: r["max_E"])
log(f"family worst: {best}")

def step_colour(c_end):
    def colour(mg):
        mg = np.asarray(mg, dtype=float)
        base = np.interp(mg, ms_locus.LOCUS_G, ms_locus.LOCUS_C)
        return np.where(mg <= G_LO, base, c_end)
    return colour
gq, gv, gg = max_e(step_colour(4.0))
log(f"step C_end=4.0 (worst monotone shape): max A_G = {gv / R_E_AG:.5f} at q={gq:.4f} gamma={gg}")

def sanitize(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    return x

result = {"sigmoid_family_Cend4.0": family, "family_worst": best,
          "step_Cend4.0": {"max_E": gv, "max_AG": gv / R_E_AG, "at_q": gq, "at_gamma": gg},
          "adjudication": "反例は成立する。連続性（および単調性）だけでは最大値の不動は保証されない。"
                          "段型は単調な延長の最悪形状であり、その境界 2.30 が数学的な天井を与える",
          "revised_conclusion": "検証した4形状（線形・二次・平方根・段）では終端色 4.0 でも最大値は"
                                "等質量の 0.263 等のままだった、とは言えない — 段型は 4.0 で既に動く。"
                                "正しい結論: 線形・二次・平方根型では終端色 4.0 まで最大値は動かない。"
                                "ただし一般化には、軌跡の中間部（絶対等級 9〜12 の色）を観測データで"
                                "拘束することが必要で、それは DR4 公開後に Gaia の実測主系列で実施する",
          "bp_measurability": "BP フラックスが検出限界以下で色が測定できない天体は、物理的な色が"
                              "存在しないのではなく測定不能として扱う。本モデルの対象は色が"
                              "測定できる天体の軌跡であり、その範囲で結論を述べる"}
with open("colour_correction_audit14.json", "w") as fp:
    json.dump(sanitize(result), fp, ensure_ascii=False, indent=1, allow_nan=False)
json.load(open("colour_correction_audit14.json"),
          parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
log("saved: colour_correction_audit14.json (strict JSON verified)")
open("colour_correction_audit14_log.txt", "w").write("\n".join(LOG) + "\n")
print("saved: colour_correction_audit14_log.txt")
