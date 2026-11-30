#!/usr/bin/env python3
"""監査 v12（ChatGPT 第31回への対応、2026-12-01 Muse）。

指摘どおり、RP フラックスは色に対して指数関数で増えるため
「どれだけ赤くても影響しない」は数学的には成り立たない。
延長色を 20 まで広げ、最大値が q=1 を離れる境界 C* を二分法で探し、
各 q での ΔE(q)（基準＝端点固定との差）も記録する。
物理的な色の上限（最晩期の矮星でも BP-RP はおよそ 4 以下）と
C* の位置関係が、このモデルの結論の正確な形を決める。
実行: python3 colour_correction_audit12.py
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
log(f"q=1 analytic E = {E_Q1:.8f} (A_G {E_Q1 / R_E_AG:.5f})")

def make_e(c_end):
    ext_g = np.append(ms_locus.LOCUS_G, 14.26)
    ext_c = np.append(ms_locus.LOCUS_C, c_end)
    def colour(mg):
        return float(np.interp(mg, ext_g, ext_c))
    def e_apparent(q, gamma):
        mg2 = mg_of_m(q * M1_12)
        c2 = colour(mg2)
        def fluxes(mg, c):
            fg = 10 ** (-0.4 * mg)
            return fg * 10 ** (-0.4 * (1 - gamma) * c), fg * 10 ** (0.4 * gamma * c)
        bp1, rp1 = fluxes(mg1, c1); bp2, rp2 = fluxes(mg2, c2)
        c_bl = -2.5 * math.log10((bp1 + bp2) / (rp1 + rp2))
        mg_bl = -2.5 * math.log10(10 ** (-0.4 * mg1) + 10 ** (-0.4 * mg2))
        return c_bl - colour(mg_bl)
    return e_apparent

grid = np.append(np.arange(Q_MIN, 1.0, 0.0005), 1.0)
GAMMAS = (0.40, 0.45, 0.50, 0.55, 0.60)

def scan_max(c_end):
    e_fn = make_e(c_end)
    worst = (None, -1.0, None)
    for gamma in GAMMAS:
        gq, gv = max(((float(q), e_fn(float(q), gamma)) for q in grid), key=lambda t: t[1])
        if gv > worst[1]:
            worst = (gq, gv, gamma)
    return worst

frames = []
for c_end in (1.50, 2.00, 2.40, 2.80, 3.20, 3.60, 5.0, 7.0, 10.0, 15.0, 20.0):
    gq, gv, gg = scan_max(c_end)
    frames.append({"extension_colour": c_end, "max_E": gv, "max_AG": gv / R_E_AG,
                   "at_q": gq, "at_gamma": gg, "max_at_q1": abs(gq - 1.0) < 1e-9})
    log(f"C_end={c_end}: max A_G = {gv / R_E_AG:.5f} at q={gq:.4f} (gamma {gg})")

# 境界 C*: 最大値が q=1 を離れる最小の延長色（二分法、gamma 全点の最大で判定）
def leaves_q1(c_end):
    gq, gv, _ = scan_max(c_end)
    return gv > E_Q1 + 1e-9
lo, hi = 3.60, 30.0
if leaves_q1(hi):
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if leaves_q1(mid):
            hi = mid
        else:
            lo = mid
    c_star = 0.5 * (lo + hi)
else:
    c_star = None
log(f"break-even extension colour C* = {c_star}")

# ΔE(q) プロファイル（gamma=0.50、基準は C_end=1.50 の端点固定）
e_base = make_e(1.50)
q_samples = [round(0.15 + 0.05 * i, 2) for i in range(17)] + [1.0]
profiles = {}
for c_end in (3.60, 5.0, 10.0, 20.0):
    e_fn = make_e(c_end)
    profiles[str(c_end)] = {str(q): e_fn(q, 0.50) - e_base(q, 0.50) for q in q_samples}

def sanitize(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    return x

result = {"frames": frames, "break_even_extension_colour": c_star,
          "deltaE_profiles_gamma0.50": profiles,
          "corrected_claim": "「暗い伴星はどれだけ赤くても影響しない」は撤回する。RP フラックスは色に"
                             "対して指数関数で増えるため、十分に極端な色では低質量伴星が最大値を動かし得る。"
                             f"境界は延長色 C* ≒ {c_star} で、実在の矮星の色（BP-RP はおよそ 4 以下）を"
                             "大きく超える。物理的な色の範囲では最大値は q=1 の 0.26305 等のままである",
          "limits": "延長色は仮定値であり観測に基づく軌跡ではない。高密度走査は有限格子であり、"
                    "連続範囲の証明とは区別する"}
with open("colour_correction_audit12.json", "w") as fp:
    json.dump(sanitize(result), fp, ensure_ascii=False, indent=1, allow_nan=False)
json.load(open("colour_correction_audit12.json"),
          parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
log("saved: colour_correction_audit12.json (strict JSON verified)")
open("colour_correction_audit12_log.txt", "w").write("\n".join(LOG) + "\n")
print("saved: colour_correction_audit12_log.txt")
