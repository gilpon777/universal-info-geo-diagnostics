#!/usr/bin/env python3
"""監査 v6（ChatGPT 第25回・A〜E への対応、2026-12-01 Muse）。

1. #13 の和集合の分解: 追記3 §5 の和集合は「計算範囲 ∪ [1.0, 3.0]」。
   枝ごとに正本アンカーで再計算し、単一区間と和集合を別々に保存する。
2. #12 玩具モデル v2: BP と RP のフラックスを帯域別に合成してから色を出す。
   G-RP = gamma * (BP-RP) と置き gamma を走査、質量比 q は連続走査、
   アンカー範囲外（端点で止まる）領域を明示する。厳密な上限
   （合成色は2星の色の間に収まる）も併記する。
3. JSON の衛生: 非有限値（NaN/Infinity）を null に変換し、
   allow_nan=False で保存、標準パーサーで読み直して確認する。
4. 三重系の多パラメータ感度（DR3）: e_out だけでなく P_out も
   DR3 の誤差で独立ガウスとして振り、P_in,max の分布を出す。
   共分散は使っていない近似であることを明記する。
実行: python3 colour_correction_audit6.py
"""
import csv, json, math, random
import numpy as np
import dr4_apply_rules_v4 as rules
import colour_correction_audit5 as a5

random.seed(20261201)

# ---------- 1. #13 和集合の分解 ----------
o13 = rules.build(13)
sid13 = [s for s, n in a5.tab.SHORT.items() if n == 13][0]
branch_calc = a5.m1_range(a5.tab.MG_TAB[sid13], a5.gsp[sid13]["ag"])  # 計算枝（正本アンカー、GSP 減光）
branch_fixed = [1.0, 3.0]                # 追記3 §5 の固定枝
union_unified = [min(branch_calc[0], branch_fixed[0]), max(branch_calc[1], branch_fixed[1])]
o13u = dict(o13); o13u["M1_range"] = union_unified
part1 = {"computed_branch_unified_anchor": branch_calc,
         "fixed_branch_supp3_s5": branch_fixed,
         "union_unified_anchor": union_unified,
         "union_frozen_ROWS": o13["M1_range"],
         "label_frozen": rules.label(o13)["label"],
         "label_unified_union": rules.label(o13u)["label"]}

# ---------- 2. 玩具モデル v2（帯域別フラックス合成） ----------
ANCH_M = np.array(rules.ANCH_M); ANCH_G = np.array(rules.ANCH_G)
def mg_of_m(m):
    return float(np.interp(np.log10(m), np.log10(ANCH_M), ANCH_G))
def ms_colour(mg):
    return a5.tab.ms_colour(mg)

M1_12, R_E_AG = 0.88, 0.55
c_primary = ms_colour(mg_of_m(M1_12))
def blend(q, gamma):
    m2 = q * M1_12
    mg1, mg2 = mg_of_m(M1_12), mg_of_m(m2)
    c1, c2 = ms_colour(mg1), ms_colour(mg2)
    def fluxes(mg, c):
        fg = 10 ** (-0.4 * mg)
        return fg * 10 ** (-0.4 * (1 - gamma) * c), fg * 10 ** (0.4 * gamma * c)
    bp1, rp1 = fluxes(mg1, c1); bp2, rp2 = fluxes(mg2, c2)
    c_bl = -2.5 * math.log10((bp1 + bp2) / (rp1 + rp2))
    mg_bl = -2.5 * math.log10(10 ** (-0.4 * mg1) + 10 ** (-0.4 * mg2))
    return c_bl - c1, mg1 - mg_bl, m2 < ANCH_M.min()

toy_rows, worst = [], 0.0
for gamma in (0.40, 0.45, 0.50, 0.55, 0.60):
    row = {"gamma_GRP_over_colour": gamma, "max_E_spurious": 0.0, "at_q": None,
           "max_E_in_anchor_range": 0.0}
    for qi in range(5, 101):
        q = qi / 100
        e_sp, dmg, clamped = blend(q, gamma)
        if e_sp > row["max_E_spurious"]:
            row["max_E_spurious"], row["at_q"] = e_sp, q
        if not clamped and e_sp > row["max_E_in_anchor_range"]:
            row["max_E_in_anchor_range"] = e_sp
    row["max_AG_spurious"] = row["max_E_spurious"] / R_E_AG
    worst = max(worst, row["max_E_spurious"])
    toy_rows.append(row)
part2 = {"primary_colour": c_primary, "rows": toy_rows,
         "worst_AG_spurious": worst / R_E_AG,
         "rigorous_bound": "合成色は2星の色の間に収まるため E <= c_companion - c_primary。"
                             "主系列の最も赤い端（色 1.50）でも E <= 約0.58、A_G では約1.05 等が絶対上限",
         "caveat": "G-RP と色の関係は係数 gamma の走査で代表させた近似。"
                   "GSP の同時フィット（温度・重力・金属量・距離の縮退）は含まない"}

# ---------- 4. 三重系の多パラメータ感度 ----------
nss = json.load(open("nss_orbits_numbers.json"))["stars"]
errs = {}
for r in csv.DictReader(open("nss_orbits.csv")):
    errs[r["source_id"]] = r
def ma_y0(q, e):
    return 2.8 * (((1 + q) * (1 + e) / math.sqrt(1 - e)) ** 0.4)
def pin_max(m1, ms, mc, p_out, e_out):
    m_in, m_tot = ms + mc, ms + mc + m1
    a_out = (m_tot * (p_out / 365.25) ** 2) ** (1 / 3)
    a_in = a_out * (1 - e_out) / ma_y0(m1 / m_in, e_out)
    return 365.25 * math.sqrt(a_in ** 3 / m_in)
tri = {}
for name, sid, m1, ms, mc in (("#9", "4370289481799067008", 0.85, 1.10, 8.50),
                              ("#4", "4370723823251080832", 0.95, 1.30, 14.75)):
    s, er = nss[sid], errs[sid]
    p0, e0 = s["period_d"], s["eccentricity"]
    sp, se = float(er["period_error"]), float(er["eccentricity_error"])
    base = pin_max(m1, ms, mc, p0, e0)
    only_e, both = [], []
    for _ in range(4000):
        e1 = min(max(random.gauss(e0, se), 0.0), 0.999)
        only_e.append(pin_max(m1, ms, mc, p0, e1))
        p1 = max(random.gauss(p0, sp), 1.0)
        both.append(pin_max(m1, ms, mc, p1, e1))
    q = lambda v, f: float(np.quantile(v, f))
    tri[name] = {"P_out": p0, "P_out_err": sp, "e_out": e0, "e_out_err": se,
                 "P_in_max_point_days": base,
                 "e_only_median": q(only_e, .5), "e_only_16_84": [q(only_e, .16), q(only_e, .84)],
                 "both_median": q(both, .5), "both_16_84": [q(both, .16), q(both, .84)],
                 "note": "独立ガウス近似（共分散なし）。質量は Claude v8 のスポット解で固定"}
part4 = tri

# ---------- 3. JSON 衛生 ----------
def sanitize(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    return x

result = {"part1_13_union": part1, "part2_toy_v2": part2, "part4_triple_mc": part4}
with open("colour_correction_audit6.json", "w") as fp:
    json.dump(sanitize(result), fp, ensure_ascii=False, indent=1, allow_nan=False)
json.load(open("colour_correction_audit6.json"),
          parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
fixed = []
for n in (2, 3, 4, 5):
    fn = f"colour_correction_audit{n}.json"
    raw = open(fn).read()
    if "NaN" in raw or "Infinity" in raw:
        data = json.load(open(fn))
        with open(fn, "w") as fp:
            json.dump(sanitize(data), fp, ensure_ascii=False, indent=1, allow_nan=False)
        json.load(open(fn), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        fixed.append(fn)
print("#13:", part1)
print("toy v2 worst A_G spurious:", round(part2["worst_AG_spurious"], 3))
for r in toy_rows:
    print("  gamma", r["gamma_GRP_over_colour"], "maxE", round(r["max_E_spurious"], 3),
          "at q", r["at_q"], "in-range maxE", round(r["max_E_in_anchor_range"], 3))
for k, v in tri.items():
    print(k, "point", round(v["P_in_max_point_days"], 2), "d | e-only med", round(v["e_only_median"], 2),
          v["e_only_16_84"], "| both med", round(v["both_median"], 2), v["both_16_84"])
print("sanitized:", fixed or "none needed")
print("saved: colour_correction_audit6.json")
