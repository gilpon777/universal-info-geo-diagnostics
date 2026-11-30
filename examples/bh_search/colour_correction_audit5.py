#!/usr/bin/env python3
"""監査 v5（ChatGPT 第24回・優先1〜5、2026-11-29 Muse）。

A. アンカー統一後の M1 再計算: 正本は参照実装 v4 の22点アンカー
   （3 M☉ で +0.30、P&M EEM）。凍結表の生成器は旧アンカー（−0.1）のままだった。
   凍結の構成（M1_lo = 0.8*M1(M_G観測), M1_cen = M1(M_G - A_G), M1_hi = 1.3*M1_cen、
   A_G は GSP、#12 は追記7の規則で TGE a0、GSP 欠落は A_G=0）を正本アンカーで
   再計算し、凍結 ROWS と全13件で差分を取る。
B. G・T・M の独立した計算経路（k_G = 0.84）:
   G: M1・M_G,0・色すべて GSP（#12 も例外なしの純 GSP）。
   T: M1・M_G,0・色すべて TGE 変換値（変換係数 r_i は GSP 由来 — 名称に明記）。
   M: M1 は凍結 ROWS（運用上の混合として明示）、天井 max、色は TGE 変換。
C. 区間分割の記録 v2: 小区間ごとに dcolour / M_G_corr / flip_margin /
   margin_cand の範囲を保存し、臨界点での内部量も記録する。
D. #12 の伴星吸収仮説の玩具モデル: 主系列2星の合成色から、単一星フィットが
   誤って帰属させる減光の上限を見積もる。
実行: python3 colour_correction_audit5.py
"""
import csv, importlib.util, io, contextlib, json, hashlib, datetime
import numpy as np

spec = importlib.util.spec_from_file_location("tab", "dr4_m1m2_table.py")
tab = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(tab)
import dr4_apply_rules_v4 as rules
import colour_correction_audit3 as a3

gsp = a3.gsp
R_MEDIAN = a3.R_MEDIAN
K_MID = 0.84
ANCH_M = np.array(rules.ANCH_M)
ANCH_G = np.array(rules.ANCH_G)


def m1_inv(mg):
    return float(10 ** np.interp(mg, ANCH_G[::-1], np.log10(ANCH_M[::-1])))


def m1_range(mg, ag_used):
    cen = m1_inv(mg - ag_used)
    return [round(0.8 * m1_inv(mg), 2), round(1.3 * cen, 2)]


def judge(o0, m1_rng, ag_gsp_in, ag_tge_in, mg_corr, dcolour):
    o = dict(o0)
    o["M1_range"] = m1_rng
    o["A_G_gsp"] = ag_gsp_in
    o["A_G_tge"] = ag_tge_in
    o["M_G_corr"] = mg_corr
    o["dcolour"] = dcolour
    return rules.label(o)


rowsA, rowsB = [], []
for sid, num in sorted(tab.SHORT.items(), key=lambda kv: kv[1]):
    g = gsp[sid]
    mg, bp = tab.MG_TAB[sid], g["bp_rp"]
    a0 = rules.TGE.get(num)
    o0 = rules.build(num)
    ri = (g["ebp"] / g["ag"]) if (g["ag"] and g["ebp"]) else R_MEDIAN
    # --- A: 凍結構成 × 正本アンカー ---
    if num == 12:
        ag_for_m1, m1_note = a0, "追記7の規則（TGE a0）"
    elif g["ag"] is not None:
        ag_for_m1, m1_note = g["ag"], "GSP"
    else:
        ag_for_m1, m1_note = 0.0, "GSP欠落のため補正なし"
    rng_new = m1_range(mg, ag_for_m1)
    lab_new = judge(o0, rng_new, o0.get("A_G_gsp"), o0.get("A_G_tge"),
                    o0["M_G_corr"], o0["dcolour"])["label"]
    rowsA.append({"num": num, "M1_frozen_ROWS": o0["M1_range"], "M1_unified_anchor": rng_new,
                  "m1_extinction": m1_note, "label_A_frozen": rules.label(o0)["label"],
                  "label_A_unified_M1": lab_new})
    # --- B: 3経路 ---
    entry = {"num": num, "pipelines": {}}
    if g["ag"] is not None:
        r = judge(o0, m1_range(mg, g["ag"]), g["ag"], None, mg - g["ag"], o0["dcolour"])
        entry["pipelines"]["G"] = {"M1_range": m1_range(mg, g["ag"]), "M_G_corr": mg - g["ag"],
                                   "dcolour": o0["dcolour"], "label": r["label"],
                                   "margins": r["margins"]}
    else:
        entry["pipelines"]["G"] = "構成不可（GSP欠落）"
    if a0 is not None:
        agt = K_MID * a0
        dc_t = (bp - ri * agt) - tab.ms_colour(mg - agt)
        r = judge(o0, m1_range(mg, agt), None, agt, mg - agt, dc_t)
        entry["pipelines"]["T"] = {"M1_range": m1_range(mg, agt), "M_G_corr": mg - agt,
                                   "dcolour": dc_t, "label": r["label"], "margins": r["margins"]}
        out = a3.variant_object(o0, mg, bp, a0, ri, K_MID, "M")
        r = out[0]
        entry["pipelines"]["M"] = {"M1_range": o0["M1_range"], "M_G_corr": out[1]["M_G_corr"],
                                   "dcolour": out[1]["dcolour"], "label": r["label"],
                                   "margins": r["margins"]}
    rowsB.append(entry)

# --- C: 区間記録 v2（方式 M、凍結 M1） ---
def quantities2(o0, mg, bp, a0, ri, kg):
    out = a3.variant_object(o0, mg, bp, a0, ri, kg, "M")
    res, used = out
    m = res["margins"] or {}
    return {"dcolour": used["dcolour"], "M_G_corr": used["M_G_corr"],
            "flip_margin": m.get("flip_margin"),
            "margin_cand": m.get("margin_cand")}

partition = []
for sid, num in sorted(tab.SHORT.items(), key=lambda kv: kv[1]):
    g = gsp[sid]
    mg, bp = tab.MG_TAB[sid], g["bp_rp"]
    a0 = rules.TGE.get(num)
    o0 = rules.build(num)
    if a0 is None:
        continue
    ri = (g["ebp"] / g["ag"]) if (g["ag"] and g["ebp"]) else R_MEDIAN
    crit = a3.critical_points(o0, mg, bp, a0, ri, "M")
    subs = []
    for a, b in zip(crit, crit[1:]):
        qa, qb = quantities2(o0, mg, bp, a0, ri, a), quantities2(o0, mg, bp, a0, ri, b)
        rng = {}
        for key in ("dcolour", "M_G_corr", "flip_margin", "margin_cand"):
            vals = [qa[key], qb[key]]
            rng[key] = [min(vals), max(vals)] if None not in vals else None
        subs.append({"kG_interval": [a, b], "ranges": rng})
    at_points = [{"kG": c, **quantities2(o0, mg, bp, a0, ri, c)} for c in crit]
    partition.append({"num": num, "subintervals": subs, "at_critical_points": at_points})

# --- D: #12 玩具モデル（合成色 → 単一星が誤帰属する減光） ---
def blend_spurious_ag(m_primary, q):
    mg1 = float(np.interp(np.log10(m_primary), np.log10(ANCH_M), ANCH_G))
    m2 = q * m_primary
    mg2 = float(np.interp(np.log10(m2), np.log10(ANCH_M), ANCH_G))
    c1, c2 = tab.ms_colour(mg1), tab.ms_colour(mg2)
    # BP/RP フラックス比は G フラックス比で近似し、色はフラックス加重で合成
    fr = 10 ** (-0.4 * (mg2 - mg1))
    # 色の合成: BP と RP を別々に足す代わりに、色差をフラックス加重平均で近似
    c_blend = (c1 + fr * c2) / (1 + fr)
    e_spurious = c_blend - c1
    return e_spurious, e_spurious / 0.55

toy = {f"q={q}": blend_spurious_ag(0.88, q) for q in (0.3, 0.5, 0.7, 0.9, 1.0)}

def sha(fn):
    return hashlib.sha256(open(fn, "rb").read()).hexdigest()

meta = {"executed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "anchor_canonical": "参照実装 v4 の22点アンカー（3 M☉ = +0.30、P&M EEM）",
        "hashes": {fn: sha(fn) for fn in ("colour_correction_audit5.py",
                                          "dr4_apply_rules_v4.py", "dr4_m1m2_table.py",
                                          "gaia_gspphot_13.csv")}}
import math as _math
def _san(x):
    if isinstance(x, float) and not _math.isfinite(x): return None
    if isinstance(x, dict): return {k: _san(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [_san(v) for v in x]
    return x
json.dump(_san({"meta": meta, "A_unified_M1": rowsA, "B_pipelines": rowsB,
           "C_partition_M": partition, "D_toy_12": toy}),
          open("colour_correction_audit5.json", "w"), ensure_ascii=False, indent=1, allow_nan=False)
for r in rowsA:
    flag = "" if r["M1_frozen_ROWS"] == r["M1_unified_anchor"] else "  <- M1 差分"
    print(f"#{r['num']:>2} frozen={r['M1_frozen_ROWS']} unified={r['M1_unified_anchor']} "
          f"label {r['label_A_frozen']}->{r['label_A_unified_M1']}{flag}")
for e in rowsB:
    labs = {k: (v["label"] if isinstance(v, dict) else "不可") for k, v in e["pipelines"].items()}
    print(f"#{e['num']:>2} pipelines: {labs}")
print("toy #12 (E_spurious, A_G_spurious):", {k: (round(a, 3), round(b, 3)) for k, (a, b) in toy.items()})
print("saved: colour_correction_audit5.json")
