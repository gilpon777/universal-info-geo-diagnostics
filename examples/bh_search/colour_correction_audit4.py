#!/usr/bin/env python3
"""監査 v4（ChatGPT 第23回・優先1/2/3、2026-11-29 Muse）。

名称の正確化（優先1）:
  G  = GSP のみ
  T  = TGE 減光量 + GSP 由来変換係数（r_i は GSP 実測由来。GSP 非依存ではない）
  M  = 天井 max(GSP, TGE変換) + 色は TGE 変換（変換係数は GSP 由来）
  GSP に依存しない変換（DR3 減光則の係数）は 12/2 以降の課題で、本監査には無い。

優先2: 固定 M1 比較と全体再計算比較の分離。
  凍結表の M1 は GSP で算出済み（M1_cen = M1(M_G - A_G,GSP)、コードの method 記述）。
  したがって「凍結 M1 での比較」はそのまま GSP 一貫の全体計算でもある。
  ここでは TGE 一貫の全体再計算を新たに行う: M1_cen_T = M1(M_G - k_G*A_0)、
  M1_range_T = [0.8*M1(M_G 観測値), 1.3*M1_cen_T]（凍結表と同じ構成、丸めも同じ）。

優先3: 区間分割の各小区間に、ラベルだけでなく内部量
  (dcolour, M_G_corr, flip_margin, margin_cand) の範囲も保存する。
  境界点では k*-1e-9 / k* / k*+1e-9 のラベルも記録する。
実行: python3 colour_correction_audit4.py
"""
import csv, importlib.util, io, contextlib, json

spec = importlib.util.spec_from_file_location("tab", "dr4_m1m2_table.py")
tab = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(tab)
import dr4_apply_rules_v4 as rules
import colour_correction_audit3 as a3

gsp = a3.gsp
R_MEDIAN = a3.R_MEDIAN
K_MID = 0.84

# --- 優先2: 全体再計算（TGE 一貫） ---
full = []
for sid, num in sorted(tab.SHORT.items(), key=lambda kv: kv[1]):
    g = gsp[sid]
    mg, bp = tab.MG_TAB[sid], g["bp_rp"]
    a0 = rules.TGE.get(num)
    o0 = rules.build(num)
    frozen_label = rules.label(o0)["label"]
    rec = {"num": num, "M1_range_frozen_GSP": o0["M1_range"], "label_frozen": frozen_label,
           "M1_range_TGE_full": None, "label_TGE_full": None}
    if a0 is not None:
        ri = (g["ebp"] / g["ag"]) if (g["ag"] and g["ebp"]) else R_MEDIAN
        m1_cen_t = tab.m1_from_mg(mg - K_MID * a0)
        m1_range_t = [round(0.8 * tab.m1_from_mg(mg), 2), round(1.3 * m1_cen_t, 2)]
        out = a3.variant_object(o0, mg, bp, a0, ri, K_MID, "M")
        o_t = dict(o0)
        o_t["M1_range"] = m1_range_t
        # variant_object は o0 を基にするため、M1 差し替え版を別途判定する
        res_m, used = out
        o_full = dict(o0)
        o_full["M1_range"] = m1_range_t
        o_full["A_G_tge"] = used["agmax"] if False else K_MID * a0
        cands = [a for a in (o0.get("A_G_gsp"), K_MID * a0) if a is not None]
        o_full["M_G_corr"] = mg - max(cands)
        o_full["dcolour"] = used["dcolour"]
        res_full = rules.label(o_full)
        rec["M1_range_TGE_full"] = m1_range_t
        rec["label_TGE_full"] = res_full["label"]
        rec["margins_TGE_full"] = res_full["margins"]
    full.append(rec)

# --- 優先3: 区間ごとの内部量の範囲 + 境界点テスト（方式 M） ---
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
        qa = a3.quantities(o0, mg, bp, a0, ri, a, "M")
        qb = a3.quantities(o0, mg, bp, a0, ri, b, "M")
        rng = {}
        for key in ("dcolour", "M_G_corr", "flip"):
            vals = [qa[key], qb[key]]
            rng[key] = [min(vals), max(vals)]
        subs.append({"kG_interval": [a, b], "quantity_ranges": rng})
    btests = []
    for c in crit:
        trip = {}
        for tag, kg in (("minus", c - 1e-9), ("at", c), ("plus", c + 1e-9)):
            if a3.K_LO <= kg <= a3.K_HI:
                out = a3.variant_object(o0, mg, bp, a0, ri, kg, "M")
                trip[tag] = out[0]["label"] if out else None
        btests.append({"kG": c, "labels": trip})
    partition.append({"num": num, "subintervals": subs, "boundary_tests": btests})

json.dump({"meta": {"names": {"G": "GSPのみ",
                              "T": "TGE減光量+GSP由来変換係数",
                              "M": "天井max(GSP,TGE変換)+色はTGE変換(係数はGSP由来)"},
                    "note": "GSP非依存の変換は本監査に含まれない(12/2以降の課題)"},
           "full_recomputation": full, "partition_quantities_M": partition},
          open("colour_correction_audit4.json", "w"), ensure_ascii=False, indent=1)
for rec in full:
    print(f"#{rec['num']:>2} frozen M1={rec['M1_range_frozen_GSP']} label={rec['label_frozen']} | "
          f"TGE-full M1={rec['M1_range_TGE_full']} label={rec['label_TGE_full']}")
print("saved: colour_correction_audit4.json")
