#!/usr/bin/env python3
"""3方向周期整合性チェック（ChatGPT v71追加査読 改善②、v74 で識別情報を追加）。

NSS Orbital / NSS SB1 / RVS の周期を pairwise に z スコアで比較する。
誤差は独立近似（解どうしの交差共分散は公表されていないため）。
出力には採用した行の識別情報（source_id は文字列、solution_id、
solution_type、subtype、選択規則、入力ハッシュ、取得時刻）を残す。
入力: dr4_data/nss_two_body_orbit_13.json, dr4_data/rvs_two_body_orbit_13.json
"""
import json, math, hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent

def load_artefact(name):
    raw = (HERE / "dr4_data" / name).read_bytes()
    d = json.loads(raw)
    body = json.loads(d["body"]) if isinstance(d.get("body"), str) else d["body"]
    rows = body["data"] if isinstance(body, dict) else body
    return rows, d.get("retrieved_at"), hashlib.sha256(raw).hexdigest()

nss, nss_time, nss_sha = load_artefact("nss_two_body_orbit_13.json")
rvs, rvs_time, rvs_sha = load_artefact("rvs_two_body_orbit_13.json")

# 重複検査: (source_id, solution_type) の重複があれば停止する
seen = {}
for r in nss:
    key = (int(r["source_id"]), r.get("solution_type"))
    seen[key] = seen.get(key, 0) + 1
dups = {k: v for k, v in seen.items() if v > 1}
if dups:
    raise ValueError(f"duplicate (source_id, solution_type) rows: {dups}")

IDS = {1: 4373996966286538240, 4: 4370723823251080832,
       9: 4370289481799067008, 13: 4375290679157690368}

def pick(rows, sid, stype):
    for r in rows:
        if int(r["source_id"]) == sid and r.get("solution_type") == stype:
            return r
    return None

def prow(r):
    if r is None: return None
    return {"source_id": str(r["source_id"]),
            "solution_id": str(r.get("solution_id")),
            "solution_type": r.get("solution_type"),
            "subtype": r.get("subtype"),
            "period": float(r["period"]), "period_error": float(r["period_error"])}

def z(a, b):
    if a is None or b is None: return None
    return abs(a["period"] - b["period"]) / math.hypot(a["period_error"], b["period_error"])

out = {"meta": {"selection_rule": "NSS: solution_type の完全一致で最初の行（重複は検査で停止）。RVS: 取得に solution_type 列が無く全行が RVS 解のため source_id のみで選択",
                "nss_input": {"file": "nss_two_body_orbit_13.json", "retrieved_at": nss_time, "sha256": nss_sha},
                "rvs_input": {"file": "rvs_two_body_orbit_13.json", "retrieved_at": rvs_time, "sha256": rvs_sha},
                "note": "ARI 提供の solution_id は表ごとに単一の定数。解の識別は source_id × solution_type × subtype で行う"}}
for num, sid in IDS.items():
    orb = prow(pick(nss, sid, "Orbital"))
    sb1 = prow(pick(nss, sid, "SB1"))
    rv = None
    for r in rvs:
        if int(r["source_id"]) == sid:
            rv = prow(r); break
    out[str(num)] = {"orbital": orb, "sb1": sb1, "rvs": rv,
                     "z_orb_sb1": z(orb, sb1), "z_orb_rvs": z(orb, rv), "z_sb1_rvs": z(sb1, rv)}
    print(f"#{num}: z(Orb,SB1)={out[str(num)]['z_orb_sb1']}  z(Orb,RVS)={out[str(num)]['z_orb_rvs']}  z(SB1,RVS)={out[str(num)]['z_sb1_rvs']}")

(HERE / "crosscheck_periods_3way_2026-12-03.json").write_text(
    json.dumps(out, indent=1, ensure_ascii=False))
print("saved crosscheck_periods_3way_2026-12-03.json (with provenance)")
