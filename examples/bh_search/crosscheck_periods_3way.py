#!/usr/bin/env python3
"""3方向周期整合性チェック（ChatGPT v71追加査読 改善②への実装）。

NSS Orbital / NSS SB1 / RVS の周期を pairwise に z スコアで比較する。
誤差は独立近似（解どうしの交差共分散は公表されていないため）。
入力: dr4_data/nss_two_body_orbit_13.json, dr4_data/rvs_two_body_orbit_13.json
（ARI 形式: 本体は "body" キー内の JSON 文字列、行は dict）
"""
import json, math
from pathlib import Path

HERE = Path(__file__).resolve().parent

def load_rows(name):
    d = json.loads((HERE / "dr4_data" / name).read_text())
    body = json.loads(d["body"]) if isinstance(d.get("body"), str) else d["body"]
    return body["data"] if isinstance(body, dict) else body

IDS = {1: 4373996966286538240, 4: 4370723823251080832,
       9: 4370289481799067008, 13: 4375290679157690368}

nss = load_rows("nss_two_body_orbit_13.json")
rvs = load_rows("rvs_two_body_orbit_13.json")

def pick(rows, sid, stype):
    for r in rows:
        if int(r["source_id"]) == sid and r.get("solution_type") == stype:
            return float(r["period"]), float(r["period_error"])
    return None

def z(a, b):
    if a is None or b is None: return None
    return abs(a[0] - b[0]) / math.hypot(a[1], b[1])

out = {}
for num, sid in IDS.items():
    orb = pick(nss, sid, "Orbital")
    sb1 = pick(nss, sid, "SB1")
    rv = None
    for r in rvs:  # RVS 取得には solution_type 列が無い（全行が RVS 解）
        if int(r["source_id"]) == sid:
            rv = (float(r["period"]), float(r["period_error"])); break
    out[num] = {
        "orbital": orb, "sb1": sb1, "rvs": rv,
        "z_orb_sb1": z(orb, sb1), "z_orb_rvs": z(orb, rv), "z_sb1_rvs": z(sb1, rv),
    }
    print(f"#{num}: Orbital={orb} SB1={sb1} RVS={rv}")
    print(f"     z(Orb,SB1)={out[num]['z_orb_sb1']}  z(Orb,RVS)={out[num]['z_orb_rvs']}  z(SB1,RVS)={out[num]['z_sb1_rvs']}")

(HERE / "crosscheck_periods_3way_2026-12-03.json").write_text(
    json.dumps(out, indent=1, ensure_ascii=False))
print("saved crosscheck_periods_3way_2026-12-03.json")
