#!/usr/bin/env python3
"""RTI の単位不変性テスト（v82 追加検証、ChatGPT v81-A 要求項目 4 の一部）。

周期を日→年に変えても D^2 が不変であることを、rti_compute.py と
同じ入力・同じ共分散構成で 9 件すべてについて確認する。
P と sigma_P を 365.25 で割る（NSS・RVS 両方）。D^2 は
d^T C^{-1} d の形で、d と C が同じスケールで変わるため理論上不変。
結果は rti_unit_invariance_2026-12-04.json に保存する。
"""
import csv, json
import numpy as np
from pathlib import Path
import dr4_fullcov_common as C0

HERE = Path(__file__).resolve().parent

def load_rows(name):
    d = json.loads((HERE / "dr4_data" / name).read_text())
    body = json.loads(d["body"]) if isinstance(d.get("body"), str) else d["body"]
    return body["data"] if isinstance(body, dict) else body

nss = load_rows("nss_two_body_orbit_13.json")
rvs = load_rows("rvs_two_body_orbit_13.json")
corr = {}
with open(HERE / "dr4_correlations_13_2026-12-03.csv") as f:
    for row in csv.DictReader(f):
        vec = [float(x) for x in row["correlations"].strip("{}").split(",")]
        corr[(int(row["source_id"]), row["solution_type"])] = vec

PREF = ["Orbital", "AstroSpectroSB1", "OrbitalAlternative"]

def d2_for(num, sid, prim, rv, scale):
    order = C0.ORDERS[prim["solution_type"]]
    n = len(order)
    R = C0.build_R(corr[(sid, prim["solution_type"])], n)
    ip, ie = order.index("period"), order.index("eccentricity")
    rho = R[ip, ie]
    sp = float(prim["period_error"]) / scale
    se = float(prim["eccentricity_error"])
    C_nss = np.array([[sp * sp, rho * sp * se], [rho * sp * se, se * se]])
    C_rvs = np.diag([(float(rv["period_error"]) / scale) ** 2,
                     float(rv["eccentricity_error"]) ** 2])
    d = np.array([(float(prim["period"]) - float(rv["period"])) / scale,
                  float(prim["eccentricity"]) - float(rv["eccentricity"])])
    return float(d @ np.linalg.solve(C_nss + C_rvs, d))

rows = {}
for sid, num in sorted(C0.NUM.items(), key=lambda kv: kv[1]):
    cands = [r for r in nss if int(r["source_id"]) == sid
             and r.get("solution_type") in PREF]
    prim = min(cands, key=lambda r: PREF.index(r["solution_type"])) if cands else None
    rv = next((r for r in rvs if int(r["source_id"]) == sid), None)
    if prim is None or rv is None:
        continue
    d_day = d2_for(num, sid, prim, rv, 1.0)
    d_year = d2_for(num, sid, prim, rv, 365.25)
    rel = abs(d_day - d_year) / max(1.0, abs(d_day))
    rows[str(num)] = {"D2_days": d_day, "D2_years": d_year, "rel_diff": rel}
    print(f"#{num}: days={d_day:.12f} years={d_year:.12f} rel_diff={rel:.3e}")

out = {"test": "RTI unit invariance: period days -> years",
       "n_cases": len(rows), "max_rel_diff": max(r["rel_diff"] for r in rows.values()),
       "rows": rows}
(HERE / "rti_unit_invariance_2026-12-04.json").write_text(
    json.dumps(out, indent=1, ensure_ascii=False))
print(f"n={len(rows)} max_rel_diff={out['max_rel_diff']:.3e}")
print("saved rti_unit_invariance_2026-12-04.json")
