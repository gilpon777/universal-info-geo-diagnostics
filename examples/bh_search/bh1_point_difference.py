"""BH1 の点値の差の切り分け（2026-12-03、v65）。

公表 f（bh_two_body_orbit の mass_function_astro = 7.6632943）と、
NSS Orbital 行からの再計算（代表値 8.7219）の差を、入力の差と
未説明残差に分離する。f = (a0/ϖ)^3 / (P/yr)^2。
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def find_input(name):
    candidates = (HERE / name, HERE / "dr4_data" / name)
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"{name} not found in: " + ", ".join(str(p) for p in candidates))


def load(name):
    d = json.load(open(find_input(name), encoding="utf-8"))
    body = d["body"] if isinstance(d, dict) and "body" in d else d
    if isinstance(body, str):
        body = json.loads(body)
    cols = [c["name"] for c in body["metadata"]]
    out = []
    for r in body["data"]:
        if isinstance(r, list):
            if len(r) != len(cols):
                raise ValueError(f"row length {len(r)} != metadata columns {len(cols)}")
            out.append(dict(zip(cols, r)))
        else:
            out.append(r)
    return out


def f_of(a0, plx, per):
    return (a0 / plx) ** 3 / (per / 365.25) ** 2


BH1_ID = 4373465352415301632
nss_rows = [r for r in load("nss_two_body_orbit_13.json")
            if int(r["source_id"]) == BH1_ID and r["solution_type"] == "Orbital"]
if len(nss_rows) != 1:
    raise ValueError(f"BH1 NSS Orbital row count must be 1, got {len(nss_rows)}")
nss = nss_rows[0]
bh_rows = [r for r in load("bh_two_body_orbit_13.json")
           if int(r["source_id"]) == BH1_ID]
if len(bh_rows) != 1:
    raise ValueError(f"BH1 bh-table row count must be 1, got {len(bh_rows)}")
bh = bh_rows[0]
if int(nss["source_id"]) != int(bh["source_id"]):
    raise ValueError("source_id mismatch between NSS and bh table rows")
print(f"比較対象: source_id = {BH1_ID}")
print(f"  NSS 側: solution_type = {nss['solution_type']}")
print(f"  bh 側:  solution_type = {bh['solution_type']}, "
      f"special_solution_flag = {bh['special_solution_flag']}, subtype = {bh.get('subtype')}")

f_nss = f_of(nss["semi_major_axis"], nss["parallax"], nss["period"])
f_bh_inputs = f_of(bh["semi_major_axis"], bh["parallax"], bh["period"])
f_pub = bh["mass_function_astro"]

print(f"NSS Orbital 入力:  a0={nss['semi_major_axis']:.6f}, plx={nss['parallax']:.6f}, P={nss['period']:.5f} -> f = {f_nss:.4f}")
print(f"bh テーブル入力:   a0={bh['semi_major_axis']:.6f}, plx={bh['parallax']:.6f}, P={bh['period']:.5f} -> f = {f_bh_inputs:.4f}")
print(f"bh テーブル公表 f: {f_pub:.4f}")
print()
for name, ratio in [
    ("a0 の差のみ", (bh["semi_major_axis"] / nss["semi_major_axis"]) ** 3),
    ("視差の差のみ", (nss["parallax"] / bh["parallax"]) ** 3),
    ("周期の差のみ", (nss["period"] / bh["period"]) ** 2),
]:
    print(f"  {name}: x{ratio:.5f} ({(ratio - 1) * 100:+.2f}%)")
print(f"  入力の差の合計: {f_bh_inputs / f_nss:.5f} ({(f_bh_inputs / f_nss - 1) * 100:+.2f}%)")
print(f"  未説明残差（入力で説明できない残り）: {f_pub / f_bh_inputs:.5f} ({(f_pub / f_bh_inputs - 1) * 100:+.2f}%)")
print(f"  全体の差: {f_pub / f_nss:.5f} ({(f_pub / f_nss - 1) * 100:+.2f}%)")

json.dump({"f_nss_inputs": f_nss, "f_bh_table_inputs": f_bh_inputs, "f_published": f_pub,
           "factor_a0": (bh["semi_major_axis"] / nss["semi_major_axis"]) ** 3,
           "factor_parallax": (nss["parallax"] / bh["parallax"]) ** 3,
           "factor_period": (nss["period"] / bh["period"]) ** 2,
           "factor_inputs_total": f_bh_inputs / f_nss,
           "factor_unexplained_residual": f_pub / f_bh_inputs},
          open(HERE / "bh1_point_difference_2026-12-03.json", "w"), indent=1)
print("\nsaved bh1_point_difference_2026-12-03.json")
