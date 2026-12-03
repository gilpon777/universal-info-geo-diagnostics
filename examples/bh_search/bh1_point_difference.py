"""BH1 の点値の差の切り分け（2026-12-03、v65）。

公表 f（bh_two_body_orbit の mass_function_astro = 7.6632943）と、
NSS Orbital 行からの再計算（代表値 8.7219）の差を、入力の差と
テーブル内部の計算方法の差に分離する。f = (a0/ϖ)^3 / (P/yr)^2。
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def load(name):
    d = json.load(open(HERE / "dr4_data" / name))
    body = d["body"] if isinstance(d, dict) and "body" in d else d
    if isinstance(body, str):
        body = json.loads(body)
    cols = [c["name"] for c in body["metadata"]]
    return [dict(zip(cols, r)) if isinstance(r, list) else r for r in body["data"]]


def f_of(a0, plx, per):
    return (a0 / plx) ** 3 / (per / 365.25) ** 2


nss = [r for r in load("nss_two_body_orbit_13.json")
       if int(r["source_id"]) == 4373465352415301632 and r["solution_type"] == "Orbital"][0]
bh = load("bh_two_body_orbit_13.json")[0]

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
print(f"  テーブル内部の方法の差（残り）: {f_pub / f_bh_inputs:.5f} ({(f_pub / f_bh_inputs - 1) * 100:+.2f}%)")
print(f"  全体の差: {f_pub / f_nss:.5f} ({(f_pub / f_nss - 1) * 100:+.2f}%)")

json.dump({"f_nss_inputs": f_nss, "f_bh_table_inputs": f_bh_inputs, "f_published": f_pub,
           "factor_a0": (bh["semi_major_axis"] / nss["semi_major_axis"]) ** 3,
           "factor_parallax": (nss["parallax"] / bh["parallax"]) ** 3,
           "factor_period": (nss["period"] / bh["period"]) ** 2,
           "factor_inputs_total": f_bh_inputs / f_nss,
           "factor_method_residual": f_pub / f_bh_inputs},
          open(HERE / "bh1_point_difference_2026-12-03.json", "w"), indent=1)
print("\nsaved bh1_point_difference_2026-12-03.json")
