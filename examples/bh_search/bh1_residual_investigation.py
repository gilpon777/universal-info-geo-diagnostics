#!/usr/bin/env python3
"""BH1 未説明残差 −7.37% の切り分け調査 (1)(2)（2026-12-04、本人承認）。

(1) 公表 f = 7.6632943 に使われた軌道要素の特定:
    手元の全要素セット（NSS Orbital / bh 行 / RVS 周期の代入）で
    プラグイン f を計算し、公表値と比べる。さらに単一パラメータの
    逆問題（a0・ϖ・P のどれをどれだけ変えれば公表値になるか）を解く。
(2) NSS semi_major_axis の定義と単位の確認:
    OrbitalAlternative 行の Thiele-Innes → a0 伝播で公表
    semi_major_axis_error を再現できるか（v62 検証の再実行）で、
    列が「光心半長軸 [mas]」であることをデータ側から確認する。

公式は formula_sources.md の台帳に従う（プラグイン f はケプラー第3法則）。
"""
import json, math
import numpy as np
from pathlib import Path
import bh1_point_difference as B

HERE = Path(__file__).resolve().parent
SID = 4373465352415301632
F_PUB = 7.6632943

nss = [r for r in B.load("nss_two_body_orbit_13.json") if int(r["source_id"]) == SID]
bh = [r for r in B.load("bh_two_body_orbit_13.json") if int(r["source_id"]) == SID]
assert len(nss) == 1 and len(bh) == 1
n, b = nss[0], bh[0]

def f_of(a0, plx, per): return (a0 / plx) ** 3 / (per / 365.25) ** 2

sets = {}
for _an, _av in (("NSS", n["semi_major_axis"]), ("bh", b["semi_major_axis"])):
    for _pn, _pv in (("NSS", n["parallax"]), ("bh", b["parallax"])):
        for _tn, _tv in (("NSS", n["period"]), ("bh", b["period"])):
            sets[f"a0={_an},plx={_pn},P={_tn}"] = (_av, _pv, _tv)
out = {"published_f": F_PUB, "plug_in": {}}
print(f"published f = {F_PUB}")
for name, (a0, plx, per) in sets.items():
    v = f_of(a0, plx, per)
    out["plug_in"][name] = v
    print(f"  {name}: f = {v:.6f}  (ratio to published {v/F_PUB:.5f})")

# 単一パラメータの逆問題（bh 行を基準）
a0_b, plx_b, per_b = sets["a0=bh,plx=bh,P=bh"]
a0_need = plx_b * (F_PUB * (per_b / 365.25) ** 2) ** (1 / 3)
plx_need = a0_b / (F_PUB * (per_b / 365.25) ** 2) ** (1 / 3)
per_need = 365.25 * math.sqrt((a0_b / plx_b) ** 3 / F_PUB)
out["inverse_single_parameter"] = {
    "a0_needed_mas": a0_need, "a0_bh_mas": a0_b, "a0_ratio": a0_need / a0_b,
    "a0_sigma_vs_bh_error": abs(a0_b - a0_need) / float(b["semi_major_axis_error"]),
    "plx_needed_mas": plx_need, "plx_bh_mas": plx_b, "plx_ratio": plx_need / plx_b,
    "plx_sigma_vs_bh_error": abs(plx_need - plx_b) / float(b["parallax_error"]),
    "period_needed_d": per_need, "period_bh_d": per_b, "period_ratio": per_need / per_b,
    "period_sigma_vs_bh_error": abs(per_need - per_b) / float(b["period_error"]),
    "period_sigma_vs_nss_error": abs(per_need - per_b) / float(n["period_error"]),
    "note_v79": "v78 の「周期誤差の約26倍」は誤り。bh 行誤差では約3568σ、NSS 誤差では約53.2σ",
}
print(f"  inverse: a0 needed {a0_need:.5f} mas (bh {a0_b:.5f}, ratio {a0_need/a0_b:.5f})")
print(f"           plx needed {plx_need:.5f} mas (bh {plx_b:.5f}, ratio {plx_need/plx_b:.5f})")
print(f"           P needed {per_need:.4f} d (bh {per_b:.4f}, ratio {per_need/per_b:.5f})")

# (2) TI -> a0 誤差伝播（OrbitalAlternative 3行）
import dr4_fullcov_common as C0
rows = B.load("nss_two_body_orbit_13.json")
corr = {}
import csv
with open(HERE / "dr4_correlations_13_2026-12-03.csv") as fh:
    for row in csv.DictReader(fh):
        corr[(int(row["source_id"]), row["solution_type"])] = \
            [float(x) for x in row["correlations"].strip("{}").split(",")]
alt_check = []
for r in rows:
    if r.get("solution_type") != "OrbitalAlternative":
        continue
    order = C0.ORDERS["OrbitalAlternative"]
    R = C0.build_R(corr[(int(r["source_id"]), "OrbitalAlternative")], len(order))
    idx = {nm: order.index(nm) for nm in ("a_thiele_innes", "b_thiele_innes", "f_thiele_innes", "g_thiele_innes")}
    errs = {nm: float(r[nm + "_error"]) for nm in idx}
    A, Bv, F, G = (float(r["a_thiele_innes"]), float(r["b_thiele_innes"]),
                   float(r["f_thiele_innes"]), float(r["g_thiele_innes"]))
    S = A * A + Bv * Bv + F * F + G * G
    a0 = math.sqrt(S / 2 * (1 + math.sqrt(max(0.0, 1 - ((A * G - Bv * F) ** 2) / (S * S / 4)
          if S > 0 else 0.0)))) if False else None
    # 数値微分で a0 の誤差伝播（相関込み）
    base = np.array([A, Bv, F, G])
    sd = np.array([errs["a_thiele_innes"], errs["b_thiele_innes"], errs["f_thiele_innes"], errs["g_thiele_innes"]])
    keys = [idx["a_thiele_innes"], idx["b_thiele_innes"], idx["f_thiele_innes"], idx["g_thiele_innes"]]
    Rsub = R[np.ix_(keys, keys)]
    cov = np.outer(sd, sd) * Rsub
    def a0_of(v):
        a, bb, f_, g = v
        s = a * a + bb * bb + f_ * f_ + g * g
        det = a * g - bb * f_
        disc = max(0.0, 1 - (2 * det / s) ** 2) if s > 0 else 0.0
        return math.sqrt(s / 2 * (1 + math.sqrt(disc)))
    grad = np.zeros(4)
    for i in range(4):
        dv = np.zeros(4); dv[i] = 1e-7 * max(1.0, abs(base[i]))
        grad[i] = (a0_of(base + dv) - a0_of(base - dv)) / (2 * dv[i])
    sig = math.sqrt(float(grad @ cov @ grad))
    pub = float(r["semi_major_axis_error"])
    alt_check.append({"num": C0.NUM[int(r["source_id"])],
                      "a0_recomputed": a0_of(base), "a0_published": float(r["semi_major_axis"]),
                      "sigma_propagated": sig, "sigma_published": pub,
                      "ratio": sig / pub if pub else None})
    print(f"  TI check #{alt_check[-1]['num']}: a0 recomp {a0_of(base):.5f} vs pub {float(r['semi_major_axis']):.5f}; "
          f"sigma {sig:.5f} vs pub {pub:.5f} (ratio {sig/pub:.4f})")
out["ti_definition_check"] = alt_check
(HERE / "bh1_residual_investigation_2026-12-04.json").write_text(
    json.dumps(out, indent=1, ensure_ascii=False))
print("saved bh1_residual_investigation_2026-12-04.json")
