#!/usr/bin/env python3
"""#1 の仮説的三重系構成に対する Mardling–Aarseth (2001) 完全基準の走査（v81）。

Gemini のうなり解釈（v80 で周期比の概算により棄却）について、
ChatGPT の指摘を受け、周期比だけではなく MA2001 の完全な基準
Y = a_out/a_in > Y0(q_out, e_out) を質量・離心率の格子で評価する。

入力: #1 の Orbital 解（P_out = 1084.219 d, e_out = 0.1431）と
SB1 解（P_in = 1036.409 d）を仮に内周・外周とみなす。
式は formula_sources.md の MA2001 行に基づく。
"""
import json, math
from pathlib import Path

HERE = Path(__file__).resolve().parent
P_IN, P_OUT, E_MEAS = 1036.409361119268, 1084.2190508812387, 0.1431163773927924


def a_au(m_tot, p_days):
    return (m_tot * (p_days / 365.25) ** 2) ** (1 / 3)


def y0(q_out, e_out):
    return 2.8 * ((1 + q_out) * (1 + e_out) / math.sqrt(1 - e_out)) ** 0.4


rows = []
for m_in in (0.5, 1.0, 2.0, 5.0):
    for m3 in (0.3, 1.0, 3.0, 10.0):
        for e in (0.0, E_MEAS, 0.3):
            Y = a_au(m_in + m3, P_OUT) / a_au(m_in, P_IN)
            crit = y0(m3 / m_in, e)
            rows.append({"M_in": m_in, "M3": m3, "e_out": e,
                         "a_ratio": Y, "Y0": crit, "Y_over_Y0": Y / crit})
best = max(rows, key=lambda r: r["Y_over_Y0"])
out = {"object": 1, "P_in_d": P_IN, "P_out_d": P_OUT,
       "e_out_measured": E_MEAS, "n_cases": len(rows),
       "max_Y_over_Y0": best["Y_over_Y0"], "best_case": best,
       "all_stable": all(r["Y_over_Y0"] > 1 for r in rows),
       "conclusion": "仮説構成は全格子点で不安定（最大でも Y/Y0 = 0.367）。"
                     "うなり解釈の棄却は周期比ではなく MA2001 完全基準に基づく",
       "grid": rows}
(HERE / "triple_ma_check_num1_2026-12-04.json").write_text(
    json.dumps(out, indent=1, ensure_ascii=False))
for r in rows:
    print(f"M_in={r['M_in']:4.1f} M3={r['M3']:4.1f} e={r['e_out']:.3f}: "
          f"Y={r['a_ratio']:.3f} Y0={r['Y0']:.3f} Y/Y0={r['Y_over_Y0']:.3f}")
print(f"max Y/Y0 = {best['Y_over_Y0']:.3f} -> excluded in all {len(rows)} cases")
print("saved triple_ma_check_num1_2026-12-04.json")
