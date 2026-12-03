#!/usr/bin/env python3
"""#1 の仮説的三重系構成に対する MA2001 基準の再評価 v2（v82）。

v1（triple_ma_check_num1.py）の誤りの訂正：
  v1 は Y0（近日点距離比 a_out(1-e_out)/a_in に対する臨界値）を
  軌道長半径比 a_out/a_in にそのまま適用していた。
  プロジェクトの正準コード triple_stability_check.py は
  近日点比で正しく適用しており、#4/#9 の窓は影響を受けない。
v2 では (a) 正準の共面順行形を近日点比で、(b) 長半径比の形
  Ycrit = Y0/(1-e_out) * (1 - 0.3*i_mut/pi) に相互傾斜を
  明示入力として加えた形、の両方で評価する。

結論の範囲：否定されるのは「SB1 周期を内側、Orbital 周期を
外側と仮定した特定の階層構成」であり、#1 の三重系一般ではない。
式と出典は formula_sources.md の MA2001 行（v82 で精密化）。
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
            a_in = a_au(m_in, P_IN)
            a_out = a_au(m_in + m3, P_OUT)
            crit = y0(m3 / m_in, e)
            # (a) canonical: pericentre ratio vs Y0
            peri_ratio = a_out * (1 - e) / a_in
            # (b) semi-major ratio vs corrected critical value, per inclination
            a_ratio = a_out / a_in
            incl = {}
            for i_deg in (0, 90, 180):
                crit_a = crit / (1 - e) * (1 - 0.3 * math.radians(i_deg) / math.pi)
                incl[str(i_deg)] = a_ratio / crit_a
            rows.append({"M_in": m_in, "M3": m3, "e_out": e,
                         "pericentre_ratio_over_Y0": peri_ratio / crit,
                         "a_ratio": a_ratio,
                         "a_ratio_over_Ycrit_by_imut": incl})
best_peri = max(r["pericentre_ratio_over_Y0"] for r in rows)
best_incl = max(max(r["a_ratio_over_Ycrit_by_imut"].values()) for r in rows)
out = {"object": 1, "version": "v2 (v82)",
       "supersedes": "triple_ma_check_num1.py v1 の式の適用誤り（結果 JSON は履歴として保持）",
       "P_in_d": P_IN, "P_out_d": P_OUT, "e_out_measured": E_MEAS,
       "n_cases": len(rows),
       "max_pericentre_ratio_over_Y0_canonical": best_peri,
       "max_a_ratio_over_Ycrit_inclination_extended": best_incl,
       "conclusion": "どちらの形でも全格子点で安定条件に届かない"
                     "（共面形で最大 %.3f、傾斜 180° まで許しても最大 %.3f）。"
                     "否定されるのは SB1=内側・Orbital=外側と仮定した特定の階層構成のみ"
                     % (best_peri, best_incl),
       "grid": rows}
(HERE / "triple_ma_check_num1_v2_2026-12-04.json").write_text(
    json.dumps(out, indent=1, ensure_ascii=False))
print(f"canonical (pericentre): max ratio/Y0 = {best_peri:.3f}")
print(f"inclination-extended:   max ratio/Ycrit = {best_incl:.3f} (i_mut up to 180 deg)")
print("saved triple_ma_check_num1_v2_2026-12-04.json")
