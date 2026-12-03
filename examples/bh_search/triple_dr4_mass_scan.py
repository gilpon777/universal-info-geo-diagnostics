"""#9 三重系安定窓の質量走査（再現可能な形、2026-12-03）。

DR4 の外側軌道（Orbital 解）を固定し、質量条件を 7 通りに振って
Mardling & Aarseth (2001) の安定窓 P_in,max を計算する。
あわせて、SB1 周期 11.39 日を内側周期とするのに必要な安定限界の
緩和倍率（Y0 の必要値）を逆算する。
"""
import json

src = open("triple_stability_check.py").read()
ns = {}
exec(src.split("def analyse")[0], ns)
kepler_a_au, kepler_p_days, ma2001_y0 = ns["kepler_a_au"], ns["kepler_p_days"], ns["ma2001_y0"]

P_OUT, E_OUT = 1432.7250918527084, 0.9414198829497052  # #9 DR4 Orbital
P_SB1 = 11.385950469231174  # #9 DR4 SB1

def window(m_out, m_vis, m_comp, p_out=P_OUT, e_out=E_OUT):
    m_in = m_vis + m_comp
    q_out = m_out / m_in
    a_out = kepler_a_au(m_in + m_out, p_out)
    y0 = ma2001_y0(q_out, e_out)
    return kepler_p_days(m_in, a_out * (1 - e_out) / y0), y0

cases = [(1.57, 1.0, 3.0), (1.57, 0.5, 0.5), (3.0, 1.0, 3.0), (1.0, 1.0, 1.0),
         (5.0, 2.0, 8.0), (0.5, 0.3, 0.3), (10.0, 5.0, 20.0)]
results = []
for m_out, m_vis, m_comp in cases:
    p_max, y0 = window(m_out, m_vis, m_comp)
    results.append({"M_out": m_out, "M_in": m_vis + m_comp, "Y0": round(y0, 4),
                    "P_in_max_days": round(p_max, 3)})
    print(f"M_out={m_out:>5}, M_in={m_vis + m_comp:>5}: Y0={y0:.4f}, P_in,max = {p_max:.2f} d")

# 11.39 日を許すのに必要な Y0：P ∝ a^{3/2}, a ∝ 1/Y0 なので
# Y0_needed = Y0 * (P_in,max / P_SB1)^{2/3}
p_ref, y0_ref = window(1.57, 1.0, 3.0)
y0_needed = y0_ref * (p_ref / P_SB1) ** (2 / 3)
print(f"\nSB1 周期 {P_SB1:.2f} d を内側周期とするのに必要な Y0 = {y0_needed:.3f}"
      f"（MA2001 の値 {y0_ref:.3f} の {y0_needed / y0_ref:.2f} 倍まで緩める必要がある）")
print("相互傾斜角の補正（逆行で安定側）でも、この倍率（約 "
      f"{(P_SB1 / p_ref) ** (2 / 3):.1f} 倍の分離比の緩和）に届く補正は知られていない。")

json.dump({"object": 9, "P_out_days": P_OUT, "e_out": E_OUT, "P_SB1_days": P_SB1,
           "cases": results, "Y0_MA2001_reference": round(y0_ref, 4),
           "Y0_needed_for_SB1_period": round(y0_needed, 4)},
          open("triple_dr4_mass_scan_results.json", "w"), indent=1)
print("\nsaved: triple_dr4_mass_scan_results.json")
