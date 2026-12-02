"""三重系安定窓の DR4 再計算（記録のみ）。DR3 解析と同じ設定・式で、外側軌道だけ DR4 値に差し替える。"""
import importlib.util, json
spec = importlib.util.spec_from_file_location("ts", "triple_stability_check.py")
# analyse() は print 主体なので、関数だけ取り出して使う
src = open("triple_stability_check.py").read()
ns = {}
exec(src.split("def analyse")[0], ns)
kepler_a_au, kepler_p_days, ma2001_y0 = ns["kepler_a_au"], ns["kepler_p_days"], ns["ma2001_y0"]
import math
def window(m1, ms, mc, p_out, e_out):
    m_in = ms + mc; q_out = m1 / m_in
    a_out = kepler_a_au(m_in + m1, p_out)
    y0 = ma2001_y0(q_out, e_out)
    a_in_max = a_out * (1 - e_out) / y0
    return kepler_p_days(m_in, a_in_max)
# DR3 解析の設定（Claude v8 のスポット解。質量設定は triple_stability_check.py の呼び出しと同一）
print("#4 DR4 (P_out=1287.79, e_out=0.45594): P_in,max =", round(window(1.87, 1.0, 3.0, 1287.7867273806526, 0.45594384802598986), 1), "d  (DR3: ~76 d, same masses assumed - see note)")
print("#9 DR4 (P_out=1432.73, e_out=0.94142): P_in,max =", round(window(1.57, 1.0, 3.0, 1432.7250918527084, 0.9414198829497052), 2), "d  (DR3: ~1.3 d)")
