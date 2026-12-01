#!/usr/bin/env python3
"""監査 v13（ChatGPT 第32回への対応、2026-12-01 Muse）。

監査 v12 の境界 C* を、(1) 高密度格子（q 刻み 0.00001、γ 刻み 0.01）、
(2) 延長形状を3種（線形／二次曲線／一定色の段）に変えた条件で再測定し、
境界を「区間」として記録する。ΔE プロファイルには q_min 一帯を含める。
計算は numpy でベクトル化した。
実行: python3 colour_correction_audit13.py
"""
import json, math
import numpy as np
import dr4_apply_rules_v4 as rules
import ms_locus

LOG = []
def log(s):
    LOG.append(s); print(s)

ANCH_M = np.array(rules.ANCH_M); ANCH_G = np.array(rules.ANCH_G)
def mg_of_m(m):
    return np.interp(np.log10(m), np.log10(ANCH_M), ANCH_G)

M1_12, R_E_AG = 0.88, 0.55
Q_MIN = float(ANCH_M.min() / M1_12)
mg1 = float(mg_of_m(np.array([M1_12]))[0]); c1 = ms_locus.ms_colour(mg1)
E_Q1 = c1 - ms_locus.ms_colour(mg1 - 2.5 * math.log10(2))
G_LO, G_HI = float(ms_locus.LOCUS_G.max()), 14.26

def make_colour(c_end, shape):
    def colour(mg):
        mg = np.asarray(mg, dtype=float)
        base = np.interp(mg, ms_locus.LOCUS_G, ms_locus.LOCUS_C)
        x = np.clip((mg - G_LO) / (G_HI - G_LO), 0.0, 1.0)
        if shape == "linear":
            ext = ms_locus.LOCUS_C[-1] + (c_end - ms_locus.LOCUS_C[-1]) * x
        elif shape == "sqrt":
            ext = ms_locus.LOCUS_C[-1] + (c_end - ms_locus.LOCUS_C[-1]) * np.sqrt(x)
        elif shape == "quadratic":
            ext = ms_locus.LOCUS_C[-1] + (c_end - ms_locus.LOCUS_C[-1]) * x ** 2
        elif shape == "step":
            ext = np.where(mg > G_LO, c_end, ms_locus.LOCUS_C[-1])
        else:
            raise ValueError(shape)
        return np.where(mg <= G_LO, base, ext)
    return colour

Q_FINE = np.append(np.arange(Q_MIN, 1.0, 0.00001), 1.0)
GAMMAS_FINE = np.round(np.arange(0.40, 0.6001, 0.01), 2)
MG2 = mg_of_m(Q_FINE * M1_12)
FG1 = 10 ** (-0.4 * mg1)

def max_gap(c_end, shape):
    """max_{q!=1} E - E(q=1) を高密度格子で返す（正なら最大値は q=1 を離れている）。"""
    colour = make_colour(c_end, shape)
    c2 = colour(MG2)
    c_bl_ref = colour(-2.5 * np.log10(FG1 + 10 ** (-0.4 * MG2)))
    fg2 = 10 ** (-0.4 * MG2)
    worst = -1e9
    for gamma in GAMMAS_FINE:
        bp = FG1 * 10 ** (-0.4 * (1 - gamma) * c1) + fg2 * 10 ** (-0.4 * (1 - gamma) * c2)
        rp = FG1 * 10 ** (0.4 * gamma * c1) + fg2 * 10 ** (0.4 * gamma * c2)
        e = -2.5 * np.log10(bp / rp) - c_bl_ref
        worst = max(worst, float(e[:-1].max()) - E_Q1)  # 末尾の q=1 を除く
    return worst

def find_interval(shape):
    lo, hi = 1.50, 30.0
    if max_gap(hi, shape) <= 0:
        return None
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if max_gap(mid, shape) > 0:
            hi = mid
        else:
            lo = mid
    return {"C_star_interval": [lo, hi],
            "gap_at_lo": max_gap(lo, shape), "gap_at_hi": max_gap(hi, shape)}

shapes = {}
for shape in ("linear", "quadratic", "sqrt", "step"):
    iv = find_interval(shape)
    shapes[shape] = iv
    log(f"shape={shape}: C* interval = {iv['C_star_interval'] if iv else None}")

# ΔE プロファイル（γ=0.50、線形延長、基準は端点固定）
def e_scalar(q, gamma, c_end):
    colour = make_colour(c_end, "linear")
    mg2 = float(mg_of_m(np.array([q * M1_12]))[0])
    c2 = float(colour(np.array([mg2]))[0])
    def fluxes(mg, c):
        fg = 10 ** (-0.4 * mg)
        return fg * 10 ** (-0.4 * (1 - gamma) * c), fg * 10 ** (0.4 * gamma * c)
    bp1, rp1 = fluxes(mg1, c1); bp2, rp2 = fluxes(mg2, c2)
    c_bl = -2.5 * math.log10((bp1 + bp2) / (rp1 + rp2))
    mg_bl = -2.5 * math.log10(10 ** (-0.4 * mg1) + 10 ** (-0.4 * mg2))
    return c_bl - float(colour(np.array([mg_bl]))[0])

q_samples = [Q_MIN, 0.12, 0.13, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
             0.55, 0.60, 0.65, 0.70, 0.80, 0.90, 1.0]
profiles = {}
for c_end in (3.60, 15.0, 20.0):
    profiles[str(c_end)] = {str(round(q, 6)): e_scalar(q, 0.50, c_end) - e_scalar(q, 0.50, 1.50)
                            for q in q_samples}
log("deltaE profiles saved (q_min included)")

def sanitize(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    return x

result = {"grid": "q step 0.00001 (88637 points), gamma step 0.01 (21 points)",
          "boundary_by_shape": shapes,
          "deltaE_profiles_gamma0.50": profiles,
          "real_dwarf_colours": "実在の矮星の色: 本研究のアンカーと同じ Pecaut & Mamajek の"
                                "経験的主系列表では、最晩期の M 型矮星でも BP-RP はおよそ 4 まで。"
                                "それより低温の天体では Gaia の BP バンドのフラックス自体が"
                                "検出限界以下になり、BP-RP は測定できないことが多い — "
                                "色 11.6 級の天体は、色が測れる Gaia 天体としては存在しない",
          "final_scope": "単純な主系列連星の色合成モデル（主星 0.88 M☉、質量比 0.114〜1.0、"
                         "γ 0.40〜0.60）では、見かけの減光換算の最大値は 0.263 等（等質量）。"
                         "最大値が動く境界は延長の形状に依存する: 線形・二次（連続な延長）では"
                         "終端色 ≒ 11.61、平方根型では ≒ 6.28、一定色の段（不連続な理想化）では"
                         "≒ 2.30。ただし段型の境界 2.30 は、絶対等級 8.4 直後の明るい伴星"
                         "（実在の色は 1.5 前後）にまで終端色を課す非物理的な形状での値であり、"
                         "実在の色軌跡はいずれも連続で、最も赤い矮星でも終端色は およそ 4 まで。"
                         "連続な軌跡の範囲では最大値は動かない。この範囲を超える主張はしない",
          "limits": "境界は有限格子上の区間推定であり連続範囲の証明ではない。"
                    "GSP-Phot の同時フィットと実スペクトルの経路は対象外（DR4 で扱う）"}
with open("colour_correction_audit13.json", "w") as fp:
    json.dump(sanitize(result), fp, ensure_ascii=False, indent=1, allow_nan=False)
json.load(open("colour_correction_audit13.json"),
          parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
log("saved: colour_correction_audit13.json (strict JSON verified)")
open("colour_correction_audit13_log.txt", "w").write("\n".join(LOG) + "\n")
print("saved: colour_correction_audit13_log.txt")
