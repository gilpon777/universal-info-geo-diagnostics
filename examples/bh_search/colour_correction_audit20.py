#!/usr/bin/env python3
"""監査 v20（ChatGPT 第39回への対応、2026-12-01 Muse）。

根の検出を完成に近づける:
(1) 格子点上にちょうど乗る根（関数値 ≈ 0）も登録し、近接する根は統合する。
(2) 接点は局所極値を精密化して判定する（単なる近接と区別）。
(3) 非物理領域はシナリオ属性（PARTIALLY_UNPHYSICAL）とし、
    根ごとに物理領域・校正範囲を分類する。
検出器は自己テスト（格子点の根・接点・複数解を仕込んだ関数）で検証する。
γ の (0,1) は「BP>G>RP の順序が成り立つスペクトルと帯域応答の下での
条件付き制約」として扱う。
実行: python3 colour_correction_audit20.py
"""
import json, math
import numpy as np

LOG = []
def log(s):
    LOG.append(s); print(s)

PM_G = np.array([4.325, 4.635, 4.801, 5.098, 5.34, 5.553, 5.65, 5.83, 6.20, 6.53,
                 6.83, 7.02, 7.57, 7.74, 8.03, 8.16, 8.44, 8.82, 8.98, 9.29, 9.67,
                 10.05, 10.87, 11.21, 12.04, 12.45, 13.35, 14.26])
PM_C = np.array([0.784, 0.823, 0.850, 0.900, 0.950, 0.983, 1.01, 1.10, 1.21, 1.34,
                 1.43, 1.53, 1.70, 1.73, 1.79, 1.84, 1.97, 2.09, 2.13, 2.23, 2.39,
                 2.50, 2.78, 2.94, 3.16, 3.35, 3.71, 4.16])
PM_GRP = np.array([0.439, 0.459, 0.473, 0.499, 0.524, 0.56, 0.56, 0.62, 0.66, 0.70,
                   0.74, 0.79, 0.86, 0.88, 0.90, 0.92, 0.97, 1.00, 1.02, 1.06, 1.10,
                   1.13, 1.19, 1.24, 1.28, 1.33, 1.38, 1.43])
GAM = PM_GRP / PM_C
C_MIN, C_MAX = float(PM_C.min()), float(PM_C.max())

def locus_c(mg):
    return np.interp(mg, PM_G, PM_C)
def gamma_endpoint(c):
    return float(np.interp(c, PM_C, GAM))
def gamma_linear(c):
    if C_MIN <= c <= C_MAX:
        return float(np.interp(c, PM_C, GAM))
    if c < C_MIN:
        s = (GAM[1] - GAM[0]) / (PM_C[1] - PM_C[0])
        return float(GAM[0] + s * (c - PM_C[0]))
    s = (GAM[-1] - GAM[-2]) / (PM_C[-1] - PM_C[-2])
    return float(GAM[-1] + s * (c - PM_C[-1]))

ROOT_TOL = 1e-9
TANGENT_TOL = 0.005
MERGE_TOL = 0.01

def golden_extremum(f, a, b, find_max):
    gr = (math.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    for _ in range(60):
        if (f(c) > f(d)) == find_max:
            b, d = d, c; c = b - gr * (b - a)
        else:
            a, c = c, d; d = a + gr * (b - a)
    x = 0.5 * (a + b)
    return x, f(x)

def find_roots(f, lo, hi, step=0.001):
    """根（符号変化・格子点・接点）を分類つきで返す。"""
    grid = np.arange(lo, hi + 1e-12, step)
    vals = np.array([f(c) for c in grid])
    roots = []  # (colour, kind)
    for i, v in enumerate(vals):
        if abs(v) <= ROOT_TOL:
            roots.append((float(grid[i]), "ON_GRID"))
    for i in range(len(grid) - 1):
        if vals[i] * vals[i + 1] < 0:
            a, b = grid[i], grid[i + 1]
            for _ in range(50):
                m = 0.5 * (a + b)
                if f(a) * f(m) <= 0:
                    b = m
                else:
                    a = m
            roots.append((float(0.5 * (a + b)), "SIGN_CHANGE"))
    extrema = []
    for i in range(1, len(grid) - 1):
        if (vals[i] - vals[i - 1]) * (vals[i + 1] - vals[i]) < 0:
            x, fx = golden_extremum(f, grid[i - 1], grid[i + 1], vals[i] > vals[i - 1])
            extrema.append((float(x), float(fx)))
            if abs(fx) <= TANGENT_TOL and all(abs(x - r) > MERGE_TOL for r, _ in roots):
                roots.append((float(x), "TANGENT"))
    roots.sort()
    priority = {"ON_GRID": 0, "TANGENT": 1, "SIGN_CHANGE": 2}
    merged = []
    for r in roots:
        if merged and abs(r[0] - merged[-1][0]) <= MERGE_TOL:
            if priority[r[1]] < priority[merged[-1][1]]:
                merged[-1] = r
            continue
        merged.append(r)
    closest = min((abs(fx) for _, fx in extrema), default=None)
    return {"roots": [{"colour": round(c, 2), "kind": k} for c, k in merged],
            "n_extrema": len(extrema),
            "closest_extremum_abs_f": None if closest is None else round(closest, 5)}

# --- 検出器の自己テスト ---
t1 = find_roots(lambda c: c - 6.0, 0.5, 12.0)                      # 格子点の根
t2 = find_roots(lambda c: (c - 7.0003) ** 2, 0.5, 12.0)            # 接点（格子外）
t3 = find_roots(lambda c: (c - 3.0) * (c - 8.0), 0.5, 12.0)        # 複数解
log(f"self-test on-grid root: {t1['roots']}")
log(f"self-test tangent root: {t2['roots']}")
log(f"self-test two roots: {t3['roots']}")
assert t1["roots"] and t1["roots"][0]["kind"] == "ON_GRID"
assert t2["roots"] and t2["roots"][0]["kind"] == "TANGENT"
assert len(t3["roots"]) == 2

R_E_AG = 0.55
E_TARGET = 2.6713 * R_E_AG

def e_val(mg1, c1, g1, mg2, c2, g2):
    fg1, fg2 = 10 ** (-0.4 * mg1), 10 ** (-0.4 * mg2)
    bp = fg1 * 10 ** (-0.4 * (1 - g1) * c1) + fg2 * 10 ** (-0.4 * (1 - g2) * c2)
    rp = fg1 * 10 ** (0.4 * g1 * c1) + fg2 * 10 ** (0.4 * g2 * c2)
    c_bl = -2.5 * math.log10(bp / rp)
    mg_bl = -2.5 * math.log10(fg1 + fg2)
    return c_bl - float(locus_c(np.array([mg_bl]))[0])

def solve(mg1, c1, g1, mg2, g2fun, provenance):
    def f(c):
        g = g2fun(c)
        if not (0.0 < g < 1.0):
            return float("nan")
        return e_val(mg1, c1, g1, mg2, c, g) - E_TARGET
    # 非物理領域の割合（シナリオ属性）
    probe = np.arange(0.5, 12.0001, 0.01)
    unphys_frac = float(np.mean([not (0.0 < g2fun(c) < 1.0) for c in probe]))
    # NaN 区間を避けるため、物理領域の最大連続区間 [0.5, c_phys_hi] で探索
    c_hi = 12.0
    for c in probe:
        if not (0.0 < g2fun(c) < 1.0):
            c_hi = float(c); break
    res = find_roots(lambda c: (f(c) if not math.isnan(f(c)) else 1.0), 0.5, c_hi) \
        if c_hi > 0.5 else {"roots": [], "n_extrema": 0, "closest_extremum_abs_f": None}
    for r in res["roots"]:
        r["domain"] = ("CALIBRATION_EXTRAPOLATION" if r["colour"] > C_MAX else "PHYSICAL_DOMAIN")
        r["reliability"] = ("UNCONSTRAINED" if (provenance == "empirical-endpoint" and r["colour"] > C_MAX)
                            else "ASSUMPTION_DEPENDENT")
        if c_hi < 12.0 and abs(r["colour"] - c_hi) <= 0.02:
            r["boundary_of_physical_domain"] = True
            r["note"] = "根が物理領域の境界（γ→0）に張り付いている。外挿シナリオの端の形で決まる値で、物理的な解としては扱わない"
    res["scenario_attribute"] = "PARTIALLY_UNPHYSICAL" if unphys_frac > 0 else "PHYSICAL_THROUGHOUT"
    res["physical_colour_limit"] = c_hi
    res["status"] = ("MULTIPLE_ROOTS" if len(res["roots"]) > 1 else
                     "FOUND" if res["roots"] else "NO_ROOT_IN_RANGE")
    return res

SCEN = {"empirical-endpoint": gamma_endpoint, "linear-extrapolation": gamma_linear,
        "fixed-0.25": lambda c: 0.25, "fixed-0.35": lambda c: 0.35,
        "fixed-0.45": lambda c: 0.45, "fixed-0.60": lambda c: 0.60}
G1_A = float(np.interp(0.983, PM_C, GAM))
cases = {"A_K0V": (5.553, 0.983, G1_A), "B_12_endpoint": (5.74, 0.60, gamma_endpoint(0.60))}
out = {}
for name, (mg1, c1, g1) in cases.items():
    out[name] = {}
    for mg2 in (6.0, 7.0):
        row = {sc: solve(mg1, c1, g1, mg2, fn, sc) for sc, fn in SCEN.items()}
        out[name][str(mg2)] = row
        log(f"{name} M_G2={mg2}: " + ", ".join(
            f"{sc}={r['status']}{[x['colour'] for x in r['roots']]}[{r['scenario_attribute']}]"
            for sc, r in row.items()))

def sanitize(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    return x

result = {"classified_results": out,
          "detector_self_test": {"on_grid": t1["roots"], "tangent": t2["roots"], "two_roots": t3["roots"]},
          "gamma_constraint_status": "γ の (0,1) は、対象スペクトルと帯域応答の下で BP>G>RP の順序が"
                                     "成り立つ場合の条件付き制約。無条件の物理法則ではない",
          "root_record_fields": ["探索範囲", "格子幅 0.001", "根の種類（符号変化/格子点/接点）",
                                 "根ごとの物理領域と校正範囲", "局所極値の数と最近接値",
                                 "シナリオ属性（PARTIALLY_UNPHYSICAL 等）"],
          "conversion_note": "換算係数 0.55 は引き続き仮定値。次段階では帯域別に A_BP・A_G・A_RP を"
                             "個別に計算し、色超過 E = A_BP − A_RP を直接求める（v41 の実装案）"}
with open("colour_correction_audit20.json", "w") as fp:
    json.dump(sanitize(result), fp, ensure_ascii=False, indent=1, allow_nan=False)
json.load(open("colour_correction_audit20.json"),
          parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
log("saved: colour_correction_audit20.json (strict JSON verified)")
open("colour_correction_audit20_log.txt", "w").write("\n".join(LOG) + "\n")
print("saved: colour_correction_audit20_log.txt")
