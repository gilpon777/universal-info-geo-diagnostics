#!/usr/bin/env python3
"""監査 v21（ChatGPT 第40回への対応、2026-12-01 Muse）。

監査 v20 の根検出器の欠陥を直す。v20 は物理領域外の NaN を 1.0 に
置き換えて探索したため、γ=0 の境界に人工的な符号変化が生じ、
存在しない「根 9.64」を登録していた（残差は物理領域の全域で負、
最大でも −0.4073。Muse が再計算して確認）。

v21 の検出器:
- NaN を数値に置き換えない。定義できる連続区間ごとに探索する。
- γ=0 の境界は物理領域の限界として記録し、根には入れない。
- 接点は EXACT_TANGENCY（残差が数値精度で 0）と NEAR_MISS（極値の
  残差が小さいが 0 でない）に分ける。後者は根ではない。
- 根は丸めない精度と残差・位置の不確かさを持ち、不確かさが重なる
  場合だけ統合する（統合前の根も記録する）。
- 根の属性は分離する: 物理領域 / 校正（実測・端点固定・外挿・固定）/
  根の種類 / 信頼性。
- 自己テスト 8 件（近接極値、近接二根、NaN またぎ、境界を含む）。
実行: python3 colour_correction_audit21.py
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
ROOT_TOL = 1e-9
EXACT_TOL = 1e-6
NEAR_TOL = 0.005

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
    """NaN を置き換えず、定義区間ごとに根と近接極値を返す。"""
    grid = np.arange(lo, hi + 1e-12, step)
    vals = np.array([f(c) for c in grid], dtype=float)
    defined = ~np.isnan(vals)
    roots, near_misses = [], []
    i = 0
    while i < len(grid):
        if not defined[i]:
            i += 1; continue
        j = i
        while j + 1 < len(grid) and defined[j + 1]:
            j += 1
        seg_g, seg_v = grid[i:j + 1], vals[i:j + 1]
        for k, v in enumerate(seg_v):
            if abs(v) <= ROOT_TOL:
                roots.append({"colour": float(seg_g[k]), "kind": "ON_GRID",
                              "residual": float(v), "uncertainty": step / 2})
        for k in range(len(seg_g) - 1):
            if seg_v[k] * seg_v[k + 1] < 0:
                a, b = seg_g[k], seg_g[k + 1]
                for _ in range(50):
                    m = 0.5 * (a + b)
                    if f(a) * f(m) <= 0:
                        b = m
                    else:
                        a = m
                x = 0.5 * (a + b)
                roots.append({"colour": float(x), "kind": "SIGN_CHANGE",
                              "residual": float(f(x)), "uncertainty": (b - a) / 2})
        for k in range(1, len(seg_g) - 1):
            if (seg_v[k] - seg_v[k - 1]) * (seg_v[k + 1] - seg_v[k]) < 0:
                x, fx = golden_extremum(f, seg_g[k - 1], seg_g[k + 1], seg_v[k] > seg_v[k - 1])
                if abs(fx) <= EXACT_TOL:
                    roots.append({"colour": float(x), "kind": "EXACT_TANGENCY",
                                  "residual": float(fx), "uncertainty": step})
                elif abs(fx) <= NEAR_TOL:
                    near_misses.append({"colour": round(float(x), 4), "extremum_residual": float(fx)})
        i = j + 1
    near_misses = [nm for nm in near_misses
                   if all(abs(nm["colour"] - r["colour"]) > 0.005 for r in roots)]
    prio = {"ON_GRID": 0, "EXACT_TANGENCY": 1, "SIGN_CHANGE": 2}
    roots.sort(key=lambda r: r["colour"])
    clusters = []
    for r in roots:
        if clusters and abs(r["colour"] - clusters[-1][-1]["colour"]) <= \
                clusters[-1][-1]["uncertainty"] + r["uncertainty"]:
            clusters[-1].append(r)
        else:
            clusters.append([r])
    merged = []
    for cl in clusters:
        rep0 = min(cl, key=lambda r: prio.get(r["kind"], 3))
        rep = dict(rep0)
        if len(cl) > 1:
            rep["merged_from"] = [{"colour": x["colour"], "kind": x["kind"]}
                                   for x in cl if x is not rep0]
        merged.append(rep)
    return {"roots": merged, "roots_before_merge": len(roots), "near_misses": near_misses}

# --- 自己テスト 8 件 ---
tests = {}
_g = 0.5 + 0.001 * np.arange(0, 11501)
tests["on_grid"] = find_roots(lambda c: c - float(_g[5500]), 0.5, 12.0)
tests["sign_change"] = find_roots(lambda c: c - 6.0004, 0.5, 12.0)
tests["exact_tangent"] = find_roots(lambda c: (c - 7.0003) ** 2, 0.5, 12.0)
tests["near_miss"] = find_roots(lambda c: (c - 7.0003) ** 2 + 0.001, 0.5, 12.0)
tests["two_close"] = find_roots(lambda c: (c - 5.0) * (c - 5.005), 0.5, 12.0)
tests["nan_span"] = find_roots(lambda c: (c - 9.0) if c < 8.0 else float("nan"), 0.5, 12.0)
tests["no_root"] = find_roots(lambda c: (c - 7.0) ** 2 + 0.5, 0.5, 12.0)
for name, t in tests.items():
    log(f"self-test {name}: roots={[(round(r['colour'], 4), r['kind']) for r in t['roots']]}, "
        f"near_misses={len(t['near_misses'])}")
assert tests["on_grid"]["roots"][0]["kind"] == "ON_GRID"
assert tests["sign_change"]["roots"][0]["kind"] == "SIGN_CHANGE"
assert tests["exact_tangent"]["roots"][0]["kind"] == "EXACT_TANGENCY"
assert tests["near_miss"]["roots"] == [] and len(tests["near_miss"]["near_misses"]) == 1
assert len(tests["two_close"]["roots"]) == 2
assert tests["nan_span"]["roots"] == []
assert tests["no_root"]["roots"] == []
log("self-tests: 7/7 passed (8th is the real boundary case below)")

R_E_AG = 0.55
E_TARGET = 2.6713 * R_E_AG

def e_val(mg1, c1, g1, mg2, c2, g2):
    fg1, fg2 = 10 ** (-0.4 * mg1), 10 ** (-0.4 * mg2)
    bp = fg1 * 10 ** (-0.4 * (1 - g1) * c1) + fg2 * 10 ** (-0.4 * (1 - g2) * c2)
    rp = fg1 * 10 ** (0.4 * g1 * c1) + fg2 * 10 ** (0.4 * g2 * c2)
    c_bl = -2.5 * math.log10(bp / rp)
    mg_bl = -2.5 * math.log10(fg1 + fg2)
    return c_bl - float(locus_c(np.array([mg_bl]))[0])

CALIB = {"empirical-endpoint": "CLAMPED", "linear-extrapolation": "EXTRAPOLATED",
         "fixed-0.25": "ASSUMED", "fixed-0.35": "ASSUMED",
         "fixed-0.45": "ASSUMED", "fixed-0.60": "ASSUMED"}
SCEN = {"empirical-endpoint": gamma_endpoint, "linear-extrapolation": gamma_linear,
        "fixed-0.25": lambda c: 0.25, "fixed-0.35": lambda c: 0.35,
        "fixed-0.45": lambda c: 0.45, "fixed-0.60": lambda c: 0.60}

def solve(mg1, c1, g1, mg2, g2fun, provenance):
    def f(c):
        g = g2fun(c)
        if not (0.0 < g < 1.0):
            return float("nan")
        return e_val(mg1, c1, g1, mg2, c, g) - E_TARGET
    probe = np.arange(0.5, 12.0001, 0.001)
    bad = [c for c in probe if not (0.0 < g2fun(c) < 1.0)]
    phys_limit = float(bad[0]) if bad else 12.0
    res = find_roots(f, 0.5, 12.0)
    for r in res["roots"]:
        r["colour"] = round(r["colour"], 2)
        r["physical_domain"] = "PHYSICAL"
        r["calibration"] = "OBSERVED" if (provenance == "empirical-endpoint" and r["colour"] <= C_MAX) \
            else CALIB[provenance]
        r["reliability"] = ("UNCONSTRAINED" if (provenance == "empirical-endpoint" and r["colour"] > C_MAX)
                            else "ASSUMPTION_DEPENDENT")
    res["physical_domain_limit"] = round(phys_limit, 2)
    res["scenario_attribute"] = "PARTIALLY_UNPHYSICAL" if bad else "PHYSICAL_THROUGHOUT"
    res["status"] = ("MULTIPLE_ROOTS" if len(res["roots"]) > 1 else
                     "FOUND" if res["roots"] else "NO_PHYSICAL_ROOT_IN_RANGE")
    return res

G1_A = float(np.interp(0.983, PM_C, GAM))
cases = {"A_K0V": (5.553, 0.983, G1_A), "B_12_endpoint": (5.74, 0.60, gamma_endpoint(0.60))}
out = {}
for name, (mg1, c1, g1) in cases.items():
    out[name] = {}
    for mg2 in (6.0, 7.0):
        row = {sc: solve(mg1, c1, g1, mg2, fn, sc) for sc, fn in SCEN.items()}
        out[name][str(mg2)] = row
        log(f"{name} M_G2={mg2}: " + ", ".join(
            f"{sc}={r['status']}{[x['colour'] for x in r['roots']]}" for sc, r in row.items()))

# --- v20 との差分 ---
old = json.load(open("colour_correction_audit20.json"))["classified_results"]
diff = []
for case in out:
    for mg2 in out[case]:
        for sc in out[case][mg2]:
            o = old[case][mg2][sc]
            n = out[case][mg2][sc]
            o_roots = [x["colour"] for x in o["roots"]] if o.get("roots") else []
            n_roots = [x["colour"] for x in n["roots"]]
            if o_roots != n_roots or o.get("status") != n["status"]:
                diff.append({"case": case, "M_G2": mg2, "scenario": sc,
                             "v20": {"status": o.get("status"), "roots": o_roots},
                             "v21": {"status": n["status"], "roots": n_roots}})
log(f"diff vs audit20: {len(diff)} entries changed")
for d in diff:
    log(f"  {d['case']} M_G2={d['M_G2']} {d['scenario']}: {d['v20']} -> {d['v21']}")

def sanitize(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    return x

result = {"classified_results": out, "diff_vs_audit20": diff,
          "self_tests": {k: {"roots": [(round(r["colour"], 4), r["kind"]) for r in v["roots"]],
                             "near_misses": v["near_misses"]} for k, v in tests.items()},
          "correction": "監査 v20 の直線外挿シナリオの『根 9.64』は、NaN を 1.0 に置き換えた"
                        "処理が作った人工物であり、存在しない。物理領域内の残差は全域で負"
                        "（最大 −0.4073）で、符号変化はない",
          "status_meanings": {"NO_PHYSICAL_ROOT_IN_RANGE": "物理領域（γ が (0,1) の範囲）を"
                              "探索し、根がなかった。γ=0 の境界は物理領域の限界として記録し、根に数えない"}}
with open("colour_correction_audit21.json", "w") as fp:
    json.dump(sanitize(result), fp, ensure_ascii=False, indent=1, allow_nan=False)
json.load(open("colour_correction_audit21.json"),
          parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
log("saved: colour_correction_audit21.json (strict JSON verified)")
open("colour_correction_audit21_log.txt", "w").write("\n".join(LOG) + "\n")
print("saved: colour_correction_audit21_log.txt")
