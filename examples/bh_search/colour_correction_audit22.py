#!/usr/bin/env python3
"""監査 v22（ChatGPT 第41回への対応、2026-12-01 Muse）。

v21 の検出器は (x-5.0002)(x-5.0008) を 5.0005 の EXACT_TANGENCY 一つに
誤分類した（真の根は二つ。極小値 −9e-8 が固定閾値 1e-6 の内側だったため）。
Muse が v21 の検出器で再現して確認した。

v22 の検出器:
- 極値を先に調べる。極値が符号を持つ（極小 < 0 / 極大 > 0）場合は接点にせず、
  極値の左右へ符号変化を探して二根を回収する。
- 接点の確定は |極値| ≤ 1e-9 のときだけ。1e-9〜1e-6 は TANGENCY_UNRESOLVED
  （保留、根ではない）、〜0.005 は NEAR_MISS（記録のみ）。
- 格子セルは中点が端点の範囲を出たら適応的に細分化する（深さ 8 まで）。
- 無効値は np.isfinite で判定（NaN と無限大を除外）。
- 根は丸めない値で持ち、数値区間（numerical_bracket）と格子分解能を
  別々に記録する。モデル・観測の不確かさは玩具モデルでは未定量化（null）。
- 物理領域の限界（γ=0）は格子点ではなく二分法で直接解く。
- 実ケースの境界条件は独立した assert で固定する。
実行: python3 colour_correction_audit22.py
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
EXACT_TOL = 1e-9
UNRESOLVED_TOL = 1e-6
NEAR_TOL = 0.005
STEP = 0.001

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
    for _ in range(80):
        if (f(c) > f(d)) == find_max:
            b, d = d, c; c = b - gr * (b - a)
        else:
            a, c = c, d; d = a + gr * (b - a)
    x = 0.5 * (a + b)
    return x, f(x)

def bisect_root(f, a, b):
    fa = f(a)
    for _ in range(60):
        m = 0.5 * (a + b)
        if fa * f(m) <= 0:
            b = m
        else:
            a, fa = m, f(m)
    return 0.5 * (a + b), [a, b]

def find_roots(f, lo, hi, step=STEP):
    grid = lo + step * np.arange(0, int(round((hi - lo) / step)) + 1)
    vals = np.array([f(c) for c in grid], dtype=float)
    ok = np.isfinite(vals)
    roots, near_misses, unresolved = [], [], []

    def add_root(x, kind, bracket, via):
        roots.append({"colour": float(x), "kind": kind, "residual": float(f(x)),
                      "numerical_bracket": [float(bracket[0]), float(bracket[1])],
                      "grid_resolution": step, "recovered_via": via})

    i = 0
    while i < len(grid):
        if not ok[i]:
            i += 1; continue
        j = i
        while j + 1 < len(grid) and ok[j + 1]:
            j += 1
        xs = list(grid[i:j + 1]); vs = list(vals[i:j + 1])
        # 適応細分化: 中点が端点の範囲を出るセルを割る
        k = 0
        depth_guard = 0
        while k < len(xs) - 1 and depth_guard < 20000:
            a, b = xs[k], xs[k + 1]
            m = 0.5 * (a + b); fm = f(m)
            if np.isfinite(fm) and (fm < min(vs[k], vs[k + 1]) or fm > max(vs[k], vs[k + 1])) \
                    and (b - a) > step / 256:
                xs.insert(k + 1, m); vs.insert(k + 1, fm); depth_guard += 1
                continue
            k += 1
        for k, v in enumerate(vs):
            if abs(v) <= ROOT_TOL:
                add_root(xs[k], "ON_GRID", [xs[k] - step / 2, xs[k] + step / 2], "grid")
        for k in range(len(xs) - 1):
            if vs[k] * vs[k + 1] < 0:
                x, br = bisect_root(f, xs[k], xs[k + 1])
                add_root(x, "SIGN_CHANGE", br, "grid")
        # 極値: 左右の符号を先に見る
        extrema_done = []
        for k in range(1, len(xs) - 1):
            d1, d2 = vs[k] - vs[k - 1], vs[k + 1] - vs[k]
            is_min = (d1 < 0 and d2 >= 0) or (d1 <= 0 and d2 > 0)
            is_max = (d1 > 0 and d2 <= 0) or (d1 >= 0 and d2 < 0)
            if not (is_min or is_max):
                continue
            x_e, f_e = golden_extremum(f, xs[k - 1], xs[k + 1], is_max)
            if any(abs(x_e - e) < step for e in extrema_done):
                continue
            extrema_done.append(x_e)
            if (is_min and f_e < 0) or (is_max and f_e > 0):
                # 極値の左右へ符号変化を探し、二根を回収する
                pts = sorted([(x, v) for x, v in zip(xs, vs)] + [(x_e, f_e)])
                idx = min(range(len(pts)), key=lambda t: abs(pts[t][0] - x_e))
                for direction in (-1, 1):
                    t = idx + direction
                    while 0 <= t < len(pts):
                        if pts[t][1] * f_e < 0:
                            a, b = sorted([pts[t][0], x_e])
                            x, br = bisect_root(f, a, b)
                            add_root(x, "SIGN_CHANGE", br, "extremum")
                            break
                        t += direction
            elif abs(f_e) <= EXACT_TOL:
                add_root(x_e, "EXACT_TANGENCY", [xs[k - 1], xs[k + 1]], "extremum")
            elif abs(f_e) <= UNRESOLVED_TOL:
                unresolved.append({"colour": round(float(x_e), 4),
                                   "extremum_residual": float(f_e)})
            elif abs(f_e) <= NEAR_TOL:
                near_misses.append({"colour": round(float(x_e), 4),
                                    "extremum_residual": float(f_e)})
        i = j + 1
    roots.sort(key=lambda r: r["colour"])
    merged = []
    for r in roots:
        if merged and r["numerical_bracket"][0] <= merged[-1]["numerical_bracket"][1]:
            merged[-1].setdefault("merged_from", []).append(
                {"colour": r["colour"], "kind": r["kind"], "recovered_via": r["recovered_via"]})
            continue
        merged.append(r)
    near_misses = [nm for nm in near_misses
                   if all(abs(nm["colour"] - r["colour"]) > 0.005 for r in merged)]
    return {"roots": merged, "roots_before_merge": len(roots),
            "near_misses": near_misses, "tangency_unresolved": unresolved}

# --- 敵対的テスト群（期待結果を個別に assert し、検出内容を記録する） ---
_g = 0.5 + STEP * np.arange(0, 11501)
BATTERY = [
    ("on_grid", lambda c: c - float(_g[5500]), 1, ["ON_GRID"]),
    ("sign_change", lambda c: c - 6.0004, 1, ["SIGN_CHANGE"]),
    ("exact_tangent", lambda c: (c - 7.0003) ** 2, 1, ["EXACT_TANGENCY"]),
    ("near_miss", lambda c: (c - 7.0003) ** 2 + 0.001, 0, []),
    ("tangency_unresolved", lambda c: (c - 7.0003) ** 2 + 1e-7, 0, []),
    ("two_close_0.005", lambda c: (c - 5.0002) * (c - 5.0052), 2, ["SIGN_CHANGE", "SIGN_CHANGE"]),
    ("two_close_0.001", lambda c: (c - 5.0002) * (c - 5.0012), 2, ["SIGN_CHANGE", "SIGN_CHANGE"]),
    ("two_close_0.0006", lambda c: (c - 5.0002) * (c - 5.0008), 2, ["SIGN_CHANGE", "SIGN_CHANGE"]),
    ("two_close_0.0002", lambda c: (c - 5.0004) * (c - 5.0006), 2, ["SIGN_CHANGE", "SIGN_CHANGE"]),
    ("two_close_shifted", lambda c: (c - 5.0005) * (c - 5.0011), 2, ["SIGN_CHANGE", "SIGN_CHANGE"]),
    ("nan_span", lambda c: (c - 9.0) if c < 8.0 else float("nan"), 0, []),
    ("no_root", lambda c: (c - 7.0) ** 2 + 0.5, 0, []),
]
battery_record = {}
for name, fn, n_expect, kinds_expect in BATTERY:
    r = find_roots(fn, 0.5, 12.0)
    got = [(round(x["colour"], 4), x["kind"]) for x in r["roots"]]
    battery_record[name] = {"detected": got, "near_misses": r["near_misses"],
                            "tangency_unresolved": r["tangency_unresolved"]}
    log(f"test {name}: {got} near={len(r['near_misses'])} unresolved={len(r['tangency_unresolved'])}")
    assert len(r["roots"]) == n_expect, (name, got)
    assert sorted(x["kind"] for x in r["roots"]) == sorted(kinds_expect), (name, got)
assert len(battery_record["near_miss"]["near_misses"]) == 1
assert len(battery_record["tangency_unresolved"]["tangency_unresolved"]) == 1
log("battery: 12/12 passed")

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

def physical_limit(g2fun):
    probe = 0.5 + STEP * np.arange(0, 11501)
    prev = probe[0]
    for c in probe[1:]:
        if not (0.0 < g2fun(c) < 1.0):
            a, b = prev, c
            for _ in range(50):
                m = 0.5 * (a + b)
                if 0.0 < g2fun(m) < 1.0:
                    a = m
                else:
                    b = m
            return 0.5 * (a + b)
        prev = c
    return 12.0

def solve(mg1, c1, g1, mg2, g2fun, provenance):
    def f(c):
        g = g2fun(c)
        if not (0.0 < g < 1.0):
            return float("nan")
        return e_val(mg1, c1, g1, mg2, c, g) - E_TARGET
    res = find_roots(f, 0.5, 12.0)
    for r in res["roots"]:
        r["calibration"] = "OBSERVED" if (provenance == "empirical-endpoint" and r["colour"] <= C_MAX) \
            else CALIB[provenance]
        r["physical_domain"] = "PHYSICAL"
        r["reliability"] = ("UNCONSTRAINED" if (provenance == "empirical-endpoint" and r["colour"] > C_MAX)
                            else "ASSUMPTION_DEPENDENT")
        r["colour_rounded"] = round(r["colour"], 2)
    lim = physical_limit(g2fun)
    res["physical_domain_limit"] = round(lim, 4)
    res["scenario_attribute"] = "PARTIALLY_UNPHYSICAL" if lim < 12.0 else "PHYSICAL_THROUGHOUT"
    res["status"] = ("MULTIPLE_ROOTS" if len(res["roots"]) > 1 else
                     "FOUND" if res["roots"] else "NO_PHYSICAL_ROOT_IN_RANGE")
    res["model_uncertainty"] = None
    res["measurement_uncertainty"] = None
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
            f"{sc}={r['status']}{[x['colour_rounded'] for x in r['roots']]}" for sc, r in row.items()))

# 実ケースの境界条件を独立テストとして固定する
for case in out:
    for mg2 in out[case]:
        lin = out[case][mg2]["linear-extrapolation"]
        assert lin["roots"] == [] and lin["status"] == "NO_PHYSICAL_ROOT_IN_RANGE", (case, mg2)
        assert abs(lin["physical_domain_limit"] - 9.6419) < 0.001, lin["physical_domain_limit"]
log("real-case boundary test: passed (no root at the gamma=0 limit; limit solved directly)")

old = json.load(open("colour_correction_audit21.json"))["classified_results"]
diff = []
for case in out:
    for mg2 in out[case]:
        for sc in out[case][mg2]:
            o, n = old[case][mg2][sc], out[case][mg2][sc]
            o_roots = sorted(round(x["colour"], 2) for x in (o["roots"] if o.get("roots") else []))
            n_roots = sorted(x["colour_rounded"] for x in n["roots"])
            if o_roots != n_roots or o.get("status") != n["status"]:
                diff.append({"case": case, "M_G2": mg2, "scenario": sc,
                             "v21": {"status": o.get("status"), "roots": o_roots},
                             "v22": {"status": n["status"], "roots": n_roots}})
log(f"diff vs audit21: {len(diff)} entries changed")
for d in diff:
    log(f"  {d}")

def sanitize(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    return x

result = {"classified_results": out, "diff_vs_audit21": diff, "battery": battery_record,
          "detector_changes": ["極値の符号を先に見て二根を回収する",
                               "接点の確定は |極値| <= 1e-9、1e-9〜1e-6 は TANGENCY_UNRESOLVED",
                               "適応細分化（中点が端点範囲を出るセルを割る）",
                               "np.isfinite で無効値を判定",
                               "数値区間と格子分解能を分離、丸めない色で分類",
                               "物理領域の限界を二分法で直接解く"],
          "known_limit": "有限サンプリングである以上、あらゆる隠れた根の保証はできない。"
                         "適応細分化で格子幅以下の構造は拾うが、保証ではなく検出範囲の拡大"}
with open("colour_correction_audit22.json", "w") as fp:
    json.dump(sanitize(result), fp, ensure_ascii=False, indent=1, allow_nan=False)
json.load(open("colour_correction_audit22.json"),
          parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
log("saved: colour_correction_audit22.json (strict JSON verified)")
open("colour_correction_audit22_log.txt", "w").write("\n".join(LOG) + "\n")
print("saved: colour_correction_audit22_log.txt")
