#!/usr/bin/env python3
"""監査 v31（ChatGPT 第50回への対応、2026-12-02 Muse）。

v22 の残りの欠陥 2 件を Muse が再現して認め、直す:
1. 統合バグ: (x-5.0)(x-5.0004) で、格子上の根に付けた幅 step/2 の区間が
   隣の根 5.0004 を呑み、3 根が 1 根に統合された。
   → 格子上の根の数値区間は点 [x, x] とし、統合は二分法の区間との
   重なりだけで判定する。
2. 接点の誤判定: (x-7.0003)^2 + 5e-10 は至る所で正（根なし）なのに、
   極小値 5e-10 が固定閾値 1e-9 の内側で EXACT_TANGENCY になった。
   → 接点の判定を関数の局所スケールに対する相対基準にする。
   極値がちょうど 0 のときだけ EXACT_TANGENCY（根）、数値ノイズの
   範囲内なら TANGENCY_CANDIDATE（候補、根ではない）、符号が確定
   する正の極小は NEAR_MISS（根がないことの確認）。
3. 細分化は中点だけでなく四分点も見る。それでも有限サンプリングの
   保証にはならない（探査格子と同位相で振動する関数は隠れうる）。
   保証には滑らかさの前提が要る、という限界は維持する。
実行: python3 colour_correction_audit31.py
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
NEAR_TOL = 0.005
STEP = 0.001
EPS = 2.220446049250313e-16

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
    return x, f(x), [a, b]

def opp(a, b):
    """符号が反対かどうかを、積を作らずに判定する（アンダーフロー対策）。"""
    return (a < 0 < b) or (b < 0 < a)

def refine_cell(f, a, fa, b, fb, step, depth=0):
    """セル [a, b] を再帰的に細分化し、内部の標本（右端を含む）を返す。"""
    probes = [a + q * (b - a) for q in (0.25, 0.5, 0.75)]
    pvs = [f(p) for p in probes]
    seq = [fa] + pvs + [fb]
    fin = [v for v in seq if np.isfinite(v)]
    changes = sum(1 for u, v in zip(seq, seq[1:]) if opp(u, v))
    has_nonfinite = len(fin) < len(seq)
    mixed = bool(fin) and min(fin) < 0 < max(fin)
    outside = False
    if np.isfinite(fa) and np.isfinite(fb):
        fpv = [p for p in pvs if np.isfinite(p)]
        outside = bool(fpv) and (min(fpv) < min(fa, fb) or max(fpv) > max(fa, fb))
    if depth < 10 and (b - a) > step / 256 and \
            (changes >= 2 or (mixed and (outside or has_nonfinite))):
        out = []
        bounds = [(a, fa)] + list(zip(probes, pvs)) + [(b, fb)]
        for t in range(4):
            out.extend(refine_cell(f, bounds[t][0], bounds[t][1],
                                   bounds[t + 1][0], bounds[t + 1][1], step, depth + 1))
        return out
    return [(p, pv) for p, pv in zip(probes, pvs)] + [(b, fb)]

def bisect_root(f, a, b):
    fa = f(a)
    if not np.isfinite(fa):
        return None
    for _ in range(60):
        m = 0.5 * (a + b)
        fm = f(m)
        if not np.isfinite(fm):
            return None
        if fm == 0.0:
            return m, [m, m]
        if opp(fa, fm):
            b = m
        else:
            a, fa = m, fm
    return 0.5 * (a + b), [a, b]

def find_roots(f, lo, hi, step=STEP):
    grid = lo + step * np.arange(0, int(round((hi - lo) / step)) + 1)
    vals = np.array([f(c) for c in grid], dtype=float)
    ok = np.isfinite(vals)
    roots, near_misses, candidates, unresolved, aborted = [], [], [], [], []

    def add_root(x, kind, bracket, via):
        roots.append({"colour": float(x), "kind": kind, "residual": float(f(x)),
                      "numerical_bracket": [float(bracket[0]), float(bracket[1])],
                      "grid_resolution": step, "recovered_via": via})

    xs = [grid[0]]; vs = [vals[0]]
    for k in range(len(grid) - 1):
        for x, v in refine_cell(f, grid[k], vals[k], grid[k + 1], vals[k + 1], step):
            xs.append(x); vs.append(v)
    # 非有限な標本の連続は未解決範囲として記録する（格子点でも探査点でも同じ扱い）
    _last_fin = None; _run_start = None
    for _x, _v in zip(xs, vs):
        if np.isfinite(_v):
            if _run_start is not None:
                unresolved.append({"bracket": [_run_start, float(_x)],
                                   "reason": "non_finite_region"})
                _run_start = None
            _last_fin = float(_x)
        elif _run_start is None:
            _run_start = _last_fin if _last_fin is not None else float(xs[0])
    if _run_start is not None:
        unresolved.append({"bracket": [_run_start, float(xs[-1])],
                           "reason": "non_finite_region"})
    for k in range(len(xs) - 1):
        if opp(vs[k], vs[k + 1]):
            res = bisect_root(f, xs[k], xs[k + 1])
            if res is None:
                aborted.append({"bracket": [float(xs[k]), float(xs[k + 1])],
                                   "reason": "bisection_aborted_non_finite"})
            else:
                x, br = res
                add_root(x, "SIGN_CHANGE", br, "grid")
    for k, v in enumerate(vs):
        if v == 0.0:
            add_root(xs[k], "ON_GRID", [xs[k], xs[k]], "grid")
    extrema_done = []
    for k in range(1, len(xs) - 1):
        d1, d2 = vs[k] - vs[k - 1], vs[k + 1] - vs[k]
        is_min = (d1 < 0 and d2 >= 0) or (d1 <= 0 and d2 > 0)
        is_max = (d1 > 0 and d2 <= 0) or (d1 >= 0 and d2 < 0)
        if not (is_min or is_max):
            continue
        if not (np.isfinite(vs[k - 1]) and np.isfinite(vs[k]) and np.isfinite(vs[k + 1])):
            continue
        x_e, f_e, br_e = golden_extremum(f, xs[k - 1], xs[k + 1], is_max)
        if not np.isfinite(f_e):
            continue
        if any(abs(x_e - e) < step for e in extrema_done):
            continue
        extrema_done.append(x_e)
        scale = max(abs(vs[k - 1]), abs(vs[k]), abs(vs[k + 1]), 1e-300)
        noise = 1e4 * EPS * scale
        if (is_min and f_e < -noise) or (is_max and f_e > noise):
            pts = sorted([(x, v) for x, v in zip(xs, vs)] + [(x_e, f_e)])
            idx = min(range(len(pts)), key=lambda t: abs(pts[t][0] - x_e))
            for direction in (-1, 1):
                t = idx + direction
                while 0 <= t < len(pts):
                    if opp(pts[t][1], f_e):
                        a, b = sorted([pts[t][0], x_e])
                        res = bisect_root(f, a, b)
                        if res is not None:
                            x, br = res
                            add_root(x, "SIGN_CHANGE", br, "extremum")
                        break
                    t += direction
        elif f_e == 0.0:
            add_root(x_e, "EXACT_TANGENCY", br_e, "extremum")
        elif abs(f_e) <= noise:
            candidates.append({"colour": round(float(x_e), 4),
                               "extremum_residual": float(f_e), "noise_estimate": noise})
        elif abs(f_e) <= NEAR_TOL:
            near_misses.append({"colour": round(float(x_e), 4),
                                "extremum_residual": float(f_e)})
    roots.sort(key=lambda r: r["colour"])
    merged = []
    for r in roots:
        if merged and r["numerical_bracket"][0] - merged[-1]["numerical_bracket"][1] <= 1e-9:
            merged[-1].setdefault("merged_from", []).append(
                {"colour": r["colour"], "kind": r["kind"], "recovered_via": r["recovered_via"]})
            continue
        merged.append(r)
    near_misses = [nm for nm in near_misses
                   if all(abs(nm["colour"] - r["colour"]) > 0.005 for r in merged)]
    return {"roots": merged, "roots_before_merge": len(roots),
            "near_misses": near_misses, "tangency_candidates": candidates,
            "unresolved_brackets": unresolved, "aborted_brackets": aborted}

_g = 0.5 + STEP * np.arange(0, 11501)
BATTERY = [
    ("on_grid", lambda c: c - float(_g[5500]), (0.5, 12.0), 1, ["ON_GRID"], 0, 0),
    ("sign_change", lambda c: c - 6.0004, (0.5, 12.0), 1, ["SIGN_CHANGE"], 0, 0),
    ("tangency_candidate", lambda c: (c - 7.0003) ** 2, (0.5, 12.0), 0, [], 0, 1),
    ("small_amplitude_no_root", lambda c: 1e-12 * (c - 7.0003) ** 2 + 5e-13, (0.5, 12.0), 0, [], 1, 0),
    ("small_amplitude_no_root_x1e6", lambda c: 1e-6 * (c - 7.0003) ** 2 + 5e-7, (0.5, 12.0), 0, [], 1, 0),
    ("small_amplitude_no_root_x1em6", lambda c: 1e-18 * (c - 7.0003) ** 2 + 5e-19, (0.5, 12.0), 0, [], 1, 0),
    ("small_amplitude_linear", lambda c: 1e-12 * (c - 6.0004), (0.5, 12.0), 1, ["SIGN_CHANGE"], 0, 0),
    ("tiny_amp_1e-160", lambda c: 1e-160 * (c - 6.0004), (0.5, 12.0), 1, ["SIGN_CHANGE"], 0, 0),
    ("tiny_amp_1e-200", lambda c: 1e-200 * (c - 6.0004), (0.5, 12.0), 1, ["SIGN_CHANGE"], 0, 0),
    ("tiny_amp_1e-300", lambda c: 1e-300 * (c - 6.0004), (0.5, 12.0), 1, ["SIGN_CHANGE"], 0, 0),
    ("tangency_impostor", lambda c: (c - 7.0003) ** 2 + 5e-10, (0.5, 12.0), 0, [], 1, 0),
    ("near_miss", lambda c: (c - 7.0003) ** 2 + 0.001, (0.5, 12.0), 0, [], 1, 0),
    ("near_miss_small", lambda c: (c - 7.0003) ** 2 + 1e-7, (0.5, 12.0), 0, [], 1, 0),
    ("two_close_0.005", lambda c: (c - 5.0002) * (c - 5.0052), (0.5, 12.0), 2, ["SIGN_CHANGE"] * 2, 0, 0),
    ("two_close_0.001", lambda c: (c - 5.0002) * (c - 5.0012), (0.5, 12.0), 2, ["SIGN_CHANGE"] * 2, 0, 0),
    ("two_close_0.0006", lambda c: (c - 5.0002) * (c - 5.0008), (0.5, 12.0), 2, ["SIGN_CHANGE"] * 2, 0, 0),
    ("two_close_0.0004_grid", lambda c: (c - 5.0) * (c - 5.0004), (0.5, 12.0), 2, ["ON_GRID", "SIGN_CHANGE"], 0, 0),
    ("two_close_0.0002", lambda c: (c - 5.0004) * (c - 5.0006), (0.5, 12.0), 2, ["SIGN_CHANGE"] * 2, 0, 0),
    ("two_close_shifted", lambda c: (c - 5.0005) * (c - 5.0011), (0.5, 12.0), 2, ["SIGN_CHANGE"] * 2, 0, 0),
    ("scaled_small", lambda c: 1e-6 * (c - 6.0004), (0.5, 12.0), 1, ["SIGN_CHANGE"], 0, 0),
    ("scaled_large_tangent", lambda c: 1e6 * (c - 7.0003) ** 2, (0.5, 12.0), 0, [], 0, 1),
    ("oscillatory_window", lambda c: 0.5 + math.cos(4 * math.pi * (c - 5.0) / 0.001), (5.0, 5.001), 4, ["SIGN_CHANGE"] * 4, 0, 0),
    ("nan_span", lambda c: (c - 9.0) if c < 8.0 else float("nan"), (0.5, 12.0), 0, [], 0, 0),
    ("inf_span", lambda c: (c - 9.0) if c < 8.0 else float("inf"), (0.5, 12.0), 0, [], 0, 0),
    ("no_root", lambda c: (c - 7.0) ** 2 + 0.5, (0.5, 12.0), 0, [], 0, 0),
    ("cell_1root_offprobe", lambda c: c - 5.0003, (5.0, 5.001), 1, ["SIGN_CHANGE"], 0, 0),
    ("cell_1root_onprobe", lambda c: c - 5.0005, (5.0, 5.001), 1, ["SIGN_CHANGE"], 0, 0),
    ("cell_2roots", lambda c: (c - 5.0002) * (c - 5.0008), (5.0, 5.001), 2, ["SIGN_CHANGE"] * 2, 0, 0),
    ("cell_3roots", lambda c: (c - 5.0001) * (c - 5.0005) * (c - 5.0009), (5.0, 5.001), 3, ["SIGN_CHANGE", "SIGN_CHANGE", "SIGN_CHANGE"], 0, 0),
    ("cell_3roots_shifted", lambda c: (c - 5.00023) * (c - 5.00063) * (c - 5.00093), (5.0, 5.001), 3, ["SIGN_CHANGE"] * 3, 0, 0),
    ("cell_nan_centre", lambda c: (c - 5.0002) if c < 5.0004 else (float("nan") if c <= 5.0006 else c - 5.0008), (5.0, 5.001), 2, ["SIGN_CHANGE"] * 2, 0, 0),
    ("cell_inf_centre", lambda c: (c - 5.0002) if c < 5.0004 else (float("inf") if c <= 5.0006 else c - 5.0008), (5.0, 5.001), 2, ["SIGN_CHANGE"] * 2, 0, 0),
    ("cell_nan_left", lambda c: (c - 5.0001) if c < 5.0002 else (float("nan") if c <= 5.0004 else c - 5.0008), (5.0, 5.001), 2, ["SIGN_CHANGE"] * 2, 0, 0),
    ("cell_nan_right", lambda c: (c - 5.0002) if c < 5.0006 else (float("nan") if c <= 5.0008 else c - 5.0009), (5.0, 5.001), 2, ["SIGN_CHANGE"] * 2, 0, 0),
    ("cell_nan_two_bands", lambda c: (c - 5.00015) if c < 5.0003 else (float("nan") if c <= 5.00045 else ((c - 5.00052) if c < 5.0006 else (float("nan") if c <= 5.00075 else c - 5.0009))), (5.0, 5.001), 3, ["SIGN_CHANGE"] * 3, 0, 0),
    ("cell_nan_band_sign_flip", lambda c: float("nan") if 5.0004 <= c <= 5.0006 else c - 5.0005, (5.0, 5.001), 0, [], 0, 0),
    ("grid_nan_centre", lambda c: (c - 5.0002) if c < 5.0004 else (float("nan") if c <= 5.0014 else c - 5.0016), (5.0, 5.002), 2, ["SIGN_CHANGE"] * 2, 0, 0),
    ("grid_inf_centre", lambda c: (c - 5.0002) if c < 5.0004 else (float("inf") if c <= 5.0014 else c - 5.0016), (5.0, 5.002), 2, ["SIGN_CHANGE"] * 2, 0, 0),
    ("grid_nan_root_before", lambda c: (c - 5.0006) if c < 5.0009 else float("nan"), (5.0, 5.002), 1, ["SIGN_CHANGE"], 0, 0),
    ("grid_nan_root_after", lambda c: float("nan") if c <= 5.0011 else c - 5.0016, (5.0, 5.002), 1, ["SIGN_CHANGE"], 0, 0),
    ("grid_nan_no_false_root", lambda c: float("nan") if 5.0009 <= c <= 5.0014 else c - 5.001, (5.0, 5.002), 0, [], 0, 0),
    ("grid_nan_first", lambda c: float("nan") if c < 5.0006 else c - 5.0016, (5.0, 5.002), 1, ["SIGN_CHANGE"], 0, 0),
    ("grid_inf_first", lambda c: float("inf") if c < 5.0006 else c - 5.0016, (5.0, 5.002), 1, ["SIGN_CHANGE"], 0, 0),
    ("grid_nan_last", lambda c: (c - 5.0004) if c <= 5.0014 else float("nan"), (5.0, 5.002), 1, ["SIGN_CHANGE"], 0, 0),
    ("grid_inf_last", lambda c: (c - 5.0004) if c <= 5.0014 else float("inf"), (5.0, 5.002), 1, ["SIGN_CHANGE"], 0, 0),
]
battery_record = {}
EXPECT_UNRESOLVED = {"grid_nan_centre", "grid_inf_centre", "grid_nan_root_before",
                     "grid_nan_root_after", "grid_nan_no_false_root", "cell_nan_band_sign_flip",
                     "grid_nan_first", "grid_inf_first", "grid_nan_last", "grid_inf_last"}
EXPECTED_POS = {
    "on_grid": [6.0], "sign_change": [6.0004], "small_amplitude_linear": [6.0004],
    "tiny_amp_1e-160": [6.0004], "tiny_amp_1e-200": [6.0004], "tiny_amp_1e-300": [6.0004],
    "two_close_0.005": [5.0002, 5.0052], "two_close_0.001": [5.0002, 5.0012],
    "two_close_0.0006": [5.0002, 5.0008], "two_close_0.0004_grid": [5.0, 5.0004],
    "two_close_0.0002": [5.0004, 5.0006], "two_close_shifted": [5.0005, 5.0011],
    "oscillatory_window": [5 + 1/6000, 5 + 1/3000, 5 + 1/1500, 5 + 1/1200],
    "cell_1root_offprobe": [5.0003], "cell_1root_onprobe": [5.0005],
    "cell_2roots": [5.0002, 5.0008], "cell_3roots": [5.0001, 5.0005, 5.0009],
    "cell_3roots_shifted": [5.00023, 5.00063, 5.00093],
    "cell_nan_centre": [5.0002, 5.0008], "cell_inf_centre": [5.0002, 5.0008],
    "cell_nan_left": [5.0001, 5.0008], "cell_nan_right": [5.0002, 5.0009],
    "cell_nan_two_bands": [5.00015, 5.00052, 5.0009],
    "grid_nan_centre": [5.0002, 5.0016], "grid_inf_centre": [5.0002, 5.0016],
    "grid_nan_root_before": [5.0006], "grid_nan_root_after": [5.0016],
    "grid_nan_first": [5.0016], "grid_inf_first": [5.0016],
    "grid_nan_last": [5.0004], "grid_inf_last": [5.0004],
}
for name, fn, window, n_expect, kinds_expect, n_near, n_cand in BATTERY:
    r = find_roots(fn, window[0], window[1])
    got = [(round(x["colour"], 4), x["kind"]) for x in r["roots"]]
    battery_record[name] = {"detected": got, "roots_before_merge": r["roots_before_merge"],
                            "near_misses": r["near_misses"], "tangency_candidates": r["tangency_candidates"],
                            "unresolved_brackets": r["unresolved_brackets"],
                            "aborted_brackets": r["aborted_brackets"]}
    if name in EXPECT_UNRESOLVED:
        assert len(r["unresolved_brackets"]) >= 1, (name, r["unresolved_brackets"])
    _regs = sorted(u["bracket"] for u in r["unresolved_brackets"])
    for _u in r["unresolved_brackets"]:
        assert _u["reason"] == "non_finite_region", (name, _u)
    for _a, _b in zip(_regs, _regs[1:]):
        assert _a[1] <= _b[0] + 1e-12, (name, "overlapping regions", _regs)
    if name in ("grid_nan_centre", "grid_inf_centre"):
        assert len(_regs) == 1 and _regs[0][0] <= 5.0004 and _regs[0][1] >= 5.0014, (name, _regs)
    if name in ("grid_nan_first", "grid_inf_first"):
        assert len(_regs) == 1 and abs(_regs[0][0] - 5.0) < 1e-12 and _regs[0][1] < 5.001, (name, _regs)
    if name in ("grid_nan_last", "grid_inf_last"):
        assert len(_regs) == 1 and abs(_regs[0][1] - 5.002) < 1e-12 and _regs[0][0] > 5.001, (name, _regs)
    log(f"test {name}: {got} near={len(r['near_misses'])} cand={len(r['tangency_candidates'])}")
    assert len(r["roots"]) == n_expect, (name, got)
    assert sorted(x["kind"] for x in r["roots"]) == sorted(kinds_expect), (name, got)
    assert len(r["near_misses"]) == n_near, (name, r["near_misses"])
    assert len(r["tangency_candidates"]) == n_cand, (name, r["tangency_candidates"])
    if name in EXPECTED_POS:
        probe = np.linspace(window[0], window[1], 2001)
        scale = max(abs(fn(p)) for p in probe if np.isfinite(fn(p)))
        for root, expected in zip(r["roots"], EXPECTED_POS[name]):
            assert abs(root["colour"] - expected) < 1e-6, (name, root["colour"], expected)
            assert root["numerical_bracket"][0] - 1e-12 <= expected <= root["numerical_bracket"][1] + 1e-12, \
                (name, root["numerical_bracket"], expected)
            assert abs(root["residual"]) <= 1e-6 * scale, (name, root["residual"], scale)
log("battery: 45/45 passed (positions, brackets, residuals, unresolved asserted)")

# --- 検出感度の実測 v2（近接2根: 配置を細かく、境界を二分探索、根の同一性まで照合） ---
def probe_pair(a, d):
    if a + d > 5.001:
        return None
    r = find_roots(lambda c: (c - a) * (c - a - d), 5.0, 5.001)
    det = [{"colour": x["colour"], "kind": x["kind"], "residual": x["residual"],
            "numerical_bracket": x["numerical_bracket"]} for x in r["roots"]]
    pos = sorted(x["colour"] for x in det)
    if len(pos) == 2 and abs(pos[0] - a) < 1e-6 and abs(pos[1] - (a + d)) < 1e-6:
        ok, reason = True, "both_roots_identified"
    elif len(pos) == 0:
        ok, reason = False, "no_detection"
    elif len(pos) == 1:
        ok, reason = False, "one_root_only"
    elif len(pos) == 2:
        ok, reason = False, "wrong_positions"
    else:
        ok, reason = False, "extra_roots"
    return {"true_roots": [a, a + d], "separation": d, "phase": a,
            "detected": det, "success": ok, "failure_reason": None if ok else reason}

PHASES2 = [round(5.0 + 0.00005 * i, 10) for i in range(20)]
SEPS_COARSE = [1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6]
sens2_cases = {}
sens2_bounds = {}
for _a in PHASES2:
    _cases = {}
    for _d in SEPS_COARSE:
        _c = probe_pair(_a, _d)
        if _c is not None:
            _cases[str(_d)] = _c
    sens2_cases[str(_a)] = _cases
    _succ = sorted(float(_d) for _d, _c in _cases.items() if _c["success"])
    _fail = sorted(float(_d) for _d, _c in _cases.items() if not _c["success"])
    _mono = all((_d in _succ) == (_d >= min(_succ)) for _d in map(float, _cases)) if _succ else True
    if _succ and _fail and max(_fail) < min(_succ):
        _lo, _hi = max(_fail), min(_succ)
        for _ in range(24):
            _mid = 0.5 * (_lo + _hi)
            _c = probe_pair(_a, _mid)
            if _c is not None and _c["success"]:
                _hi = _mid
            else:
                _lo = _mid
        _b = {"boundary_bracket": [max(_fail), min(_succ)], "boundary_refined": _hi,
              "monotone_on_coarse_grid": _mono}
    elif _succ:
        _b = {"boundary_bracket": None, "boundary_refined": None,
              "below_tested_range": True, "smallest_tested_separation": min(_succ),
              "monotone_on_coarse_grid": _mono}
    else:
        _b = {"boundary_bracket": None, "boundary_refined": None,
              "no_success_in_tested_range": True, "monotone_on_coarse_grid": _mono}
    sens2_bounds[str(_a)] = _b
    log(f"sensitivity v2 phase {_a}: boundary={_b}")
SENSITIVITY = {"setup": "quadratic root pair (x-a)(x-a-d) in one cell [5.000, 5.001]; "
                        "success requires both roots identified at their true positions (tol 1e-6)",
               "phases_a": PHASES2, "coarse_separations_d": SEPS_COARSE,
               "cases": sens2_cases, "boundaries": sens2_bounds,
               "note": "boundary_refined is a measured boundary inside boundary_bracket; "
                       "below_tested_range means detection succeeded at the smallest tested "
                       "separation, so the true boundary is at or below it (unmeasured)",
               "chatgpt_case": probe_pair(5.00010, 1e-4)}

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

for case in out:
    for mg2 in out[case]:
        lin = out[case][mg2]["linear-extrapolation"]
        assert lin["roots"] == [] and lin["status"] == "NO_PHYSICAL_ROOT_IN_RANGE", (case, mg2)
        assert abs(lin["physical_domain_limit"] - 9.6419) < 0.001, lin["physical_domain_limit"]
log("real-case boundary test: passed")

old = json.load(open("colour_correction_audit30.json"))["classified_results"]
def _root_sig(roots):
    return sorted((x["colour"], x["kind"], tuple(x["numerical_bracket"]), x["residual"],
                   x.get("calibration"), x.get("physical_domain"), x.get("reliability"),
                   x.get("colour_rounded"))
                  for x in (roots or []))
def _close(a, b, tol=1e-9):
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= tol
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_close(u, v, tol) for u, v in zip(a, b))
    return a == b
diff = []
for case in out:
    for mg2 in out[case]:
        for sc in out[case][mg2]:
            o, n = old[case][mg2][sc], out[case][mg2][sc]
            changed = []
            if o.get("status") != n["status"]:
                changed.append("status")
            for fld in ("physical_domain_limit", "scenario_attribute"):
                if o.get(fld) != n.get(fld):
                    changed.append(fld)
            if not _close(_root_sig(o.get("roots")), _root_sig(n["roots"])):
                changed.append("roots(position/kind/bracket/residual)")
            for fld in ("near_misses", "tangency_candidates", "unresolved_brackets", "aborted_brackets"):
                if not _close(o.get(fld) or [], n.get(fld) or []):
                    changed.append(fld)
            if changed:
                diff.append({"case": case, "M_G2": mg2, "scenario": sc,
                             "fields_changed": changed,
                             "v27": {"status": o.get("status"), "roots": _root_sig(o.get("roots"))},
                             "v28": {"status": n["status"], "roots": _root_sig(n["roots"])}})
log(f"diff vs audit30 (extended): {len(diff)} entries changed")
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

import hashlib, os, datetime
_inp = "colour_correction_audit30.json"
PROV = {"script": os.path.basename(__file__),
        "executed_at": datetime.datetime.now().astimezone().isoformat(),
        "working_dir": os.getcwd(),
        "input_file": _inp,
        "input_sha256": hashlib.sha256(open(_inp, "rb").read()).hexdigest(),
        "output_file": "colour_correction_audit31.json"}
LOG[:0] = [f"provenance: {PROV}"]
result = {"provenance": PROV, "detector_sensitivity": SENSITIVITY, "classified_results": out, "diff_vs_audit30": diff, "battery": battery_record,
          "detector_changes": ["検出器本体は v29 から変更していない",
                               "感度測定を作り直した: 配置 20 点（0.00005 刻み）、"
                               "成功は根の同一性（真の位置との一致）まで照合し、"
                               "ケースごとに真値・検出位置・残差・区間・失敗理由を"
                               "記録する。検出境界は二分探索で詰め、測定範囲と"
                               "未測定範囲を区別して記録する"],
          "known_limit": "有限サンプリングでは完全な保証はできない。探査格子と同位相で"
                         "振動する構造は四分点でも隠れうる。保証には関数の滑らかさ"
                         "（導関数・曲率の上限）の前提が要り、玩具モデルの残差には"
                         "その前提を置いていない"}
with open("colour_correction_audit31.json", "w") as fp:
    json.dump(sanitize(result), fp, ensure_ascii=False, indent=1, allow_nan=False)
json.load(open("colour_correction_audit31.json"),
          parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
log("saved: colour_correction_audit31.json (strict JSON verified)")
open("colour_correction_audit31_log.txt", "w").write("\n".join(LOG) + "\n")
print("saved: colour_correction_audit31_log.txt")
