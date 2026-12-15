#!/usr/bin/env python3
"""v160: v159 recomputed with per-control covariance; analytic profile intervals.

ChatGPT v159-A response. No sharing, no kappa significance,
frozen rules v4 / 13 labels unchanged. Formal errors are reference only.

Fixes vs v159:
- Covariance is taken per control from v158_checks.json
  (controls[cname].schemes.unweighted.amplitude.stack_covariance_11x11
  * 1e8 * (1+1/150), units (x1e-4)^2), instead of applying the
  2D-stratified covariance to both controls.
- Profile chi2 intervals are analytic: for linear GLS,
  delta_chi2(A) = (A-Ahat)^2 / Var(A) exactly, so the
  delta_chi2 <= k interval is Ahat +/- sqrt(k*Var(A)).
  No grid truncation. Direct const-refit checks verify the formula
  at points including outside the old [-30,40] grid.

Definitions otherwise identical to v159: subsets centre bands 0-3,
outer 4-10, all11, excl-innermost 1-10, centre-excl-innermost 1-3;
models A+const and A_only; joint A_centre/A_outer/shared const;
information accounting (order-dependent increments, not a partition).
"""
import json
import numpy as np

SRC = "v158_checks.json"
OLD = "v159_checks.json"
j = json.load(open(SRC))
old = json.load(open(OLD))

SUBSETS = {
    "centre_0_0p5_bands0_3": list(range(0, 4)),
    "outer_ge_0p5_bands4_10": list(range(4, 11)),
    "all11": list(range(11)),
    "excl_innermost_0_0p125": list(range(1, 11)),
    "centre_excl_innermost_bands1_3": list(range(1, 4)),
}


def control_cov(cname):
    return np.array(
        j["controls"][cname]["schemes"]["unweighted"]["amplitude"]
        ["stack_covariance_11x11"]) * 1e8 * (1.0 + 1.0 / 150.0)


def fit(diff, shape, cov, subset, model):
    d, s = diff[subset], shape[subset]
    C = cov[np.ix_(subset, subset)]
    Ci = np.linalg.inv(C)
    if model == "A_only":
        X = s[:, None]
    else:
        X = np.stack([s, np.ones(len(s))], axis=1)
    F = X.T @ Ci @ X
    bcov = np.linalg.inv(F)
    beta = bcov @ (X.T @ Ci @ d)
    resid = d - X @ beta
    evals = np.linalg.eigvalsh(F)
    corr = bcov / np.sqrt(np.outer(np.diag(bcov), np.diag(bcov)))
    out = {
        "A": float(beta[0]),
        "A_formal_se_reference": float(np.sqrt(bcov[0, 0])),
        "const_x1e4": float(beta[1]) if len(beta) > 1 else None,
        "const_formal_se_x1e4": float(np.sqrt(bcov[1, 1]))
        if len(beta) > 1 else None,
        "corr_A_const": float(corr[0, 1]) if len(beta) > 1 else None,
        "fisher_matrix": F.tolist(),
        "fisher_eigenvalues": evals.tolist(),
        "fisher_condition_number": float(evals.max() / evals.min()),
        "param_correlation_matrix": corr.tolist(),
        "param_correlation_condition_number": float(np.linalg.cond(corr)),
        "beta_covariance": bcov.tolist(),
        "effective_info_1_over_var_A": float(1.0 / bcov[0, 0]),
        "chi2_min_descriptive": float(resid @ Ci @ resid),
        "dof": int(len(s) - len(beta)),
        "shape_x1e4": s.tolist(),
        "shape_range_x1e4": float(s.max() - s.min()),
        "shape_mean_x1e4": float(s.mean()),
    }
    if model == "A_plus_const":
        # Analytic profile: delta_chi2(A)=(A-Ahat)^2/Var(A) exactly.
        varA = float(bcov[0, 0])
        intervals = {}
        for dc in (1.0, 4.0, 9.0):
            half = float(np.sqrt(dc * varA))
            intervals[f"delta_chi2_le_{dc:g}"] = {
                "A_min_analytic": float(beta[0] - half),
                "A_max_analytic": float(beta[0] + half),
                "analytic_half_width": half,
                "exceeds_old_grid_minus30_40": bool(
                    beta[0] - half < -30.0 or beta[0] + half > 40.0),
            }
        # Direct const-refit verification, incl. outside old grid.
        checks, formula = {}, {}
        for A0 in (-60.0, -41.2, -10.0, 0.0, 1.0, 4.29, 10.0, 20.0,
                   53.4, 60.0):
            r = d - A0 * s
            one = np.ones(len(s))
            b = float(one @ Ci @ r / (one @ Ci @ one))
            rr = r - b
            checks[str(A0)] = float(rr @ Ci @ rr)
            formula[str(A0)] = float(
                out["chi2_min_descriptive"] + (A0 - beta[0]) ** 2 / varA)
        out["profile_chi2_descriptive"] = {
            "method": "analytic; delta_chi2=(A-Ahat)^2/Var(A); "
                      "no grid, no truncation",
            "chi2_at_A_0": checks["0.0"],
            "chi2_at_A_1": checks["1.0"],
            "chi2_min": out["chi2_min_descriptive"],
            "A_at_min": float(beta[0]),
            "delta_chi2_at_A_0": checks["0.0"]
            - out["chi2_min_descriptive"],
            "delta_chi2_at_A_1": checks["1.0"]
            - out["chi2_min_descriptive"],
            "direct_refit_checks": checks,
            "quadratic_formula_checks": formula,
            "max_abs_check_difference": float(max(
                abs(checks[k] - formula[k]) for k in checks)),
            "intervals_analytic": intervals,
            "note": "descriptive curvature only; no p-value or "
                    "sigma conversion",
        }
        one = np.ones(len(s))
        s_perp = s - one * (one @ Ci @ s) / (one @ Ci @ one)
        out["shape_orthogonal_to_const"] = {
            "weighted_norm_sq": float(s_perp @ Ci @ s_perp),
            "equals_effective_info": bool(abs(
                s_perp @ Ci @ s_perp - 1.0 / bcov[0, 0]) < 1e-9),
            "s_perp_x1e4": s_perp.tolist(),
            "max_abs_s_perp_x1e4": float(np.abs(s_perp).max()),
        }
    return out


def joint(diff, shape, cov):
    Ci = np.linalg.inv(cov)
    sc = shape.copy(); sc[4:] = 0.0
    so = shape.copy(); so[:4] = 0.0
    X = np.stack([sc, so, np.ones(11)], axis=1)
    F = X.T @ Ci @ X
    bcov = np.linalg.inv(F)
    beta = bcov @ (X.T @ Ci @ diff)
    resid = diff - X @ beta
    evals = np.linalg.eigvalsh(F)
    corr = bcov / np.sqrt(np.outer(np.diag(bcov), np.diag(bcov)))
    v = np.array([1.0, -1.0, 0.0])
    return {
        "parameterisation": "A_centre*shape*I(centre) + "
                            "A_outer*shape*I(outer) + const (shared)",
        "A_centre": float(beta[0]),
        "A_centre_formal_se": float(np.sqrt(bcov[0, 0])),
        "A_outer": float(beta[1]),
        "A_outer_formal_se": float(np.sqrt(bcov[1, 1])),
        "const_x1e4": float(beta[2]),
        "const_formal_se_x1e4": float(np.sqrt(bcov[2, 2])),
        "A_centre_minus_A_outer": float(v @ beta),
        "A_centre_minus_A_outer_formal_se": float(np.sqrt(v @ bcov @ v)),
        "fisher_matrix": F.tolist(),
        "fisher_eigenvalues": evals.tolist(),
        "fisher_condition_number": float(evals.max() / evals.min()),
        "param_correlation_matrix": corr.tolist(),
        "param_correlation_condition_number": float(np.linalg.cond(corr)),
        "beta_covariance": bcov.tolist(),
        "chi2_descriptive": float(resid @ Ci @ resid),
        "dof": 8,
    }


out = {"date": "2026-12-15", "version": "v160",
       "note": "v159 recomputed with per-control covariance; analytic "
               "profile intervals; formal SE reference only; no kappa "
               "significance; frozen rules/labels unchanged",
       "source": SRC, "controls": {}, "gates": {},
       "comparison_vs_v159": {}}
covs = {c: control_cov(c) for c in j["controls"]}
out["covariance_difference"] = {
    "max_abs_diff_x1e4_sq": float(np.abs(
        covs["abs_b_x_abs_beta_2d_stratified"]
        - covs["position_theta_pair_preserving"]).max()),
    "note": "the two controls' stack covariances are not identical; "
            "v159 applied the 2D-stratified one to both",
}
for cname in j["controls"]:
    s = j["controls"][cname]["schemes"]["unweighted"]
    diff = np.array(s["observed_diff_x1e4"])
    shape = np.array(s["expected_diff_x1e4"])
    cov = covs[cname]
    entry = {"diff_x1e4": s["observed_diff_x1e4"],
             "shape_expected_diff_x1e4": s["expected_diff_x1e4"],
             "covariance_source": f"controls.{cname}.schemes."
             "unweighted.amplitude.stack_covariance_11x11"
             " *1e8*(1+1/150)",
             "covariance_11x11_x1e4_sq": cov.tolist(),
             "models": {}}
    for model in ("A_plus_const", "A_only"):
        entry["models"][model] = {
            name: fit(diff, shape, cov, sub, model)
            for name, sub in SUBSETS.items()}
        info = {k: entry["models"][model][k]
                ["effective_info_1_over_var_A"] for k in SUBSETS}
        entry["models"][model]["information_accounting"] = {
            "I_centre_only": info["centre_0_0p5_bands0_3"],
            "I_outer_only": info["outer_ge_0p5_bands4_10"],
            "I_all11": info["all11"],
            "I_centre_increment_after_outer":
                info["all11"] - info["outer_ge_0p5_bands4_10"],
            "I_outer_increment_after_centre":
                info["all11"] - info["centre_0_0p5_bands0_3"],
            "centre_increment_fraction":
                (info["all11"] - info["outer_ge_0p5_bands4_10"])
                / info["all11"],
            "outer_increment_fraction":
                (info["all11"] - info["centre_0_0p5_bands0_3"])
                / info["all11"],
            "increments_sum_fraction":
                (2 * info["all11"] - info["centre_0_0p5_bands0_3"]
                 - info["outer_ge_0p5_bands4_10"]) / info["all11"],
            "note": "subset fits refit the const within the subset "
                    "(A+const); increments are order-dependent and "
                    "need not sum to I_all; not an information "
                    "partition",
        }
    entry["joint_A_centre_A_outer_shared_const"] = joint(diff, shape, cov)
    out["controls"][cname] = entry

# --- comparison vs v159 (old common-cov numbers) ---
for cname in j["controls"]:
    comp = {"models": {}}
    for model in ("A_plus_const", "A_only"):
        comp["models"][model] = {}
        for name in SUBSETS:
            n = out["controls"][cname]["models"][model][name]
            o = old["controls"][cname]["models"][model][name]
            comp["models"][model][name] = {
                "A_v159": o["A"], "A_v160": n["A"],
                "A_change": n["A"] - o["A"],
                "se_v159": o["A_formal_se_reference"],
                "se_v160": n["A_formal_se_reference"],
                "se_change": n["A_formal_se_reference"]
                - o["A_formal_se_reference"],
                "corr_A_const_v159": o["corr_A_const"],
                "corr_A_const_v160": n["corr_A_const"],
                "info_v159": o["effective_info_1_over_var_A"],
                "info_v160": n["effective_info_1_over_var_A"],
            }
    nj = out["controls"][cname]["joint_A_centre_A_outer_shared_const"]
    oj = old["controls"][cname]["joint_A_centre_A_outer_shared_const"]
    comp["joint"] = {
        k: {"v159": oj[k], "v160": nj[k], "change": nj[k] - oj[k]}
        for k in ("A_centre", "A_centre_formal_se", "A_outer",
                  "A_outer_formal_se", "const_x1e4",
                  "const_formal_se_x1e4", "A_centre_minus_A_outer",
                  "A_centre_minus_A_outer_formal_se",
                  "fisher_condition_number", "chi2_descriptive")}
    out["comparison_vs_v159"][cname] = comp

# gates: 2D control must reproduce v159 exactly (same covariance);
# pair joint vs ChatGPT v159-A independent recalculation (rounded).
gate2d = max(
    abs(out["comparison_vs_v159"]["abs_b_x_abs_beta_2d_stratified"]
        ["models"][m][n][k])
    for m in ("A_plus_const", "A_only") for n in SUBSETS
    for k in ("A_change", "se_change"))
gate2d_joint = max(
    abs(v["change"]) for v in
    out["comparison_vs_v159"]["abs_b_x_abs_beta_2d_stratified"]
    ["joint"].values())
pj = out["controls"]["position_theta_pair_preserving"][
    "joint_A_centre_A_outer_shared_const"]
chatgpt = {"A_centre": 7.267, "A_outer": 1.760,
           "A_centre_minus_A_outer": 5.507,
           "A_centre_minus_A_outer_formal_se": 2.710}
out["gates"] = {
    "two_d_stratified_vs_v159_max_abs_change": float(gate2d),
    "two_d_stratified_joint_vs_v159_max_abs_change": float(gate2d_joint),
    "pair_joint_vs_chatgpt_v159A_rounded": {
        k: {"chatgpt": v, "v160": pj[k], "diff": pj[k] - v}
        for k, v in chatgpt.items()},
    "profile_formula_max_abs_check_difference": {
        c: max(out["controls"][c]["models"]["A_plus_const"][n]
               ["profile_chi2_descriptive"]
               ["max_abs_check_difference"] for n in SUBSETS)
        for c in j["controls"]},
}
out["corrected_wording"] = (
    "v159 pair-preserving numbers used the 2D-stratified covariance "
    "and are superseded by v160 per-control-covariance values. "
    "Centre-only profile intervals are analytic and extend beyond "
    "the old [-30,40] grid; grid endpoints must not be quoted as "
    "interval bounds. Centre-only A remains unidentifiable against "
    "a constant background (corr ~ +0.99).")
json.dump(out, open("v160_checks.json", "w"), indent=1)

# ---- markdown ----
L = ["# v160 v159再計算（対照群固有共分散）・解析的プロファイル区間", "",
     "共有なし。κ有意度は出さない。凍結規則v4・13件ラベル不変。",
     "ChatGPT v159-A への対応。入力は v158_checks.json の unweighted。",
     "共分散は対照群ごとに固有の stack_covariance_11x11×(1+1/150)"
     "（v159は2次元層別の共分散を両対照に適用していた）。",
     "プロファイルχ²区間は解析式 Ahat±√(k·Var(A))（格子打ち切りなし、"
     "記述のみ、p値・σ換算なし）。形式SEは参考値。", ""]
for cname, entry in out["controls"].items():
    L += [f"## {cname}", ""]
    for model in ("A_plus_const", "A_only"):
        L += [f"### {model}", "",
              "| 部分集合 | A | 形式SE | const (×10⁻⁴) | corr(A,const) | "
              "Fisher固有値 | cond(F) | cond(相関) | 実効情報 1/Var(A) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for name in SUBSETS:
            r = entry["models"][model][name]
            ev = "/".join(f"{e:.4g}" for e in r["fisher_eigenvalues"])
            L.append(
                f"| {name} | {r['A']:.3f} | "
                f"{r['A_formal_se_reference']:.3f} | "
                f"{r['const_x1e4'] if r['const_x1e4'] is None else round(r['const_x1e4'],3)} | "
                f"{r['corr_A_const'] if r['corr_A_const'] is None else round(r['corr_A_const'],4)} | "
                f"{ev} | {r['fisher_condition_number']:.4g} | "
                f"{r['param_correlation_condition_number']:.4g} | "
                f"{r['effective_info_1_over_var_A']:.4f} |")
        ia = entry["models"][model]["information_accounting"]
        L += ["",
              f"- 情報量: 中心のみ {ia['I_centre_only']:.4f}、"
              f"外側のみ {ia['I_outer_only']:.4f}、"
              f"全11帯 {ia['I_all11']:.4f}；増分 中心（外側の後）"
              f"{ia['I_centre_increment_after_outer']:.4f}"
              f"（割合 {ia['centre_increment_fraction']:.3f}）、"
              f"外側（中心の後）{ia['I_outer_increment_after_centre']:.4f}"
              f"（割合 {ia['outer_increment_fraction']:.3f}）、"
              f"増分合計割合 {ia['increments_sum_fraction']:.3f}"
              "（1にならない＝分配ではない）", ""]
    c = entry["models"]["A_plus_const"]["centre_0_0p5_bands0_3"]
    p = c["profile_chi2_descriptive"]
    L += ["### 中心単独（A+const）プロファイルχ²（解析的、記述のみ）", "",
          f"- 形状（×10⁻⁴）: {[round(x,3) for x in c['shape_x1e4']]}"
          f"、範囲 {c['shape_range_x1e4']:.3f}、"
          f"const直交成分 max {c['shape_orthogonal_to_const']['max_abs_s_perp_x1e4']:.3f}",
          f"- A最良 {p['A_at_min']:.3f}、χ²min {p['chi2_min']:.3f}、"
          f"Δχ²(A=0) {p['delta_chi2_at_A_0']:.4f}、"
          f"Δχ²(A=1) {p['delta_chi2_at_A_1']:.4f}",
          "- Δχ²≤1/4/9 区間（解析的）: " + "；".join(
              f"{k}: [{v['A_min_analytic']:.2f}, "
              f"{v['A_max_analytic']:.2f}]"
              + ("（旧格子[-30,40]を超える）"
                 if v["exceeds_old_grid_minus30_40"] else "")
              for k, v in p["intervals_analytic"].items()),
          f"- 直接再フィットとの最大差 {p['max_abs_check_difference']:.2e}",
          ""]
    jj = entry["joint_A_centre_A_outer_shared_const"]
    L += ["### 同一パラメータ化（A_centre, A_outer, 共通const）", "",
          f"- A_centre {jj['A_centre']:.3f}±{jj['A_centre_formal_se']:.3f}、"
          f"A_outer {jj['A_outer']:.3f}±{jj['A_outer_formal_se']:.3f}、"
          f"const {jj['const_x1e4']:.3f}±{jj['const_formal_se_x1e4']:.3f} ×10⁻⁴",
          f"- A_centre−A_outer {jj['A_centre_minus_A_outer']:.3f}"
          f"±{jj['A_centre_minus_A_outer_formal_se']:.3f}（形式SE）",
          f"- 相関行列 {np.round(jj['param_correlation_matrix'],4).tolist()}",
          f"- Fisher固有値 {[round(e,4) for e in jj['fisher_eigenvalues']]}、"
          f"cond(F) {jj['fisher_condition_number']:.4g}、"
          f"cond(相関) {jj['param_correlation_condition_number']:.4g}",
          f"- χ² {jj['chi2_descriptive']:.3f} / dof {jj['dof']}（記述）", ""]
    comp = out["comparison_vs_v159"][cname]
    L += ["### v159との差（固有共分散化の影響）", "",
          "- joint: " + "；".join(
              f"{k} {v['v159']:.3f}→{v['v160']:.3f}（{v['change']:+.3f}）"
              for k, v in comp["joint"].items()
              if k in ("A_centre", "A_outer",
                       "A_centre_minus_A_outer",
                       "A_centre_minus_A_outer_formal_se",
                       "const_x1e4", "const_formal_se_x1e4")), ""]
L += ["## ゲート", "",
      f"- 2次元層別 vs v159 最大変化（A/SE）: "
      f"{out['gates']['two_d_stratified_vs_v159_max_abs_change']:.2e}、"
      f"joint {out['gates']['two_d_stratified_joint_vs_v159_max_abs_change']:.2e}"
      "（同じ共分散なので一致すべき）",
      "- ペア保持 joint vs ChatGPT v159-A 独立再計算（丸め値）: "
      + "；".join(f"{k} ChatGPT {v['chatgpt']} / v160 {v['v160']:.3f}"
                  for k, v in
                  out["gates"]["pair_joint_vs_chatgpt_v159A_rounded"].items()),
      f"- プロファイル式 vs 直接再フィット最大差: "
      f"{out['gates']['profile_formula_max_abs_check_difference']}",
      "",
      "## 判定（数値は上表、解釈は最小限）", "",
      "- v159のペア保持数値は共分散取り違えのため本v160で置換する。",
      "- 中心単独では A は定数背景とほぼ縮退し、単独では識別できない"
      "（解析的区間は旧格子を超えて広い）。",
      "- κ有意度・共通振幅Aの確定は引き続き出さない。", ""]
open("v160_checks.md", "w").write("\n".join(L))
print("\n".join(L))
