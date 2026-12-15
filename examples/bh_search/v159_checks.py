#!/usr/bin/env python3
"""v159: A-constant background degeneracy quantification.

ChatGPT v158-A response. No sharing, no kappa significance,
frozen rules v4 / 13 labels unchanged. Formal errors are reference only.

Inputs are read from v158_checks.json (unweighted schemes):
observed diff, expected-diff shape (x1e-4), and the common covariance
(unweighted 2D-stratified stack covariance x (1+1/150), as in v158).

Pre-fixed definitions:
- Subsets: centre bands 0-3 (0-0.5 theta), outer bands 4-10,
  all11, excl-innermost bands 1-10.
- Models per subset: A+const (primary) and A_only (contrast).
- Fisher F = X^T C^-1 X with X=[shape, 1] (shape/diff in x1e-4,
  covariance converted to (x1e-4)^2). Report eigenvalues, condition
  number of F, condition number of the parameter-correlation matrix,
  beta covariance, corr(A, const).
- Profile chi2(A) = min over const of GLS chi2 (descriptive only;
  no p-value / sigma conversion). Grid A in [-30, 40] step 0.01.
  Report chi2 at A=0, 1, best A; delta-chi2 = 1/4/9 crossings.
- Joint same-parameterisation model over all 11 bands:
  diff = A_centre * shape * I(centre) + A_outer * shape * I(outer)
         + const, single shared const. Fisher, correlations, SEs,
  A_centre - A_outer.
- Information accounting: subset effective info 1/Var(A) refits the
  const inside each subset; increments are order-dependent and do
  not sum to I_all. The v158 reply wording "information roughly
  half centre / half outer" holds only for A_only, not A+const.
"""
import json
import numpy as np

SRC = "v158_checks.json"
j = json.load(open(SRC))
common_cov = np.array(
    j["controls"]["abs_b_x_abs_beta_2d_stratified"]["schemes"]
    ["unweighted"]["amplitude"]["stack_covariance_11x11"]) * 1e8 \
    * (1.0 + 1.0 / 150.0)  # (x1e-4)^2

SUBSETS = {
    "centre_0_0p5_bands0_3": list(range(0, 4)),
    "outer_ge_0p5_bands4_10": list(range(4, 11)),
    "all11": list(range(11)),
    "excl_innermost_0_0p125": list(range(1, 11)),
    "centre_excl_innermost_bands1_3": list(range(1, 4)),
}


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
        "param_correlation_condition_number":
            float(np.linalg.cond(corr)),
        "beta_covariance": bcov.tolist(),
        "effective_info_1_over_var_A": float(1.0 / bcov[0, 0]),
        "chi2_min_descriptive": float(resid @ Ci @ resid),
        "dof": int(len(s) - len(beta)),
        "shape_x1e4": s.tolist(),
        "shape_range_x1e4": float(s.max() - s.min()),
        "shape_mean_x1e4": float(s.mean()),
    }
    if model == "A_plus_const":
        # profile chi2 over A, const profiled out (descriptive)
        grid = np.arange(-30.0, 40.0001, 0.01)
        # chi2(A) = chi2min + (A-Ahat)^2 / Var(A) exactly for linear GLS;
        # verify numerically at a few points by direct refit of const.
        prof = out["chi2_min_descriptive"] + \
            (grid - beta[0]) ** 2 / bcov[0, 0]
        checks = {}
        for A0 in (-10.0, 0.0, 1.0, 4.29, 10.0, 20.0):
            r = d - A0 * s
            b = float(np.ones(len(s)) @ Ci @ r /
                      (np.ones(len(s)) @ Ci @ np.ones(len(s))))
            rr = r - b
            checks[str(A0)] = float(rr @ Ci @ rr)
        formula = {str(A0): float(out["chi2_min_descriptive"] +
                                  (A0 - beta[0]) ** 2 / bcov[0, 0])
                   for A0 in (-10.0, 0.0, 1.0, 4.29, 10.0, 20.0)}
        intervals = {}
        for dc in (1.0, 4.0, 9.0):
            inside = grid[prof - out["chi2_min_descriptive"] <= dc]
            intervals[f"delta_chi2_le_{dc:g}"] = {
                "A_min_grid": float(round(inside.min(),2)) if len(inside) else None,
                "A_max_grid": float(round(inside.max(),2)) if len(inside) else None,
                "analytic_half_width": float(np.sqrt(dc * bcov[0, 0])),
            }
        out["profile_chi2_descriptive"] = {
            "grid_A_range": [-30.0, 40.0], "grid_step": 0.01,
            "chi2_at_A_0": checks["0.0"],
            "chi2_at_A_1": checks["1.0"],
            "chi2_min": out["chi2_min_descriptive"],
            "A_at_min": float(beta[0]),
            "delta_chi2_at_A_0": checks["0.0"] -
            out["chi2_min_descriptive"],
            "delta_chi2_at_A_1": checks["1.0"] -
            out["chi2_min_descriptive"],
            "direct_refit_checks": checks,
            "quadratic_formula_checks": formula,
            "max_abs_check_difference": float(max(
                abs(checks[k] - formula[k]) for k in checks)),
            "intervals": intervals,
            "note": "descriptive curvature only; no p-value or "
                    "sigma conversion",
        }
        # shape component orthogonal to const (identifying variation)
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
    """A_centre, A_outer, single shared const over all 11 bands."""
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
        "A_centre_minus_A_outer_formal_se":
            float(np.sqrt(v @ bcov @ v)),
        "fisher_matrix": F.tolist(),
        "fisher_eigenvalues": evals.tolist(),
        "fisher_condition_number": float(evals.max() / evals.min()),
        "param_correlation_matrix": corr.tolist(),
        "param_correlation_condition_number": float(np.linalg.cond(corr)),
        "beta_covariance": bcov.tolist(),
        "chi2_descriptive": float(resid @ Ci @ resid),
        "dof": 8,
    }


out = {"date": "2026-12-15", "version": "v159",
       "note": "A-const degeneracy; formal SE reference only; "
               "no kappa significance; frozen rules/labels unchanged",
       "source": SRC, "controls": {}, "gates": {}}
for cname in j["controls"]:
    s = j["controls"][cname]["schemes"]["unweighted"]
    diff = np.array(s["observed_diff_x1e4"])
    shape = np.array(s["expected_diff_x1e4"])
    entry = {"diff_x1e4": s["observed_diff_x1e4"],
             "shape_expected_diff_x1e4": s["expected_diff_x1e4"],
             "models": {}}
    for model in ("A_plus_const", "A_only"):
        entry["models"][model] = {
            name: fit(diff, shape, common_cov, sub, model)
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
    entry["joint_A_centre_A_outer_shared_const"] = joint(
        diff, shape, common_cov)
    out["controls"][cname] = entry

# gates vs v158 recorded values (unweighted, common cov)
sep = j["centre_outer_separation"]["controls"]
gate = {}
for cname in j["controls"]:
    for model in ("A_plus_const", "A_only"):
        rec = sep[cname]["unweighted"]["models"][model]["subsets"]
        gate[f"{cname}/{model}"] = {
            name: {
                "A_diff_vs_v158": abs(
                    out["controls"][cname]["models"][model][name]["A"]
                    - rec[name]["A_common_cov"]),
                "se_diff_vs_v158": abs(
                    out["controls"][cname]["models"][model][name]
                    ["A_formal_se_reference"]
                    - rec[name]["A_formal_se_common_cov"]),
                "info_diff_vs_v158": abs(
                    out["controls"][cname]["models"][model][name]
                    ["effective_info_1_over_var_A"]
                    - rec[name]["fisher_info_effective_1_over_var"]),
            } for name in SUBSETS}
out["gates"]["vs_v158_max_abs"] = {
    k: max(gate[c][n][k] for c in gate for n in SUBSETS)
    for k in ("A_diff_vs_v158", "se_diff_vs_v158", "info_diff_vs_v158")}
out["gates"]["detail"] = gate

out["corrected_information_wording"] = (
    "The v158 reply phrase 'information roughly half centre / half "
    "outer' is valid only for the A_only model (no constant). For "
    "A+const, centre-only effective info is ~0.004 vs outer-only "
    "~0.20 and all11 ~0.44: the centre shape is nearly constant "
    "across bands 0-3, so A and the constant are almost degenerate "
    "within the centre subset alone. Order-dependent increments "
    "(centre after outer ~0.24, outer after centre ~0.44) are not "
    "a partition and must not be summed or quoted as shares. "
    "Centre/outer comparison should use the joint model with a "
    "single shared constant.")

json.dump(out, open("v159_checks.json", "w"), indent=1)

# ---- markdown ----
L = ["# v159 Aと定数背景の縮退・Fisher情報・中心単独識別可能性", "",
     "共有なし。κ有意度は出さない。凍結規則v4・13件ラベル不変。",
     "ChatGPT v158-A への対応。入力は v158_checks.json の unweighted、",
     "共通共分散（2次元層別スタック共分散×(1+1/150)）。形式SEは参考値。",
     "プロファイルχ²は記述のみ（p値・σ換算なし）。", ""]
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
    L += ["### 中心単独（A+const）プロファイルχ²（記述のみ）", "",
          f"- 形状（×10⁻⁴）: {[round(x,3) for x in c['shape_x1e4']]}"
          f"、範囲 {c['shape_range_x1e4']:.3f}、"
          f"const直交成分 max {c['shape_orthogonal_to_const']['max_abs_s_perp_x1e4']:.3f}",
          f"- A最良 {p['A_at_min']:.3f}、χ²min {p['chi2_min']:.3f}、"
          f"Δχ²(A=0) {p['delta_chi2_at_A_0']:.4f}、"
          f"Δχ²(A=1) {p['delta_chi2_at_A_1']:.4f}",
          "- Δχ²≤1/4/9 区間（格子）: " + "；".join(
              f"{k}: [{v['A_min_grid']}, {v['A_max_grid']}]"
              for k, v in p["intervals"].items()),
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
L += ["## 情報量の説明の修正", "",
      "- v158返信の「情報量は中心・外側ほぼ半々」は **A_only（定数なし）"
      "でのみ**成り立つ（中心のみ約0.202、外側のみ約0.205）。",
      "- A+const では中心のみの実効情報は約0.004で、外側のみ約0.20、"
      "全11帯約0.44。中心4帯の形状はほぼ一定で、中心単独では A と"
      "定数背景がほぼ縮退する（corr(A,const) は中心単独でほぼ +1）。",
      "- 増分（外側の後の中心 約0.24、中心の後の外側 約0.44）は"
      "順序依存で合計は全情報にならない。情報の分配・割合として"
      "引用しない。部分集合ごとに const を再推定している点も明示する。",
      "- 中心・外側の比較は、共通 const を1つだけ置く同一"
      "パラメータ化（上記 joint）で行う。",
      "",
      f"ゲート（v158記録値との最大差）: {out['gates']['vs_v158_max_abs']}",
      "",
      "## 判定（数値は上表、解釈は最小限）", "",
      "- 中心単独では A は定数背景とほぼ縮退し、単独では識別できない。",
      "- κ有意度・共通振幅Aの確定は引き続き出さない。", ""]
open("v159_checks.md", "w").write("\n".join(L))
print("\n".join(L))
