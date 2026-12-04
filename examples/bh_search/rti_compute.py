#!/usr/bin/env python3
"""RTI（2次元残差テンソル指標）の再現可能な実装（v72 で公開）。

定義（Gemini v71-Ext 提案、Muse v71 で採用）:
  D^2 = Δθ^T C^{-1} Δθ,  θ = (period, eccentricity)
  Δθ = NSS 主解 − RVS 解
  C  = C_NSS + C_RVS
暫定版の近似（明記）:
  - C_NSS は公表相関から復元した完全共分散（主解の相関行列の P-e 部分）。
  - C_RVS は対角近似（RVS 取得に correlations 列が含まれていなかったため）。
  - NSS-RVS 間の交差共分散は 0 と置く（独立近似）。
閾値 5.99 は χ²₂ の 95% 点（理想条件）。較正は負の対照・注入回収で行う。
"""
import csv, json
import numpy as np
from pathlib import Path
import dr4_fullcov_common as C0

HERE = Path(__file__).resolve().parent

def load_rows(name):
    # ローカル配置（dr4_data/）と GitHub 平置き配置の両対応（v82）
    path = HERE / "dr4_data" / name
    if not path.exists():
        path = HERE / name
    d = json.loads(path.read_text())
    body = json.loads(d["body"]) if isinstance(d.get("body"), str) else d["body"]
    return body["data"] if isinstance(body, dict) else body

nss = load_rows("nss_two_body_orbit_13.json")
rvs = load_rows("rvs_two_body_orbit_13.json")
corr = {}
with open(HERE / "dr4_correlations_13_2026-12-03.csv") as f:
    for row in csv.DictReader(f):
        vec = [float(x) for x in row["correlations"].strip("{}").split(",")]
        corr[(int(row["source_id"]), row["solution_type"])] = vec

PREF = ["Orbital", "AstroSpectroSB1", "OrbitalAlternative"]
published = json.loads((HERE / "rti_results_2026-12-03.json").read_text())["D2_mahalanobis_P_e"]

results = {}
for sid, num in sorted(C0.NUM.items(), key=lambda kv: kv[1]):
    cands = [r for r in nss if int(r["source_id"]) == sid
             and r.get("solution_type") in PREF]
    prim = min(cands, key=lambda r: PREF.index(r["solution_type"])) if cands else None
    rv = next((r for r in rvs if int(r["source_id"]) == sid), None)
    if prim is None or rv is None:
        continue
    order = C0.ORDERS[prim["solution_type"]]
    n = len(order)
    R = C0.build_R(corr[(sid, prim["solution_type"])], n)
    ip, ie = order.index("period"), order.index("eccentricity")
    rho = R[ip, ie]
    sp, se = float(prim["period_error"]), float(prim["eccentricity_error"])
    C_nss = np.array([[sp * sp, rho * sp * se], [rho * sp * se, se * se]])
    C_rvs = np.diag([float(rv["period_error"]) ** 2, float(rv["eccentricity_error"]) ** 2])
    d = np.array([float(prim["period"]) - float(rv["period"]),
                  float(prim["eccentricity"]) - float(rv["eccentricity"])])
    C = C_nss + C_rvs
    eig = np.linalg.eigvalsh(C)
    if eig.min() <= 0:
        raise ValueError(f"#{num}: covariance not positive definite (min eig {eig.min()})")
    cond = float(eig.max() / eig.min())
    D2 = float(d @ np.linalg.solve(C, d))
    # v81: 無次元化した相関行列による同値計算（ChatGPT v80 査読）。
    # D^2 = z^T R^{-1} z, z = d/sigma_total。正準の Ridge はこの R に適用する。
    sig = np.sqrt(np.diag(C))
    R = C / np.outer(sig, sig)
    z = d / sig
    D2_scaled = float(z @ np.linalg.solve(R, z))
    er = np.linalg.eigvalsh(R)
    if abs(D2 - D2_scaled) > 1e-9 * max(1.0, abs(D2)):
        raise ValueError(f"#{num}: scaled form disagrees: {D2} vs {D2_scaled}")
    # v82: Ridge は無次元化した相関行列 R に適用する（正準方式）。
    # eps = 1e-6 は rho -> ±1 の特異化への防御として選んだ最小桁で、
    # 現在の9件では D2 を 1e-6 以下しか動かさない（v80 で確認）。
    # Ridge 適用後の値は D2_ridge として別に保存し、正準 D2 は変更しない。
    EPS_RIDGE = 1e-6
    Rr = R + EPS_RIDGE * np.eye(2)
    dg = np.sqrt(np.diag(Rr))
    Rr = Rr / np.outer(dg, dg)
    D2_ridge = float(z @ np.linalg.solve(Rr, z))
    # v84: Gaia 公式既知問題（LIA 解は予備的軌道解に基づく場合がある）に
    # 対する公式の保守的整合性条件を、D2 とは別項目として記録する。
    # z は NSS 主解の誤差で割る（公式の定義どおり）。
    lia_zp = abs(float(rv["period"]) - float(prim["period"])) / float(prim["period_error"])
    lia_ze = abs(float(rv["eccentricity"]) - float(prim["eccentricity"])) / float(prim["eccentricity_error"])
    # v85/v87: 偏差方向。v85 で入れた phi は z（成分ごとの標準化）の
    # 角度で、相関を除いた意味での白色化ではなかった（ChatGPT v86-A
    # の指摘で訂正）。真の白色化は2通り記録する：
    #   w_chol = L^-1 z（R = L L^T、Cholesky。順序依存）
    #   w_sym  = R^-1/2 z（対称な逆平方根。固有分解経由）
    # 寄与率は D2 = z^T R^-1 z の成分別内訳 z_i (R^-1 z)_i / D2
    # （相関があると負にもなり得る。合計は1）。
    phi_unwhitened_deg = float(np.degrees(np.arctan2(z[1], z[0])))
    Lchol = np.linalg.cholesky(R)
    w_chol = np.linalg.solve(Lchol, z)
    phi_white_chol_deg = float(np.degrees(np.arctan2(w_chol[1], w_chol[0])))
    evals, evecs = np.linalg.eigh(R)
    Rinvhalf = (evecs / np.sqrt(evals)) @ evecs.T
    w_sym = Rinvhalf @ z
    phi_white_sym_deg = float(np.degrees(np.arctan2(w_sym[1], w_sym[0])))
    Rinv_z = np.linalg.solve(R, z)
    contrib = z * Rinv_z / D2_scaled
    results[num] = {"D2": D2, "D2_scaled": D2_scaled, "D2_ridge": D2_ridge,
                    "phi_unwhitened_deg_aux": phi_unwhitened_deg,
                    "phi_white_chol_deg_aux": phi_white_chol_deg,
                    "phi_white_sym_deg_aux": phi_white_sym_deg,
                    "contrib_share_period": float(contrib[0]),
                    "contrib_share_ecc": float(contrib[1]),
                    "selection": {"solution_type": prim["solution_type"],
                                  "solution_id": str(prim["solution_id"]),
                                  "n_candidates": len(cands),
                                  "rule": "PREF order Orbital > AstroSpectroSB1 > OrbitalAlternative"},
                    "official_lia_consistency": {
                        "criteria_applied": True,
                        "official_reference": "Gaia DR4 known issues (COSMOS); datamodel note on nss_two_body_orbit",
                        "reference_checked_date": "2026-12-04",
                        "rvs_table": "rvs_two_body_orbit",
                        "rvs_solution_class": "LIA (table-level classification; fetched rows carry no solution_type column)",
                        "period_ecc_consistency_checked": True,
                        "official_exclusion_list_match_status": "not_checked",
                        "period_z": lia_zp, "eccentricity_z": lia_ze,
                        "period_pass": bool(lia_zp < 3), "eccentricity_pass": bool(lia_ze < 3)},
                    "ridge_eps_on_correlation": EPS_RIDGE, "rho_P_e_NSS": float(rho),
                    "cov_min_eig": float(eig.min()), "cov_cond": cond,
                    "scaled_cond": float(er.max() / er.min()),
                    "published": published.get(str(num)),
                    "match": abs(D2 - published[str(num)]) < 5e-3 if str(num) in published else None}
    print(f"#{num}: D2={D2:.4f} (published {published.get(str(num))}) rho={rho:+.3f} cond={cond:.1f} match={results[num]['match']}")

(HERE / "rti_compute_results_2026-12-03.json").write_text(
    json.dumps(results, indent=1, ensure_ascii=False))
print("saved rti_compute_results_2026-12-03.json")
