"""完全共分散 MC の共通モジュール（2026-12-03、v65 で分離、v66 で強化）。

版履歴:
- v65 (2026-12-03): v1/v2 から共通部を分離。
- v66 (2026-12-03): load_nss の列数検査、固有値の停止条件と記録。
- v67 (2026-12-03): find_input の堅牢化、平坦配置シミュレーション。
- v68 (2026-12-03): 補正後行列の再検査（対角・対称性・固有値）。
- v102 (2026-12-05): run_mc が a0 <= 0 の抽選を除外するよう統一
  （除外数・有効抽選数・除外率を記録）。回帰：22区間すべて不変。

パラメータ順序・相関行列の復元・入力検査・MC 本体をここに一本化する。
v1／v2 は実行記録として凍結し、今後の実行は本モジュールを使う v3 から行う。
検証は assert ではなく明示的な ValueError で行う（最適化実行でも無効化されない）。

v66 の強化:
- load_nss で metadata の列数と各行の長さの一致を検査する。
- run_mc で共分散の最小固有値が許容を超えて負なら、黙ってクリップせず
  停止する。許容内のクリップは変更量（eig_clip_delta）を記録する。
"""
import csv, json, math
import numpy as np

NUM = {4373996966286538240: 1, 4370422312249022848: 2, 4375405814342089344: 3,
       4370723823251080832: 4, 4373686556112920192: 5, 4373465352415301632: 6,
       4374096880110414080: 7, 4373878115952155776: 8, 4370289481799067008: 9,
       4373814997114111744: 10, 4370722517581033088: 11, 4370246910083179136: 12,
       4375290679157690368: 13}

# 出典：DR4 予備データモデル草案（CU9, 2026-05-20, issue D rev 0）
ORDERS = {
    "Orbital": ["ra", "dec", "parallax", "pmra", "pmdec", "semi_major_axis",
                "arg_periastron", "pos_ascending_node", "inclination",
                "eccentricity", "period", "t_periastron"],
    "AstroSpectroSB1": ["ra", "dec", "parallax", "pmra", "pmdec",
                        "semi_major_axis", "arg_periastron",
                        "pos_ascending_node", "inclination",
                        "semi_amplitude_primary", "center_of_mass_velocity",
                        "eccentricity", "period", "t_periastron"],
    "OrbitalAlternative": ["ra", "dec", "parallax", "pmra", "pmdec",
                           "a_thiele_innes", "b_thiele_innes",
                           "f_thiele_innes", "g_thiele_innes", "eccentricity",
                           "period", "t_periastron", "semi_major_axis",
                           "arg_periastron", "pos_ascending_node",
                           "inclination", "astrometric_jitter"],
}


def build_R(vec, n):
    """列方向の上三角ベクトルから相関行列を復元し、妥当性を検査する。"""
    if len(vec) != n * (n - 1) // 2:
        raise ValueError(f"correlation length {len(vec)} != {n * (n - 1) // 2} for n={n}")
    if any((not math.isfinite(v)) or abs(v) > 1.0 for v in vec):
        raise ValueError("correlation value is NaN/Inf or out of [-1, 1]")
    R = np.eye(n)
    k = 0
    for j in range(1, n):
        for i in range(j):
            R[i, j] = R[j, i] = vec[k]
            k += 1
    if not np.allclose(R, R.T):
        raise ValueError("reconstructed R is not symmetric")
    if not np.allclose(np.diag(R), 1.0):
        raise ValueError("reconstructed R diagonal is not 1")
    return R


def a0_of(A, B, F, G):
    S = A * A + B * B + F * F + G * G
    D = A * G - B * F
    return math.sqrt((S + math.sqrt(max(S * S - 4 * D * D, 0.0))) / 2.0)


def load_nss(path):
    d = json.load(open(path))
    body = d["body"] if isinstance(d, dict) and "body" in d else d
    if isinstance(body, str):
        body = json.loads(body)
    cols = [c["name"] for c in body["metadata"]]
    out = []
    for r in body["data"]:
        if isinstance(r, list):
            if len(r) != len(cols):
                raise ValueError(f"row length {len(r)} != metadata columns {len(cols)}")
            out.append(dict(zip(cols, r)))
        else:
            out.append(r)
    return out


def load_corr(path):
    out = {}
    for r in csv.DictReader(open(path)):
        key = (str(r["source_id"]), r["solution_type"])
        if key in out:
            raise ValueError(f"duplicate correlation row: {key}")
        vec = [float(x) for x in r["correlations"].strip("{}").split(",") if x.strip() != ""]
        bits = bin(int(r["bit_index"])).count("1")
        if len(vec) != (bits - 1) * (bits - 2) // 2:
            raise ValueError(f"{key}: bit_index bits={bits} inconsistent with {len(vec)} values")
        if any((not math.isfinite(v)) or abs(v) > 1.0 for v in vec):
            raise ValueError(f"{key}: correlation value NaN/Inf or out of range")
        out[key] = vec
    return out


def crosscheck_keys(rows, corr):
    """NSS の全解キーと相関 CSV のキーの集合が完全一致することを確認する。"""
    expected = {(str(r["source_id"]), r["solution_type"]) for r in rows}
    actual = set(corr.keys())
    missing, extra = expected - actual, actual - expected
    if missing or extra:
        raise ValueError({"missing": sorted(missing), "extra": sorted(extra)})
    return {"n_solutions": len(expected), "n_corr_rows": len(actual), "match": True}


def run_mc(prim, R, seed, n_draws=200000):
    """f 関連 3 変数（a0・視差・周期）の完全共分散 MC。

    固有値の監査は無次元の相関行列（3x3 部分）で行う。許容を超える
    負固有値は停止し、丸め程度の負値は補正量を記録する。
    """
    names = ORDERS[prim["solution_type"]]
    ix = [names.index("semi_major_axis"), names.index("parallax"), names.index("period")]
    sub = R[np.ix_(ix, ix)]
    mu = np.array([prim["semi_major_axis"], prim["parallax"], prim["period"]], float)
    sd = np.array([prim["semi_major_axis_error"], prim["parallax_error"], prim["period_error"]], float)
    if any((not math.isfinite(x)) for x in list(mu) + list(sd)):
        raise ValueError("non-finite input to MC")
    if any(x <= 0 for x in sd):
        raise ValueError(f"non-positive error value in MC input: {sd}")
    if any(x <= 0 for x in mu):
        raise ValueError(f"non-positive mean value in MC input: {mu}")
    # 無次元監査：3x3 相関行列の固有値
    w_sub = np.linalg.eigvalsh(sub)
    min_eig_sub = float(w_sub.min())
    sub_clip_delta = 0.0
    min_eig_sub_after = min_eig_sub
    corr_change_norm = 0.0
    if min_eig_sub < 0:
        if min_eig_sub < -1e-9:
            raise ValueError(
                f"3x3 correlation min eigenvalue {min_eig_sub:.3e} is negative beyond "
                "tolerance; refusing to proceed")
        w2, V2 = np.linalg.eigh(sub)
        sub_clip_delta = float(-w2.min())
        sub_f = (V2 * np.clip(w2, 0.0, None)) @ V2.T
        dg = np.sqrt(np.outer(np.diag(sub_f), np.diag(sub_f)))
        sub_new = sub_f / dg
        # 補正後の再検査（v68）：対角・対称性・最小固有値を再確認して記録する
        if not np.allclose(np.diag(sub_new), 1.0, atol=1e-12):
            raise ValueError("corrected correlation diagonal is not 1")
        if not np.allclose(sub_new, sub_new.T, atol=1e-12):
            raise ValueError("corrected correlation is not symmetric")
        min_eig_sub_after = float(np.linalg.eigvalsh(sub_new).min())
        if min_eig_sub_after < -1e-9:
            raise ValueError("corrected correlation still has negative eigenvalue beyond tolerance")
        corr_change_norm = float(np.linalg.norm(sub_new - sub))
        sub = sub_new
    cov = np.outer(sd, sd) * sub
    rng = np.random.default_rng(seed)
    X = rng.multivariate_normal(mu, cov, size=n_draws)
    n_plx_floor = int((X[:, 1] <= 0.05).sum())
    n_per_floor = int((X[:, 2] <= 1.0).sum())
    a0_all = X[:, 0]
    n_a0_nonpositive = int((a0_all <= 0).sum())
    # a0 <= 0 draws are unphysical and are excluded (unified policy,
    # v101-A, 2026-12-05; previously they were counted but kept).
    # With n_a0_nonpositive == 0 the results are unchanged.
    keep = a0_all > 0
    n_eff = int(keep.sum())
    rate = float(n_a0_nonpositive / n_draws)
    # Pre-registered MC guard (fixed 2026-12-05, v102-A; wired into
    # the computation in v103-A): rate > 1% -> warning; rate > 10%
    # or n_effective < 100,000 (absolute floor, independent of the
    # requested draw count) -> hold, no interval is reported.
    mc_status, hold_reason = "ok", None
    if n_eff == 0:
        mc_status, hold_reason = "hold", "all draws excluded (a0 <= 0)"
    elif rate > 0.10:
        mc_status, hold_reason = "hold", \
            f"a0 exclusion rate {rate:.3f} > 0.10"
    elif n_eff < 100000:
        mc_status, hold_reason = "hold", \
            f"n_effective {n_eff} < 100000 (pre-registered floor)"
    elif rate > 0.01:
        mc_status = "warning"
    base = {"n_parallax_floor": n_plx_floor, "n_period_floor": n_per_floor,
            "n_a0_excluded": n_a0_nonpositive,
            "n_requested": int(n_draws), "n_effective": n_eff,
            "n_excluded": n_a0_nonpositive,
            "exclusion_rate": rate, "a0_exclusion_rate": rate,
            "mc_status": mc_status, "hold_reason": hold_reason,
            "eig_clipped_3x3": bool(sub_clip_delta > 0),
            "eig_clip_delta": sub_clip_delta,
            "min_eig_3x3": min_eig_sub, "min_eig_3x3_after": min_eig_sub_after,
            "corr_change_norm": corr_change_norm,
            "n_a0_nonpositive": n_a0_nonpositive,
            "corr_a0_plx": float(sub[0, 1]), "corr_a0_P": float(sub[0, 2]),
            "corr_plx_P": float(sub[1, 2])}
    if mc_status == "hold":
        base.update({"f95_joint": None, "f_median": None})
        return base
    X = X[keep]
    a0 = X[:, 0]
    plx = np.clip(X[:, 1], 0.05, None)
    per = np.clip(X[:, 2], 1.0, None) / 365.25
    f = (a0 / plx) ** 3 / per ** 2
    lo, hi = np.percentile(f, [2.5, 97.5])
    base.update({"f95_joint": [float(lo), float(hi)],
                 "f_median": float(np.median(f))})
    return base
