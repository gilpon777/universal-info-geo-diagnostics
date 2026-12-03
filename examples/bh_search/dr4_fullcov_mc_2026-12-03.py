"""DR4 完全共分散 MC（2026-12-03、下書き・未共有）。

v62 の残件「bit_index 順序の確定と完全共分散 MC」のうち、TAP を使わず
既取得データだけで進められる部分を実施した。

## 順序の確定（出典：手元の DR4 予備データモデル草案）

出典ファイル: ~/workspace/bh_search/dr4_draft/gaia-dr4-prerelease-draft-data-model.pdf
（CU9, 2026-05-20, issue D rev 0。表紙に「draft only: the final published
catalogue data model is subject to change」とある予備版であることに注意。
最終版との差異が残る可能性は、以下の検証で補っている）

- Orbital（12 パラメータ、bit_index 8191、相関 66 個）:
  [ra, dec, parallax, pmra, pmdec, semi_major_axis, arg_periastron,
   pos_ascending_node, inclination, eccentricity, period, t_periastron]
  （同書 p.817 の表。bbox で列位置を読み取った）
- AstroSpectroSB1（14 パラメータ、bit_index 32767、相関 91 個）:
  [ra, dec, parallax, pmra, pmdec, semi_major_axis, arg_periastron,
   pos_ascending_node, inclination, semi_amplitude_primary,
   center_of_mass_velocity, eccentricity, period, t_periastron]
  （同書 p.814 の表）
- OrbitalAlternative（17 パラメータ、bit_index 262143、相関 136 個）:
  箇条書きで明示されている順序
  [ra, dec, parallax, pmra, pmdec, a_thiele_innes, b_thiele_innes,
   f_thiele_innes, g_thiele_innes, eccentricity, period, t_periastron,
   semi_major_axis, arg_periastron, pos_ascending_node, inclination,
   astrometric_jitter]（同書 p.817-818）

## 順序の検証（3 重）

1. 部分型の F パターンが物理と一致:
   Orbital Circular（8155）は arg_periastron と eccentricity が F
   （円軌道では e=0 固定・ω 未定義）、Faceon（8167）は
   pos_ascending_node と inclination が F（正面視では i≈0・Ω 未定義）。
   AstroSpectroSB1 Circular（32635）も同じ 2 列が F。
2. Alternative 行の TI→a0 誤差伝播テスト（v62 で計画されたもの）:
   3 行すべてで、TI 共分散から伝播した sigma(a0) が公表の
   semi_major_axis_error と ratio 1.000 で一致し、TI から再構成した
   a0 も公表値と 0.0000 で一致。相関ベクトルの詰め方
   （列方向の上三角）と Alternative の順序が正しいことを示す。
3. 復元した相関行列 R は全行で正定値（最小固有値 +4.0e-05〜+1.6e-02）。
   固有値の床打ち修正は不要だった。

## 方法

DR4 の Orbital / AstroSpectroSB1 行では semi_major_axis が直接の
フィット量であり、Thiele-Innes 再構成は不要（BH1 の Orbital 行では
TI 係数が空）。質量関数 f = (a0/ϖ)^3 / (P/365.25)^2 に入るのは
a0・ϖ・P の 3 量だけなので、その 3×3 部分相関行列（多変量正規分布の
周辺分布として厳密）で 200,000 回の同時サンプリングを行った。
ra/dec/pmra/pmdec の誤差は f には入らないため不要。
seed 20261203 と seed 777 で再現性を確認（BH1 は [7.14, 10.53] で一致）。

## 結果

dr4_fullcov_mc_2026-12-03.json を参照。凍結規則 v4 に共分散区間を
入れて判定を回し直しても、11 件すべてのラベルは不変
（BH1 は BH候補のまま、M2 下限 8.47→8.46）。
#2 は a0–P 相関 +0.974 のため区間が [0.078, 0.093] → [0.082, 0.088] と
狭まったが、非支持の結論は変わらない。

## 残件（この下書きでは未実施）

- DISTINCT source_id / solution_id の集計（TAP が必要）
- TGE・加速度解（#5・#10）の再取得（TAP が必要）
- 光心補正の実装（119 件・27 件は補正前の探索指標のまま）
- この結果の二人への共有（返信 v63）は本人の承認後に行うこと。
  このファイル群は GitHub・Drive へ上げていない。
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 200000
SEED = 20261203

NUM = {4373996966286538240: 1, 4370422312249022848: 2, 4375405814342089344: 3,
       4370723823251080832: 4, 4373686556112920192: 5, 4373465352415301632: 6,
       4374096880110414080: 7, 4373878115952155776: 8, 4370289481799067008: 9,
       4373814997114111744: 10, 4370722517581033088: 11, 4370246910083179136: 12,
       4375290679157690368: 13}

ORDERS = {
    "Orbital": ["ra", "dec", "parallax", "pmra", "pmdec", "semi_major_axis",
                "arg_periastron", "pos_ascending_node", "inclination",
                "eccentricity", "period", "t_periastron"],
    "AstroSpectroSB1": ["ra", "dec", "parallax", "pmra", "pmdec",
                        "semi_major_axis", "arg_periastron",
                        "pos_ascending_node", "inclination",
                        "semi_amplitude_primary", "center_of_mass_velocity",
                        "eccentricity", "period", "t_periastron"],
    # 検証用（TI→a0 伝播テスト）
    "OrbitalAlternative": ["ra", "dec", "parallax", "pmra", "pmdec",
                           "a_thiele_innes", "b_thiele_innes",
                           "f_thiele_innes", "g_thiele_innes", "eccentricity",
                           "period", "t_periastron", "semi_major_axis",
                           "arg_periastron", "pos_ascending_node",
                           "inclination", "astrometric_jitter"],
}


def build_R(vec, n):
    """列方向の上三角ベクトルから相関行列を復元する。"""
    R = np.eye(n)
    k = 0
    for j in range(1, n):
        for i in range(j):
            R[i, j] = R[j, i] = vec[k]
            k += 1
    assert k == len(vec), (k, len(vec))
    return R


def a0_of(A, B, F, G):
    S = A * A + B * B + F * F + G * G
    D = A * G - B * F
    return math.sqrt((S + math.sqrt(max(S * S - 4 * D * D, 0.0))) / 2.0)


def load_nss():
    d = json.load(open(HERE / "dr4_data" / "nss_two_body_orbit_13.json"))
    cols = [c["name"] for c in d["body"]["metadata"]]
    return [dict(zip(cols, r)) if isinstance(r, list) else r
            for r in d["body"]["data"]]


def load_corr():
    out = {}
    for r in csv.DictReader(open(HERE / "dr4_correlations_13_2026-12-03.csv")):
        out[(str(r["source_id"]), r["solution_type"])] = [
            float(x) for x in r["correlations"].strip("{}").split(",")
            if x.strip() != ""]
    return out


def validate_alternative(rows, corr):
    """TI 共分散から sigma(a0) を伝播し、公表の semi_major_axis_error と照合する。"""
    out = {}
    for rec in rows:
        if rec["solution_type"] != "OrbitalAlternative":
            continue
        sid = str(rec["source_id"])
        names = ORDERS["OrbitalAlternative"]
        R = build_R(corr[(sid, "OrbitalAlternative")], 17)
        sd = np.array([rec.get(p + "_error") or 0.0 for p in names], float)
        cov = np.outer(sd, sd) * R
        idx = [5, 6, 7, 8]
        sub = cov[np.ix_(idx, idx)]
        x0 = np.array([rec[p] for p in
                       ["a_thiele_innes", "b_thiele_innes",
                        "f_thiele_innes", "g_thiele_innes"]], float)
        g = np.zeros(4)
        for i in range(4):
            xp, xm = x0.copy(), x0.copy()
            xp[i] += 1e-4
            xm[i] -= 1e-4
            g[i] = (a0_of(*xp) - a0_of(*xm)) / 2e-4
        sig = math.sqrt(float(g @ sub @ g))
        out[sid] = {"a0_ti": float(a0_of(*x0)), "sigma_a0_propagated": float(sig),
                    "a0_published": float(rec["semi_major_axis"]),
                    "sigma_a0_published": float(rec["semi_major_axis_error"]),
                    "ratio": float(sig / rec["semi_major_axis_error"]),
                    "min_eig_R": float(np.linalg.eigvalsh(R).min())}
    return out


def main():
    rows = load_nss()
    corr = load_corr()
    v2 = json.load(open(HERE / "dr4_inputs_results_2026-12-03_v2.json"))
    validation = validate_alternative(rows, corr)
    for sid, v in validation.items():
        print(f"Alternative {sid}: a0(TI)={v['a0_ti']:.4f} "
              f"sigma_prop={v['sigma_a0_propagated']:.4f} "
              f"published={v['a0_published']:.4f} +- {v['sigma_a0_published']:.4f} "
              f"ratio={v['ratio']:.3f}")
    rng = np.random.default_rng(SEED)
    out = {"validation_alternative_ti": validation, "results": {}}
    for sid, num in sorted(NUM.items(), key=lambda kv: kv[1]):
        if num in (5, 10):
            out["results"][num] = {"note": "no primary orbit; acceleration pending"}
            continue
        sols = [r for r in rows if r["source_id"] == sid]
        prim = (next((s for s in sols if s["solution_type"] == "Orbital"), None)
                or next((s for s in sols
                         if s["solution_type"] == "AstroSpectroSB1"), None))
        typ = prim["solution_type"]
        names = ORDERS[typ]
        R = build_R(corr[(str(sid), typ)], len(names))
        ix = [names.index("semi_major_axis"), names.index("parallax"),
              names.index("period")]
        sub = R[np.ix_(ix, ix)]
        mu = np.array([prim["semi_major_axis"], prim["parallax"],
                       prim["period"]], float)
        sd = np.array([prim["semi_major_axis_error"], prim["parallax_error"],
                       prim["period_error"]], float)
        cov = np.outer(sd, sd) * sub
        w, V = np.linalg.eigh(cov)
        clipped = bool(w.min() < 0)
        w = np.clip(w, 1e-12, None)
        z = rng.standard_normal((N, 3))
        X = mu + (z * np.sqrt(w)) @ V.T
        a0 = X[:, 0]
        plx = np.clip(X[:, 1], 0.05, None)
        per = np.clip(X[:, 2], 1.0, None) / 365.25
        f = (a0 / plx) ** 3 / per ** 2
        f95 = [float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))]
        ind = v2["provenance"][str(num)].get("f95_MC")
        print(f"#{num:2d} {typ:16s} minEigR={np.linalg.eigvalsh(R).min():+.2e} "
              f"corr(a0,plx)={sub[0, 1]:+.3f} corr(a0,P)={sub[0, 2]:+.3f} "
              f"corr(plx,P)={sub[1, 2]:+.3f} | f med={np.median(f):.4f} "
              f"joint95=[{f95[0]:.4f},{f95[1]:.4f}] indep95={ind} "
              f"clipped={clipped}")
        out["results"][num] = {
            "solution_type": typ, "bit_index": int(prim["bit_index"]),
            "min_eig_R": float(np.linalg.eigvalsh(R).min()),
            "min_eig_3x3": float(np.linalg.eigvalsh(sub).min()),
            "corr_a0_plx": float(sub[0, 1]), "corr_a0_P": float(sub[0, 2]),
            "corr_plx_P": float(sub[1, 2]),
            "f_median": float(np.median(f)), "f95_joint": f95,
            "f95_independent": ind, "n_draws": N, "seed": SEED,
            "eig_clipped": clipped}
    json.dump(out, open(HERE / "dr4_fullcov_mc_2026-12-03.json", "w"),
              indent=2, ensure_ascii=False)
    print("saved dr4_fullcov_mc_2026-12-03.json")


if __name__ == "__main__":
    main()
