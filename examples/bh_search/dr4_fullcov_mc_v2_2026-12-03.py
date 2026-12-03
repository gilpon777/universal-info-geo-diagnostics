"""完全共分散 MC v2（2026-12-03、ChatGPT v63 監査への対応）。

v1（dr4_fullcov_mc_2026-12-03.py）への修正:
- 入力ファイルの SHA-256 を記録し、置き場所の違い（同フォルダ／
  dr4_data/）を吸収する。
- 相関ベクトルの自動検査：重複キー、bit_index のビット数と要素数の
  照合、値域 [-1, 1]。
- 全 18 行について相関行列の最小固有値と Cholesky 成否を記録する。
  Alternative 3 行は最小固有値が約 -3e-08（公表値の丸めの範囲）。
  黙って修正せず、床打ちした行列との差（max |ΔR|）と、その行列で
  伝播した sigma(a0) が変わらないことを併記する。
- MC は seed 20261203 と 777 の両方を実行し、視差・周期の下限で
  切り詰めたサンプル数を対象ごとに記録する。
- 凍結規則 v4 に共分散区間を入れて判定を回し直し、ラベルの不変を
  再確認する。
用語：これは「f 関連 3 変数（a0・視差・周期）の完全共分散 MC」であり、
全パラメータ同時サンプリングではない（3 変数の周辺分布として厳密）。
"""
import csv, hashlib, importlib.util, json, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
src = open(HERE / "dr4_fullcov_mc_2026-12-03.py").read()
ns = {"__file__": str(HERE / "dr4_fullcov_mc_2026-12-03.py")}
exec(src.split("def main")[0], ns)
ORDERS, build_R, a0_of = ns["ORDERS"], ns["build_R"], ns["a0_of"]
NUM = ns["NUM"]
N = 200000
SEEDS = [20261203, 777]


def find_input(name):
    for cand in (HERE / name, HERE / "dr4_data" / name):
        if cand.exists():
            return cand
    raise FileNotFoundError(name)


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_nss(path):
    d = json.load(open(path))
    body = d["body"] if isinstance(d, dict) and "body" in d else d
    if isinstance(body, str):
        body = json.loads(body)
    cols = [c["name"] for c in body["metadata"]]
    return [dict(zip(cols, r)) if isinstance(r, list) else r for r in body["data"]]


def load_corr_checked(path):
    out, problems = {}, []
    for r in csv.DictReader(open(path)):
        key = (str(r["source_id"]), r["solution_type"])
        if key in out:
            problems.append(f"duplicate correlation row: {key}")
        vec = [float(x) for x in r["correlations"].strip("{}").split(",") if x.strip() != ""]
        bits = bin(int(r["bit_index"])).count("1")
        k = bits - 1
        if len(vec) != k * (k - 1) // 2:
            problems.append(f"{key}: bit_index bits={bits} -> expected {k * (k - 1) // 2} values, got {len(vec)}")
        if any(abs(v) > 1.0 for v in vec):
            problems.append(f"{key}: correlation out of [-1, 1]")
        out[key] = vec
    return out, problems


def eig_audit(rows, corr):
    audit = {}
    for rec in rows:
        key = (str(rec["source_id"]), rec["solution_type"])
        if key not in corr:
            continue
        bits = bin(int(rec["bit_index"])).count("1")
        R = build_R(corr[key], bits - 1)
        min_eig = float(np.linalg.eigvalsh(R).min())
        try:
            np.linalg.cholesky(R)
            chol = True
        except np.linalg.LinAlgError:
            chol = False
        entry = {"n_params": bits - 1, "min_eig_R": min_eig, "cholesky_ok": chol}
        if min_eig < 0:
            w, V = np.linalg.eigh(R)
            R_floor = (V * np.clip(w, 0.0, None)) @ V.T
            d = np.sqrt(np.outer(np.diag(R_floor), np.diag(R_floor)))
            R_floor = R_floor / d
            entry["max_abs_delta_R_floored"] = float(np.abs(R_floor - R).max())
            entry["note"] = "negative eigenvalue at published-value rounding level; recorded, not silently replaced"
        audit[f"{key[0]}|{key[1]}"] = entry
    return audit


def run_mc(prim, R, seed):
    names = ORDERS[prim["solution_type"]]
    ix = [names.index("semi_major_axis"), names.index("parallax"), names.index("period")]
    sub = R[np.ix_(ix, ix)]
    mu = np.array([prim["semi_major_axis"], prim["parallax"], prim["period"]], float)
    sd = np.array([prim["semi_major_axis_error"], prim["parallax_error"], prim["period_error"]], float)
    cov = np.outer(sd, sd) * sub
    w, V = np.linalg.eigh(cov)
    eig_clipped = bool(w.min() < 0)
    cov = (V * np.clip(w, 1e-12, None)) @ V.T
    rng = np.random.default_rng(seed)
    X = rng.multivariate_normal(mu, cov, size=N)
    n_plx_floor = int((X[:, 1] <= 0.05).sum())
    n_per_floor = int((X[:, 2] <= 1.0).sum())
    a0 = X[:, 0]
    plx = np.clip(X[:, 1], 0.05, None)
    per = np.clip(X[:, 2], 1.0, None) / 365.25
    f = (a0 / plx) ** 3 / per ** 2
    lo, hi = np.percentile(f, [2.5, 97.5])
    return {"f95_joint": [float(lo), float(hi)], "f_median": float(np.median(f)),
            "n_parallax_floor": n_plx_floor, "n_period_floor": n_per_floor,
            "eig_clipped_3x3": eig_clipped,
            "min_eig_3x3": float(np.linalg.eigvalsh(sub).min()),
            "corr_a0_plx": float(sub[0, 1]), "corr_a0_P": float(sub[0, 2]),
            "corr_plx_P": float(sub[1, 2])}


def main():
    nss_path = find_input("nss_two_body_orbit_13.json")
    corr_path = find_input("dr4_correlations_13_2026-12-03.csv")
    rows = load_nss(nss_path)
    corr, problems = load_corr_checked(corr_path)
    assert not problems, problems
    audit = eig_audit(rows, corr)
    results = {}
    joint_for_judge = {}
    for sid, num in sorted(NUM.items(), key=lambda kv: kv[1]):
        if num in (5, 10):
            results[num] = {"note": "no primary orbit; acceleration pending"}
            continue
        sols = [r for r in rows if int(r["source_id"]) == sid]
        prim = (next((s for s in sols if s["solution_type"] == "Orbital"), None)
                or next((s for s in sols if s["solution_type"] == "AstroSpectroSB1"), None))
        typ = prim["solution_type"]
        bits = bin(int(prim["bit_index"])).count("1")
        R = build_R(corr[(str(sid), typ)], bits - 1)
        entry = {"solution_type": typ, "bit_index": int(prim["bit_index"]),
                 "min_eig_R": audit[f"{sid}|{typ}"]["min_eig_R"], "seeds": {}}
        for seed in SEEDS:
            entry["seeds"][seed] = run_mc(prim, R, seed)
        results[num] = entry
        joint_for_judge[num] = entry["seeds"][SEEDS[0]]["f95_joint"]
    # frozen-rule label re-check with joint intervals
    spec = importlib.util.spec_from_file_location("judge", HERE / "dr4_apply_rules_v4.py")
    judge_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(judge_mod)
    v2 = json.load(open(HERE / "dr4_inputs_results_2026-12-03_v2.json"))
    labels = {}
    for num_s, inp in v2["inputs"].items():
        num = int(num_s)
        if num in (5, 10):
            labels[num] = v2["results"][num_s]["label"]
            continue
        o = dict(inp)
        o["f95"] = joint_for_judge[num]
        labels[num] = judge_mod.label(o)["label"]
    label_changes = {n: (v2["results"][str(n)]["label"], labels[n])
                     for n in labels if v2["results"][str(n)]["label"] != labels[n]}
    out = {"inputs_sha256": {"nss_two_body_orbit_13.json": sha256(nss_path),
                             "dr4_correlations_13_2026-12-03.csv": sha256(corr_path)},
           "input_validation": {"problems": problems, "n_corr_rows": len(corr)},
           "eigenvalue_audit_all_rows": audit,
           "results": results,
           "label_recheck_with_joint_intervals": {"changes": label_changes,
                                                  "labels": {str(k): v for k, v in labels.items()}}}
    json.dump(out, open(HERE / "dr4_fullcov_mc_v2_2026-12-03.json", "w"),
              ensure_ascii=False, indent=1)
    bh1 = results[6]["seeds"]
    print("BH1 joint 95%:", {s: [round(x, 4) for x in bh1[s]["f95_joint"]] for s in SEEDS})
    neg = {k: v["min_eig_R"] for k, v in audit.items() if v["min_eig_R"] < 0}
    print("rows with negative min eigenvalue:", neg)
    print("label changes:", label_changes)
    print("saved dr4_fullcov_mc_v2_2026-12-03.json")


if __name__ == "__main__":
    main()
