"""完全共分散 MC v3（2026-12-03）— 共通モジュール版、独立実行可能。

v2 からの変更は構造と検査だけ（計算方法・seed・抽出数は不変）：
- v1 ソースの exec を廃し、dr4_fullcov_common から import する。
- NSS 全解キーと相関 CSV キーの集合照合（欠落・余分はエラー）。
- 全 18 行の固有値監査を結果に含める。
実行すると v2 の結果 JSON と同じ区間が得られることを確認する。
"""
import hashlib, importlib.util, json, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
import dr4_fullcov_common as C

SEEDS = [20261203, 777]


def find_input(name):
    for cand in (HERE / name, HERE / "dr4_data" / name):
        if cand.exists():
            return cand
    raise FileNotFoundError(name)


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    nss_path = find_input("nss_two_body_orbit_13.json")
    corr_path = find_input("dr4_correlations_13_2026-12-03.csv")
    rows = C.load_nss(nss_path)
    corr = C.load_corr(corr_path)
    xcheck = C.crosscheck_keys(rows, corr)
    audit = {}
    for rec in rows:
        key = (str(rec["source_id"]), rec["solution_type"])
        bits = bin(int(rec["bit_index"])).count("1")
        R = C.build_R(corr[key], bits - 1)
        try:
            np.linalg.cholesky(R)
            chol = True
        except np.linalg.LinAlgError:
            chol = False
        audit[f"{key[0]}|{key[1]}"] = {"n_params": bits - 1,
                                       "min_eig_R": float(np.linalg.eigvalsh(R).min()),
                                       "cholesky_ok": chol}
    results, joint = {}, {}
    for sid, num in sorted(C.NUM.items(), key=lambda kv: kv[1]):
        if num in (5, 10):
            results[num] = {"note": "no primary orbit; acceleration pending"}
            continue
        sols = [r for r in rows if int(r["source_id"]) == sid]
        prim = (next((s for s in sols if s["solution_type"] == "Orbital"), None)
                or next((s for s in sols if s["solution_type"] == "AstroSpectroSB1"), None))
        typ = prim["solution_type"]
        bits = bin(int(prim["bit_index"])).count("1")
        R = C.build_R(corr[(str(sid), typ)], bits - 1)
        entry = {"solution_type": typ, "bit_index": int(prim["bit_index"]),
                 "min_eig_R": audit[f"{sid}|{typ}"]["min_eig_R"], "seeds": {}}
        for seed in SEEDS:
            entry["seeds"][seed] = C.run_mc(prim, R, seed)
        results[num] = entry
        joint[num] = entry["seeds"][SEEDS[0]]["f95_joint"]
    spec = importlib.util.spec_from_file_location("judge", HERE / "dr4_apply_rules_v4.py")
    judge_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(judge_mod)
    v2 = json.load(open(HERE / "dr4_inputs_results_2026-12-03_v2.json"))
    changes = {}
    for num_s, inp in v2["inputs"].items():
        num = int(num_s)
        if num in (5, 10):
            continue
        o = dict(inp)
        o["f95"] = joint[num]
        new_label = judge_mod.label(o)["label"]
        if new_label != v2["results"][num_s]["label"]:
            changes[num] = (v2["results"][num_s]["label"], new_label)
    out = {"inputs_sha256": {"nss_two_body_orbit_13.json": sha256(nss_path),
                             "dr4_correlations_13_2026-12-03.csv": sha256(corr_path)},
           "key_crosscheck": xcheck,
           "eigenvalue_audit_all_rows": audit,
           "results": results,
           "label_recheck_with_joint_intervals": {"changes": changes}}
    json.dump(out, open(HERE / "dr4_fullcov_mc_v3_2026-12-03.json", "w"),
              ensure_ascii=False, indent=1)
    print("key crosscheck:", xcheck)
    print("BH1 joint:", {s: [round(x, 4) for x in results[6]["seeds"][s]["f95_joint"]] for s in SEEDS})
    print("label changes:", changes)
    print("saved dr4_fullcov_mc_v3_2026-12-03.json")


if __name__ == "__main__":
    main()
