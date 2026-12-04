#!/usr/bin/env python3
"""All-sky scan stage-0 run: apply the fixed counting and selection
rules (allsky_stage0_rules.md) to the 13-object data in hand and
verify the loader reproduces the established primary solutions.

Inputs : nss_two_body_orbit_13.json, rvs_two_body_orbit_13.json
         (ARI dict-row format, as fetched 2026-12-02/03)
         dr4_inputs_results_2026-12-03.json (established primaries)
Output : allsky_stage0_run_2026-12-04.json
"""
import json
from collections import Counter

PREF = ["Orbital", "AstroSpectroSB1", "OrbitalAlternative"]


def load_rows(path):
    d = json.load(open(path))
    body = d["body"]
    return body["data"], [m["name"] for m in body["metadata"]]


def f_phot_proxy(row):
    a_pc = row["semi_major_axis"] / row["parallax"]  # AU
    p_yr = row["period"] / 365.25
    return a_pc ** 3 / p_yr ** 2


def main():
    nss, nss_cols = load_rows("nss_two_body_orbit_13.json")
    rvs, rvs_cols = load_rows("rvs_two_body_orbit_13.json")
    out = {
        "counting": {
            "nss": {
                "n_solution_rows": len(nss),
                "n_unique_source_id": len({str(r["source_id"]) for r in nss}),
                "by_solution_type": dict(Counter(r["solution_type"] for r in nss)),
                "n_columns_fetched": len(nss_cols),
                "correlations_fetched": "correlations" in nss_cols,
                "bit_index_fetched": "bit_index" in nss_cols,
            },
            "rvs": {
                "n_solution_rows": len(rvs),
                "n_unique_source_id": len({str(r["source_id"]) for r in rvs}),
                "n_columns_fetched": len(rvs_cols),
                "correlations_fetched": "correlations" in rvs_cols,
                "bit_index_fetched": "bit_index" in rvs_cols,
            },
        }
    }
    # primary selection per fixed preference order
    by_src = {}
    for r in nss:
        by_src.setdefault(str(r["source_id"]), []).append(r)
    primaries = {}
    for src, rows in by_src.items():
        rows.sort(key=lambda r: PREF.index(r["solution_type"])
                  if r["solution_type"] in PREF else 99)
        primaries[src] = rows[0]
    # established primaries from the DR4 judging inputs
    est = json.load(open("dr4_inputs_results_2026-12-03.json"))
    est_by_src = {}
    def walk(x):
        if isinstance(x, dict):
            if "source_id" in x and "period" in x:
                est_by_src[str(x["source_id"])] = x
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(est)
    checks = []
    for src, p in sorted(primaries.items()):
        row = {"source_id": src, "solution_type": p["solution_type"],
               "period": p["period"], "eccentricity": p["eccentricity"],
               "f_phot_proxy": f_phot_proxy(p)}
        e = est_by_src.get(src)
        if e:
            row["period_matches_established"] = abs(e["period"] - p["period"]) < 1e-9
        checks.append(row)
    out["primaries"] = checks
    bh1 = next(c for c in checks if c["source_id"] == "4373465352415301632")
    out["bh1_check"] = {
        "f_phot_proxy": bh1["f_phot_proxy"],
        "established_plugin_f": 8.7219303,
        "agrees": abs(bh1["f_phot_proxy"] - 8.7219303) < 1e-4,
    }
    out["all_periods_match"] = all(
        c.get("period_matches_established", True) for c in checks)
    json.dump(out, open("allsky_stage0_run_2026-12-04.json", "w"),
              indent=1, ensure_ascii=False)
    print(json.dumps(out["counting"], indent=1, ensure_ascii=False))
    print("BH1:", out["bh1_check"])
    print("all periods match established:", out["all_periods_match"])


if __name__ == "__main__":
    main()
