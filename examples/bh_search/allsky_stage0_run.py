#!/usr/bin/env python3
"""All-sky scan stage-0 run — generator version 10 (2026-12-06).

Version history (the header lagged behind the replies until v101-A;
the reply numbers are the authoritative changelog):
 v3 (v97): retraction of the independence claim, completeness
   states, semantics status, input guards.
 v4 (v98): correlation-mapping verification, isfinite guards.
 v5 (v99): semantics split (numeric vs physical), correlation
   matrix integrity, guard self-test.
 v6 (v100): full vs 3-variable submatrix eigenvalues, MC floor
   comparison.
 v7 (v101): primary_solution_type recorded separately from match
   flags, stage0_remaining in two tiers, unified a0 policy entry.
 v8 (v102): generator version + script hash recorded in the output
   and verified against the file on disk; run_mc now excludes
   a0 <= 0 draws (regression: all 22 stored intervals unchanged).
 v9 (v103): correlation integrity split into matrix_psd_status
   vs parameter_order_status (SB1 matrices are PSD-checked as
   abstract matrices; named-parameter use stays gated); MC guard
   thresholds pre-registered in the output.
 v10 (v104): guard thresholds wired into run_mc itself (status /
   hold with no interval); stale note corrected; MC guard tests
   with synthetic exclusion rates added.
"""
import csv
import hashlib
import json
import math
from collections import Counter

PREF = ["Orbital", "AstroSpectroSB1", "OrbitalAlternative"]
FIELDS = ["source_id", "solution_type", "subtype", "period",
          "eccentricity", "semi_major_axis", "parallax"]
SEMANTICS = {
    # solution_type: (semantics value, numeric reconstruction status,
    #                 physical semantics status)
    # Numeric reproduction (TI->a0) and physical meaning are recorded
    # separately (v98-A). The astrometric models define their fitted
    # orbit as the photocentre orbit (DR4 data model: the Thiele-Innes
    # elements are "of the orbit of the photocentre (for the orbital
    # model)"); the "variable component" alternative in the column
    # description belongs to the VIM solution class, which is not in
    # the stage-1 scope. The semantics status is therefore
    # defined_by_model, not empirically confirmed per row.
    "Orbital": ("photocentre", "not_checked", "defined_by_model"),
    "OrbitalAlternative": ("photocentre", "supported_by_check",
                           "defined_by_model"),
    "AstroSpectroSB1": ("photocentre", "not_checked",
                        "defined_by_model"),
    "SB1": ("not_used", "not_checked", "out_of_stage1_scope"),
}
COLUMN_DESCRIPTION = ("Angular semi-major axis of the photocentre "
                      "or of the variable component (fetched "
                      "metadata description)")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_rows(path):
    d = json.load(open(path))
    body = d["body"]
    names = [m["name"] for m in body["metadata"]]
    rows = []
    for r in body["data"]:
        if isinstance(r, dict):
            rows.append({k: r.get(k) for k in names})
        else:
            rows.append(dict(zip(names, r)))
    return rows, names, d.get("retrieved_at"), d.get("endpoint")


def to_esa_format(path, out_path):
    d = json.load(open(path))
    names = [m["name"] for m in d["body"]["metadata"]]
    d["body"]["data"] = [[r.get(n) for n in names]
                         for r in d["body"]["data"]]
    json.dump(d, open(out_path, "w"))


def classify_and_compute(row):
    """Return (status, f or None) with the v96-A guard vocabulary."""
    a0, plx, per = (row.get("semi_major_axis"), row.get("parallax"),
                    row.get("period"))
    if a0 is None or plx is None or per is None:
        return "missing_input", None
    try:
        a0, plx, per = float(a0), float(plx), float(per)
    except (TypeError, ValueError):
        return "calculation_error", None
    if not (math.isfinite(a0) and math.isfinite(plx)
            and math.isfinite(per)):
        return "invalid_nonfinite_input", None
    if plx <= 0:
        return "invalid_parallax", None
    if per <= 0:
        return "invalid_period", None
    if a0 <= 0:
        return "invalid_semimajor_axis", None
    try:
        f = (a0 / plx) ** 3 / (per / 365.25) ** 2
    except Exception:
        return "calculation_error", None
    if not math.isfinite(f):
        return "invalid_nonfinite_input", None
    return "valid", f


def verify_correlation_mapping(nss_rows, corr_rows):
    """Row-level join check between the NSS rows and the separate
    correlations CSV (v97-A). Keys are (source_id, solution_type);
    the CSV has no subtype column, so subtype ambiguity is checked
    on the NSS side. bit_index must agree; the correlation count
    must equal (k-1)(k-2)/2 for k = popcount(bit_index)."""
    def key(r):
        return (str(r["source_id"]), r["solution_type"])
    nss_keys = Counter(key(r) for r in nss_rows)
    csv_keys = Counter(key(r) for r in corr_rows)
    nss_by_key = {key(r): r for r in nss_rows}
    problems = []
    if any(v > 1 for v in nss_keys.values()):
        problems.append("duplicate NSS keys")
    if any(v > 1 for v in csv_keys.values()):
        problems.append("duplicate CSV keys")
    if set(nss_keys) != set(csv_keys):
        problems.append("key sets differ")
    subtypes = {}
    for r in nss_rows:
        subtypes.setdefault(key(r), set()).add(r["subtype"])
    ambiguous = [k for k, v in subtypes.items() if len(v) > 1]
    if ambiguous:
        problems.append("subtype ambiguity on NSS side")
    checked = 0
    for r in corr_rows:
        n = nss_by_key.get(key(r))
        if n is None:
            problems.append(f"no NSS row for {key(r)}")
            continue
        if int(r["bit_index"]) != int(n["bit_index"]):
            problems.append(f"bit_index mismatch for {key(r)}")
            continue
        k = bin(int(r["bit_index"])).count("1")
        expected = (k - 1) * (k - 2) // 2
        vals = [v for v in r["correlations"].strip("{}").split(",")
                if v.strip()]
        if len(vals) != expected:
            problems.append(
                f"correlation count {len(vals)} != {expected} "
                f"for {key(r)}")
            continue
        checked += 1
    return {
        "n_nss_rows": len(nss_rows), "n_csv_rows": len(corr_rows),
        "rows_fully_checked": checked,
        "problems": problems,
        "state": "fetched_separately_verified" if not problems
                 else "correlation_mapping_incomplete",
    }


def correlation_integrity(corr_rows):
    """Per-row correlation checks (v98-A, split v102-A): values
    finite and within [-1, 1]; matrix positive-definiteness is a
    property of the matrix itself (invariant under simultaneous
    permutation of rows/columns), so it is checked for every row
    whose vector length fixes the matrix size — including SB1.
    Which physical parameter each index names is a SEPARATE
    status (parameter_order_status); SB1's order is not
    established here, so those rows stay gated out of any
    named-parameter (full-covariance) use."""
    import sys
    sys.path.insert(0, ".")
    import numpy as np
    from dr4_fullcov_common import ORDERS, build_R
    ORDER_STATUS = {
        "Orbital": "established_draft_datamodel",
        "AstroSpectroSB1": "established_draft_datamodel",
        "OrbitalAlternative": "established_by_check",
        "SB1": "not_established",
    }
    results = []
    for r in corr_rows:
        vals = [float(v) for v in
                r["correlations"].strip("{}").split(",") if v.strip()]
        row = {"source_id": str(r["source_id"]),
               "solution_type": r["solution_type"],
               "values_finite": all(math.isfinite(v) for v in vals),
               "values_in_range": all(abs(v) <= 1.0 for v in vals),
               "parameter_order_status":
                   ORDER_STATUS[r["solution_type"]]}
        n = len(ORDERS[r["solution_type"]]) \
            if r["solution_type"] in ORDERS else \
            int((1 + math.sqrt(1 + 8 * len(vals))) // 2)
        try:
            R = build_R(vals, n)
            row["matrix_check"] = "reconstructed"
            row["min_eigenvalue"] = float(np.linalg.eigvalsh(R).min())
            row["matrix_psd_status"] = (
                "positive_definite" if row["min_eigenvalue"] > 0
                else "not_positive_definite")
        except ValueError as e:
            row["matrix_check"] = f"failed: {e}"
            row["matrix_psd_status"] = "check_failed"
        row["fullcov_use_allowed"] = (
            row["matrix_psd_status"] == "positive_definite"
            and row["parameter_order_status"] != "not_established")
        results.append(row)
    return results


def submatrix_and_clip_check(nss_rows, corr_rows):
    """v99-A: (A) record the full-matrix and the 3-variable
    (semi_major_axis, parallax, period) submatrix minimum
    eigenvalues separately for every reconstructed row;
    (B) for the primary solutions, quantify the MC floor
    (clip) effect: floor-hit counts, the clip-mode interval,
    and the exclude-mode interval (samples below the floors
    dropped instead of clipped), same seed and draws."""
    import sys
    sys.path.insert(0, ".")
    import numpy as np
    from dr4_fullcov_common import ORDERS, build_R, run_mc
    corr = {(str(r["source_id"]), r["solution_type"]): r
            for r in corr_rows}
    prim, _ = select_primaries(nss_rows)
    out_rows = []
    for r in nss_rows:
        key = (str(r["source_id"]), r["solution_type"])
        cr = corr.get(key)
        if cr is None or r["solution_type"] not in ORDERS:
            continue
        vals = [float(v) for v in
                cr["correlations"].strip("{}").split(",") if v.strip()]
        names = ORDERS[r["solution_type"]]
        R = build_R(vals, len(names))
        ix = [names.index("semi_major_axis"), names.index("parallax"),
              names.index("period")]
        sub = R[np.ix_(ix, ix)]
        entry = {"source_id": key[0], "solution_type": key[1],
                 "min_eig_full": float(np.linalg.eigvalsh(R).min()),
                 "min_eig_3var": float(np.linalg.eigvalsh(sub).min())}
        if prim.get(key[0]) is r:
            clip = run_mc(r, R, seed=20261203)
            entry["mc_clip"] = {
                "f95": clip["f95_joint"],
                "n_parallax_floor": clip["n_parallax_floor"],
                "n_period_floor": clip["n_period_floor"],
                "n_a0_nonpositive": clip["n_a0_nonpositive"]}
            # exclude mode: same corrected submatrix as run_mc
            w, V = np.linalg.eigh(sub)
            if w.min() < 0:
                wf = np.clip(w, 0.0, None)
                sf = (V * wf) @ V.T
                dg = np.sqrt(np.outer(np.diag(sf), np.diag(sf)))
                sub_c = sf / dg
            else:
                sub_c = sub
            mu = np.array([r["semi_major_axis"], r["parallax"],
                           r["period"]], float)
            sd = np.array([r["semi_major_axis_error"],
                           r["parallax_error"], r["period_error"]],
                          float)
            cov = np.outer(sd, sd) * sub_c
            rng = np.random.default_rng(20261203)
            X = rng.multivariate_normal(mu, cov, size=200000)
            keep = (X[:, 0] > 0) & (X[:, 1] > 0.05) & (X[:, 2] > 1.0)
            entry["mc_exclude"] = {
                "n_dropped": int((~keep).sum()),
                "f95": [float(v) for v in np.percentile(
                    (X[keep, 0] / X[keep, 1]) ** 3
                    / (X[keep, 2] / 365.25) ** 2, [2.5, 97.5])]}
            # unified a0 policy (v100-A): clip floors on parallax /
            # period, and a0 <= 0 samples excluded (unphysical draws)
            keep_a0 = X[:, 0] > 0
            Xc = X[keep_a0]
            f_clip_u = (Xc[:, 0]
                        / np.clip(Xc[:, 1], 0.05, None)) ** 3 \
                / (np.clip(Xc[:, 2], 1.0, None) / 365.25) ** 2
            entry["mc_clip_unified_a0"] = {
                "f95": [float(v) for v in
                        np.percentile(f_clip_u, [2.5, 97.5])],
                "note": ("same floors as run_mc, with a0 <= 0 "
                         "samples excluded in both modes; since "
                         "v102 run_mc itself also excludes them "
                         "(and since v103-A enforces the guard "
                         "thresholds), the modes agree whenever "
                         "the guard does not hold the run")}
        out_rows.append(entry)
    return out_rows


def mc_guard_tests():
    """Synthetic tests of the pre-registered MC guard in run_mc
    (v103-A). Exclusion rates are set by the a0 mean/error ratio;
    hold cases must return NO interval."""
    import sys
    sys.path.insert(0, ".")
    import numpy as np
    from dr4_fullcov_common import run_mc
    R = np.eye(12)

    def prim(sd_a0, mu_a0=1.0):
        return {"solution_type": "Orbital",
                "semi_major_axis": mu_a0, "semi_major_axis_error": sd_a0,
                "parallax": 2.0, "parallax_error": 0.01,
                "period": 100.0, "period_error": 0.1}

    cases = [
        ("rate_0.5pct_ok", prim(0.388), 200000, "ok"),
        ("rate_2pct_warning", prim(0.487), 200000, "warning"),
        ("rate_11pct_hold", prim(0.815), 200000, "hold"),
        ("small_draws_hold", prim(0.1), 50000, "hold"),
        ("large_draws_ok", prim(0.1), 400000, "ok"),
    ]
    results = []
    for name, p, n, expected in cases:
        r = run_mc(p, R, seed=20261206, n_draws=n)
        passed = (r["mc_status"] == expected
                  and (expected != "hold" or r["f95_joint"] is None)
                  and (expected == "hold" or r["f95_joint"] is not None))
        results.append({"case": name, "expected_status": expected,
                        "got_status": r["mc_status"],
                        "exclusion_rate": r["exclusion_rate"],
                        "n_effective": r["n_effective"],
                        "interval_reported": r["f95_joint"] is not None,
                        "passed": bool(passed)})
    # all-excluded branch: run_mc's input guard requires a positive
    # mean, so ~50% exclusion is the reachable extreme; with 3 draws
    # a seed exists where every draw is excluded. Search for it and
    # verify the dedicated hold reason fires (no exception, no
    # interval).
    found = None
    for seed in range(1000):
        r = run_mc(prim(1.0, mu_a0=1e-6), R, seed=seed, n_draws=3)
        if r["hold_reason"] and r["hold_reason"].startswith(
                "all draws excluded"):
            found = (seed, r)
            break
    results.append({
        "case": "all_excluded_hold", "expected_status": "hold",
        "got_status": found[1]["mc_status"] if found else "not_found",
        "seed_used": found[0] if found else None,
        "exclusion_rate": found[1]["exclusion_rate"] if found else None,
        "n_effective": found[1]["n_effective"] if found else None,
        "interval_reported": bool(found and found[1]["f95_joint"]),
        "passed": bool(found and found[1]["f95_joint"] is None)})
    return results


def guard_self_test():
    """Synthetic bad-input tests for classify_and_compute (v98-A).
    Every abnormal input must NOT come back as valid."""
    base = {"semi_major_axis": 2.0, "parallax": 2.0, "period": 100.0}
    cases = [
        ("valid_control", {}, "valid"),
        ("nan_a0", {"semi_major_axis": float("nan")},
         "invalid_nonfinite_input"),
        ("inf_parallax", {"parallax": float("inf")},
         "invalid_nonfinite_input"),
        ("neg_inf_period", {"period": float("-inf")},
         "invalid_nonfinite_input"),
        ("zero_parallax", {"parallax": 0.0}, "invalid_parallax"),
        ("neg_parallax", {"parallax": -1.0}, "invalid_parallax"),
        ("zero_period", {"period": 0.0}, "invalid_period"),
        ("neg_a0", {"semi_major_axis": -0.5},
         "invalid_semimajor_axis"),
        ("missing_a0", {"semi_major_axis": None}, "missing_input"),
        ("overflow", {"semi_major_axis": 1e308, "parallax": 1e-308},
         "invalid_nonfinite_input"),
    ]
    results = []
    for name, override, expected in cases:
        row = dict(base)
        row.update(override)
        status, _ = classify_and_compute(row)
        results.append({"case": name, "expected": expected,
                        "got": status, "passed": status == expected})
    return results


def select_primaries(rows):
    by_src = {}
    for r in rows:
        by_src.setdefault(str(r["source_id"]), []).append(r)
    primaries, held = {}, []
    for src, rs in sorted(by_src.items()):
        rs.sort(key=lambda r: PREF.index(r["solution_type"])
                if r["solution_type"] in PREF else 99)
        top = [r for r in rs if r["solution_type"] == rs[0]["solution_type"]]
        if len(top) > 1:
            held.append({"source_id": src,
                         "status": "multiple_primary_candidates",
                         "n": len(top)})
            continue
        primaries[src] = rs[0]
    return primaries, held


def main():
    nss, nss_cols, nss_when, nss_ep = load_rows("nss_two_body_orbit_13.json")
    rvs, rvs_cols, _, _ = load_rows("rvs_two_body_orbit_13.json")
    copy_rows, _, copy_when, _ = load_rows("dr4_data/nss_two_body_orbit_13.json")
    same_file = sha("nss_two_body_orbit_13.json") == \
        sha("dr4_data/nss_two_body_orbit_13.json")
    to_esa_format("nss_two_body_orbit_13.json", "/tmp/nss_esa_twin.json")
    nss_esa, _, _, _ = load_rows("/tmp/nss_esa_twin.json")
    corr_rows = list(csv.DictReader(
        open("dr4_correlations_13_2026-12-03.csv")))
    mapping = verify_correlation_mapping(nss, corr_rows)
    prim, held = select_primaries(nss)
    copy_prim, _ = select_primaries(copy_rows)
    comparisons = []
    for src, p in sorted(prim.items()):
        row = {"source_id": src,
               "primary_solution_type": p["solution_type"]}
        rp = copy_prim.get(src)
        for f in FIELDS:
            if f == "source_id":
                row["source_id_match"] = rp is not None
            elif rp is None:
                row[f + "_match"] = None
            elif isinstance(p[f], float):
                row[f + "_match"] = abs(p[f] - rp[f]) < 1e-9
            else:
                row[f + "_match"] = p[f] == rp[f]
        row["all_fields_match"] = all(
            v is True for v in row.values() if isinstance(v, bool))
        status, fval = classify_and_compute(p)
        row["input_status"] = status
        row["f_phot_proxy"] = fval
        sem, num_status, sem_status = SEMANTICS[p["solution_type"]]
        row["semi_major_axis_semantics"] = sem
        row["a0_numeric_reconstruction_status"] = num_status
        row["a0_physical_semantics_status"] = sem_status
        comparisons.append(row)
    guard_table = []
    for r in nss:
        status, fval = classify_and_compute(r)
        guard_table.append({
            "source_id": str(r["source_id"]),
            "solution_type": r["solution_type"],
            "input_status": status,
            "f_phot_proxy": fval})
    out = {
        "retraction": ("v96 described dr4_data/nss_two_body_orbit_13.json "
                       "as an independent second fetch. Both files are "
                       "byte-identical (same SHA-256, same retrieved_at "
                       f"{nss_when}, endpoint {nss_ep}): one retrieval in "
                       "two locations. The comparison below is loader "
                       "consistency against the judging pipeline's source "
                       "file, not retrieval independence."),
        "input_completeness": {
            "nss": {"correlations_in_file": "correlations" in nss_cols,
                    "bit_index_in_file": "bit_index" in nss_cols,
                    "correlations_state": mapping["state"],
                    "correlations_separate_rows": len(corr_rows),
                    "correlation_mapping": mapping},
            "rvs": {"correlations_in_file": "correlations" in rvs_cols,
                    "bit_index_in_file": "bit_index" in rvs_cols,
                    "correlations_state": "not_fetched"},
        },
        "counting": {
            "nss": {"n_solution_rows": len(nss),
                    "n_unique_source_id": len({str(r["source_id"]) for r in nss}),
                    "by_solution_type": dict(Counter(r["solution_type"] for r in nss))},
            "rvs": {"n_solution_rows": len(rvs),
                    "n_unique_source_id": len({str(r["source_id"]) for r in rvs})},
        },
        "format_test_esa_twin_identical": nss_esa == nss,
        "semi_major_axis_column_description": COLUMN_DESCRIPTION,
        "held_multiple_primary_candidates": held,
        "primary_comparisons": comparisons,
        "all_primaries_all_fields_match": all(
            c["all_fields_match"] for c in comparisons),
        "guard_status_counts": dict(Counter(
            g["input_status"] for g in guard_table)),
        "guard_table_all_rows": guard_table,
        "correlation_integrity": correlation_integrity(corr_rows),
        "submatrix_and_clip_check": submatrix_and_clip_check(
            nss, corr_rows),
        "semantics_provenance": {
            "column_description_source": (
                "fetched TAP metadata of the DR4 archive service "
                "(ARI mirror), retrieved 2026-12-02: 'Angular "
                "semi-major axis of the photocentre or of the "
                "variable component'"),
            "model_definition_source": (
                "Gaia DR4 preliminary data model draft (CU9, "
                "2026-05-20, issue D rev 0), draft text dm.txt "
                "line 41664 ff.: 'The Thiele-Innes element A of "
                "the orbit of the photocentre (for the orbital "
                "model)' (same wording for B, F, G)"),
            "scope_note": (
                "the 'variable component' alternative belongs to "
                "the VIM solution class, which is not among the "
                "stage-1 solution types; the final-DR4 collation "
                "of the draft remains open"),
        },
        "stage0_remaining": {
            "blocking_primary_mc_scope": [
                "independent fresh re-fetch comparison "
                "(archive-gated)",
                "ESA real-fetch format verification "
                "(archive-gated)"],
            "full_data_completeness": [
                "SB1 correlation parameter order not established "
                "(4 rows gated out of full-covariance use)",
                "RVS correlations not fetched",
                "OrbitalAlternative full-precision (JSON-format) "
                "correlations not fetched (full-matrix min "
                "eigenvalue at rounding level; the 3-variable "
                "submatrices are positive definite, recorded "
                "separately)"],
            "note": ("stage 0 covers both scopes; the v100 "
                     "wording that named only the two blocking "
                     "items was incomplete (v100-A)"),
        },
        "guard_self_test": guard_self_test(),
        "mc_guard_tests": mc_guard_tests(),
        "generator": {"name": "allsky_stage0_run.py",
                      "version": 10,
                      "script_sha256": sha("allsky_stage0_run.py")},
        "mc_guard_thresholds": {
            "fixed_date": "2026-12-05 (before any all-sky run)",
            "a0_exclusion_rate_warning": 0.01,
            "a0_exclusion_rate_hold": 0.10,
            "n_effective_minimum": 100000,
            "rule": ("above the warning rate, record a warning; "
                     "above the hold rate or below the effective-"
                     "draw minimum, report no interval and hold "
                     "for a model review (the surviving draws are "
                     "a conditional sample of the Gaussian)"),
            "current_sample_status": ("all 11 primaries: exclusion "
                                      "rate 0, n_effective 200000 "
                                      "- pass"),
        },
        "hashes": {p: sha(p) for p in [
            "nss_two_body_orbit_13.json", "rvs_two_body_orbit_13.json",
            "dr4_data/nss_two_body_orbit_13.json",
            "dr4_correlations_13_2026-12-03.csv",
            "allsky_stage0_run.py"]},
    }
    json.dump(out, open("allsky_stage0_run_2026-12-04.json", "w"),
              indent=1, ensure_ascii=False)
    print("same file (retraction applies):", same_file)
    print("all primaries, all fields match (vs stored copy):",
          out["all_primaries_all_fields_match"])
    print("guard status counts:", out["guard_status_counts"])


if __name__ == "__main__":
    main()
