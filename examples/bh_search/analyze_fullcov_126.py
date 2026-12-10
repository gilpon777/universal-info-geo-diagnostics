#!/usr/bin/env python3
"""Full-covariance MC for the 126 scan — v116 (ChatGPT v109-A,
v110-A, v111-A, v112-A, v113-A, v114-A, v115-A).

Discipline:
- Consistency gates, all hard: bit_index bit length == n+1;
  every fitted index in range; finite count == |F|(|F|-1)/2;
  and the full pairwise check that R_ij is finite iff both
  i and j are fitted. A failure stops that object; nothing is
  auto-corrected.
- Input hashes cover exactly the files this script reads.
- The full run_mc() audit record is stored per object.
- Two comparisons are kept separate: (method) independent vs
  full-covariance intervals of the SAME quantity f_phot_proxy;
  (physics) containment of the official mass_function_astro,
  which includes the flux term and is a different quantity.
Paths resolve relative to this script.
"""
import datetime, hashlib, json, math
from pathlib import Path
import numpy as np
import dr4_fullcov_common as C

BASE = Path(__file__).resolve().parent
READ_FILES = ["nss_two_body_orbit_126.json",
              "bh126_two_mode_scan_2026-12-06.json"]


def data_path(name):
    p = BASE / "dr4_data" / name
    return p if p.exists() else BASE / name


def full_matrix(vec):
    L = len(vec)
    n = int((1 + (1 + 8 * L) ** 0.5) / 2)
    if n * (n - 1) // 2 != L:
        return None
    R = np.eye(n)
    k = 0
    for j in range(1, n):
        for i in range(j):
            v = vec[k]
            R[i, j] = R[j, i] = float(v) if v is not None else float("nan")
            k += 1
    return R


def fitted_from_bits(bit_index):
    b = bin(int(bit_index))[2:]
    return {i for i, ch in enumerate(b[1:]) if ch == "1"}


def fitted_from_nan(vec, n):
    has = [False] * n
    k = 0
    for j in range(1, n):
        for i in range(j):
            v = vec[k]
            if v is not None and math.isfinite(float(v)):
                has[i] = has[j] = True
            k += 1
    return {j for j in range(n) if has[j]}


def position_check(row):
    """(status, detail) with status in {verified, mismatch,
    unsupported_valid_structure, unsupported_invalid_structure}.

    Common structure gates run for EVERY row, known type or not:
    triangular vector length; bit_index bit length == n+1;
    fitted indices in range; finite count == |F|(|F|-1)/2; the
    full pairwise check (R_ij finite iff both i and j fitted);
    and every finite correlation within [-1, 1]. A failure is
    mismatch for a known type and unsupported_invalid_structure
    for an unknown one. If all structure gates pass, an unknown
    type (no established parameter order in C.ORDERS) is
    unsupported_valid_structure — structure sound, semantics
    unverified, not a data error — and a known type must also
    match its parameter count to be verified. Nothing is
    auto-corrected."""
    vec = row["correlations"]
    st = row.get("solution_type")
    known = st in C.ORDERS

    def fail(detail):
        return ("mismatch" if known
                else "unsupported_invalid_structure"), detail

    R = full_matrix(vec)
    if R is None:
        return fail("vector length is not triangular")
    n = R.shape[0]
    bit_len = int(row["bit_index"]).bit_length()
    if bit_len != n + 1:
        return fail(f"bit_index bit length {bit_len} != n+1 ({n + 1})")
    F = fitted_from_bits(row["bit_index"])
    if any(i >= n for i in F):
        return fail(f"fitted index out of range: {sorted(F)} vs n={n}")
    finite = sum(1 for v in vec
                 if v is not None and math.isfinite(float(v)))
    if finite != len(F) * (len(F) - 1) // 2:
        return fail(f"finite count {finite} != |F|(|F|-1)/2 "
                    f"({len(F) * (len(F) - 1) // 2})")
    bad = []
    for j in range(1, n):
        for i in range(j):
            finite_ij = bool(np.isfinite(R[i, j]))
            expect = (i in F) and (j in F)
            if finite_ij != expect:
                bad.append((i, j, finite_ij, expect))
            elif finite_ij and abs(R[i, j]) > 1.0:
                bad.append((i, j, float(R[i, j]), "outside [-1,1]"))
    if bad:
        return fail(f"pairwise mismatches: {bad[:4]} (total {len(bad)})")
    if not known:
        return "unsupported_valid_structure", \
            f"solution_type {st} has no established parameter " \
            f"order; all structure gates passed (n={n})"
    if n != len(C.ORDERS[st]):
        return "mismatch", f"dimension {n} != parameter count " \
                           f"{len(C.ORDERS[st])} for solution_type {st}"
    return "verified", f"fitted={sorted(F)} all gates passed"


def main(nss_rows=None, scan_rows=None, out_path=None):
    if nss_rows is None:
        hashes = {fn: hashlib.sha256(
            open(data_path(fn), "rb").read()).hexdigest()
            for fn in READ_FILES}
        nss = C.load_nss(str(data_path("nss_two_body_orbit_126.json")))
        scan = {r["source_id"]: r for r in json.load(
            open(data_path("bh126_two_mode_scan_2026-12-06.json")))["rows"]}
    else:
        hashes = {"synthetic": "test input"}
        nss = nss_rows
        scan = scan_rows

    consistency = []
    for r in nss:
        if r.get("correlations") is None:
            continue
        status, detail = position_check(r)
        vec = r["correlations"]
        n_fit = bin(int(r["bit_index"])).count("1") - 1
        finite = sum(1 for v in vec
                     if v is not None and math.isfinite(float(v)))
        consistency.append({
            "source_id": str(r["source_id"]),
            "solution_type": r["solution_type"],
            "count_consistent": finite == n_fit * (n_fit - 1) // 2,
            "check_status": status,
            "structure_consistent": status in (
                "verified", "unsupported_valid_structure"),
            "parameter_semantics_verified": status == "verified",
            "position_consistent": status == "verified",
            "detail": detail})

    results, accounting = [], []
    for sid, rec in sorted(scan.items()):
        entry = {"source_id": sid, "name": rec["name"],
                 "official_level": rec["official_level"]}
        prim_type = rec.get("primary_solution")
        if prim_type is None:
            entry["status"] = "excluded_no_primary"
            accounting.append(entry)
            continue
        if prim_type == "SB1":
            entry["status"] = "excluded_sb1_parameter_order_unestablished"
            accounting.append(entry)
            continue
        if prim_type not in C.ORDERS:
            entry["status"] = "excluded_unsupported_solution_type"
            accounting.append(entry)
            continue
        sols = [r for r in nss if str(r["source_id"]) == sid]
        prim = next((s for s in sols if s["solution_type"] == prim_type),
                    None)
        if prim is None or prim.get("correlations") is None:
            entry["status"] = "excluded_no_correlations"
            accounting.append(entry)
            continue
        status, detail = position_check(prim)
        if status != "verified":
            entry["status"] = ("excluded_position_mismatch"
                               if status == "mismatch"
                               else "excluded_unsupported_solution_type")
            entry["detail"] = detail
            accounting.append(entry)
            continue
        Rfull = full_matrix(prim["correlations"])
        names = C.ORDERS[prim_type]
        ix = [names.index("semi_major_axis"), names.index("parallax"),
              names.index("period")]
        sub = Rfull[np.ix_(ix, ix)]
        if not np.all(np.isfinite(sub)):
            entry["status"] = "excluded_needed_parameter_unfitted"
            accounting.append(entry)
            continue
        Rpass = np.eye(len(names))
        Rpass[np.ix_(ix, ix)] = sub
        res = C.run_mc(prim, Rpass, seed=20261206)
        fi, ff = rec.get("f95"), res["f95_joint"]
        method = None
        if fi and ff:
            method = {
                "width_independent": fi[1] - fi[0],
                "width_fullcov": ff[1] - ff[0],
                "width_ratio": (ff[1] - ff[0]) / (fi[1] - fi[0]),
                "centre_shift": (ff[0] + ff[1] - fi[0] - fi[1]) / 2}
        off = rec.get("official_f_astro")
        entry.update({
            "status": "computed_fullcov", "primary_solution": prim_type,
            "f95_independent": fi, "f95_fullcov": ff,
            "mc_audit": {k: res[k] for k in (
                "mc_status", "n_requested", "n_effective", "n_excluded",
                "exclusion_rate", "a0_exclusion_rate", "eig_clipped_3x3",
                "eig_clip_delta", "min_eig_3x3", "min_eig_3x3_after",
                "corr_change_norm", "f_median")},
            "method_comparison_same_quantity": method,
            "official_comparison_different_quantity": {
                "official_f_astro": off,
                "note": "official includes the flux term (eq. 11.114 "
                        "family); f_phot_proxy does not. Containment "
                        "is not a covariance-quality metric.",
                "inside_independent": bool(
                    off is not None and fi and fi[0] <= off <= fi[1]),
                "inside_fullcov": bool(
                    off is not None and ff and ff[0] <= off <= ff[1])}})
        results.append(entry)
        accounting.append(entry)

    out = {"generator": "analyze_fullcov_126.py v116",
           "generated_at": datetime.datetime.now(
               datetime.timezone(datetime.timedelta(hours=9))
           ).isoformat(),
           "input_sha256": hashes,
           "row_consistency": consistency,
           "accounting": accounting, "results": results}
    json.dump(out, open(out_path or BASE / "bh126_fullcov_2026-12-07.json",
                        "w"), ensure_ascii=False, indent=1)
    import collections
    print("accounting:", dict(collections.Counter(
        a["status"] for a in accounting)))
    print("check_status:", dict(collections.Counter(
        c["check_status"] for c in consistency)))
    oc = [r["official_comparison_different_quantity"] for r in results]
    print("official containment (different quantity): indep",
          sum(o["inside_independent"] for o in oc), "-> fullcov",
          sum(o["inside_fullcov"] for o in oc), f"(of {len(oc)})")
    wr = [r["method_comparison_same_quantity"]["width_ratio"]
          for r in results if r["method_comparison_same_quantity"]]
    if wr:
        print(f"width ratio fullcov/indep: median {np.median(wr):.3f}, "
              f"range [{min(wr):.3f}, {max(wr):.3f}]")
    return out


if __name__ == "__main__":
    main()
