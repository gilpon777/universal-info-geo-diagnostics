#!/usr/bin/env python3
"""Full-covariance MC for the 126 scan — v109 (ChatGPT v108-A).

Consistency discipline:
- For every NSS row, the fitted-parameter count from bit_index
  (popcount - 1, per the DR4 data model: bit_index has N+1 bits,
  MSB always 1) is checked against the correlations vector.
- ESA serves the full-M upper triangle with NaN for unfitted
  parameters (verified exactly on the 2 mismatched rows: finite
  count == N(N-1)/2). The (a0, parallax, period) submatrix is
  extracted from the full triangle at the canonical positions;
  if any needed entry is NaN, the object is excluded with the
  reason recorded. No parameter count is silently adopted.
- Every one of the 126 objects gets an explicit status.
Paths are resolved relative to this script; input SHA-256 values
are recorded in the output.
"""
import hashlib, json, math
from pathlib import Path
import numpy as np
import dr4_fullcov_common as C

BASE = Path(__file__).resolve().parent
INPUTS = ["nss_two_body_orbit_126.json", "bh126_official_fm.json"]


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


def main():
    hashes = {fn: hashlib.sha256(
        open(data_path(fn), "rb").read()).hexdigest() for fn in INPUTS}
    nss = C.load_nss(str(data_path("nss_two_body_orbit_126.json")))
    scan = {r["source_id"]: r for r in json.load(
        open(BASE / "bh126_two_mode_scan_2026-12-06.json"))["rows"]}

    # per-row consistency enumeration (all NSS rows)
    consistency = []
    for r in nss:
        if r.get("correlations") is None:
            continue
        vec = r["correlations"]
        n_fit = bin(int(r["bit_index"])).count("1") - 1
        finite = sum(1 for v in vec
                     if v is not None and math.isfinite(float(v)))
        consistency.append({
            "source_id": str(r["source_id"]),
            "solution_type": r["solution_type"],
            "n_fitted_from_bit_index": n_fit,
            "vector_length": len(vec),
            "finite_values": finite,
            "expected_finite": n_fit * (n_fit - 1) // 2,
            "consistent": finite == n_fit * (n_fit - 1) // 2})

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
        sols = [r for r in nss if str(r["source_id"]) == sid]
        prim = next((s for s in sols if s["solution_type"] == prim_type),
                    None)
        if prim is None or prim.get("correlations") is None:
            entry["status"] = "excluded_no_correlations"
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
        off = rec.get("official_f_astro")
        inside_i = bool(off is not None and rec.get("f95")
                        and rec["f95"][0] <= off <= rec["f95"][1])
        inside_f = bool(off is not None and res["f95_joint"] is not None
                        and res["f95_joint"][0] <= off
                        <= res["f95_joint"][1])
        change = ("unchanged_inside" if inside_i and inside_f else
                  "unchanged_outside" if not inside_i and not inside_f
                  else "improved" if inside_f else "worsened")
        entry.update({"status": "computed_fullcov",
                      "primary_solution": prim_type,
                      "f95_independent": rec.get("f95"),
                      "f95_fullcov": res["f95_joint"],
                      "mc_status": res["mc_status"],
                      "official_f_astro": off,
                      "official_inside_independent": inside_i,
                      "official_inside_fullcov": inside_f,
                      "change_class": change})
        results.append(entry)
        accounting.append(entry)

    out = {"generator": "analyze_fullcov_126.py v109",
           "input_sha256": hashes,
           "row_consistency": consistency,
           "accounting": accounting, "results": results}
    json.dump(out, open(BASE / "bh126_fullcov_2026-12-07.json", "w"),
              ensure_ascii=False, indent=1)
    import collections
    print("accounting:", dict(collections.Counter(
        a["status"] for a in accounting)))
    print("consistency: all rows finite-count consistent:",
          all(c["consistent"] for c in consistency),
          f"({len(consistency)} rows)")
    print("change classes:", dict(collections.Counter(
        r["change_class"] for r in results)))
    l1 = [r for r in results if r["official_level"] == 1]
    print("level1 inside: independent",
          sum(r["official_inside_independent"] for r in l1),
          "-> fullcov", sum(r["official_inside_fullcov"] for r in l1),
          f"(of {len(l1)})")


if __name__ == "__main__":
    main()
