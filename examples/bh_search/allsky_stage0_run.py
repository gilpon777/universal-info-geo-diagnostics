#!/usr/bin/env python3
"""All-sky scan stage-0 run v3 (2026-12-04, v96-A audit fixes).

Changes from v2:
 - RETRACTION: the two NSS files are byte-identical (same SHA-256,
   same retrieved_at 2026-12-02T20:15:56+0900, ARI) - one retrieval
   stored in two places, NOT an independent second fetch. The
   7-field comparison therefore verifies loader consistency with
   the judging pipeline's source file, not retrieval independence.
   A genuinely independent re-fetch is archive-gated (pending).
 - Input completeness recorded per table: correlations are absent
   from the NSS flat file but were fetched separately for all
   18 rows (dr4_correlations_13_2026-12-03.csv); RVS correlations
   have not been fetched anywhere.
 - semi_major_axis semantics carry a status: supported_by_check
   (OrbitalAlternative, via the TI->a0 reproduction) vs
   assumed_by_model (Orbital, AstroSpectroSB1).
 - f_phot_proxy input guards classify every row: valid /
   missing_input / invalid_parallax / invalid_period /
   invalid_semimajor_axis / calculation_error. Nothing is
   silently replaced with zero.
"""
import csv
import hashlib
import json
from collections import Counter

PREF = ["Orbital", "AstroSpectroSB1", "OrbitalAlternative"]
FIELDS = ["source_id", "solution_type", "subtype", "period",
          "eccentricity", "semi_major_axis", "parallax"]
SEMANTICS = {
    "Orbital": ("photocentre", "assumed_by_model"),
    "OrbitalAlternative": ("photocentre", "supported_by_check"),
    "AstroSpectroSB1": ("photocentre", "assumed_by_model"),
    "SB1": ("not_used", "out_of_stage1_scope"),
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
    if plx <= 0:
        return "invalid_parallax", None
    if per <= 0:
        return "invalid_period", None
    if a0 <= 0:
        return "invalid_semimajor_axis", None
    try:
        return "valid", (a0 / plx) ** 3 / (per / 365.25) ** 2
    except Exception:
        return "calculation_error", None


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
    prim, held = select_primaries(nss)
    copy_prim, _ = select_primaries(copy_rows)
    comparisons = []
    for src, p in sorted(prim.items()):
        row = {"source_id": src}
        rp = copy_prim.get(src)
        for f in FIELDS:
            if f == "source_id":
                row["source_id_match"] = rp is not None
            elif rp is None:
                row[f] = None
            elif isinstance(p[f], float):
                row[f] = abs(p[f] - rp[f]) < 1e-9
            else:
                row[f] = p[f] == rp[f]
        row["all_fields_match"] = all(
            v is True for v in row.values() if isinstance(v, bool))
        status, fval = classify_and_compute(p)
        row["input_status"] = status
        row["f_phot_proxy"] = fval
        sem, sem_status = SEMANTICS[p["solution_type"]]
        row["semi_major_axis_semantics"] = sem
        row["semantics_status"] = sem_status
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
                    "correlations_state": "fetched_separately",
                    "correlations_separate_rows": len(corr_rows)},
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
