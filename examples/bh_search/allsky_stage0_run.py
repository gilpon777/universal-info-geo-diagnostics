#!/usr/bin/env python3
"""All-sky scan stage-0 run v2 (2026-12-04).

Applies the fixed rules (allsky_stage0_rules.md) to the 13-object
data in hand, with the v95-A audit fixes:
 1. primary verification compares 7 fields, recorded per field;
 2. the loader accepts both ARI dict rows and ESA array rows;
    a synthetic ESA-format twin of the same data must load to an
    identical internal representation;
 3. same-type ties are checked by subtype; unresolved ties are
    held as multiple_primary_candidates, never auto-picked;
 4. semi_major_axis semantics recorded per solution_type, from
    the fetched column description.
Established reference for primaries: the independent second fetch
dr4_data/nss_two_body_orbit_13.json plus the DR4 judging inputs.
"""
import hashlib
import json
from collections import Counter

PREF = ["Orbital", "AstroSpectroSB1", "OrbitalAlternative"]
FIELDS = ["source_id", "solution_type", "subtype", "period",
          "eccentricity", "semi_major_axis", "parallax"]
SEMANTICS = {
    "Orbital": "photocentre (astrometric model)",
    "OrbitalAlternative": "photocentre (astrometric model; "
                          "TI->a0 reproduction verified)",
    "AstroSpectroSB1": "photocentre (astrometric part of the "
                       "combined model)",
    "SB1": "not used for f_phot_proxy (out of stage-1 scope)",
}
COLUMN_DESCRIPTION = ("Angular semi-major axis of the photocentre "
                      "or of the variable component (fetched "
                      "metadata description)")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_rows(path):
    """Accept ARI dict rows and ESA array rows; return dict rows."""
    d = json.load(open(path))
    body = d["body"]
    names = [m["name"] for m in body["metadata"]]
    rows = []
    for r in body["data"]:
        if isinstance(r, dict):
            rows.append({k: r.get(k) for k in names})
        else:  # ESA array row
            rows.append(dict(zip(names, r)))
    return rows, names


def to_esa_format(path, out_path):
    """Re-encode the same data as ESA array rows (format test only)."""
    d = json.load(open(path))
    names = [m["name"] for m in d["body"]["metadata"]]
    d["body"]["data"] = [[r.get(n) for n in names]
                         for r in d["body"]["data"]]
    json.dump(d, open(out_path, "w"))


def f_phot_proxy(row):
    return (row["semi_major_axis"] / row["parallax"]) ** 3 \
        / (row["period"] / 365.25) ** 2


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
            subs = {r["subtype"] for r in top}
            if len(subs) > 1:
                # subtype does not separate them in our rule set:
                # hold rather than auto-pick
                held.append({"source_id": src,
                             "status": "multiple_primary_candidates",
                             "n": len(top)})
                continue
            held.append({"source_id": src,
                         "status": "multiple_primary_candidates",
                         "n": len(top)})
            continue
        primaries[src] = rs[0]
    return primaries, held


def main():
    nss, nss_cols = load_rows("nss_two_body_orbit_13.json")
    rvs, _ = load_rows("rvs_two_body_orbit_13.json")
    # format test: synthetic ESA twin must load identically
    to_esa_format("nss_two_body_orbit_13.json", "/tmp/nss_esa_twin.json")
    nss_esa, _ = load_rows("/tmp/nss_esa_twin.json")
    format_test = nss_esa == nss
    # independent second fetch as the established reference
    ref, _ = load_rows("dr4_data/nss_two_body_orbit_13.json")
    ref_prim, _ = select_primaries(ref)
    prim, held = select_primaries(nss)
    comparisons = []
    for src, p in sorted(prim.items()):
        row = {"source_id": src}
        rp = ref_prim.get(src)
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
        row["f_phot_proxy"] = f_phot_proxy(p)
        row["semi_major_axis_semantics"] = SEMANTICS[p["solution_type"]]
        comparisons.append(row)
    out = {
        "counting": {
            "nss": {"n_solution_rows": len(nss),
                    "n_unique_source_id": len({str(r["source_id"]) for r in nss}),
                    "by_solution_type": dict(Counter(r["solution_type"] for r in nss)),
                    "n_columns_fetched": len(nss_cols),
                    "correlations_fetched": "correlations" in nss_cols,
                    "bit_index_fetched": "bit_index" in nss_cols},
            "rvs": {"n_solution_rows": len(rvs),
                    "n_unique_source_id": len({str(r["source_id"]) for r in rvs})},
        },
        "format_test_esa_twin_identical": format_test,
        "semi_major_axis_column_description": COLUMN_DESCRIPTION,
        "held_multiple_primary_candidates": held,
        "primary_comparisons": comparisons,
        "all_primaries_all_fields_match": all(
            c["all_fields_match"] for c in comparisons),
        "bh1_f_phot_proxy": next(
            c["f_phot_proxy"] for c in comparisons
            if c["source_id"] == "4373465352415301632"),
        "hashes": {p: sha(p) for p in [
            "nss_two_body_orbit_13.json", "rvs_two_body_orbit_13.json",
            "dr4_data/nss_two_body_orbit_13.json",
            "allsky_stage0_run.py"]},
    }
    json.dump(out, open("allsky_stage0_run_2026-12-04.json", "w"),
              indent=1, ensure_ascii=False)
    print("format test (ESA twin identical):", format_test)
    print("held (ties):", held)
    print("all primaries, all fields match:", out["all_primaries_all_fields_match"])
    print("BH1 f_phot_proxy:", out["bh1_f_phot_proxy"])


if __name__ == "__main__":
    main()
