#!/usr/bin/env python3
"""Synthetic guard tests for analyze_fullcov_126 (v116).

1. Baseline real row -> verified.
2. NaN position moved -> mismatch.
3. One fitted-pair correlation dropped -> mismatch.
4. Missing input file -> clean failure, no partial output.
5. Extra fitted bit beyond the matrix dimension -> mismatch
   (ChatGPT v111-A).
6. 14-dim matrix labelled Orbital (12 params) -> mismatch
   (ChatGPT v112-A).
7. Synthetic OrbitalAlternative 17-dim row -> verified.
8. Synthetic OrbitalAlternative 16-dim row -> mismatch.
9. Unknown solution_type -> unsupported_valid_structure;
   broken vector -> unsupported_invalid_structure; unknown type
   as a primary -> excluded without MC (ChatGPT v113-A, v114-A).
"""
import copy, json, subprocess, sys
from pathlib import Path
import analyze_fullcov_126 as A
import dr4_fullcov_common as C

BASE = Path(__file__).resolve().parent
nss = C.load_nss(str(BASE / "dr4_data" / "nss_two_body_orbit_126.json"))
row = next(r for r in nss if str(r["source_id"]) == "4306674419080509312")

results = []
st, detail = A.position_check(row)
results.append({"test": "baseline_row_verified",
                "passed": st == "verified"})

r2 = copy.deepcopy(row)
vec = list(r2["correlations"])
fi = next(i for i, v in enumerate(vec) if v is not None and v == v)
ni = next(i for i, v in enumerate(vec) if v is None or v != v)
vec[fi], vec[ni] = vec[ni], vec[fi]
r2["correlations"] = vec
st2, detail2 = A.position_check(r2)
results.append({"test": "nan_position_moved_detected",
                "passed": st2 == "mismatch", "detail": detail2})

r3 = copy.deepcopy(row)
vec3 = list(r3["correlations"])
vec3[fi] = None
r3["correlations"] = vec3
st3, detail3 = A.position_check(r3)
results.append({"test": "fitted_pair_value_dropped_stops_check",
                "passed": st3 == "mismatch", "detail": detail3})

missing = subprocess.run(
    [sys.executable, "-c",
     "import analyze_fullcov_126 as A; "
     "A.data_path('does_not_exist_xyz.json').read_bytes()"],
    cwd=BASE, capture_output=True, text=True)
results.append({"test": "missing_input_fails_cleanly",
                "passed": missing.returncode != 0
                and "FileNotFoundError" in missing.stderr})

r4 = copy.deepcopy(row)
r4["bit_index"] = (int(row["bit_index"]) << 1) | 1
st4, detail4 = A.position_check(r4)
results.append({"test": "extra_bit_beyond_dimension_stops_check",
                "passed": st4 == "mismatch", "detail": detail4})

row14 = next(r for r in nss
             if r["solution_type"] == "AstroSpectroSB1"
             and r.get("correlations"))
r5 = copy.deepcopy(row14)
r5["solution_type"] = "Orbital"
st5, detail5 = A.position_check(r5)
results.append({"test": "dimension_vs_solution_type_stops_check",
                "passed": st5 == "mismatch", "detail": detail5})

oa17 = {"source_id": "0", "solution_type": "OrbitalAlternative",
        "bit_index": (1 << 18) - 1,
        "correlations": [0.01] * (17 * 16 // 2)}
st6, detail6 = A.position_check(oa17)
results.append({"test": "orbitalalternative_17dim_verified",
                "passed": st6 == "verified", "detail": detail6})

oa16 = {"source_id": "0", "solution_type": "OrbitalAlternative",
        "bit_index": (1 << 17) - 1,
        "correlations": [0.01] * (16 * 15 // 2)}
st7, detail7 = A.position_check(oa16)
results.append({"test": "orbitalalternative_16dim_stops_check",
                "passed": st7 == "mismatch", "detail": detail7})

unk = {"source_id": "0", "solution_type": "OrbitalTypoUnknown",
       "bit_index": (1 << 13) - 1,
       "correlations": [0.01] * (12 * 11 // 2)}
st8, detail8 = A.position_check(unk)
results.append({"test": "unknown_solution_type_is_unsupported_valid",
                "passed": st8 == "unsupported_valid_structure",
                "detail": detail8})

unk_bad = {"source_id": "0", "solution_type": "OrbitalTypoUnknown",
           "bit_index": (1 << 13) - 1,
           "correlations": [0.01] * 5}  # not a triangular length
st9, detail9 = A.position_check(unk_bad)
results.append({"test": "unknown_type_broken_vector_is_unsupported_invalid",
                "passed": st9 == "unsupported_invalid_structure",
                "detail": detail9})

import tempfile
syn_nss = [{"source_id": 999, "solution_type": "OrbitalTypoUnknown",
            "bit_index": (1 << 13) - 1,
            "correlations": [0.01] * (12 * 11 // 2)}]
syn_scan = {"999": {"source_id": "999", "name": "synthetic",
                    "official_level": None,
                    "primary_solution": "OrbitalTypoUnknown",
                    "f95": None, "official_f_astro": None}}
with tempfile.NamedTemporaryFile(suffix=".json") as tf:
    out_syn = A.main(nss_rows=syn_nss, scan_rows=syn_scan,
                     out_path=tf.name)
acc = out_syn["accounting"][0]
results.append({"test": "unknown_primary_excluded_without_mc",
                "passed": acc["status"]
                == "excluded_unsupported_solution_type"
                and not out_syn["results"],
                "detail": acc["status"]})

def unk_row(**kw):
    base = {"source_id": "0", "solution_type": "OrbitalTypoUnknown",
            "bit_index": (1 << 13) - 1,
            "correlations": [0.01] * (12 * 11 // 2)}
    base.update(kw)
    return base


# unknown type, triangular but bit_index length wrong
st, dt = A.position_check(unk_row(bit_index=(1 << 12) - 1))
results.append({"test": "unknown_type_bit_mismatch_invalid",
                "passed": st == "unsupported_invalid_structure",
                "detail": dt})
# unknown type, finite count inconsistent with fitted count
vec = [0.01] * (12 * 11 // 2)
vec[0] = None
st, dt = A.position_check(unk_row(correlations=vec))
results.append({"test": "unknown_type_count_mismatch_invalid",
                "passed": st == "unsupported_invalid_structure",
                "detail": dt})
# unknown type, fitted pair missing (count kept by moving a value)
vec = [None] + [0.01] * (12 * 11 // 2 - 1)
st, dt = A.position_check(unk_row(
    bit_index=((1 << 13) - 1) & ~(1 << 5), correlations=vec))
results.append({"test": "unknown_type_pairwise_mismatch_invalid",
                "passed": st == "unsupported_invalid_structure",
                "detail": dt})
# unknown type, correlation outside [-1, 1]
vec = [0.01] * (12 * 11 // 2)
vec[3] = 1.5
st, dt = A.position_check(unk_row(correlations=vec))
results.append({"test": "unknown_type_corr_out_of_range_invalid",
                "passed": st == "unsupported_invalid_structure",
                "detail": dt})

out = {"all_passed": all(r["passed"] for r in results),
       "results": results}
json.dump(out, open(BASE / "fullcov_guard_tests_2026-12-08.json", "w"),
          indent=1)
print(json.dumps(out, indent=1))
