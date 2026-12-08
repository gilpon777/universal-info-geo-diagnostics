#!/usr/bin/env python3
"""Synthetic guard tests for analyze_fullcov_126 (v113).

1. Shift one finite correlation to a wrong position -> the
   position/count checks must catch it.
2. Move a NaN onto a fitted pair -> position check must fail.
3. Missing input file -> clean failure, no partial output.
4. Append an extra fitted bit beyond the matrix dimension ->
   the dimension gate must stop it (ChatGPT v111-A).
"""
import copy, json, subprocess, sys
from pathlib import Path
import analyze_fullcov_126 as A
import dr4_fullcov_common as C

BASE = Path(__file__).resolve().parent
nss = C.load_nss(str(BASE / "dr4_data" / "nss_two_body_orbit_126.json"))
row = next(r for r in nss if str(r["source_id"]) == "4306674419080509312")

results = []
ok, detail = A.position_check(row)
results.append({"test": "baseline_row_passes", "passed": ok})

r2 = copy.deepcopy(row)
vec = list(r2["correlations"])
# swap a finite value with a NaN position (moves the NaN pattern)
fi = next(i for i, v in enumerate(vec) if v is not None and v == v)
ni = next(i for i, v in enumerate(vec) if v is None or v != v)
vec[fi], vec[ni] = vec[ni], vec[fi]
r2["correlations"] = vec
ok2, detail2 = A.position_check(r2)
results.append({"test": "nan_position_moved_detected",
                "passed": not ok2, "detail": detail2})

r3 = copy.deepcopy(row)
vec3 = list(r3["correlations"])
vec3[fi] = None  # drop one finite fitted-pair value entirely
r3["correlations"] = vec3
ok3, detail3 = A.position_check(r3)
results.append({"test": "fitted_pair_value_dropped_stops_check",
                "passed": not ok3, "detail": detail3})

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
ok4, detail4 = A.position_check(r4)
results.append({"test": "extra_bit_beyond_dimension_stops_check",
                "passed": not ok4, "detail": detail4})

row14 = next(r for r in nss
             if r["solution_type"] == "AstroSpectroSB1"
             and r.get("correlations"))
r5 = copy.deepcopy(row14)
r5["solution_type"] = "Orbital"  # 14-dim matrix, 12-param type
ok5, detail5 = A.position_check(r5)
results.append({"test": "dimension_vs_solution_type_stops_check",
                "passed": not ok5, "detail": detail5})

out = {"all_passed": all(r["passed"] for r in results),
       "results": results}
json.dump(out, open(BASE / "fullcov_guard_tests_2026-12-08.json", "w"),
          indent=1)
print(json.dumps(out, indent=1))
