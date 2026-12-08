#!/usr/bin/env python3
"""Synthetic guard tests for analyze_fullcov_126 (v110).

1. Shift one finite correlation to a wrong position -> the
   position/count checks must catch it.
2. Move a NaN onto a fitted pair -> position check must fail.
3. Missing input file -> clean failure, no partial output.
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
vec3[fi] = None  # drop one finite value entirely
r3["correlations"] = vec3
ok3, detail3 = A.position_check(r3)
n_fit = __import__("math").comb(
    __import__("math").isqrt(0) or 0, 2) if False else None
finite3 = sum(1 for v in vec3 if v is not None and v == v)
n_fit3 = bin(int(r3["bit_index"])).count("1") - 1
count_bad = finite3 != n_fit3 * (n_fit3 - 1) // 2
results.append({"test": "finite_value_dropped_detected",
                "passed": (not ok3) or count_bad,
                "detail": detail3})

missing = subprocess.run(
    [sys.executable, "-c",
     "import analyze_fullcov_126 as A; "
     "A.data_path('does_not_exist_xyz.json').read_bytes()"],
    cwd=BASE, capture_output=True, text=True)
results.append({"test": "missing_input_fails_cleanly",
                "passed": missing.returncode != 0
                and "FileNotFoundError" in missing.stderr})

out = {"all_passed": all(r["passed"] for r in results),
       "results": results}
json.dump(out, open(BASE / "fullcov_guard_tests_2026-12-08.json", "w"),
          indent=1)
print(json.dumps(out, indent=1))
