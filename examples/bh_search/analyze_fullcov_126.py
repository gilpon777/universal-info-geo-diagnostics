#!/usr/bin/env python3
"""Full-covariance MC for the 126 scan (v107-A C + A test).
For every object whose primary is Orbital/AstroSpectroSB1, recompute
f95 with the published correlations (dr4_fullcov_common.run_mc,
guard wired) and compare against the independent-marginal f95 in
the scan JSON and the official mass_function_astro. SB1 primaries
are skipped (parameter order unestablished)."""
import json
import numpy as np
import dr4_fullcov_common as C

nss = C.load_nss("dr4_data/nss_two_body_orbit_126.json")
scan = {r["source_id"]: r for r in
        json.load(open("bh126_two_mode_scan_2026-12-06.json"))["rows"]}
out = []
for sid, rec in sorted(scan.items()):
    prim_type = rec.get("primary_solution")
    if prim_type not in ("Orbital", "AstroSpectroSB1"):
        continue
    sols = [r for r in nss if str(r["source_id"]) == sid]
    prim = next((s for s in sols if s["solution_type"] == prim_type), None)
    if prim is None or prim.get("correlations") is None:
        continue
    bits = bin(int(prim["bit_index"])).count("1")
    try:
        vec = [float(x) for x in prim["correlations"]]
    except (TypeError, ValueError):
        continue
    if not all(np.isfinite(vec)):
        continue
    # n from the vector length; cross-check against bit_index.
    n_from_len = int((1 + (1 + 8 * len(vec)) ** 0.5) / 2)
    if n_from_len * (n_from_len - 1) // 2 != len(vec):
        continue
    if n_from_len != len(C.ORDERS[prim_type]):
        continue
    R = C.build_R(vec, n_from_len)
    res = C.run_mc(prim, R, seed=20261206)
    off = rec.get("official_f_astro")
    out.append({
        "source_id": sid, "name": rec["name"],
        "official_level": rec["official_level"],
        "primary_solution": prim_type,
        "f95_independent": rec["f95"],
        "f95_fullcov": res["f95_joint"], "mc_status": res["mc_status"],
        "bit_index_params": bits - 1, "n_from_corr_length": n_from_len,
        "official_f_astro": off,
        "official_inside_independent": bool(
            off is not None and rec["f95"][0] <= off <= rec["f95"][1]),
        "official_inside_fullcov": bool(
            off is not None and res["f95_joint"] is not None
            and res["f95_joint"][0] <= off <= res["f95_joint"][1])})
json.dump(out, open("bh126_fullcov_2026-12-07.json", "w"),
          ensure_ascii=False, indent=1)
l1 = [r for r in out if r["official_level"] == 1]
print("computed:", len(out), "| level1:", len(l1))
print("level1 inside: independent",
      sum(r["official_inside_independent"] for r in l1),
      "-> fullcov", sum(r["official_inside_fullcov"] for r in l1))
print("all inside: independent",
      sum(r["official_inside_independent"] for r in out),
      "-> fullcov", sum(r["official_inside_fullcov"] for r in out))
for r in l1:
    if r["official_inside_independent"] != r["official_inside_fullcov"]:
        print("changed:", r["name"], r["f95_independent"],
              "->", r["f95_fullcov"], "official", r["official_f_astro"])
