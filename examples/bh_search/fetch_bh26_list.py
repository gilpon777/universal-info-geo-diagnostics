#!/usr/bin/env python3
"""Fetch the official DR4 bh_two_body_orbit table listing (26 rows
expected) from ARI TAP for cross-matching against our 13.
Step 1: discover columns. Step 2: fetch source_id + identifiers."""
import json, urllib.parse, urllib.request, urllib.error, datetime

BASE = "https://gaia.ari.uni-heidelberg.de/tap/sync"

def q(adql, timeout=300):
    data = urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json",
         "QUERY": adql}).encode()
    r = urllib.request.Request(BASE, data=data,
                               headers={"User-Agent": "muse-bh26"})
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.load(resp)

keep = ["gaia_black_hole_candidate_id", "gaia_black_hole_name",
        "confidence_level", "refute_reason", "source_id",
        "special_solution_flag", "solution_type", "subtype"]
rows = q("SELECT " + ", ".join(keep) + " FROM gaiadr4.bh_two_body_orbit")
out = {"table": "gaiadr4.bh_two_body_orbit", "endpoint": "ARI TAP sync",
       "retrieved_at": datetime.datetime.now(
           datetime.timezone(datetime.timedelta(hours=9))).isoformat(),
       "columns_fetched": keep, "n_rows": len(rows["data"]),
       "metadata": rows.get("metadata"), "rows": rows["data"]}
with open("dr4_data/bh_two_body_orbit_all.json", "w") as f:
    json.dump(out, f)
print("rows:", len(rows["data"]))
