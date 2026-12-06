#!/usr/bin/env python3
"""Decompose the 9 level-1 f95-vs-official mismatches (v106-A A).
Per object: plug-in f from the bh table's OWN elements vs the
published mass_function_astro (same test as the BH1 investigation),
our primary solution type, and our f95."""
import json

def load(name):
    d = json.load(open("dr4_data/" + name))
    cols = [c["name"] for c in d["metadata"]]
    raw = d["data"]
    return raw if (raw and isinstance(raw[0], dict)) else \
        [dict(zip(cols, r)) for r in raw]

el = {r["source_id"]: r for r in load("bh26_elements.json")}
scan = {r["source_id"]: r for r in
        json.load(open("bh126_two_mode_scan_2026-12-06.json"))["rows"]}
rows = []
for sid, e in el.items():
    plug = (e["semi_major_axis"] / e["parallax"]) ** 3 \
        / (e["period"] / 365.25) ** 2
    s = scan[str(sid)]
    inside = s["f95"][0] <= e["mass_function_astro"] <= s["f95"][1]
    rows.append({"name": s["name"], "official_f": e["mass_function_astro"],
                 "plugin_from_bh_elements": round(plug, 4),
                 "ratio_official_over_plugin": round(
                     e["mass_function_astro"] / plug, 4),
                 "our_primary": s.get("primary_solution"),
                 "our_f95": s["f95"], "official_inside_our_f95": inside})
rows.sort(key=lambda r: r["official_inside_our_f95"])
json.dump(rows, open("bh126_f_mismatch_2026-12-06.json", "w"),
          ensure_ascii=False, indent=1)
for r in rows:
    print(r["name"], "| official", r["official_f"],
          "| plug-in(bh elem)", r["plugin_from_bh_elements"],
          "| ratio", r["ratio_official_over_plugin"],
          "| prim", r["our_primary"], "| inside:", r["official_inside_our_f95"])
