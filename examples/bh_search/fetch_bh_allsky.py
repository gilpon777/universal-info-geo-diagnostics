"""bh_two_body_orbit 全行の取得（ARI）：plug-in f と公表 f_astro の比を全行で見る。"""
import json, time, urllib.request, urllib.parse
Q = ("SELECT source_id, semi_major_axis, parallax, period, mass_function_astro, "
     "mass_function_spectro, m1, m2, fluxratio, combination_method "
     "FROM gaiadr4.bh_two_body_orbit")
url = "https://gaia.ari.uni-heidelberg.de/tap/sync?" + urllib.parse.urlencode(
    {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": Q})
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=280) as r:
    body = json.loads(r.read().decode())
cols = [c["name"] for c in body["metadata"]]
rows = [dict(zip(cols, x)) if isinstance(x, list) else x for x in body["data"]]
out = []
for r in rows:
    if r["semi_major_axis"] and r["parallax"] and r["period"] and r["mass_function_astro"]:
        f_plug = (r["semi_major_axis"] / r["parallax"]) ** 3 / (r["period"] / 365.25) ** 2
        out.append({**r, "f_plugin": f_plug, "ratio": r["mass_function_astro"] / f_plug})
    else:
        out.append({**r, "f_plugin": None, "ratio": None})
json.dump(out, open("bh_allsky_check_2026-12-03.json", "w"), indent=1)
for o in out:
    print(o["source_id"], "f_plugin=", None if o["f_plugin"] is None else round(o["f_plugin"], 4),
          "f_pub=", o["mass_function_astro"], "ratio=", None if o["ratio"] is None else round(o["ratio"], 5),
          "| method:", o["combination_method"])
print("rows:", len(out))
