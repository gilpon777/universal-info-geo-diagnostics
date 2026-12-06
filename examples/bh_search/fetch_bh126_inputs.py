#!/usr/bin/env python3
"""Fetch NSS orbits + gaia_source + ap_xp GSP for all 126
bh_two_body_orbit source_ids (ESA TAP sync), for the two-mode
scan credibility test (v106)."""
import json, urllib.parse, urllib.request, datetime

d = json.load(open("dr4_data/bh_two_body_orbit_all.json"))
cols = [m["name"] for m in d["metadata"]]
rows = [dict(zip(cols, r)) for r in d["data"]]
ids = sorted({int(r["source_id"]) for r in rows})
print("unique source_ids:", len(ids))
IN = "(" + ",".join(str(i) for i in ids) + ")"

def q(adql, timeout=600):
    data = urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json",
         "QUERY": adql}).encode()
    r = urllib.request.Request("https://gea.esac.esa.int/tap-server/tap/sync",
                               data=data, headers={"User-Agent": "muse-bh126"})
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.load(resp)

def save(name, adql):
    body = q(adql)
    out = {"query": adql, "endpoint": "ESA TAP sync",
           "retrieved_at": datetime.datetime.now(
               datetime.timezone(datetime.timedelta(hours=9))).isoformat(),
           "metadata": body.get("metadata"), "data": body.get("data")}
    json.dump(out, open(f"dr4_data/{name}", "w"))
    print(name, "rows:", len(body["data"]))

save("nss_two_body_orbit_126.json",
     "SELECT * FROM gaiadr4.nss_two_body_orbit "
     f"WHERE source_id IN {IN}")
save("gaia_source_126.json",
     "SELECT source_id, ra, dec, parallax, parallax_error, "
     "phot_g_mean_mag, bp_rp FROM gaiadr4.gaia_source "
     f"WHERE source_id IN {IN}")
save("ap_xp_126.json",
     "SELECT * FROM gaiadr4.ap_xp "
     f"WHERE source_id IN {IN}")
