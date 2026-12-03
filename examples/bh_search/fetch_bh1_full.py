"""BH1 の bh_two_body_orbit 完全行を再取得する（全列、ARI）。"""
import json, urllib.request, urllib.parse, hashlib, datetime
Q = "SELECT * FROM gaiadr4.bh_two_body_orbit WHERE source_id = 4373465352415301632"
url = "https://gaia.ari.uni-heidelberg.de/tap/sync?" + urllib.parse.urlencode(
    {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": Q})
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=240) as r:
    raw = r.read()
body = json.loads(raw.decode())
cols = [c["name"] for c in body["metadata"]]
rows = [dict(zip(cols, x)) if isinstance(x, list) else x for x in body["data"]]
out = {"query": Q, "endpoint": "ARI", "retrieved_at": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat(),
       "n_rows": len(rows), "n_cols": len(cols), "columns": cols, "rows": rows,
       "sha256_body": hashlib.sha256(raw).hexdigest()}
json.dump(out, open("bh1_bh_fullrow_2026-12-03.json", "w"), indent=1)
print("rows:", len(rows), "cols:", len(cols))
print("has bit_index:", "bit_index" in cols, "| has correlations:", "correlations" in cols)
if rows:
    r0 = rows[0]
    print("bit_index:", r0.get("bit_index"))
    c = r0.get("correlations")
    print("correlations type/len:", type(c).__name__, (len(c) if hasattr(c, "__len__") else c))
