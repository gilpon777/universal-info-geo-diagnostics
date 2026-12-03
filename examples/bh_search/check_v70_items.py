"""v70 用の軽い確認：bh 26件の source_id 一覧と、epoch 製品の提供状況。"""
import json, urllib.request, urllib.parse
BASE = "https://gaia.ari.uni-heidelberg.de/tap/sync?"
def tap(q, timeout=120):
    url = BASE + urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q})
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())
try:
    b = tap("SELECT source_id FROM gaiadr4.bh_two_body_orbit")
    ids = [row[0] if isinstance(row, list) else row["source_id"] for row in b["data"]]
    print("bh rows:", len(ids))
    json.dump(ids, open("bh26_source_ids.json", "w"))
    print("saved bh26_source_ids.json")
except Exception as e:
    print("bh id query FAILED:", type(e).__name__, str(e)[:120])
try:
    b = tap("SELECT table_name FROM TAP_SCHEMA.tables WHERE table_name LIKE '%epoch%'")
    names = [row[0] if isinstance(row, list) else row["table_name"] for row in b["data"]]
    print("epoch tables on ARI:", names)
except Exception as e:
    print("epoch schema query FAILED:", type(e).__name__, str(e)[:120])
