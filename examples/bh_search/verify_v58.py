import json, math

def load(name):
    d = json.load(open(name))
    body = d["body"]
    meta = body["metadata"]
    cols = [c["name"] for c in meta]
    raw = body["data"]
    rows = raw if (raw and isinstance(raw[0], dict)) else [dict(zip(cols, r)) for r in raw]
    return d, cols, rows

out = {}

# --- row counts ---
for name in ["nss_two_body_orbit_13.json","rvs_two_body_orbit_13.json","nss_masses_13.json",
             "bh_two_body_orbit_13.json","nss_multiple_orbits_13.json","vari_compact_companion_13.json"]:
    try:
        d, cols, rows = load(name)
        out[name] = {"rows": len(rows), "endpoint": d["endpoint"], "retrieved_at": d["retrieved_at"]}
    except Exception as e:
        out[name] = {"error": str(e)}

print(json.dumps(out, indent=1, ensure_ascii=False))

# --- BH1: three solutions ---
_,_,nss = load("nss_two_body_orbit_13.json")
BH1 = 4373465352415301632
bh1_nss = [r for r in nss if r["source_id"]==BH1]
print("\nBH1 nss rows:", [(r["solution_type"], r.get("period"), r.get("eccentricity"), r.get("semi_major_axis"), r.get("parallax")) for r in bh1_nss])

_,bcols,bh = load("bh_two_body_orbit_13.json")
print("\nbh cols:", bcols)
for r in bh: print("BH row:", {k:r[k] for k in bcols})

_,_,rvs = load("rvs_two_body_orbit_13.json")
print("\nBH1 rvs rows:", [{k:r.get(k) for k in ("source_id","period","eccentricity","semi_major_axis","parallax")} for r in rvs if r["source_id"]==BH1])

# f_ast direct from inputs
def f_ast(a0, plx, period_d):
    return (a0/plx)**3 / (period_d/365.25)**2
for r in bh1_nss:
    if r.get("semi_major_axis") and r.get("parallax"):
        print("f_ast(nss Orbital) =", f_ast(r["semi_major_axis"], r["parallax"], r["period"]))
for r in bh:
    keys = {k.lower(): k for k in r}
    print("bh keys:", list(r.keys()))

# --- nss_masses BH1 ---
_,mcols,masses = load("nss_masses_13.json")
print("\nmasses cols:", mcols)
for r in masses:
    if r["source_id"]==BH1: print("masses BH1:", r)

# --- #9 solutions ---
N9 = 4370289481799067008
print("\n#9 nss:", [(r["solution_type"], r.get("period"), r.get("mass_function"), r.get("semi_amplitude_primary")) for r in nss if r["source_id"]==N9])
print("#9 rvs:", [(r.get("period"),) for r in rvs if r["source_id"]==N9])

# --- SB1 f_RV verification ---
print("\nSB1 f_RV check (table vs recomputed):")
for r in nss:
    if r["solution_type"]=="SB1" and r.get("semi_amplitude_primary") and r.get("mass_function"):
        K = r["semi_amplitude_primary"]; P = r["period"]; e = r["eccentricity"]
        f_rv = 1.036149e-7 * K**3 * P * (1-e*e)**1.5
        mf = r["mass_function"]
        tab = mf[0] if isinstance(mf, list) else mf
        print(f"  src {r['source_id']}: table={tab} recomputed={f_rv:.8g} rel.diff={(f_rv-tab)/tab:+.2%}")
