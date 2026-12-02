import json, math, random
random.seed(20261202)

def load(name):
    d = json.load(open("dr4_data/"+name)); b = d["body"]
    cols = [c["name"] for c in b["metadata"]]; raw = b["data"]
    rows = raw if (raw and isinstance(raw[0], dict)) else [dict(zip(cols, r)) for r in raw]
    return d, b["metadata"], rows

# (f) a0_ref description in bh table metadata
_, meta_bh, bh = load("bh_two_body_orbit_13.json")
for c in meta_bh:
    if c["name"] in ("a0_ref","combination_method","mass_function_astro"):
        print("(f)", c["name"], "->", c.get("description"))
r = bh[0]
print("\n(a) Gaussian MC from bh-table marginal errors (independent):")
N=400000; fs=[]
for _ in range(N):
    a0 = random.gauss(r["semi_major_axis"], r["semi_major_axis_error"])
    plx = random.gauss(r["parallax"], r["parallax_error"])
    P = random.gauss(r["period"], r["period_error"])
    fs.append((a0/plx)**3/(P/365.25)**2)
fs.sort()
print("   median %.4f  95%% CI [%.4f, %.4f]   published: 7.6633 [7.4084, 7.9133]" % (fs[N//2], fs[int(N*0.025)], fs[int(N*0.975)]))

print("\n(b) M2^3/(M1+M2)^2 identity check (bh row):")
val = r["m2"]**3/(r["m1"]+r["m2"])**2
print("   = %.5f   vs mass_function_astro %.5f   vs mass_function_spectro %.5f" % (val, r["mass_function_astro"], r["mass_function_spectro"]))

# (c) #9 period consistency
_,_,nss = load("nss_two_body_orbit_13.json"); _,_,rvs = load("rvs_two_body_orbit_13.json")
N9=4370289481799067008
print("\n(c) #9 periods with errors:")
for t,rows in [("nss",nss),("rvs",rvs)]:
    for x in rows:
        if x["source_id"]==N9: print("   ", t, x.get("solution_type"), x.get("period"), "+/-", x.get("period_error"))

# (d) solution_id distinctness
print("\n(d) distinct solution_id: nss:", len(set(x["solution_id"] for x in nss)), "of", len(nss),
      "| rvs:", len(set(x["solution_id"] for x in rvs)), "of", len(rvs))
_,_,masses = load("nss_masses_13.json")
print("    masses solution_ids:", sorted(set(x["solution_id"] for x in masses))[:3], "... total distinct", len(set(x["solution_id"] for x in masses)))

# (e) #9 masses row
print("\n(e) masses rows with missing m2 centre:")
for x in masses:
    if x.get("m2") is None: print("   num src", x["source_id"], "m2:", x.get("m2"), "lower:", x.get("m2_lower"), "upper:", x.get("m2_upper"))
