import json, csv, io

NUM = {4373996966286538240:1,4370422312249022848:2,4375405814342089344:3,4370723823251080832:4,
4373686556112920192:5,4373465352415301632:6,4374096880110414080:7,4373878115952155776:8,
4370289481799067008:9,4373814997114111744:10,4370722517581033088:11,4370246910083179136:12,
4375290679157690368:13}

def load(name):
    d = json.load(open("dr4_data/"+name)); b = d["body"]
    cols = [c["name"] for c in b["metadata"]]; raw = b["data"]
    rows = raw if (raw and isinstance(raw[0], dict)) else [dict(zip(cols, r)) for r in raw]
    return d, rows

def mf_split(v):
    if isinstance(v, list): return v[0], (v[1] if len(v)>1 else None)
    return v, None

def state(c, lo, hi):
    if c is not None and lo is not None and hi is not None: return "centre_and_interval"
    if c is None and lo is not None and hi is not None: return "interval_only"
    if c is None and lo is not None and hi is None: return "lower_only"
    if c is None and lo is None and hi is not None: return "upper_only"
    if c is not None: return "centre_only"
    return "none"

dn, nss = load("nss_two_body_orbit_13.json")
dr, rvs = load("rvs_two_body_orbit_13.json")
db, bh  = load("bh_two_body_orbit_13.json")
out = io.StringIO(); w = csv.writer(out)
w.writerow(["source_table","endpoint","retrieved_at","num","source_id","solution_id","solution_type","period_d","period_error","eccentricity",
            "parallax_mas","parallax_error","semi_major_axis_mas","a_thiele_innes","b_thiele_innes",
            "f_thiele_innes","g_thiele_innes","semi_amplitude_primary_kms","mass_function_spectro_value","mass_function_spectro_second",
            "mass_function_astro_value","inclination_deg"])
for tbl, dd, rows in [("nss_two_body_orbit", dn, nss), ("rvs_two_body_orbit", dr, rvs)]:
    for r in rows:
        mv, ms = mf_split(r.get("mass_function"))
        w.writerow([tbl, dd["endpoint"], dd["retrieved_at"], NUM.get(r["source_id"]), str(r["source_id"]), r.get("solution_id"), r.get("solution_type"),
                    r.get("period"), r.get("period_error"), r.get("eccentricity"), r.get("parallax"),
                    r.get("parallax_error"), r.get("semi_major_axis"), r.get("a_thiele_innes"),
                    r.get("b_thiele_innes"), r.get("f_thiele_innes"), r.get("g_thiele_innes"),
                    r.get("semi_amplitude_primary"), mv, ms, None, r.get("inclination")])
for r in bh:
    w.writerow(["bh_two_body_orbit", db["endpoint"], db["retrieved_at"], NUM.get(r["source_id"]), str(r["source_id"]), None, r.get("solution_type"),
                r.get("period"), r.get("period_error"), r.get("eccentricity"), r.get("parallax"),
                r.get("parallax_error"), r.get("semi_major_axis"), None, None, None, None, None,
                r.get("mass_function_spectro"), None, r.get("mass_function_astro"), r.get("inclination")])
open("dr4_solutions_flat_2026-12-02.csv","w").write(out.getvalue())

dm, masses = load("nss_masses_13.json")
out = io.StringIO(); w = csv.writer(out)
w.writerow(["source_table","endpoint","retrieved_at","num","source_id","solution_id","combination_method","m1","m1_lower","m1_upper","m1_state","m2","m2_lower","m2_upper","m2_state","fluxratio"])
for r in masses:
    w.writerow(["nss_masses", dm["endpoint"], dm["retrieved_at"], NUM.get(r["source_id"]), str(r["source_id"]), r.get("solution_id"), r.get("combination_method"),
                r.get("m1"), r.get("m1_lower"), r.get("m1_upper"), state(r.get("m1"), r.get("m1_lower"), r.get("m1_upper")),
                r.get("m2"), r.get("m2_lower"), r.get("m2_upper"), state(r.get("m2"), r.get("m2_lower"), r.get("m2_upper")), r.get("fluxratio")])
for r in bh:
    w.writerow(["bh_two_body_orbit", db["endpoint"], db["retrieved_at"], NUM.get(r["source_id"]), str(r["source_id"]), None, r.get("combination_method"),
                r.get("m1"), r.get("m1_lower"), r.get("m1_upper"), state(r.get("m1"), r.get("m1_lower"), r.get("m1_upper")),
                r.get("m2"), r.get("m2_lower"), r.get("m2_upper"), state(r.get("m2"), r.get("m2_lower"), r.get("m2_upper")), r.get("fluxratio")])
open("dr4_masses_flat_2026-12-02.csv","w").write(out.getvalue())

_, gs = load("gaia_source_13.json")
_, ap = load("ap_xp_13.json")
apmap = {}
for r in ap: apmap.setdefault(r["source_id"], r)
out = io.StringIO(); w = csv.writer(out)
w.writerow(["num","source_id","parallax_mas","phot_g_mean_mag","bp_rp","gsp_libname","ag_gspphot","ag_lower","ag_upper","azero_gspphot","azero_lower","azero_upper"])
for r in gs:
    a = apmap.get(r["source_id"], {})
    w.writerow([NUM.get(r["source_id"]), str(r["source_id"]), r.get("parallax"), r.get("phot_g_mean_mag"),
                r.get("bp_rp"), a.get("libname_gspphot"), a.get("ag_gspphot"), a.get("ag_gspphot_lower"),
                a.get("ag_gspphot_upper"), a.get("azero_gspphot"), a.get("azero_gspphot_lower"), a.get("azero_gspphot_upper")])
open("dr4_photometry_flat_2026-12-02.csv","w").write(out.getvalue())
print("flat CSVs rebuilt (v2)")
