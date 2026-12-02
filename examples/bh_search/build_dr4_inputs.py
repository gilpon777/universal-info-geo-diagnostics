"""DR4 入力の組立（2026-12-03 朝）。DR3 と同じ導出経路を DR4 の数値で再実行する。
- f95: 独立周辺 MC（DR3 の独立周辺 MC と同じ段。TI が Orbital 行に無いため
  semi_major_axis とその誤差を直接サンプルする）
- M_G: gaia_source の G 等級と視差から。M_G_corr = M_G - A_G_gsp(DR4)
- dcolour: (BP-RP) - (A_BP - A_RP) を DR3 と同じ主系列 locus と比較
- M1_range: [0.8*M1(M_G), 1.3*M1(M_G_corr)]、M1 は参照実装 v4 のアンカーで逆引き
- A_G_tge: 未取得のため None（GSP のみで判定し、TGE 依存部は記録で保留）
- #5/#10: 加速度解が未確認のため判定器に渡さず、理由つき保留として記録する
"""
import json, math, importlib.util
import numpy as np

spec = importlib.util.spec_from_file_location("r4", "dr4_apply_rules_v4.py"); r4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r4)
spec2 = importlib.util.spec_from_file_location("ad", "dr4_input_adapter.py"); ad = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(ad)

NUM = {4373996966286538240:1,4370422312249022848:2,4375405814342089344:3,4370723823251080832:4,
4373686556112920192:5,4373465352415301632:6,4374096880110414080:7,4373878115952155776:8,
4370289481799067008:9,4373814997114111744:10,4370722517581033088:11,4370246910083179136:12,
4375290679157690368:13}
LOCUS_G = np.array([0.2,2.0,3.0,4.0,4.8,5.35,6.0,7.0,8.4]); LOCUS_C = np.array([0.02,0.28,0.45,0.62,0.74,0.85,0.97,1.18,1.50])
FROZEN = {4:[0.05233166499420931,0.09913539779506524],6:[7.58,18.14],7:[0.03591066662087977,0.06671779870462954],
8:[0.024709736466311003,0.0766031920234604],9:[0.014168281215786137,0.024917291774521833],
12:[0.078,90.3],13:[0.04255985715166325,0.07198666889242408]}

def load(name):
    d = json.load(open("dr4_data/"+name)); b = d["body"]
    cols = [c["name"] for c in b["metadata"]]; raw = b["data"]
    return raw if (raw and isinstance(raw[0], dict)) else [dict(zip(cols, r)) for r in raw]

nss = load("nss_two_body_orbit_13.json"); gs = {r["source_id"]: r for r in load("gaia_source_13.json")}
ap = {}
for r in load("ap_xp_13.json"): ap.setdefault(r["source_id"], r)

def m1_from_mg(mg):
    return float(10 ** np.interp(mg, r4.ANCH_G[::-1], np.log10(np.array(r4.ANCH_M)[::-1])))

rng = np.random.default_rng(20261203)
inputs, provenance, results = {}, {}, {}
for sid, num in sorted(NUM.items(), key=lambda kv: kv[1]):
    sols = [r for r in nss if r["source_id"] == sid]
    g, a = gs[sid], ap.get(sid, {})
    MG = g["phot_g_mean_mag"] + 5*math.log10(g["parallax"]) - 10
    ag = a.get("ag_gspphot")
    MG0 = MG - ag if ag is not None else MG
    ebprp = (a["abp_gspphot"] - a["arp_gspphot"]) if a.get("abp_gspphot") is not None else 0.0
    dcol = (g["bp_rp"] - ebprp) - float(np.interp(MG0, LOCUS_G, LOCUS_C))
    m1r = [0.8*m1_from_mg(MG), 1.3*m1_from_mg(MG0)]
    provenance[num] = dict(source_id=str(sid), M_G=round(MG,4), A_G_gsp=ag, M_G_corr=round(MG0,4),
                           dcolour=round(dcol,4), M1_range=[round(x,4) for x in m1r],
                           solutions=[s["solution_type"] for s in sols])
    if num in (5, 10):
        results[num] = dict(label="判定保留（入力不足）", mass_axis="判定不能", phot_axis="判定不能",
                            reasons=["加速度解（nss_acceleration_astro）が未確認のため、軌道解の有無が未確定。解なしとは扱わない（追補5の状態分離）"], margins={}, judged=False)
        continue
    prim = next((s for s in sols if s["solution_type"]=="Orbital"), None) or \
           next((s for s in sols if s["solution_type"]=="AstroSpectroSB1"), None) or sols[0]
    a0 = rng.normal(prim["semi_major_axis"], prim["semi_major_axis_error"], 200000)
    plx = rng.normal(prim["parallax"], prim["parallax_error"], 200000)
    per = rng.normal(prim["period"], prim["period_error"], 200000)
    f = (a0/plx)**3/(per/365.25)**2
    f95 = [float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))]
    provenance[num].update(primary_solution=prim["solution_type"], f_plugin=round(float((prim["semi_major_axis"]/prim["parallax"])**3/(prim["period"]/365.25)**2),4),
                           f95_MC=[round(x,4) for x in f95])
    o = ad.build_input(num, True, solution="astrometric", f95=f95, M1_range=m1r, M_G=MG, M_G_corr=MG0,
                       dcolour=dcol, A_G_gsp=ag, A_G_tge=None, match="A", f95_frozen=FROZEN.get(num))
    inputs[num] = o
    results[num] = dict(r4.label(o), judged=True)

json.dump(dict(inputs={str(k): v for k, v in inputs.items()}, provenance={str(k): v for k, v in provenance.items()},
               results={str(k): v for k, v in results.items()}),
          open("dr4_inputs_results_2026-12-03.json","w"), ensure_ascii=False, indent=1)
for n in range(1, 14):
    r = results[n]; p = provenance[n]
    print(f'#{n:<2d} {r["label"]:<16s} f95={p.get("f95_MC")} M1={p["M1_range"]} dc={p["dcolour"]} sol={p.get("primary_solution","-")} margins={r["margins"]}')
