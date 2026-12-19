"""v186: Claude v183 review small verification. Injection/geometry only, no real kappa."""
import hashlib, json, time
from pathlib import Path
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u

t0=time.time(); BH=Path(__file__).resolve().parent
DATA=BH.parent/"info_geo_diag/void_validation/data"
v183=json.loads((BH/"v183_checks.json").read_text())
inj=v183["injection_only"]["lmax1535"]
real=np.array(inj["real_stack_x1e4"])
void=np.array(inj["void_centre"]["control_stack_x1e4"])
geo=np.array(inj["geometric"]["control_stack_x1e4"])
t_void=np.array(inj["void_centre"]["expected_diff_t_x1e4"])
t_geo=np.array(inj["geometric"]["expected_diff_t_x1e4"])

# 1. t column identity
diff_void=real-void; diff_geo=real-geo
t_check={
 "definition_in_code":"expected_diff_t_x1e4 = (real_stack - control_stack)*1e4 (v183_checks.py line 198)",
 "is_test_statistic":False,
 "diff_over_t_void":(diff_void/t_void).tolist(),
 "diff_over_t_geo":(diff_geo/t_geo).tolist(),
 "max_abs_deviation_from_1":float(max(np.max(np.abs(diff_void/t_void-1)),np.max(np.abs(diff_geo/t_geo-1)))),
 "control_sd_x1e4_void":inj["void_centre"]["control_stack_sd_x1e4"],
 "control_sd_x1e4_geo":inj["geometric"]["control_stack_sd_x1e4"],
 "rename_recommendation":"表見出しは t（幾何）/t（ボイド中心）→ 期待差 Δ_inj（幾何対照）/Δ_inj（ボイド中心対照）[×10^-4]。設計書の t（同時注入期待差、d=A·t+c）と同一量であり、検定統計量ではない旨を注記。JSONキー expected_diff_t_x1e4 は自己説明的なので維持可。",
 "sign_flip_unaffected":True,
 "sign_flip_centre_band":{"t_geo":float(t_geo[0]),"t_void":float(t_void[0])},
}

# 2. mechanism ratio
ratio=void/real
mech={
 "ratio_void_over_real_by_band":ratio.tolist(),
 "inner_bands0_3_ratio_min":float(ratio[:4].min()),"inner_bands0_3_ratio_max":float(ratio[:4].max()),
 "inner_bands0_3_ratio_mean":float(ratio[:4].mean()),
 "residual_real_minus_void_over_1p45":(real-void/1.45).tolist(),
 "residual_inner_range":[float((real-void/1.45)[:4].min()),float((real-void/1.45)[:4].max())],
 "outer_bands4_6_ratio":ratio[4:].tolist(),
 "note":"内側は振幅約1.45倍の写し、外側は符号・形が崩れる（θ割当てずれ＋壁位置ずれ）。",
}

# 3. precompute ratio from catalogue pref (v183 formula)
rows=[]
for line in (DATA/"boss_voids/mao2017_mrt.txt").read_text().splitlines():
    p=line.split()
    if len(p)==14 and p[0] in ("CMASS","LOWZ"): rows.append(p)
assert len(rows)==1228
sample=np.array([p[0]+" "+p[1] for p in rows]); bid=np.array([int(p[2]) for p in rows])
ra=np.array([float(p[3]) for p in rows]); dec=np.array([float(p[4]) for p in rows])
z=np.array([float(p[5]) for p in rows]); r=np.array([float(p[8]) for p in rows])
zz=np.concatenate([np.linspace(0,2,40001),np.linspace(2,1100,20001)[1:]])
Ez=np.sqrt(0.315*(1+zz)**3+0.685)
Dc=2997.92458*np.concatenate([[0],np.cumsum(0.5*(1/Ez[1:]+1/Ez[:-1])*np.diff(zz))])
dc=np.interp(z,zz,Dc); theta=np.degrees(np.arctan(r/dc)); H=0.674
pref=(1.5*0.315*(67.4/299792.458)**2*(1+z)*(dc/H)*(1-(dc/H)/(9346/H))*(r/H))
design180=json.loads((BH/"boss_prefix_design_v180.json").read_text())
key={(s,i):k for k,(s,i) in enumerate(zip(sample,bid))}
act=np.zeros(1228,bool)
for e in design180["samples"]["act_bands0_6_ge90"]["ids_sorted"]:
    s,i=e.rsplit("|",1); act[key[(s,int(i))]]=True
assert act.sum()==253
gal=SkyCoord(ra=ra*u.deg,dec=dec*u.deg).galactic
glat=gal.b.deg
ecl=np.abs(SkyCoord(l=gal.l.deg*u.deg,b=glat*u.deg,frame="galactic").barycentrictrueecliptic.lat.deg)
BB=[0,20,30,45,60,90]; EB=[0,20,40,60,90]
def cell(absb,abse):
    i=np.clip(np.searchsorted(BB,absb,side="right")-1,0,4)
    j=np.clip(np.searchsorted(EB,abse,side="right")-1,0,3)
    return i*4+j
cells=cell(np.abs(glat),ecl)
# expected drawn pref: for each real void, mean pref of pool in its cell (fallback all)
exp_pref=np.array([pref[cells==cells[k]].mean() if (cells==cells[k]).any() else pref.mean()
                   for k in np.where(act)[0]])
pre={
 "amplitude_definition":"中心帯振幅 ∝ pref（LOS中心値は全ボイド共通因子のため比では消える）。prefはv183式（Ωm=0.315,H0=67.4,χs=9346/0.674Mpc,dc・rはMpc/h）。",
 "pref_mean_pool1228":float(pref.mean()),"pref_mean_act253":float(pref[act].mean()),
 "ratio_pool_over_act253_unweighted":float(pref.mean()/pref[act].mean()),
 "pref_expected_drawn_strata_matched_mean":float(exp_pref.mean()),
 "ratio_strata_matched_over_act253":float(exp_pref.mean()/pref[act].mean()),
 "theta_median_pool_deg":float(np.median(theta)),"theta_median_act253_deg":float(np.median(theta[act])),
 "observed_stack_ratio_inner_mean":float(ratio[:4].mean()),
 "variants":{name:{"pool_over_act":float(f.mean()/f[act].mean()),
   "strata_over_act":float(np.array([f[cells==cells[k]].mean() for k in np.where(act)[0]]).mean()/f[act].mean())}
   for name,f in [("pref",pref),("pref_x_theta",pref*theta),("pref_x_theta2",pref*theta**2),
                  ("pref_beam_dilution",pref/(1+(0.5/theta)**2))]},
 "note":"prefのみでは1.09–1.12で観測1.43–1.47に届かない。pref×θ（層別）で1.39と近づく。対照中心ボイド自身のθが割当てθより大きい（プールθ中央値2.44°対ACT253 2.18°）ため、注入プロファイル幅が広く平滑化希釈が弱いことが主因とみられる。pref単独の事前計算では機構を説明しきれない。",
}

# 4. outer leakage
leak={
 "geo_control_bands4_6_x1e4":geo[4:].tolist(),
 "real_bands4_6_x1e4":real[4:].tolist(),
 "t_geo_bands4_6_x1e4":t_geo[4:].tolist(),
 "leakage_over_abs_t_geo":(np.abs(geo[4:])/np.abs(t_geo[4:])).tolist(),
 "note":"壁帯（帯5）でも漏れ−2.03はt_geo+8.69の23%。帯4はt自体が−1.28と小さく漏れが支配的。壁帯判定はフットプリント定義による漏れ量の不確かさに敏感。",
}
out={"version":"v186","date":"2026-12-19","real_kappa_read":False,
 "t_column":t_check,"mechanism":mech,"precompute_ratio":pre,"outer_leakage":leak,
 "warnings":["injection/geometry only; no real kappa read","pref ratio ignores theta-assignment disc-averaging differences and neighbour leakage"],
 "input_sha256":{f:hashlib.sha256((BH/f).read_bytes()).hexdigest() for f in
   ["v183_checks.json","v183_checks.md","boss_design_v183.md"]},
 "runtime_s":round(time.time()-t0,2)}
(BH/"v186_checks.json").write_text(json.dumps(out,indent=1,ensure_ascii=False))
print(json.dumps({"t_max_dev":t_check["max_abs_deviation_from_1"],
 "ratio_inner":ratio[:4].tolist(),"resid_inner":(real-void/1.45)[:4].tolist(),
 "precompute_unweighted":pre["ratio_pool_over_act253_unweighted"],
 "precompute_strata":pre["ratio_strata_matched_over_act253"],
 "leak_over_t":leak["leakage_over_abs_t_geo"]},indent=1))
