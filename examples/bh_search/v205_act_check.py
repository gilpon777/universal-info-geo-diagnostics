#!/usr/bin/env python3
"""v205 ACT check (Claude review follow-up): ACT kappa d for same 14 voids
(ACT already opened v191; frozen judgement unchanged) + noise
normalization descriptive check ACT vs Planck. Exploratory/post-hoc.
Operator: v194-style maps (alm trunc1024, filter l<2 zero ACT, smoothing
0.5deg, ud_grade256, galactic, common valid mask), band means via
healpy query_disc pixel-centre assignment (approx vs C kernel; Planck
14-void d0 compared with v204 value as calibration)."""
import hashlib, json, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np, healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
t0=time.time(); BH=Path(__file__).resolve().parent
DATA=BH.parent/"info_geo_diag/void_validation/data"; ACT=DATA/"act_dr6_lensing_v1"
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(1<<23),b""): h.update(c)
    return h.hexdigest()
zzg=np.concatenate([np.linspace(0,2,40001),np.linspace(2,1100,20001)[1:]])
Ez=np.sqrt(0.315*(1+zzg)**3+0.685)
Dc=2997.92458*np.concatenate([[0],np.cumsum(0.5*(1/Ez[1:]+1/Ez[:-1])*np.diff(zzg))])
dc_of=lambda z: np.interp(z,zzg,Dc)
rows=[p for p in (l.split() for l in (DATA/"boss_voids/mao2017_mrt.txt").read_text().splitlines())
      if len(p)==14 and p[0] in ("CMASS","LOWZ")]
b_sample=np.array([p[0]+" "+p[1] for p in rows]); b_bid=np.array([int(p[2]) for p in rows])
b_ra=np.array([float(p[3]) for p in rows]); b_dec=np.array([float(p[4]) for p in rows])
b_z=np.array([float(p[5]) for p in rows]); b_r=np.array([float(p[8]) for p in rows])
b_theta=np.degrees(np.arctan(b_r/dc_of(b_z)))
gal=SkyCoord(ra=b_ra*u.deg,dec=b_dec*u.deg).galactic; b_lon,b_lat=gal.l.deg,gal.b.deg
design180=json.loads((BH/"boss_prefix_design_v180.json").read_text())
key={(s,i):k for k,(s,i) in enumerate(zip(b_sample,b_bid))}
def ids_mask(name):
    m=np.zeros(1228,bool)
    for e in design180["samples"][name]["ids_sorted"]:
        s,i=e.rsplit("|",1); m[key[(s,int(i))]]=True
    return m
MAIN673=ids_mask("planck_bands0_6_ge90"); ACT253m=ids_mask("act_bands0_6_ge90")
overlap=np.where(MAIN673&ACT253m)[0]; assert len(overlap)==131
ctrl188=json.loads((BH/"boss_controls_v188.json").read_text())
act_ids=np.array([key[(e.rsplit("|",1)[0],int(e.rsplit("|",1)[1]))] for e in ctrl188["act253"]["void_ids"]])
pos={g:i for i,g in enumerate(act_ids)}; ov_pos=np.array([pos[g] for g in overlap])
ctrl_lon=np.array(ctrl188["act253"]["stacks_gal_lon_deg"])[:,ov_pos]
ctrl_lat=np.array(ctrl188["act253"]["stacks_gal_lat_deg"])[:,ov_pos]
def trunc_alm(alm,lmax=1024):
    alm=alm.astype(np.complex128); l0=hp.Alm.getlmax(len(alm)); ls,ms=hp.Alm.getlm(lmax)
    return alm[hp.Alm.getidx(l0,ls,ms)]
def alm_map256(a): return hp.ud_grade(hp.smoothing(hp.alm2map(a,512),fwhm=np.deg2rad(0.5),lmax=1024),256)
pr3_alm=trunc_alm(hp.read_alm(DATA/"lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits")
                  -hp.read_alm(DATA/"lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits"))
filt=np.loadtxt(ACT/"kappa_filter_act_dr6_lensing_v1_baseline.txt"); fl=filt[:1025,1]
k_planck=alm_map256(pr3_alm)
alm_act=trunc_alm(hp.read_alm(str(ACT/"kappa_alm_data_act_dr6_lensing_v1_baseline.fits")))
n_nonfinite=int((~np.isfinite(alm_act)).sum()); alm_act[~np.isfinite(alm_act)]=0.0
alm_act_f=hp.almxfl(alm_act,fl)
rot=hp.Rotator(coord=["C","G"]); k_act=alm_map256(rot.rotate_alm(alm_act_f))
pr3_cov=hp.ud_grade(hp.read_map(DATA/"lensing/COM_Lensing_4096_R3.00/mask.fits.gz"),256)
pr4_cov=hp.ud_grade(hp.read_map(DATA/"planck_pr4_lensing/PR4_variations/mask.fits.gz"),256)
act_frac_eq=np.load(ACT/"mask_act_dr6_baseline_nside256_equatorial.npz")["frac_ge_0p99"]
act_valid_gal=rot.rotate_map_pixel((act_frac_eq>=0.99).astype(float))>=0.99
common=(pr3_cov>=0.99)&(pr4_cov>=0.99)&act_valid_gal&np.isfinite(k_planck)&np.isfinite(k_act)
EDGES=np.array([0,.125,.25,.375,.5,1.0,1.4,1.8]); NB=7
VEC=np.array(hp.pix2vec(256,np.arange(hp.nside2npix(256)))).T
def measure(lons,lats,ths,kmap):
    out=np.full((len(lons),NB),np.nan); cov=np.zeros((len(lons),NB))
    for i in range(len(lons)):
        c=hp.ang2vec(np.deg2rad(90-lats[i]),np.deg2rad(lons[i]))
        pix=hp.query_disc(256,c,np.deg2rad(EDGES[-1]*ths[i]),inclusive=True)
        ang=np.degrees(np.arccos(np.clip(VEC[pix]@c,-1,1)))/ths[i]
        band=np.searchsorted(EDGES,ang,side="right")-1
        for b in range(NB):
            sel=pix[band==b]; ok=sel[common[sel]]
            cov[i,b]=len(ok)/max(len(sel),1)
            if len(ok): out[i,b]=kmap[ok].mean()
    return out,cov
systems=b_sample[overlap]
idx14=np.where(systems=="LOWZ North")[0]; idx117=np.array([i for i in range(131) if i not in set(idx14.tolist())])
assert len(idx14)==14
res={}
for name,kmap in [("planck",k_planck),("act",k_act)]:
    real,cov=measure(b_lon[overlap],b_lat[overlap],b_theta[overlap],kmap)
    ctrl=np.array([measure(ctrl_lon[s],ctrl_lat[s],b_theta[overlap],kmap)[0] for s in range(150)])
    with np.errstate(invalid="ignore"):
        ctrl_mean=np.nanmean(ctrl,axis=0); d_pervoid=(real-ctrl_mean)*1e4
        ctrl_stack=np.nanmean(ctrl,axis=1)*1e4
    groups={}
    for g,idx in [("lowz14",idx14),("remaining117",idx117),("overlap131",np.arange(131))]:
        groups[g]={"real_bands_x1e4":(np.nanmean(real[idx],axis=0)*1e4).tolist(),
                   "ctrl_bands_x1e4":(np.nanmean(ctrl_mean[idx],axis=0)*1e4).tolist(),
                   "d_bands_x1e4":np.nanmean(d_pervoid[idx],axis=0).tolist(),
                   "d0_pervoid_x1e4":d_pervoid[idx,0].tolist(),
                   "coverage_band0_mean":float(cov[idx,0].mean())}
    res[name]={"groups":groups,
               "map_rms_common_valid_x1e4":float(np.sqrt(np.mean(kmap[common]**2))*1e4),
               "map_mean_common_valid_x1e4":float(kmap[common].mean()*1e4),
               "map_sd_common_valid_x1e4":float(kmap[common].std()*1e4),
               "ctrl_stack_sd_bands_x1e4":ctrl_stack.std(axis=0,ddof=1).tolist(),
               "pervoid_real_sd_band0_x1e4":float(np.nanstd(real[:,0],ddof=1)*1e4)}
    print(name,"d14",groups["lowz14"]["d_bands_x1e4"],"d117_0",groups["remaining117"]["d_bands_x1e4"][0],flush=True)
# alm power normalization descriptive
def alm_power(a):
    ls,ms=hp.Alm.getlm(1024); p=np.abs(a)**2
    return {"sum_abs2":float(p.sum()),"l2_40":float(p[(ls>=2)&(ls<40)].sum()),
            "l40_300":float(p[(ls>=40)&(ls<300)].sum()),"l300_1024":float(p[ls>=300].sum())}
out={"round":"v205_act_check","timestamp_jst":datetime.now(timezone(timedelta(hours=9))).isoformat(),
 "label":"exploratory/post-hoc; ACT opened v191, frozen judgement unchanged; descriptive",
 "note_claude_review":"noise normalization claims text not in workspace; verified map-level normalization descriptively (rms/sd/alm power/control-stack sd, same operator/mask)",
 "operator":"v194-style maps, common valid mask, query_disc pixel-centre bands (approx vs C kernel)",
 "act_alm_nonfinite_replaced":n_nonfinite,"filter_zero_l":[0,1],
 "fsky_common":float(common.mean()),"results":res,
 "alm_power":{"planck_pr3_dat_minus_mf":alm_power(pr3_alm),"act_filtered":alm_power(alm_act_f)},
 "planck_d0_14_calibration_vs_v204_205p08":res["planck"]["groups"]["lowz14"]["d_bands_x1e4"][0],
 "elapsed_s":round(time.time()-t0,1)}
(BH/"v205_act_check.json").write_text(json.dumps(out,ensure_ascii=False,indent=1))
print(json.dumps({k:res[k]["groups"]["lowz14"]["d_bands_x1e4"] for k in res},indent=1))
print("rms",res["planck"]["map_rms_common_valid_x1e4"],res["act"]["map_rms_common_valid_x1e4"])
