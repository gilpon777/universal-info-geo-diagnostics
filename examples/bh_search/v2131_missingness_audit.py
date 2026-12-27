#!/usr/bin/env python3
"""v213.1 missingness audit from v212_matrices.npz only.
No fetch/sim/kappa remeasurement. Exploratory/post-hoc, descriptive only.
Frozen v191 no-judgement unchanged; no significance/p/sigma conversion.
User approved 2026-12-27 (v213.1 audit execution).
"""
import csv, hashlib, json, math
from pathlib import Path
import numpy as np
import healpy as hp
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
NPZ = BASE / "v212_matrices.npz"
OUT_JSON = BASE / "v2131_missingness_audit.json"
OUT_MD = BASE / "v2131_missingness_audit.md"
OUT_CSV = BASE / "v2131_missing_cells.csv"
OUT_PNG = BASE / "v2131_missingness_sky_map.png"

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def f(x):
    x=float(x); return x if math.isfinite(x) else None
def stats(a):
    a=np.asarray(a,float); a=a[np.isfinite(a)]
    if len(a)==0: return {"n":0}
    return {"n":int(len(a)),"mean":f(a.mean()),"sd_ddof1":f(a.std(ddof=1)) if len(a)>1 else None,
            "median":f(np.median(a)),"min":f(a.min()),"max":f(a.max()),
            "q25":f(np.quantile(a,.25)),"q75":f(np.quantile(a,.75))}

d=np.load(NPZ)
idx=d["idx14"]; theta=d["slot_theta_deg"][idx]
ra=d["ctrl_ra_deg"][:,idx]; dec=d["ctrl_dec_deg"][:,idx]
glon=d["ctrl_gal_lon_deg"][:,idx]; glat=d["ctrl_gal_lat_deg"][:,idx]
mask=d["common_mask_nside256_galactic"]; nside=256
# pixel centres galactic
npix=hp.nside2npix(nside)
pix_theta,pix_phi=hp.pix2ang(nside,np.arange(npix))
pix_vec=hp.ang2vec(pix_theta,pix_phi)
# centre vectors galactic
cth=np.deg2rad(90-glat.ravel()); cph=np.deg2rad(glon.ravel())
cvec=hp.ang2vec(cth,cph)
centre_pix=hp.ang2pix(nside,cth,cph)
centre_valid=mask[centre_pix].reshape(150,14)
# signed distance approx: nearest opposite-class pixel centre
signed=np.empty(150*14)
for valid_flag,tree_mask,sign in [(True,~mask,1.0),(False,mask,-1.0)]:
    tree=cKDTree(pix_vec[tree_mask])
    sel=np.where(mask[centre_pix]==valid_flag)[0]
    dist,_=tree.query(cvec[sel],k=1)
    ang=np.rad2deg(2*np.arcsin(np.clip(dist/2,0,1)))
    signed[sel]=sign*ang
signed=signed.reshape(150,14)

configs={
 "band0":{"radius_deg":0.125*theta,"cov":d["ctrl_coverage_bands"][:,idx,0],
          "npix":d["ctrl_npix_bands"][:,idx,0],"nvalid":d["ctrl_nvalid_bands"][:,idx,0]},
 "aperture0p5deg":{"radius_deg":np.full(14,0.5),"cov":d["ctrl_coverage_aper"][:,idx],
          "npix":d["ctrl_npix_aper"][:,idx],"nvalid":d["ctrl_nvalid_aper"][:,idx]},
}
maps={
 "planck_unified":{"band0":(d["planck_unified_real_bands"][idx,0],d["planck_unified_ctrl_bands"][:,idx,0]),
                   "aperture0p5deg":(d["planck_unified_real_aper"][idx],d["planck_unified_ctrl_aper"][:,idx])},
 "act_unified":{"band0":(d["act_unified_real_bands"][idx,0],d["act_unified_ctrl_bands"][:,idx,0]),
                "aperture0p5deg":(d["act_unified_real_aper"][idx],d["act_unified_ctrl_aper"][:,idx])},
}

def dB(y,x,slots=None):
    if slots is None: slots=np.arange(14)
    return float(np.nanmean(y[slots]-np.nanmean(x[:,slots],axis=0))*1e4)
def nullB(x,slots=None,stacks=None):
    if slots is None: slots=np.arange(14)
    if stacks is None: stacks=np.arange(150)
    out=[]
    for r in stacks:
        others=np.array([t for t in range(150) if t!=r])
        terms=x[r,slots]-np.nanmean(x[np.ix_(others,slots)],axis=0)
        out.append(np.nanmean(terms)*1e4)
    return np.array(out)
def summ(y,x,slots=None,stacks=None):
    dv=dB(y,x,slots); nb=nullB(x,slots,stacks)
    return {"d_B_x1e4":f(dv),"null_B_sd_x1e4":f(nb.std(ddof=1)),"null_B_median_x1e4":f(np.median(nb)),
            "null_B_ge_dB_count":int((nb>=dv).sum()),"n_stacks":int(len(nb)),
            "exceedance_fraction_descriptive":f((nb>=dv).mean())}

result={"meta":{"input":"v212_matrices.npz","input_sha256":sha(NPZ),
  "script":"v2131_missingness_audit.py","common_mask":"PR3∩PR4 common mask NSIDE256 galactic, shared by Planck/ACT downstream measurement; missingness is not separate Planck/ACT observing-mask missingness",
  "mask_valid_fraction":f(mask.mean()),"pixel_scale_deg_approx":f(np.rad2deg(np.sqrt(4*np.pi/npix))),
  "signed_distance_definition":"approx: +nearest invalid pixel-centre distance if centre pixel valid; -nearest valid pixel-centre distance if centre pixel invalid. Not exact boundary distance.",
  "notes":["exploratory/post-hoc, descriptive only","frozen v191 no-judgement unchanged","no significance/p/sigma","main B definition retained; sensitivities not replacements","no fetch/sim/kappa remeasurement"]},
 "geometry":{},"slots":{},"statistics":{},"spatial":{}}

rows=[]
for name,cfg in configs.items():
    cov=cfg["cov"]; radius=np.broadcast_to(cfg["radius_deg"],(150,14))
    cls=np.where(cov==0,"missing",np.where(cov<1,"partial","full"))
    result["geometry"][name]={}
    for c in ["missing","partial","full"]:
        sel=cls==c
        result["geometry"][name][c]={"n":int(sel.sum()),"fraction":f(sel.mean()),
            "signed_distance_deg":stats(signed[sel]),"coverage":stats(cov[sel]),
            "centre_pixel_valid_fraction":f(centre_valid[sel].mean()),
            "radius_deg":stats(radius[sel]),
            "signed_distance_minus_radius_deg":stats((signed-radius)[sel])}
    result["geometry"][name]["boundary_crossing_cells_cov_between_0_1"]=int(((cov>0)&(cov<1)).sum())
    result["geometry"][name]["coverage_signed_distance_pearson_descriptive"]=f(np.corrcoef(cov.ravel(),signed.ravel())[0,1])
    # distance bins (signed): missing rate by bin
    bins=[-np.inf,-1,-0.5,-0.25,0,0.25,0.5,1,2,np.inf]
    bl=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        sel=(signed>=lo)&(signed<hi)
        bl.append({"signed_distance_bin_deg":[f(lo) if np.isfinite(lo) else None,f(hi) if np.isfinite(hi) else None],
                   "n_cells":int(sel.sum()),"n_missing":int((sel&(cov==0)).sum()),
                   "missing_rate":f((cov[sel]==0).mean()) if sel.sum() else None,
                   "n_partial":int((sel&(cov>0)&(cov<1)).sum())})
    result["geometry"][name]["signed_distance_bins"]=bl
    # slot table
    result["slots"][name]=[]
    for i in range(14):
        result["slots"][name].append({"slot_position_1based":i+1,"slot_index_in_131":int(idx[i]),
            "theta_deg":f(theta[i]),"radius_deg":f(cfg["radius_deg"][i]),
            "n_missing":int((cov[:,i]==0).sum()),"missing_rate":f((cov[:,i]==0).mean()),
            "n_partial":int(((cov[:,i]>0)&(cov[:,i]<1)).sum()),"mean_coverage":f(cov[:,i].mean()),
            "signed_distance_median_deg":f(np.median(signed[:,i]))})
    # missing rows csv (band0 and aperture)
    for r,i in zip(*np.where(cov==0)):
        rows.append({"statistic":name,"stack_id_1based":int(r+1),"slot_position_1based":int(i+1),
            "slot_index_in_131":int(idx[i]),"ra_deg":f(ra[r,i]),"dec_deg":f(dec[r,i]),
            "gal_lon_deg":f(glon[r,i]),"gal_lat_deg":f(glat[r,i]),"coverage":f(cov[r,i]),
            "npix_region":int(cfg["npix"][r,i]),"nvalid_region":int(cfg["nvalid"][r,i]),
            "centre_pixel_valid":bool(centre_valid[r,i]),"signed_distance_approx_deg":f(signed[r,i]),
            "radius_deg":f(radius[r,i]),"missing_reason":"coverage_zero_common_mask"})
    # spatial NN among missing cells (equatorial unit vectors)
    def vecs(ra_,dec_):
        return np.column_stack([np.cos(np.deg2rad(dec_))*np.cos(np.deg2rad(ra_)),
                                np.cos(np.deg2rad(dec_))*np.sin(np.deg2rad(ra_)),np.sin(np.deg2rad(dec_))])
    miss=np.where(cov==0)
    mv=vecs(ra[miss],dec[miss]); av=vecs(ra.ravel(),dec.ravel())
    def nn(v):
        if len(v)<2: return {"n":int(len(v))}
        dist,_=cKDTree(v).query(v,k=2)
        ang=np.rad2deg(2*np.arcsin(np.clip(dist[:,1]/2,0,1)))
        return stats(ang)
    per_slot={}
    for i in range(14):
        sel=np.where(cov[:,i]==0)[0]
        if len(sel): per_slot[str(i+1)]={"n_missing":int(len(sel)),"nn_deg":nn(vecs(ra[sel,i],dec[sel,i])),
                                        "ra_range_deg":[f(ra[sel,i].min()),f(ra[sel,i].max())],
                                        "dec_range_deg":[f(dec[sel,i].min()),f(dec[sel,i].max())]}
    result["spatial"][name]={"missing_nn_deg":nn(mv),"all_cells_nn_deg_reference":nn(av),
                             "per_slot_missing":per_slot,
                             "note":"NN descriptive; cells share stacks/slots and are not independent; no clustering significance"}

# statistics S0/S1/S2
for mapname,mp in maps.items():
    result["statistics"][mapname]={}
    for name,(y,x) in mp.items():
        cov=configs[name]["cov"]
        complete=np.where(np.all(cov>0,axis=1))[0]
        s0=summ(y,x); s1=summ(y,x,stacks=complete)
        # S1 d_B in v212 sensitivity used complete stacks for both? check: v212 table d differs, so control mean over complete only.
        # Recompute S1 properly: restrict control stacks for observed too, null LOO within complete set
        def summ_restricted(y,x,stacks):
            dv=float(np.nanmean(y-np.nanmean(x[stacks],axis=0))*1e4)
            nb=[]
            for r in stacks:
                others=np.array([t for t in stacks if t!=r])
                nb.append(np.nanmean(x[r]-np.nanmean(x[others],axis=0))*1e4)
            nb=np.array(nb)
            return {"d_B_x1e4":f(dv),"null_B_sd_x1e4":f(nb.std(ddof=1)),"null_B_median_x1e4":f(np.median(nb)),
                    "null_B_ge_dB_count":int((nb>=dv).sum()),"n_stacks":int(len(nb)),
                    "exceedance_fraction_descriptive":f((nb>=dv).mean())}
        s1=summ_restricted(y,x,complete)
        slot_contrib=[]
        ctrlmean=np.nanmean(x,axis=0)
        for i in range(14):
            loo_slots=np.array([j for j in range(14) if j!=i])
            loo=summ(y,x,slots=loo_slots)
            slot_contrib.append({"slot_position_1based":i+1,"n_missing":int((cov[:,i]==0).sum()),
                "slot_term_y_minus_ctrlmean_x1e4":f((y[i]-ctrlmean[i])*1e4),
                "contribution_to_dB_x1e4":f((y[i]-ctrlmean[i])*1e4/14),
                "leave_one_slot_out":loo})
        miss_slots=[i for i in range(14) if (cov[:,i]==0).any()]
        clean_slots=[i for i in range(14) if not (cov[:,i]==0).any()]
        result["statistics"][mapname][name]={"S0_current_B":s0,"S1_complete_stacks_only":s1,
            "S2_slot_contributions":slot_contrib,
            "missing_slots_1based":[i+1 for i in miss_slots],
            "mean_slot_term_missing_slots_x1e4":f(np.mean((y[miss_slots]-ctrlmean[miss_slots])*1e4)) if miss_slots else None,
            "mean_slot_term_clean_slots_x1e4":f(np.mean((y[clean_slots]-ctrlmean[clean_slots])*1e4)) if clean_slots else None}

OUT_JSON.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
with OUT_CSV.open("w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# sky map: band0 classification, RA/Dec scatter per slot colour? simple 2 panels
fig,axes=plt.subplots(1,2,figsize=(12,5),sharex=True,sharey=True)
for ax,name in zip(axes,["band0","aperture0p5deg"]):
    cov=configs[name]["cov"]
    for label,sel,kw in [("full",cov>=1,dict(s=4,alpha=.35)),("partial",(cov>0)&(cov<1),dict(s=18,alpha=.8)),
                         ("missing",cov==0,dict(s=55,marker="x"))]:
        ax.scatter(ra[sel],dec[sel],label=f"{label} n={sel.sum()}",**kw)
    ax.set_title(name); ax.set_xlabel("RA deg"); ax.grid(alpha=.3); ax.legend(fontsize=8)
axes[0].set_ylabel("Dec deg"); fig.suptitle("v213.1 control cells (150x14), common-mask coverage class")
fig.tight_layout(); fig.savefig(OUT_PNG,dpi=150); plt.close(fig)

# markdown
L=[]
L.append("# v213.1 欠損監査（探索的・事後、2026-12-27）\n")
L.append("凍結v191無判定不変。記述のみ（有意度・p値・σへ変換しない）。既存 `v212_matrices.npz` のみ、新規取得・sim・κ再測定なし。主条件B維持、感度は置き換えに使わない。\n")
L.append(f"入力sha256 `{result['meta']['input_sha256']}`。共通マスク（NSIDE256銀河座標、有効割合{mask.mean():.3f}）をPlanck/ACT共通の後段測定に使用。欠損は別々の観測マスク由来ではない。符号付き距離は画素中心間距離の近似（画素約0.23°）で境界への厳密距離ではない。\n")
for name in configs:
    L.append(f"## {name} 幾何\n")
    L.append("| 区分 | n | 符号付き距離中央値° | 範囲° | 中心画素有効率 | 被覆中央値 | 距離−半径中央値° |")
    L.append("|---|---:|---:|---|---:|---:|---:|")
    for c in ["missing","partial","full"]:
        g=result["geometry"][name][c]; sd=g["signed_distance_deg"]
        L.append(f"| {c} | {g['n']} | {sd['median']:+.2f} | {sd['min']:+.2f}〜{sd['max']:+.2f} | {g['centre_pixel_valid_fraction']:.2f} | {g['coverage']['median']:.3f} | {g['signed_distance_minus_radius_deg']['median']:+.2f} |")
    L.append(f"\n境界交差（0<被覆<1）{result['geometry'][name]['boundary_crossing_cells_cov_between_0_1']}セル。欠損NN距離中央値 {result['spatial'][name]['missing_nn_deg'].get('median',float('nan')):.2f}°（全セル参照 {result['spatial'][name]['all_cells_nn_deg_reference']['median']:.2f}°、記述のみ）。\n")
    L.append("スロット別欠損数: "+", ".join(f"{s['slot_position_1based']}:{s['n_missing']}" for s in result["slots"][name])+"\n")
for mapname in maps:
    L.append(f"## {mapname} 統計量への影響（×10⁻⁴）\n")
    L.append("| 統計量 | 条件 | d_B | null_B sd | null_B中央値 | null_B≥d_B | n |")
    L.append("|---|---|---:|---:|---:|---:|---:|")
    for name in configs:
        for cond,key in [("S0現行B","S0_current_B"),("S1完全スタック","S1_complete_stacks_only")]:
            s=result["statistics"][mapname][name][key]
            L.append(f"| {name} | {cond} | {s['d_B_x1e4']:+.1f} | {s['null_B_sd_x1e4']:.1f} | {s['null_B_median_x1e4']:+.1f} | {s['null_B_ge_dB_count']}/{s['n_stacks']} | {s['n_stacks']} |")
        st=result["statistics"][mapname][name]
        L.append(f"\n{name}: 欠損スロット平均項 {st['mean_slot_term_missing_slots_x1e4']:+.1f}、欠損なしスロット平均項 {st['mean_slot_term_clean_slots_x1e4']:+.1f}（スロット構成が違うため主結果の置き換えではない）。スロット別寄与・leave-one-slot-outはJSON。\n")
L.append("## 読み方\n")
L.append("- 欠損は共通マスク幾何で決まる。欠損セル中心は無効領域内側、部分被覆は境界近傍に多い（v213と一致）。")
L.append("- 空間依存性と統計量への影響は別問題。S1でsd・超過件数の記述は大きく動かないが、欠損の偏り自体を否定しない。")
L.append("- セルはスタック・スロット間で独立でない。NN・相関・割合は記述のみ。")
L.append("- スロット位置は1始まり（v213メモの位置表記は0始まりで、帯0欠損最大は本書位置5＝v213位置4）。")
L.append("- 成果物: py/json/md/csv/png。欠損セル一覧はCSV（帯0+開口）。")
OUT_MD.write_text("\n".join(L)+"\n")
print(json.dumps({"geometry":{k:{c:v["n"] for c,v in result["geometry"][k].items() if isinstance(v,dict) and "n" in v} for k in configs},
 "stats":{m:{n:result["statistics"][m][n]["S0_current_B"] for n in configs} for m in maps}},indent=2))
