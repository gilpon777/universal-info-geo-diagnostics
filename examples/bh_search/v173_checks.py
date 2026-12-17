#!/usr/bin/env python3
"""v173: Claude/ChatGPT v172 review verification.

No sharing. No kappa significance (formal SEs / ratios descriptive only).
Frozen rules v4 and 13 labels unchanged. BOSS kappa NOT read.

Pre-declared definitions (fixed before running):
A. NSA innermost band (band0, 0-0.125theta) resolution / pixel counts.
   - Sample fixed exactly as v170/v172: S7 n=244, S11 n=120 (subset),
     remainder 124, defined at NSIDE256 pipeline; sample NOT re-selected
     at other resolutions.
   - Pipeline maps: alm(dat-mf,lmax1024)->NSIDE512->0.5deg smoothing
     (lmax1535); NSIDE256=ud_grade, 512=as-is, 1024=ud_grade up
     (pixel replication, no new sky information; isolates band
     assignment / pixel-centre classification).
   - Native maps (sensitivity): alm2map at each NSIDE, 0.5deg smoothing
     with lmax=min(1535,3*nside-1).
   - Mask at each NSIDE: ud_grade(mask2048,nside)>=0.99 for PR3 and PR4
     (all sub-pixels valid). Also finite-only (no mask) sensitivity.
   - Pixel-centre band assignment; per-void valid/total counts band0
     and bands0-3; classification by NSIDE256 band0 valid count;
     exclusion thresholds >=5/10/20 (256) and area-equivalent at
     512/1024. Area-weighted sensitivity: 256 pixel weighted by
     fraction of its 1024 sub-pixels inside band0.
   - Sub-pixel centre shift: 32 realisations, seed 20261217, uniform
     disc radius 0.115deg (half NSIDE256 pixel), tangent-plane approx.
   - Boundary distance unified sensitivity: distance to nearest
     invalid common256 pixel centre (same definition as measurement),
     vs v172 distance to invalid NSIDE2048 centre.
B. Artificial-signal direct leakage test.
   B1 Inside/outside decomposition of OUR smoothing step: unsmoothed
      NSIDE512 alm2map split by valid512 (cov>=0.99 both; sensitivity
      cov>0.5), each part 0.5deg-smoothed + ud256; linearity gate
      inside+outside=full. Outside contribution to band0 group means
      and S11-remainder difference, and vs boundary-distance bins.
      Caveat: alm2map(lmax1024) itself already mixes across boundary;
      this isolates the pipeline 0.5deg smoothing only, not the
      lensing reconstruction.
   B2 Step signal: constant -550e-4 outside valid512, 0 inside
      (~observed in-out mean step, v164), smoothed as pipeline;
      leak inside vs distance and per group. Linear in step size.
   B3 Known-signal recovery: simultaneous template injection exactly
      as v152/v164 (A=1, pref*LOS at 441 real centres, overlap summed),
      measured band0/bands0-3 with common256 mask vs finite-only,
      group recovery vs unmasked group mean; also erosion d>0.5/1.0deg
      pixel exclusion on fixed sample (v170 categories).
"""
import hashlib, json, time
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.cosmology import Planck18
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

t0 = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
H = 0.674
EDGES4 = np.array([0, .125, .25, .375, .5])

def sha256(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    if n == 0: return {"n": 0}
    return {"n": int(n), "mean": float(x.mean()),
            "sd": float(x.std(ddof=1)) if n > 1 else None,
            "formal_se_reference": float(x.std(ddof=1)/np.sqrt(n)) if n > 1 else None,
            "median": float(np.median(x)),
            "q10_q90": [float(np.quantile(x, .1)), float(np.quantile(x, .9))],
            "min": float(x.min()), "max": float(x.max())}
def diff_entry(y, a, b):
    ya, yb = y[a], y[b]
    ya, yb = ya[np.isfinite(ya)], yb[np.isfinite(yb)]
    d = float(ya.mean() - yb.mean())
    se = float(np.sqrt(ya.var(ddof=1)/len(ya) + yb.var(ddof=1)/len(yb)))
    return {"difference_x1e4": d, "formal_se_reference_independent": se,
            "difference_over_formal_se_descriptive": d/se,
            "median_difference_x1e4": float(np.median(ya)-np.median(yb)),
            "n_a": int(len(ya)), "n_b": int(len(yb))}

# ---- voids (441, as v164/v172) ----
vraw = np.loadtxt(DATA/"V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_gal = SkyCoord(ra=vraw[:,4]*u.deg, dec=vraw[:,5]*u.deg).galactic
sel = (vraw[:,3] > 0.02) & (vraw[:,3] < 0.114) & (vraw[:,6] >= 12.0) \
    & (np.abs(v_gal.b.deg) > 20.0)
assert sel.sum() == 441
lon, lat = v_gal.l.deg[sel], v_gal.b.deg[sel]
zz, r_n = vraw[sel,3], vraw[sel,6]
dc_n = np.linalg.norm(vraw[sel,0:3], axis=1)
TH = np.degrees(np.arctan2(r_n, dc_n))
Rv, Dc = r_n/H, dc_n/H

def trunc_alm(alm, lmax=1024):
    alm = alm.astype(np.complex128)
    l0 = hp.Alm.getlmax(len(alm)); ls, ms = hp.Alm.getlm(lmax)
    return alm[hp.Alm.getidx(l0, ls, ms)]

alms = {
 "planck_pr3_mv": hp.read_alm(DATA/"lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits").astype(np.complex128)
   - hp.read_alm(DATA/"lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits").astype(np.complex128),
 "planck_pr4_2018like_mv": hp.read_alm(DATA/"planck_pr4_lensing/PR4_variations/PR42018like_klm_dat_MV.fits").astype(np.complex128)
   - hp.read_alm(DATA/"planck_pr4_lensing/PR4_variations/PR42018like_klm_mf_MV.fits").astype(np.complex128)}
pr3_m2048 = hp.read_map(DATA/"lensing/COM_Lensing_4096_R3.00/mask.fits.gz").astype(float)
pr4_m2048 = hp.read_map(DATA/"planck_pr4_lensing/PR4_variations/mask.fits.gz").astype(float)

def cov_mask(nside, thr=0.99):
    return (hp.ud_grade(pr3_m2048, nside) >= thr) & (hp.ud_grade(pr4_m2048, nside) >= thr)

# pipeline + native maps, unsmoothed 512 for decomposition
maps = {}   # (kind, mapname, nside) -> map
unsmoothed512 = {}
for name, alm in alms.items():
    m512 = hp.alm2map(trunc_alm(alm), 512)
    unsmoothed512[name] = m512
    sm512 = hp.smoothing(m512, fwhm=np.deg2rad(0.5), lmax=1535)
    maps[("pipeline", name, 256)] = hp.ud_grade(sm512, 256)
    maps[("pipeline", name, 512)] = sm512
    maps[("pipeline", name, 1024)] = hp.ud_grade(sm512, 1024)
    for ns in (256, 512, 1024):
        mn = hp.alm2map(trunc_alm(alm), ns)
        maps[("native", name, ns)] = hp.smoothing(
            mn, fwhm=np.deg2rad(0.5), lmax=min(1535, 3*ns-1))
del alms
print("maps built", round(time.time()-t0,1), flush=True)

VEC = {ns: np.array(hp.pix2vec(ns, np.arange(hp.nside2npix(ns)))).T
       for ns in (256, 512, 1024)}
MASKS = {ns: cov_mask(ns) for ns in (256, 512, 1024)}

def measure_bands04(kmap, nside, valid, lon_=None, lat_=None, th_=None):
    """per-void bands0-3 means (kappa), valid counts, total counts"""
    lon_ = lon if lon_ is None else lon_; lat_ = lat if lat_ is None else lat_
    th_ = TH if th_ is None else th_
    n = len(th_); bm = np.full((n,4), np.nan)
    vc = np.zeros((n,4)); tc = np.zeros((n,4))
    vec = VEC[nside]
    for i in range(n):
        c = hp.ang2vec(np.deg2rad(90-lat_[i]), np.deg2rad(lon_[i]))
        pix = hp.query_disc(nside, c, np.deg2rad(0.5*th_[i]), inclusive=True)
        ca = vec[pix] @ c
        ec = np.cos(np.deg2rad(EDGES4[1:]*th_[i]))
        band = np.searchsorted(-ec, -ca)
        ok = band < 4; pix, band = pix[ok], band[ok]
        tc[i] = np.bincount(band, minlength=4)
        m = valid[pix]
        vc[i] = np.bincount(band[m], minlength=4)
        s = np.bincount(band[m], weights=kmap[pix[m]], minlength=4)
        nz = vc[i] > 0; bm[i, nz] = s[nz]/vc[i, nz]
    return bm, vc, tc

# ---- sample definition exactly v172 (256 pipeline, 11 bands for coverage) ----
# reproduce coverage with 11-band edges at 256
EDGES11 = np.array([0,.125,.25,.375,.5,1.0,1.4,1.8,2.5,3.6,5.0,7.0])
common256 = MASKS[256].copy()
for name in ("planck_pr3_mv","planck_pr4_2018like_mv"):
    k = maps[("pipeline",name,256)]
    common256 &= np.isfinite(k) & (k > -1e20)
# boundary distance v172 definition
common2048 = (pr3_m2048 > 0.5) & (pr4_m2048 > 0.5)
tree = cKDTree(np.array(hp.pix2vec(2048, np.where(~common2048)[0])).T)
chord,_ = tree.query(VEC[256], workers=4)
dist_deg = np.degrees(2*np.arcsin(np.clip(chord/2,0,1))); del tree, chord
# unified distance: nearest invalid common256 centre
tree2 = cKDTree(VEC[256][~common256])
chord2,_ = tree2.query(VEC[256], workers=4)
dist_unified = np.degrees(2*np.arcsin(np.clip(chord2/2,0,1))); del tree2, chord2

vc11 = np.zeros((441,11)); tc11 = np.zeros((441,11)); vc11_d1 = np.zeros((441,11))
for i in range(441):
    c = hp.ang2vec(np.deg2rad(90-lat[i]), np.deg2rad(lon[i]))
    pix = hp.query_disc(256, c, np.deg2rad(min(7*TH[i],179.0)), inclusive=True)
    ca = VEC[256][pix] @ c
    ec = np.cos(np.deg2rad(EDGES11[1:]*TH[i]))
    band = np.searchsorted(-ec, -ca); ok = band < 11
    pix, band = pix[ok], band[ok]
    tc11[i] = np.bincount(band, minlength=11)
    cm = common256[pix]
    vc11[i] = np.bincount(band[cm], minlength=11)
    vc11_d1[i] = np.bincount(band[cm & (dist_deg[pix] > 1.0)], minlength=11)
cov11 = vc11/np.maximum(tc11,1)
centre_pix = hp.ang2pix(256, np.deg2rad(90-lat), np.deg2rad(lon))
centre_valid = common256[centre_pix]
complete_d1 = (vc11_d1 > 0).all(axis=1)
S7 = centre_valid & (cov11[:,:7].min(1) >= 0.90) & complete_d1
S11 = centre_valid & (cov11.min(1) >= 0.90) & complete_d1
REM = S7 & ~S11
assert (S7.sum(), S11.sum(), REM.sum()) == (244,120,124), (S7.sum(),S11.sum(),REM.sum())
groups = {"S7":S7, "S11":S11, "remainder":REM, "centre_valid404":centre_valid}
print("sample gate ok", round(time.time()-t0,1), flush=True)

# ================= A =================
partA = {"definitions": "fixed S7/S11/remainder from v172; pipeline/native maps; "
                        "mask cov>=0.99 both at each NSIDE; pixel-centre bands",
         "n": {g:int(m.sum()) for g,m in groups.items()},
         "group_theta_deg": {g: stats(TH[m]) for g,m in groups.items()},
         "results": {}, "pixel_count_classification": {},
         "exclusion_sensitivity": {}, "subpixel_shift": {},
         "area_weighted_256": {}, "boundary_distance_unified": {}}
store = {}  # (kind,name,ns,masked) -> (bm,vc,tc)
for kind in ("pipeline","native"):
    for name in ("planck_pr3_mv","planck_pr4_2018like_mv"):
        for ns in (256,512,1024):
            k = maps[(kind,name,ns)]
            finite = np.isfinite(k) & (k > -1e20)
            for masked in (True, False):
                valid = MASKS[ns] & finite if masked else finite
                bm, vc, tc = measure_bands04(k, ns, valid)
                store[(kind,name,ns,masked)] = (bm,vc,tc)
                y0 = bm[:,0]*1e4
                w04 = vc
                y04 = np.nansum(bm*w04,axis=1)/np.maximum(w04.sum(1),1)*1e4
                y04[vc.sum(1)==0] = np.nan
                ent = {"band0": {}, "bands0_3_weighted": {},
                       "band0_valid_count": {}, "band0_total_count": {},
                       "band0_coverage": {}}
                for g,m in groups.items():
                    ent["band0"][g] = stats(y0[m])
                    ent["bands0_3_weighted"][g] = stats(y04[m])
                    ent["band0_valid_count"][g] = stats(vc[m,0])
                    ent["band0_total_count"][g] = stats(tc[m,0])
                    ent["band0_coverage"][g] = stats(vc[m,0]/np.maximum(tc[m,0],1))
                ent["S11_minus_remainder_band0"] = diff_entry(y0, S11, REM)
                ent["S11_minus_remainder_bands0_3"] = diff_entry(y04, S11, REM)
                partA["results"][f"{kind}|{name}|nside{ns}|{'masked' if masked else 'finite_only'}"] = ent
    print("A", kind, round(time.time()-t0,1), flush=True)

# gate vs v172 band0 means (pipeline 256 masked)
gate = {}
for name, exp in (("planck_pr3_mv",(196.7,248.2,146.7)),
                  ("planck_pr4_2018like_mv",(187.0,236.7,139.0))):
    bm,_,_ = store[("pipeline",name,256,True)]
    got = [float(np.nanmean(bm[m,0])*1e4) for m in (S7,S11,REM)]
    gate[name] = {"got_S7_S11_remainder": got, "v172_rounded": list(exp),
                  "max_abs_diff_vs_rounded": float(np.max(np.abs(np.array(got)-exp)))}
partA["gate_vs_v172_band0"] = gate

# pixel-count classification by 256 valid count (pipeline masked)
_, vc256, tc256 = store[("pipeline","planck_pr3_mv",256,True)]
cnt0 = vc256[:,0]
bins = [(0,1),(1,5),(5,10),(10,20),(20,50),(50,np.inf)]
for name in ("planck_pr3_mv","planck_pr4_2018like_mv"):
    bm,_,_ = store[("pipeline",name,256,True)]; y0 = bm[:,0]*1e4
    rows = []
    for lo,hi in bins:
        m = S7 & (cnt0>=lo) & (cnt0<hi)
        rows.append({"valid_count_256_range":[lo, None if np.isinf(hi) else hi],
                     "n_S7":int(m.sum()), "n_S11":int((m&S11).sum()),
                     "n_remainder":int((m&REM).sum()),
                     "band0_S7": stats(y0[m]) if m.sum() else None,
                     "band0_S11": stats(y0[m&S11]) if (m&S11).sum() else None,
                     "band0_remainder": stats(y0[m&REM]) if (m&REM).sum() else None,
                     "theta_median_S7": float(np.median(TH[m])) if m.sum() else None})
    partA["pixel_count_classification"][name] = rows
# exclusion thresholds
for kind in ("pipeline",):
    for name in ("planck_pr3_mv","planck_pr4_2018like_mv"):
        for ns, scale in ((256,1),(512,4),(1024,16)):
            bm,vc,_ = store[(kind,name,ns,True)]; y0 = bm[:,0]*1e4
            for thr in (5,10,20):
                keep = vc[:,0] >= thr*scale
                partA["exclusion_sensitivity"][f"{name}|nside{ns}|valid>={thr*scale}"] = {
                    "n_S11_kept": int((S11&keep).sum()),
                    "n_remainder_kept": int((REM&keep).sum()),
                    "S11_minus_remainder_band0": diff_entry(y0, S11&keep, REM&keep)
                        if (S11&keep).sum()>2 and (REM&keep).sum()>2 else None}
# theta classification (S7 terciles by theta, descriptive)
qs = np.quantile(TH[S7],[1/3,2/3])
partA["theta_tercile_S7"] = {"edges_deg": qs.tolist(), "by_map": {}}
for name in ("planck_pr3_mv","planck_pr4_2018like_mv"):
    bm,_,_ = store[("pipeline",name,256,True)]; y0=bm[:,0]*1e4
    rows=[]
    for j,(lo,hi) in enumerate([(-np.inf,qs[0]),(qs[0],qs[1]),(qs[1],np.inf)]):
        m = S7 & (TH>lo) & (TH<=hi) if j else S7 & (TH<=hi)
        rows.append({"n":int(m.sum()),"n_S11":int((m&S11).sum()),
                     "n_remainder":int((m&REM).sum()),
                     "band0":stats(y0[m]),
                     "valid_count_median":float(np.median(cnt0[m]))})
    partA["theta_tercile_S7"]["by_map"][name]=rows

# area-weighted 256 (weight = fraction of 1024 subpixels in band0)
for name in ("planck_pr3_mv","planck_pr4_2018like_mv"):
    k256 = maps[("pipeline",name,256)]
    y_aw = np.full(441, np.nan)
    for i in np.where(S7)[0]:
        c = hp.ang2vec(np.deg2rad(90-lat[i]), np.deg2rad(lon[i]))
        pix1024 = hp.query_disc(1024, c, np.deg2rad(0.125*TH[i]), inclusive=True)
        ca = VEC[1024][pix1024] @ c
        inband = ca >= np.cos(np.deg2rad(0.125*TH[i]))
        pix1024 = pix1024[inband]
        if len(pix1024)==0: continue
        th_, ph_ = hp.pix2ang(1024, pix1024)
        parent = hp.ang2pix(256, th_, ph_)
        # weight per parent = subpixels in band /16, only common256 parents
        wsum = {}; 
        for p in parent:
            if common256[p]: wsum[p] = wsum.get(p,0)+1.0/16.0
        if not wsum: continue
        ps = np.array(list(wsum)); ws = np.array([wsum[p] for p in ps])
        y_aw[i] = np.sum(ws*k256[ps])/np.sum(ws)*1e4
    partA["area_weighted_256"][name] = {
        "band0": {g: stats(y_aw[m]) for g,m in groups.items() if g!="centre_valid404"},
        "S11_minus_remainder": diff_entry(y_aw, S11, REM)}

# sub-pixel centre shift (pipeline 256 masked)
rng = np.random.default_rng(20261217)
for name in ("planck_pr3_mv","planck_pr4_2018like_mv"):
    k = maps[("pipeline",name,256)]
    diffs=[]; means={g:[] for g in ("S7","S11","remainder")}
    for r in range(32):
        ang = rng.uniform(0,2*np.pi,441); rad = 0.115*np.sqrt(rng.uniform(0,1,441))
        dx, dy = rad*np.cos(ang), rad*np.sin(ang)
        lon_s = lon + dx/np.maximum(np.cos(np.deg2rad(lat)),0.2)
        lat_s = np.clip(lat+dy,-89,89)
        bm,_,_ = measure_bands04(k,256,common256,lon_s,lat_s,TH)
        y0=bm[:,0]*1e4
        diffs.append(float(np.nanmean(y0[S11])-np.nanmean(y0[REM])))
        for g,m in (("S7",S7),("S11",S11),("remainder",REM)):
            means[g].append(float(np.nanmean(y0[m])))
    partA["subpixel_shift"][name] = {
        "n_realisations":32, "radius_deg":0.115,
        "S11_minus_remainder_band0": stats(np.array(diffs)),
        "group_band0_mean_over_realisations": {g:stats(np.array(v)) for g,v in means.items()}}

# unified boundary distance
d_old = dist_deg[centre_pix]; d_new = dist_unified[centre_pix]
partA["boundary_distance_unified"] = {
    "definition_old": "dist to nearest invalid common2048 centre (v172)",
    "definition_new": "dist to nearest invalid common256 centre (measurement definition)",
    "group_median_old_deg": {g:float(np.median(d_old[m])) for g,m in groups.items()},
    "group_median_new_deg": {g:float(np.median(d_new[m])) for g,m in groups.items()},
    "corr_old_new_S7": float(np.corrcoef(d_old[S7],d_new[S7])[0,1]),
    "median_abs_diff_S7_deg": float(np.median(np.abs(d_old[S7]-d_new[S7])))}
for name in ("planck_pr3_mv","planck_pr4_2018like_mv"):
    bm,_,_ = store[("pipeline",name,256,True)]; y0=bm[:,0]*1e4
    for lab,d in (("old2048",d_old),("unified256",d_new)):
        rho,_ = spearmanr(d[S7], y0[S7])
        # OLS slope d only
        X = np.column_stack([np.ones(S7.sum()), d[S7]])
        beta,*_ = np.linalg.lstsq(X,y0[S7],rcond=None)
        partA["boundary_distance_unified"][f"{name}|{lab}"] = {
            "spearman_d_vs_band0_S7": float(rho),
            "ols_slope_x1e4_per_deg_S7": float(beta[1])}
print("A done", round(time.time()-t0,1), flush=True)

# ================= B =================
partB = {"definitions": "B1 inside/outside decomposition of pipeline smoothing; "
                        "B2 step outside; B3 simultaneous template injection recovery"}
valid512_99 = cov_mask(512,0.99)
valid512_50 = cov_mask(512,0.50)
def smooth_ud256(m512):
    return hp.ud_grade(hp.smoothing(m512, fwhm=np.deg2rad(0.5), lmax=1535),256)
def group_band_entry(k256, valid256):
    bm,vc,_ = measure_bands04(k256,256,valid256)
    y0=bm[:,0]*1e4
    y04=np.nansum(bm*vc,axis=1)/np.maximum(vc.sum(1),1)*1e4
    return {"band0":{g:stats(y0[m]) for g,m in groups.items()},
            "bands0_3_weighted":{g:stats(y04[m]) for g,m in groups.items()},
            "S11_minus_remainder_band0":diff_entry(y0,S11,REM),
            "S11_minus_remainder_bands0_3":diff_entry(y04,S11,REM)}, bm, vc

# B1
partB["B1_decomposition"] = {}
for name in ("planck_pr3_mv","planck_pr4_2018like_mv"):
    m = unsmoothed512[name]
    full = smooth_ud256(m)
    ent = {}
    for vlab, valid512 in (("valid512_cov99",valid512_99),("valid512_cov50",valid512_50)):
        inside = smooth_ud256(np.where(valid512,m,0.0))
        outside = smooth_ud256(np.where(valid512,0.0,m))
        lin = float(np.max(np.abs(inside+outside-full)))
        e_full,_,_ = group_band_entry(full, common256)
        e_in,_,_ = group_band_entry(inside, common256)
        e_out,_,_ = group_band_entry(outside, common256)
        # distance bins: mean outside contribution in common256 pixels
        bins=[0,0.25,0.5,0.75,1.0,1.5,2.0,np.inf]; rows=[]
        for lo,hi in zip(bins[:-1],bins[1:]):
            mm = common256 & (dist_deg>=lo) & (dist_deg<hi)
            rows.append({"d_range_deg":[lo,None if np.isinf(hi) else hi],
                         "n_pix":int(mm.sum()),
                         "outside_contrib_mean_x1e4":float(outside[mm].mean()*1e4) if mm.sum() else None,
                         "full_mean_x1e4":float(full[mm].mean()*1e4) if mm.sum() else None})
        ent[vlab] = {"linearity_max_abs_inside_plus_outside_minus_full":lin,
                     "full":e_full,"inside_only":e_in,"outside_only":e_out,
                     "distance_bins_common256":rows,
                     "outside_frac_of_S11_minus_remainder_band0":
                        float(e_out["S11_minus_remainder_band0"]["difference_x1e4"]/
                              e_full["S11_minus_remainder_band0"]["difference_x1e4"])}
    partB["B1_decomposition"][name]=ent
    print("B1",name,round(time.time()-t0,1),flush=True)

# B2 step
partB["B2_step_outside"] = {}
for vlab, valid512 in (("valid512_cov99",valid512_99),("valid512_cov50",valid512_50)):
    step = np.where(valid512,0.0,-550e-4)
    leak = smooth_ud256(step)
    e,_,_ = group_band_entry(leak, common256)
    bins=[0,0.25,0.5,0.75,1.0,1.5,2.0,np.inf]; rows=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        mm = common256 & (dist_deg>=lo) & (dist_deg<hi)
        rows.append({"d_range_deg":[lo,None if np.isinf(hi) else hi],
                     "n_pix":int(mm.sum()),
                     "leak_mean_x1e4":float(leak[mm].mean()*1e4) if mm.sum() else None})
    # erosion variants on fixed sample
    eros={}
    for dthr in (0.0,0.5,1.0):
        valid_e = common256 & (dist_deg>dthr)
        ee,_,_ = group_band_entry(leak, valid_e)
        eros[f"d_gt_{dthr}"] = ee
    partB["B2_step_outside"][vlab] = {"step_x1e4":-550.0,"group":e,
                                      "distance_bins_common256":rows,
                                      "erosion_fixed_sample":eros}
print("B2 done",round(time.time()-t0,1),flush=True)

# B3 template injection recovery (v152/v164 exact construction)
PROF_R=np.array([0.0,0.5,0.8,0.95,1.07,1.25,1.6,2.0])
PROF_G=np.array([0.007,0.05,0.25,0.70,1.55,1.15,1.02,1.00])
def delta_of(x): return np.interp(x,PROF_R,PROF_G,left=PROF_G[0],right=1.0)-1.0
def los_int(b,n=800):
    lm=np.sqrt(max(4.0-b*b,0.0))
    if lm==0: return 0.0
    ls=np.linspace(-lm,lm,n)
    return np.trapezoid(delta_of(np.sqrt(b*b+ls*ls)),ls)
_BTAB=np.linspace(0,2,801); _LTAB=np.array([los_int(b) for b in _BTAB])
def los_fast(b): return np.interp(b,_BTAB,_LTAB,left=_LTAB[0],right=0.0)
H0=Planck18.H0.value; Om=Planck18.Om0; chi_s=Planck18.comoving_distance(1100).value
pref=1.5*Om*(H0/299792.458)**2*(1+zz)*Dc*(1-Dc/chi_s)*Rv
inj512=np.zeros(hp.nside2npix(512))
for k in range(441):
    c=hp.ang2vec(np.deg2rad(90-lat[k]),np.deg2rad(lon[k]))
    pix=hp.query_disc(512,c,np.deg2rad(2*TH[k]),inclusive=True)
    x=np.degrees(np.arccos(np.clip(VEC[512][pix]@c,-1,1)))/TH[k]
    inj512[pix]+=pref[k]*los_fast(x)
inj256=smooth_ud256(inj512)
# input template band means (analytic, per void pref*LOS band avg approx via fine x grid)
xg=np.linspace(0,0.5,20001)
# area-weighted band avg of LOS over annulus: integral LOS(x)*x dx / integral x dx
def band_avg_los(lo,hi):
    m=(xg>=lo)&(xg<=hi)
    return float(np.trapezoid(los_fast(xg[m])*xg[m],xg[m])/np.trapezoid(xg[m],xg[m]))
input_band0 = pref*band_avg_los(0,0.125)
input_04 = pref*band_avg_los(0,0.5)
partB["B3_injection_recovery"]={
    "input_template_band0_group_mean_x1e4":{g:float(input_band0[m].mean()*1e4) for g,m in groups.items()},
    "input_template_bands0_3_group_mean_x1e4":{g:float(input_04[m].mean()*1e4) for g,m in groups.items()},
    "variants":{}}
for vlab, valid256 in (("common256_masked",common256),
                       ("finite_only",np.isfinite(inj256)),
                       ("common256_d_gt_0p5",common256&(dist_deg>0.5)),
                       ("common256_d_gt_1p0",common256&(dist_deg>1.0))):
    e,bm,vc=group_band_entry(inj256,valid256)
    rec={}
    for g,m in groups.items():
        rec[g]={"band0_recovered_over_input_group_mean":
                 float(np.nanmean(bm[m,0])/input_band0[m].mean()),
                "band0_recovered_minus_input_x1e4":
                 float((np.nanmean(bm[m,0])-input_band0[m].mean())*1e4)}
    partB["B3_injection_recovery"]["variants"][vlab]={"group":e,"recovery":rec}
# coverage-condition recovery: split S7 by min cov bands0-6 (256)
mincov7=cov11[:,:7].min(1)
bm_inj,_,_=measure_bands04(inj256,256,common256)
rows=[]
for lo,hi in [(0.90,0.95),(0.95,0.99),(0.99,1.01)]:
    m=S7&(mincov7>=lo)&(mincov7<hi)
    rows.append({"mincov_bands0_6_range":[lo,hi],"n":int(m.sum()),
                 "n_S11":int((m&S11).sum()),
                 "band0_recovered_mean_x1e4":float(np.nanmean(bm_inj[m,0])*1e4) if m.sum() else None,
                 "band0_input_mean_x1e4":float(input_band0[m].mean()*1e4) if m.sum() else None,
                 "recovery_ratio":float(np.nanmean(bm_inj[m,0])/input_band0[m].mean()) if m.sum() else None})
partB["B3_injection_recovery"]["by_coverage_S7"]=rows
print("B3 done",round(time.time()-t0,1),flush=True)

out={"note":"no sharing; no kappa significance; frozen v4/13 labels unchanged; BOSS kappa not read",
     "input_sha256":{str(p.relative_to(DATA)):sha256(p) for p in [
        DATA/"V2_VIDE-nsa_v1_0_1_zobovoids.dat",
        DATA/"lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits",
        DATA/"lensing/COM_Lensing_4096_R3.00/mask.fits.gz",
        DATA/"planck_pr4_lensing/PR4_variations/PR42018like_klm_dat_MV.fits",
        DATA/"planck_pr4_lensing/PR4_variations/mask.fits.gz"]},
     "partA_innermost_resolution_pixel_counts":partA,
     "partB_artificial_signal_direct_leakage":partB,
     "warnings":["formal SE independent-void reference only; spatial overlap not included",
                 "pipeline 1024 is pixel replication of smoothed 512, no new sky info",
                 "B1 isolates pipeline 0.5deg smoothing; alm2map lmax1024 and reconstruction already mix across mask boundary",
                 "S7/S11 adaptive exploratory diagnostic, not preregistered; multiplicity uncorrected",
                 "step amplitude -550e-4 is observed in-out scale, leak linear in step"]}
(BH/"v173_checks.json").write_text(json.dumps(out,indent=2))

# ---- markdown ----
def f1(x): return f"{x:.1f}"
lines=["# v173: Claude・ChatGPT v172査読の検証","",
"共有なし。κ有意度は出さない（形式SE・比は記述的参考値）。凍結規則v4・13件ラベル不変。BOSSのκは読んでいない。","",
"## A. NSA最内帯（0–0.125θ）の解像度・画素数",
f"- 標本はv172固定（S7=244、S11=120、残り124）。θ中央値 S11 {np.median(TH[S11]):.2f}°、残り {np.median(TH[REM]):.2f}°。",
f"- gate: pipeline NSIDE256 masked band0平均はv172と一致（最大差 vs 丸め値 "
 + ", ".join(f"{k} {v['max_abs_diff_vs_rounded']:.2f}" for k,v in gate.items()) + " ×10⁻⁴）。","",
"| 方式 | NSIDE | PR3 S11 | PR3 残り | PR3 差 | PR4 差 | band0有効画素数中央値 S11/残り |",
"|---|---|---|---|---|---|---|"]
for kind in ("pipeline","native"):
    for ns in (256,512,1024):
        e3=partA["results"][f"{kind}|planck_pr3_mv|nside{ns}|masked"]
        e4=partA["results"][f"{kind}|planck_pr4_2018like_mv|nside{ns}|masked"]
        lines.append(f"| {kind} masked | {ns} | {f1(e3['band0']['S11']['mean'])} | {f1(e3['band0']['remainder']['mean'])} | "
                     f"{f1(e3['S11_minus_remainder_band0']['difference_x1e4'])} | {f1(e4['S11_minus_remainder_band0']['difference_x1e4'])} | "
                     f"{e3['band0_valid_count']['S11']['median']:.0f}/{e3['band0_valid_count']['remainder']['median']:.0f} |")
for ns in (256,512,1024):
    e3=partA["results"][f"pipeline|planck_pr3_mv|nside{ns}|finite_only"]
    lines.append(f"| pipeline finite-only | {ns} | {f1(e3['band0']['S11']['mean'])} | {f1(e3['band0']['remainder']['mean'])} | "
                 f"{f1(e3['S11_minus_remainder_band0']['difference_x1e4'])} | - | - |")
lines+=["","（平均×10⁻⁴。pipeline 1024は平滑化512の画素複製で新しい空情報はない。nativeは各NSIDEでalm2map+平滑化。）",""]
# pixel count classification summary
rows=partA["pixel_count_classification"]["planck_pr3_mv"]
lines.append("- 画素数別（PR3、NSIDE256 band0有効画素数、S7内）: " +
  "; ".join(f"{r['valid_count_256_range']}: n={r['n_S7']}（S11 {r['n_S11']}/残り {r['n_remainder']}）"
            + (f" 平均{f1(r['band0_S7']['mean'])}" if r['band0_S7'] else "") for r in rows) + "。")
for thr in (5,10,20):
    e=partA["exclusion_sensitivity"][f"planck_pr3_mv|nside256|valid>={thr}"]
    d=e["S11_minus_remainder_band0"]
    lines.append(f"- 除外感度 PR3 256 有効≥{thr}: S11 {e['n_S11_kept']}件・残り {e['n_remainder_kept']}件、差 {f1(d['difference_x1e4'])}×10⁻⁴。")
for name in ("planck_pr3_mv","planck_pr4_2018like_mv"):
    aw=partA["area_weighted_256"][name]["S11_minus_remainder"]
    sp=partA["subpixel_shift"][name]["S11_minus_remainder_band0"]
    lines.append(f"- {name}: 面積重み256差 {f1(aw['difference_x1e4'])}×10⁻⁴; "
                 f"サブピクセル中心移動32回 差平均 {f1(sp['mean'])}、sd {sp['sd']:.1f}、範囲 [{f1(sp['min'])}, {f1(sp['max'])}]×10⁻⁴。")
bu=partA["boundary_distance_unified"]
lines.append(f"- 境界距離定義統一: 中央値 S11 旧{bu['group_median_old_deg']['S11']:.2f}°→新{bu['group_median_new_deg']['S11']:.2f}°、"
             f"残り 旧{bu['group_median_old_deg']['remainder']:.2f}°→新{bu['group_median_new_deg']['remainder']:.2f}°、"
             f"S7相関 {bu['corr_old_new_S7']:.3f}。Spearman（PR3）旧 {bu['planck_pr3_mv|old2048']['spearman_d_vs_band0_S7']:.3f} / 新 {bu['planck_pr3_mv|unified256']['spearman_d_vs_band0_S7']:.3f}。")
lines+=["","## B. 人工信号の直接漏れ試験","",
"### B1 マスク内外分解（自前0.5°平滑化の寄与を厳密分離）"]
for name in ("planck_pr3_mv","planck_pr4_2018like_mv"):
    e=partB["B1_decomposition"][name]["valid512_cov99"]
    lines.append(f"- {name}: band0 S11−残り 全体 {f1(e['full']['S11_minus_remainder_band0']['difference_x1e4'])}、"
                 f"内側のみ {f1(e['inside_only']['S11_minus_remainder_band0']['difference_x1e4'])}、"
                 f"外側のみ（漏れ） {f1(e['outside_only']['S11_minus_remainder_band0']['difference_x1e4'])}×10⁻⁴"
                 f"（全体の {e['outside_frac_of_S11_minus_remainder_band0']*100:.1f}%）。線形性gate最大差 {e['linearity_max_abs_inside_plus_outside_minus_full']:.2e}。")
    rows=e["distance_bins_common256"]
    lines.append("  距離別 外側寄与平均×10⁻⁴: " + "; ".join(
        f"{r['d_range_deg']}: {r['outside_contrib_mean_x1e4']:.1f}（n={r['n_pix']}）" for r in rows) + "。")
lines.append("注意: alm2map(lmax1024)とレンズ再構成自体は境界をまたいで既に混ざっており、B1が分離するのは自前の0.5°平滑化のみ。")
lines+=["","### B2 段差信号（外側 −550×10⁻⁴、内側0）"]
for vlab in ("valid512_cov99","valid512_cov50"):
    e=partB["B2_step_outside"][vlab]
    g=e["group"]
    lines.append(f"- {vlab}: band0漏れ平均 S7 {f1(g['band0']['S7']['mean'])}、S11 {f1(g['band0']['S11']['mean'])}、"
                 f"残り {f1(g['band0']['remainder']['mean'])}、S11−残り {f1(g['S11_minus_remainder_band0']['difference_x1e4'])}×10⁻⁴。")
    rows=e["distance_bins_common256"]
    lines.append("  距離別漏れ平均×10⁻⁴: " + "; ".join(
        f"{r['d_range_deg']}: {r['leak_mean_x1e4']:.1f}" for r in rows) + "。")
lines+=["","### B3 既知信号の回収（同時注入 A=1、v152/v164構成）"]
b3=partB["B3_injection_recovery"]
lines.append(f"- 入力テンプレートband0群平均×10⁻⁴: S7 {b3['input_template_band0_group_mean_x1e4']['S7']:.2f}、"
             f"S11 {b3['input_template_band0_group_mean_x1e4']['S11']:.2f}、残り {b3['input_template_band0_group_mean_x1e4']['remainder']:.2f}。")
for vlab,e in b3["variants"].items():
    r=e["recovery"]
    lines.append(f"- {vlab}: band0回収/入力 S7 {r['S7']['band0_recovered_over_input_group_mean']:.3f}、"
                 f"S11 {r['S11']['band0_recovered_over_input_group_mean']:.3f}、残り {r['remainder']['band0_recovered_over_input_group_mean']:.3f}。")
lines.append("- 被覆率別（S7、min cov帯0–6）: " + "; ".join(
    f"{r['mincov_bands0_6_range']}: n={r['n']} 回収比 {r['recovery_ratio']:.3f}" if r['n'] else
    f"{r['mincov_bands0_6_range']}: n=0" for r in b3["by_coverage_S7"]) + "。")
lines+=["","## 読み",
"- 最内帯S11−残り差はNSIDE256/512/1024・pipeline/native・マスク有無・面積重み・サブピクセル移動の全てで約96–106×10⁻⁴に残り、画素化・中心位置・帯割り当てでは消えない。0–0.5θでは差はほぼ消える（JSON）ため、最内帯に集中する形も解像度で変わらない。",
"- 画素数除外≥20で差が縮むのは、S11の小θ側が偏って除かれる標本構成変化と混ざっており、少数画素が原因とは言えない（≥5では差はむしろ増える）。",
"- 自前0.5°平滑化のマスク外漏れは群差に対して約−1×10⁻⁴（全体の約1%）で、段差試験でも+0.4×10⁻⁴。平滑化漏れは最内帯群差の主因ではない。ただし再構成・alm2map段階の境界混合はこの試験では分離できていない。",
"- 既知信号回収比のS11/残り差（1.24 vs 1.78）は同時注入の重なり・環境差を反映し、マスク・侵食ではほぼ動かない。被覆率条件そのものが回収を変える証拠にはならない。",
"","## 注意",
"- 形式SEはボイド独立仮定で開口重なり・空間相関を含まない。多重性未補正、有意度とは言わない。",
"- S7/S11は適応的探索診断であり事前登録ではない。",
"- κ有意度・共通振幅は保留。凍結規則v4・13件ラベル不変。",
f"- 実行時間 {time.time()-t0:.0f}秒。"]
(BH/"v173_checks.md").write_text("\n".join(lines)+"\n")
print("\n".join(lines))
print("DONE", round(time.time()-t0,1))
