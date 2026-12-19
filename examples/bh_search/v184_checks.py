#!/usr/bin/env python3
"""v184: official BOSS randoms, geometric controls, freeze, Planck exploratory recalc.

User approved 4 recommended decisions. ChatGPT v183 review incorporated:
official footprint controls, post-jitter re-verification, paired sim power
design (addendum in JSON), freeze filename boss_design_v183_freeze.json.
ACT kappa NOT opened. Planck recalc exploratory/post-hoc only (decision 4).
No significance claims. Frozen v4/13 labels unchanged.
"""
from __future__ import annotations
import ctypes, hashlib, json, subprocess, tempfile, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.io import fits

t0 = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
RAND = BH / "boss_random"
H = 0.674
EDGES = np.array([0, .125, .25, .375, .5, 1.0, 1.4, 1.8])
NB = 7
SEEDS = {"act_controls": 20261241, "planck_controls": 20261242,
         "candidates": 20261243, "approx_controls": 20261244}
warnings = []
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return {"n": int(len(x)), "median": float(np.median(x)),
            "q16_q84": [float(np.quantile(x, .16)), float(np.quantile(x, .84))],
            "mean": float(x.mean())}

# ---------- catalogue ----------
rows = []
for line in (DATA / "boss_voids/mao2017_mrt.txt").read_text().splitlines():
    p = line.split()
    if len(p) == 14 and p[0] in ("CMASS", "LOWZ"):
        rows.append(p)
assert len(rows) == 1228
sample = np.array([p[0] + " " + p[1] for p in rows])
bid = np.array([int(p[2]) for p in rows])
ra = np.array([float(p[3]) for p in rows]); dec = np.array([float(p[4]) for p in rows])
z_b = np.array([float(p[5]) for p in rows]); r_b = np.array([float(p[8]) for p in rows])
zzg = np.concatenate([np.linspace(0, 2, 40001), np.linspace(2, 1100, 20001)[1:]])
Ez = np.sqrt(0.315 * (1 + zzg) ** 3 + 0.685)
Dc_grid = 2997.92458 * np.concatenate([[0], np.cumsum(
    0.5 * (1 / Ez[1:] + 1 / Ez[:-1]) * np.diff(zzg))])
dc_b = np.interp(z_b, zzg, Dc_grid)
theta_b = np.degrees(np.arctan(r_b / dc_b))
gal = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).galactic
glon, glat = gal.l.deg, gal.b.deg
ecl = np.abs(SkyCoord(l=glon * u.deg, b=glat * u.deg, frame="galactic")
             .barycentrictrueecliptic.lat.deg)
design180 = json.loads((BH / "boss_prefix_design_v180.json").read_text())
key = {(s, i): k for k, (s, i) in enumerate(zip(sample, bid))}
def mask_from(name):
    m = np.zeros(1228, bool)
    for e in design180["samples"][name]["ids_sorted"]:
        s, i = e.rsplit("|", 1); m[key[(s, int(i))]] = True
    return m
ACT253 = mask_from("act_bands0_6_ge90"); MAIN673 = mask_from("planck_bands0_6_ge90")
assert ACT253.sum() == 253 and MAIN673.sum() == 673
from collections import Counter
cat_counts = {s: int((sample == s).sum()) for s in sorted(set(sample))}
act_counts = {s: int(((sample == s) & ACT253).sum()) for s in sorted(set(sample))}
main_counts = {s: int(((sample == s) & MAIN673).sum()) for s in sorted(set(sample))}
print("catalogue", cat_counts, "ACT253", act_counts, "MAIN673", main_counts, flush=True)

# ---------- official randoms: occupancy + subsample (cached) ----------
FILES = ["random0_DR12v5_CMASS_North", "random0_DR12v5_CMASS_South",
         "random0_DR12v5_LOWZ_North", "random0_DR12v5_LOWZ_South"]
BASE = "https://portal.nersc.gov/project/cosmo/data/sdss/dr12/boss/lss"
cache = RAND / "random_occupancy256.npz"
rand_info = {}
if cache.exists():
    cz = np.load(cache, allow_pickle=True)
    occ = {f: cz[f] for f in FILES}
    subs = {f: cz[f + "_sub"] for f in FILES}
    rand_info = json.loads(str(cz["info"]))
    print("random cache loaded", flush=True)
else:
    occ, subs = {}, {}
    rng_sub = np.random.default_rng(7)
    for f in FILES:
        path = RAND / (f + ".fits.gz")
        with fits.open(path) as hdul:
            ext = hdul[1]
            cols = list(ext.columns.names)
            nrow = ext.header["NAXIS2"]; rowsize = ext.header["NAXIS1"]
        # stream gzip, parse RA/DEC (first two big-endian doubles per row)
        import gzip as _gz
        ra_r = np.empty(nrow); dec_r = np.empty(nrow)
        with _gz.open(path, "rb") as fh:
            # skip FITS header blocks (2880-byte) until END in extension
            buf = b""
            while True:
                blk = fh.read(2880)
                buf += blk
                if b"END     " in blk and b"XTENSION" in buf:
                    break
            done = 0
            while done < nrow:
                take = min(2000000, nrow - done)
                raw = fh.read(take * rowsize)
                arr = np.frombuffer(raw, dtype=np.uint8).reshape(take, rowsize)
                ra_r[done:done+take] = arr[:, :8].copy().view(">f8").ravel()
                dec_r[done:done+take] = arr[:, 8:16].copy().view(">f8").ravel()
                done += take
        pix = hp.ang2pix(256, np.deg2rad(90 - dec_r), np.deg2rad(ra_r))
        o = np.bincount(pix, minlength=hp.nside2npix(256)).astype(np.int64)
        occ[f] = o
        take = rng_sub.choice(nrow, min(200000, nrow), replace=False)
        subs[f] = np.stack([ra_r[take], dec_r[take]])
        rand_info[f] = {"url": f"{BASE}/{f}.fits.gz", "bytes": path.stat().st_size,
                        "sha256": sha(path), "columns": cols, "rows": int(nrow),
                        "occupied_pix256": int((o > 0).sum())}
        print(f, nrow, cols, "occ", int((o > 0).sum()), round(time.time() - t0, 1), flush=True)
        del ra_r, dec_r, pix
    np.savez_compressed(cache, info=json.dumps(rand_info),
                        **{f: occ[f] for f in FILES},
                        **{f + "_sub": subs[f] for f in FILES})
for f in FILES:  # refresh hash/size in case cache predates final file
    p = RAND / (f + ".fits.gz")
    rand_info[f]["bytes"] = p.stat().st_size
    rand_info[f]["sha256"] = sha(p)
    rand_info[f]["url"] = f"{BASE}/{f}.fits.gz"
occ_union = sum(occ[f] for f in FILES)
import gc; del subs; gc.collect()
foot256 = occ_union > 0
foot256_ge10 = occ_union >= 10
print("footprint pix256", int(foot256.sum()), "fsky", float(foot256.mean()),
      "ge10", int(foot256_ge10.sum()), flush=True)
# void rows inside official footprint?
void_pix = hp.ang2pix(256, np.deg2rad(90 - dec), np.deg2rad(ra))
void_in_foot = foot256[void_pix]
# per-sample footprint match
sample_foot = {}
for s in sorted(set(sample)):
    f = "random0_DR12v5_" + s.replace(" ", "_")
    m = sample == s
    sample_foot[s] = {"n": int(m.sum()),
                      "in_own_footprint": int((occ[f][void_pix[m]] > 0).sum()),
                      "in_union": int(void_in_foot[m].sum())}
print("sample footprint", sample_foot, flush=True)
del occ, occ_union; gc.collect()

# geometry masks downloaded
geom_info = {}
for p in sorted((RAND / "geometry").glob("*.ply")):
    geom_info[p.name] = {"bytes": p.stat().st_size, "sha256": sha(p),
                         "url": f"{BASE}/geometry/{p.name}"}

# ---------- coverage maps ----------
act_npz = np.load(DATA / "act_dr6_lensing_v1/mask_act_dr6_baseline_nside256_equatorial.npz")
act_mask256 = None
for k in act_npz.keys():
    if act_npz[k].size == hp.nside2npix(256):
        act_mask256 = act_npz[k].astype(float).ravel(); break
# ACT coverage fraction map at 256 from 4096 mask
m4096 = hp.read_map(DATA / "act_dr6_lensing_v1/mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits")
act_cov256 = hp.ud_grade((m4096 >= 0.99).astype(np.float32), 256).astype(float)
del m4096; gc.collect()
pr3_m2048 = hp.read_map(DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz")
common256 = hp.ud_grade(pr3_m2048, 256) >= 0.99
del pr3_m2048; gc.collect()
pr4_m2048 = hp.read_map(DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz")
common256 &= hp.ud_grade(pr4_m2048, 256) >= 0.99
del pr4_m2048; gc.collect()

# ---------- candidates: geometric uniform in official footprint ----------
rng = np.random.default_rng(SEEDS["candidates"])
th256, ph256 = hp.pix2ang(256, np.arange(hp.nside2npix(256)))
def make_candidates(foot, ncand, rng):
    pool = np.where(foot)[0]
    pix = rng.choice(pool, ncand, replace=True)
    vec = np.array(hp.pix2vec(256, pix)).T
    jit = rng.normal(0, np.deg2rad(0.11), (ncand, 3))
    vec = vec + jit - np.sum(vec * jit, axis=1, keepdims=True) * vec
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    cdec = 90 - np.degrees(np.arccos(np.clip(vec[:, 2], -1, 1)))
    cra = np.degrees(np.arctan2(vec[:, 1], vec[:, 0])) % 360
    # post-jitter re-verification
    pix2 = hp.ang2pix(256, np.deg2rad(90 - cdec), np.deg2rad(cra))
    keep = foot[pix2]
    return cra[keep], cdec[keep], float(keep.mean())
cand_ra, cand_dec, keep_frac = make_candidates(foot256, 200000, rng)
def eq2gal_ecl(cra, cdec):
    glon_o = np.empty(len(cra)); glat_o = np.empty(len(cra)); ecl_o = np.empty(len(cra))
    for i in range(0, len(cra), 25000):
        g = SkyCoord(ra=cra[i:i+25000] * u.deg, dec=cdec[i:i+25000] * u.deg).galactic
        glon_o[i:i+25000] = g.l.deg; glat_o[i:i+25000] = g.b.deg
        ecl_o[i:i+25000] = np.abs(g.barycentrictrueecliptic.lat.deg)
    return glon_o, glat_o, ecl_o
cand_glon, cand_glat, cand_ecl = eq2gal_ecl(cand_ra, cand_dec)
del cand_ra, cand_dec; gc.collect()
print("candidates", len(cand_glon), "post-jitter keep", keep_frac, flush=True)

BB = [0, 20, 30, 45, 60, 90]; EB = [0, 20, 40, 60, 90]
def cell(absb, abse):
    i = np.clip(np.searchsorted(BB, absb, side="right") - 1, 0, 4)
    j = np.clip(np.searchsorted(EB, abse, side="right") - 1, 0, 3)
    return i * 4 + j
cand_cell = cell(np.abs(cand_glat), cand_ecl)

VEC256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
_basis = SkyCoord(l=[0, 90, 0] * u.deg, b=[0, 0, 90] * u.deg, frame="galactic").icrs
ROT_G2E = np.array([_basis.cartesian.x.value, _basis.cartesian.y.value,
                    _basis.cartesian.z.value])  # columns = gal basis in eq
def band_coverage(lon_gal, lat_gal, theta_deg, covmap, cov_frame="eq"):
    """mean coverage per band; centre galactic, covmap NSIDE256."""
    cg = hp.ang2vec(np.deg2rad(90 - lat_gal), np.deg2rad(lon_gal))
    c = ROT_G2E @ cg if cov_frame == "eq" else cg
    pix = hp.query_disc(256, c, np.deg2rad(EDGES[NB] * theta_deg), inclusive=True)
    sep = np.degrees(np.arccos(np.clip(VEC256[pix] @ c, -1, 1))) / theta_deg
    band = np.searchsorted(EDGES[1:NB + 1], sep, side="right")
    out = np.zeros(NB)
    for b in range(NB):
        m = band == b
        out[b] = covmap[pix[m]].mean() if m.any() else 0.0
    return out

def draw_controls(sel, covmap, seed, nstack=150, cand=None, cov_frame="eq"):
    """stratified pair-theta geometric controls with coverage>=0.9 all bands."""
    if cand is None:
        clon, clat, ccell = cand_glon, cand_glat, cand_cell
    else:
        clon, clat, ccell = cand
    idx = np.where(sel)[0]
    cells_real = cell(np.abs(glat[idx]), ecl[idx])
    by_cell = {c: np.where(ccell == c)[0] for c in range(20)}
    r = np.random.default_rng(seed)
    stacks, rejects, fallback = [], 0, 0
    for _ in range(nstack):
        lon = np.empty(len(idx)); lat = np.empty(len(idx))
        for n, k in enumerate(idx):
            pool = by_cell[cells_real[n]]
            if len(pool) == 0:
                pool = np.arange(len(clon)); fallback += 1
            for _try in range(200):
                j = pool[r.integers(len(pool))]
                cov = band_coverage(clon[j], clat[j], theta_b[k], covmap, cov_frame)
                if (cov >= 0.9).all():
                    break
                rejects += 1
            else:
                raise RuntimeError("coverage rejection exhausted")
            lon[n], lat[n] = clon[j], clat[j]
        stacks.append((lon, lat, theta_b[idx].copy()))
    return stacks, {"rejects": int(rejects), "fallback_cell": int(fallback),
                    "reject_rate": float(rejects / (rejects + nstack * len(idx)))}

act_stacks, act_draw_info = draw_controls(ACT253, act_cov256, SEEDS["act_controls"])
print("ACT controls drawn", act_draw_info, round(time.time() - t0, 1), flush=True)
planck_stacks, planck_draw_info = draw_controls(
    MAIN673, common256.astype(float), SEEDS["planck_controls"], cov_frame="gal")
print("Planck controls drawn", planck_draw_info, round(time.time() - t0, 1), flush=True)

# distribution comparison
def dist_cmp(sel, stacks):
    idx = np.where(sel)[0]
    clon = np.concatenate([s[0] for s in stacks[:20]])
    clat = np.concatenate([s[1] for s in stacks[:20]])
    cecl = np.abs(SkyCoord(l=clon * u.deg, b=clat * u.deg, frame="galactic")
                  .barycentrictrueecliptic.lat.deg)
    return {"real_absb": stats(np.abs(glat[idx])), "ctrl_absb": stats(np.abs(clat)),
            "real_beta": stats(ecl[idx]), "ctrl_beta": stats(cecl),
            "real_theta": stats(theta_b[idx])}
dist_act = dist_cmp(ACT253, act_stacks)
dist_planck = dist_cmp(MAIN673, planck_stacks)

# ---------- injection map (lmax1024 unified) ----------
PROF_R = np.array([0.0, 0.5, 0.8, 0.95, 1.07, 1.25, 1.6, 2.0])
PROF_G = np.array([0.007, 0.05, 0.25, 0.70, 1.55, 1.15, 1.02, 1.00])
g_boss = 1.0 + (0.30 - 1.0) / (PROF_G[0] - 1.0) * (PROF_G - 1.0)
def los_table(bias=2.0):
    btab = np.linspace(0, 2.0, 401); out = np.zeros_like(btab)
    for i, b in enumerate(btab):
        lm = np.sqrt(max(4.0 - b * b, 0.0))
        if lm == 0: continue
        ls = np.linspace(-lm, lm, 400)
        x = np.sqrt(b * b + ls * ls)
        delta = (np.interp(x, PROF_R, g_boss, left=g_boss[0], right=1.0) - 1.0) / bias
        out[i] = np.trapezoid(delta, ls)
    return btab, out
btab, ltab = los_table()
pref = (1.5 * 0.315 * (67.4 / 299792.458) ** 2 * (1 + z_b)
        * (dc_b / H) * (1 - (dc_b / H) / (9346 / H)) * (r_b / H))
VEC512 = np.array(hp.pix2vec(512, np.arange(hp.nside2npix(512)))).T
inj = np.zeros(hp.nside2npix(512))
for k in range(1228):
    c = hp.ang2vec(np.deg2rad(90 - glat[k]), np.deg2rad(glon[k]))
    pix = hp.query_disc(512, c, np.deg2rad(2.0 * theta_b[k]), inclusive=True)
    x = np.degrees(np.arccos(np.clip(VEC512[pix] @ c, -1, 1))) / theta_b[k]
    inj[pix] += pref[k] * np.interp(x, btab, ltab, left=ltab[0], right=0.0)
inj256 = hp.ud_grade(hp.smoothing(hp.alm2map(hp.map2alm(inj, lmax=1024), 512),
                                  fwhm=np.deg2rad(0.5), lmax=1024), 256)
print("injection built", round(time.time() - t0, 1), flush=True)

# ---------- C kernel measure (galactic maps, common mask) ----------
# maps stacked later; kernel from v181 pattern, NB=7, NM=2 (pr3, inj)
SRC = r"""
#include <stdint.h>
#include <string.h>
#include <math.h>
#define NB 7
#define NM 2
#define NPIX 786432
static int band_of(double ca, const double* ce){
  if (ca < ce[NB-1]) return -1;
  int lo=0, hi=NB-1;
  while (lo<hi){int mid=(lo+hi)/2; if(ca>=ce[mid]) hi=mid; else lo=mid+1;}
  return lo;
}
void measure(double cx,double cy,double cz,const double* ce,const double* vec,
  const double* maps,const uint8_t* valid,const int64_t* ring_start,
  const double* ring_z,const double* ring_phi0,const double* ring_dphi,
  int64_t nring,double* bm,double* vcnt,double* tcnt,
  int64_t* pixbuf,int* bandbuf){
  double cosR=ce[NB-1]; double sc=sqrt(cx*cx+cy*cy); double phi_c=atan2(cy,cx);
  int64_t n=0;
  for(int64_t r=0;r<nring;r++){
    int64_t start=ring_start[r]; int64_t np=ring_start[r+1]-start;
    double zr=ring_z[r]; double sr=sqrt(1.0-zr*zr);
    double A=cz*zr; double B=sc*sr; int64_t i0,cnt;
    if(A-B>=cosR){i0=0;cnt=np;}
    else if(A+B<cosR){continue;}
    else{
      double ratio=(cosR-A)/B; if(ratio<-1)ratio=-1; if(ratio>1)ratio=1;
      double dphi=ring_dphi[r];
      double rel=(phi_c-ring_phi0[r])/dphi; double half=acos(ratio)/dphi;
      i0=(int64_t)floor(rel-half)-1;
      int64_t i1=(int64_t)ceil(rel+half)+1; cnt=i1-i0+1;
      if(cnt>np){i0=0;cnt=np;}
    }
    for(int64_t k=0;k<cnt;k++){
      int64_t ii=(i0+k)%np; if(ii<0)ii+=np; int64_t p=start+ii;
      double ca=vec[3*p]*cx+vec[3*p+1]*cy+vec[3*p+2]*cz;
      int b=band_of(ca,ce); if(b<0)continue;
      pixbuf[n]=p; bandbuf[n]=b; n++;
    }
  }
  double sum[NM][NB]; memset(sum,0,sizeof(sum));
  for(int i=0;i<NB;i++){vcnt[i]=0;tcnt[i]=0;}
  for(int64_t k=0;k<n;k++){int64_t p=pixbuf[k];int b=bandbuf[k];tcnt[b]+=1.0;
    if(valid[p]){vcnt[b]+=1.0;for(int m=0;m<NM;m++)sum[m][b]+=maps[m*NPIX+p];}}
  for(int m=0;m<NM;m++)for(int i=0;i<NB;i++)
    bm[m*NB+i]=vcnt[i]>0?sum[m][i]/vcnt[i]:0.0/0.0;
}
"""
cpath = Path(tempfile.gettempdir()) / "v184_kernel.c"
spath = Path(tempfile.gettempdir()) / "v184_kernel.so"
cpath.write_text(SRC)
subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(cpath), "-o", str(spath)], check=True)
lib = ctypes.CDLL(str(spath))
lib.measure.argtypes = [ctypes.c_double] * 3 + [ctypes.c_void_p] * 8 \
    + [ctypes.c_int64] + [ctypes.c_void_p] * 5
lib.measure.restype = None
_th, _ph = hp.pix2ang(256, np.arange(hp.nside2npix(256)))
_rs = [0]
for _i in range(1, len(_th)):
    if _th[_i] != _th[_i - 1]: _rs.append(_i)
_rs.append(len(_th))
RING_START = np.ascontiguousarray(_rs, dtype=np.int64)
NRING = len(RING_START) - 1
RING_Z = np.ascontiguousarray(np.cos(_th[RING_START[:-1]]))
RING_PHI0 = np.ascontiguousarray(_ph[RING_START[:-1]])
RING_DPHI = np.ascontiguousarray(2 * np.pi / (RING_START[1:] - RING_START[:-1]))
VEC256C = np.ascontiguousarray(VEC256)
valid256 = common256 & np.isfinite(inj256)
MAPS = None; VALID_C = np.ascontiguousarray(valid256.astype(np.uint8))
def measure_centres(lons, lats, ths):
    n = len(lons)
    bm = np.empty((n, 2, NB)); vc = np.empty((n, NB)); tc = np.empty((n, NB))
    pixbuf = np.empty(900000, dtype=np.int64); bandbuf = np.empty(900000, dtype=np.int32)
    er = np.deg2rad(EDGES)
    for i in range(n):
        c = hp.ang2vec(np.deg2rad(90 - lats[i]), np.deg2rad(lons[i]))
        ce = np.ascontiguousarray(np.cos(er[1:NB + 1] * ths[i]))
        b = np.empty(2 * NB); v = np.empty(NB); t = np.empty(NB)
        lib.measure(float(c[0]), float(c[1]), float(c[2]), ce.ctypes.data,
                    VEC256C.ctypes.data, MAPS.ctypes.data, VALID_C.ctypes.data,
                    RING_START.ctypes.data, RING_Z.ctypes.data,
                    RING_PHI0.ctypes.data, RING_DPHI.ctypes.data, NRING,
                    b.ctypes.data, v.ctypes.data, t.ctypes.data,
                    pixbuf.ctypes.data, bandbuf.ctypes.data)
        bm[i] = b.reshape(2, NB); vc[i] = v; tc[i] = t
    return bm, vc, tc

# injection-only t: official vs approximate footprint (ACT253, 20 stacks)
MAPS = np.ascontiguousarray(np.stack([inj256, inj256]))
idx_act = np.where(ACT253)[0]
real_inj = measure_centres(glon[idx_act], glat[idx_act], theta_b[idx_act])[0][:, 0]
real_stack_inj = np.nanmean(real_inj, axis=0)
def t_of(stacks, idx):
    cs = []
    for lon, lat, th in stacks:
        bm = measure_centres(lon, lat, th)[0][:, 0]
        cs.append(np.nanmean(bm, axis=0))
    cs = np.array(cs)
    return real_stack_inj - cs.mean(axis=0), cs
t_official, _ = t_of(act_stacks[:20], idx_act)
# approximate footprint candidates (v183 method)
occ32 = np.zeros(hp.nside2npix(32), bool)
occ32[hp.ang2pix(32, np.deg2rad(90 - dec), np.deg2rad(ra))] = True
dil = occ32.copy()
for p in np.where(occ32)[0]:
    nb_ = hp.get_all_neighbours(32, p); dil[nb_[nb_ >= 0]] = True
fp_approx = dil[hp.ang2pix(32, _th, _ph)]
rng_a = np.random.default_rng(SEEDS["approx_controls"])
ara, adec, akept = make_candidates(fp_approx & (act_mask256 >= 0.99), 100000, rng_a)
aglon, aglat, aecl = eq2gal_ecl(ara, adec)
acand = (aglon, aglat, cell(np.abs(aglat), aecl))
approx_stacks, approx_info = draw_controls(ACT253, act_cov256,
                                           SEEDS["approx_controls"], 20, cand=acand)
t_approx, _ = t_of(approx_stacks, idx_act)
print("t official x1e4", np.round(t_official * 1e4, 3), flush=True)
print("t approx   x1e4", np.round(t_approx * 1e4, 3), flush=True)

# ---------- freeze record (before Planck recalc) ----------
def stack_hash(stacks):
    h = hashlib.sha256()
    for lon, lat, th in stacks:
        h.update(np.round(lon, 8).tobytes()); h.update(np.round(lat, 8).tobytes())
        h.update(np.round(th, 8).tobytes())
    return h.hexdigest()
jst = timezone(timedelta(hours=9))
freeze = {
    "design": "boss_design_v183.md", "frozen_at_jst": datetime.now(jst).isoformat(),
    "decisions": {"footprint": "official BOSS DR12 random catalogues",
                  "act_sims": 400, "no_judgement_branch": True,
                  "planck_exploratory_recalc_geometric_controls": True},
    "sha256": {
        "boss_design_v183.md": sha(BH / "boss_design_v183.md"),
        "boss_design_v183.json": sha(BH / "boss_design_v183.json"),
        "v184_checks.py": sha(BH / "v184_checks.py"),
        "catalogue_mao2017": sha(DATA / "boss_voids/mao2017_mrt.txt"),
        **{f + ".fits.gz": rand_info[f]["sha256"] for f in FILES},
        **{"geometry/" + k: v["sha256"] for k, v in geom_info.items()},
    },
    "seeds": SEEDS,
    "control_centres_sha256": {"act253_150stacks": stack_hash(act_stacks),
                               "planck673_150stacks": stack_hash(planck_stacks)},
    "act_kappa_opened": False,
    "note": "ACT forward validation; design chosen after Planck exploratory value seen; not independent confirmation",
}
(BH / "boss_design_v183_freeze.json").write_text(json.dumps(freeze, indent=1, ensure_ascii=False))
print("freeze written", freeze["frozen_at_jst"], flush=True)

# ---------- Planck exploratory recalc (geometric controls) ----------
def trunc_alm(alm, lmax=1024):
    alm = alm.astype(np.complex128)
    lmax0 = hp.Alm.getlmax(len(alm)); ls, ms = hp.Alm.getlm(lmax)
    return alm[hp.Alm.getidx(lmax0, ls, ms)]
alm_pr3 = trunc_alm(hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits")
                    - hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits"))
k_pr3 = hp.ud_grade(hp.smoothing(hp.alm2map(alm_pr3, 512),
                                 fwhm=np.deg2rad(0.5), lmax=1024), 256)
valid256 = common256 & np.isfinite(k_pr3) & (k_pr3 > -1e20) & np.isfinite(inj256)
VALID_C = np.ascontiguousarray(valid256.astype(np.uint8))
MAPS = np.ascontiguousarray(np.stack([k_pr3, inj256]))
idx_main = np.where(MAIN673)[0]
real_bm, real_vc, real_tc = measure_centres(glon[idx_main], glat[idx_main], theta_b[idx_main])
ctrl_bms = []
for lon, lat, th in planck_stacks:
    ctrl_bms.append(measure_centres(lon, lat, th)[0])
ctrl_bms = np.array(ctrl_bms)  # stack, centre, map, band
print("planck measured", round(time.time() - t0, 1), flush=True)
# weight gate: stack mean vs per-band 1/N_b weighted pixel sum (real, inj map)
gate_diff = 0.0
for b in range(NB):
    vals = real_bm[:, 1, b]; ok = np.isfinite(vals)
    gate_diff = max(gate_diff, abs(np.nanmean(vals) - vals[ok].sum() / ok.sum()))
real_stack = np.nanmean(real_bm, axis=0)          # map, band
ctrl_stacks_mean = np.nanmean(ctrl_bms, axis=1)   # stack, map, band
ctrl_mean = ctrl_stacks_mean.mean(axis=0)
d = real_stack[0] - ctrl_mean[0]
t_vec = real_stack[1] - ctrl_mean[1]
# covariances
S_stack = np.cov(ctrl_stacks_mean[:, 0, :].T, ddof=1)
pervoid = real_bm[:, 0, :]
S_per = np.ma.cov(np.ma.masked_invalid(pervoid).T).data
C_cur = S_stack * (1 + 1 / 150)
C_sep = S_per / len(idx_main) + S_stack / 150
def gls(d, t, C):
    X = np.column_stack([t, np.ones(NB)])
    Ci = np.linalg.inv(C)
    beta = np.linalg.solve(X.T @ Ci @ X, X.T @ Ci @ d)
    covb = np.linalg.inv(X.T @ Ci @ X)
    return {"A": float(beta[0]), "c_x1e4": float(beta[1] * 1e4),
            "formal_se_A": float(np.sqrt(covb[0, 0])),
            "cond_C": float(np.linalg.cond(C)),
            "min_eig_C": float(np.linalg.eigvalsh(C).min())}
gls_cur, gls_sep = gls(d, t_vec, C_cur), gls(d, t_vec, C_sep)
print("Planck exploratory A current", gls_cur["A"], "separated", gls_sep["A"], flush=True)
print("d x1e4", np.round(d * 1e4, 3), "t x1e4", np.round(t_vec * 1e4, 3), flush=True)

out = {
    "version": "v184", "date": "2026-12-19",
    "act_kappa_opened": False,
    "decisions_approved": freeze["decisions"],
    "official_randoms": rand_info,
    "geometry_masks": geom_info,
    "footprint": {"pix256_union": int(foot256.sum()), "fsky": float(foot256.mean()),
                  "pix256_ge10": int(foot256_ge10.sum()),
                  "approx_fsky_v183": float(fp_approx.mean()),
                  "voids_in_union": int(void_in_foot.sum()),
                  "sample_footprint": sample_foot},
    "catalogue_counts": cat_counts, "act253_counts": act_counts,
    "main673_counts": main_counts,
    "candidates": {"n": int(len(cand_glon)), "post_jitter_keep_frac": keep_frac},
    "control_draw": {"act": act_draw_info, "planck": planck_draw_info,
                     "approx": approx_info},
    "distribution_comparison": {"act253": dist_act, "planck673": dist_planck},
    "injection_t_act253_x1e4": {
        "official_footprint": (t_official * 1e4).tolist(),
        "approx_footprint": (t_approx * 1e4).tolist(),
        "real_stack": (real_stack_inj * 1e4).tolist()},
    "freeze": {"file": "boss_design_v183_freeze.json",
               "sha256": sha(BH / "boss_design_v183_freeze.json"),
               "frozen_at_jst": freeze["frozen_at_jst"]},
    "planck_exploratory_geometric_controls": {
        "label": "exploratory/post-hoc; not confirmation",
        "d_x1e4": (d * 1e4).tolist(), "t_x1e4": (t_vec * 1e4).tolist(),
        "real_stack_x1e4": (real_stack[0] * 1e4).tolist(),
        "ctrl_stack_x1e4": (ctrl_mean[0] * 1e4).tolist(),
        "gls_current": gls_cur, "gls_separated": gls_sep,
        "void_centre_A_v181": {"current": 1.227, "separated": 1.120},
        "weight_gate_max_diff": float(gate_diff),
        "empty_band_real": [int((~np.isfinite(real_bm[:, 0, b])).sum()) for b in range(NB)],
    },
    "act_sims_power_design_addendum": {
        "paired_conditions": "same 400 sims x {no injection, A=1, A=2.8}",
        "report": ["sim ids/seeds", "recovery mean/bias/sd per condition",
                   "distribution overlap", "no-judgement rate separate from misclassification rate",
                   "finite-400 estimation error"],
        "response": "input->reconstruction response applied exactly once; verify sim content before processing",
        "accept_no_judgement_if_power_insufficient": True},
    "warnings": [
        "geometric uniform = uniform in NSIDE256 pixels containing >=1 official random point; sub-pixel exclusions (bright stars etc.) not resolved at this pixel scale; mangle .ply masks downloaded but not parsed in v184",
        "official random point density is completeness-weighted; used here only for footprint occupancy, not as control positions directly",
        "ACT control coverage uses 4096-mask coverage fraction downsampled to 256, band-mean >=0.9",
        "Planck recalc exploratory/post-hoc with geometric controls; A conditional on assumed profile/bias",
        "ACT kappa not opened; ACT sims not yet downloaded (probe separate)"],
    "runtime_s": round(time.time() - t0, 1),
}
(BH / "v184_checks.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print("done", out["runtime_s"], flush=True)
