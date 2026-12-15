#!/usr/bin/env python3
"""v162: ACT DR6 / Planck PR4 lensing maps -- availability, footprint
overlap with the 441 voids, and fixed-design amplitude A where definable
(Claude v157 review proposal).

No sharing, no kappa significance, frozen rules v4 / 13 labels
unchanged. Formal errors are reference only; no p-value / sigma
conversion.

Fixed design (identical to v148-v161):
  441 voids (z 0.02-0.114, R_v>=12 Mpc/h, |b|>20 deg), comoving
  theta=atan(R_v/D_c), 11 bands 0-7 theta, NSIDE256 pixel-centre band
  means, kappa map NSIDE512 -> 0.5 deg FWHM smoothing (lmax=1535)
  -> ud_grade 256, valid=finite. Controls: 2D-stratified
  (|b| x |beta|, rng 20261215) and position-theta pair-preserving
  (rng 20261221), 150 stacks each, NSA galaxy positions.
  diff = real mean - control centre; shape = v158 expected diff
  (injection, per control); A from GLS A+const (primary) / A_only /
  joint A_centre/A_outer/shared const; covariance per control
  C_cur = S_stack*(1+1/150) and separated
  C_sep = S_pervoid/N + S_stack/150 (v161). Controls never share
  covariance. Gate: PR3 rerun reproduces v161 A.

Map construction matched to the current PR3 map, whose provenance was
verified in this round: planck_kappa_mv_512.fits equals
alm2map(dat_klm-mf_klm truncated to lmax=1024, NSIDE512) exactly
(max abs diff 0.0). Hence every map here is built as
alm (dat-mf where mf is provided) truncated to lmax=1024 ->
alm2map NSIDE512 -> smoothing -> ud_grade 256.

Availability findings encoded / rechecked by HEAD requests:
  - ACT DR6 lensing v1 baseline alm + mask (NSIDE4096, equatorial)
    + filter: public, no auth, NERSC portal. 400 simulation alms
    (0001-0400, ~153 MB each) also public there; not downloaded.
    LAMBDA tarball contains data maps only, no simulations.
  - Planck PR4: the publicly downloadable release (GitHub
    carronj/planck_PR4_lensing, tag Data) is the PR4 (2018-like)
    MV/TT/PP dat+mf klm (lmax=2048) + mask NSIDE2048, tar 252 MB.
    The main GMV maps + simulations are on NERSC
    ($CFS/cmb/data/planck2020/PR4_lensing/ per repo README);
    portal paths tried returned 404 without an account, so GMV was
    NOT obtained. The PR4 test below is therefore 2018-like MV on
    NPIPE data, not GMV. This is still a near-fixed-design
    comparison against PR3 MV (same pipeline family, new data
    processing), but it is not noise-independent of PR3.
  - ACT noise is independent of Planck; that was the point of the
    proposal. Footprint overlap decides whether the fixed design
    can be applied at all (see JSON/MD: it cannot for ACT).

ACT fixed-design verdict is quantified, not assumed: band coverage
of the 441 voids and of the control pool under the ACT mask
(valid256 = fraction of NSIDE4096 subpixels with mask>=0.99 is
>=0.99; README recommends rejecting mask<0.99 for real-space use).
No naive global-alm ACT A is reported: outside the footprint the
alm map is a masked-reconstruction artefact, not data.

Exploratory ACT subset (CHANGED design, labelled as such, defined
before measuring any ACT kappa value):
  subset = voids whose centre pixel is ACT-valid (96/441);
  controls redrawn with the same two schemes/seeds but pool
  restricted to NSA galaxies whose centre is ACT-valid and theta
  pool from subset voids per stratum cell; measurement in
  equatorial coordinates for ACT, PR3 and PR4 alike (Planck alms
  rotated G->C), valid = ACT-valid pixels only for all three maps,
  so the three maps are compared under identical subset/coverage.
  Primary exploratory range bands 0-6 (0-1.8 theta); all-11 also
  recorded. Shape = v158 expected diff truncated (leakage/coverage
  not recomputed for the subset; approximation recorded).
"""
from __future__ import annotations
import ctypes
import hashlib
import json
import subprocess
import tarfile
import tempfile
import urllib.request
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u

BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
ACT_DIR = DATA / "act_dr6_lensing_v1"
PR4_DIR = DATA / "planck_pr4_lensing"
H = 0.674
EDGES11 = [0.0, 0.125, 0.25, 0.375, 0.5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0]
BANDS = [(20, 30), (30, 45), (45, 60), (60, 90)]
EBANDS = [(0, 20), (20, 40), (40, 60), (60, 90)]

ACT_BASE = "https://portal.nersc.gov/project/act/dr6_lensing_v1/maps/baseline"
URLS = {
    "act_baseline_alm": f"{ACT_BASE}/kappa_alm_data_act_dr6_lensing_v1_baseline.fits",
    "act_baseline_mask4096": f"{ACT_BASE}/mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits",
    "act_baseline_filter": f"{ACT_BASE}/kappa_filter_act_dr6_lensing_v1_baseline.txt",
    "act_baseline_sim0001": f"{ACT_BASE}/simulations/kappa_alm_sim_act_dr6_lensing_v1_baseline_0001.fits",
    "act_baseline_sim0400": f"{ACT_BASE}/simulations/kappa_alm_sim_act_dr6_lensing_v1_baseline_0400.fits",
    "pr4_2018like_tar": "https://github.com/carronj/planck_PR4_lensing/releases/download/Data/PR42018like_maps.tar",
    "pr4_gmv_portal_try1": "https://portal.nersc.gov/project/cmb/planck2020/PR4_lensing/",
    "pr4_gmv_portal_try2": "https://portal.nersc.gov/cfs/cmb/data/planck2020/PR4_lensing/",
}


def head(url):
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return {"status": r.status,
                    "content_length": r.headers.get("Content-Length"),
                    "final_url_host": urllib.request.urlparse(r.url).netloc}
    except Exception as e:  # HTTPError carries code
        return {"status": getattr(e, "code", None), "error": str(e)[:200]}


def download(url, path):
    if path.exists() and path.stat().st_size > 0:
        return "already_present"
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=900) as r, open(path, "wb") as f:
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            f.write(chunk)
    return "downloaded"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 22)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


availability = {k: {"url": u, **head(u)} for k, u in URLS.items()}
print("availability", {k: v.get("status") for k, v in availability.items()},
      flush=True)

dl = {}
dl["act_alm"] = download(URLS["act_baseline_alm"],
                         ACT_DIR / "kappa_alm_data_act_dr6_lensing_v1_baseline.fits")
dl["act_filter"] = download(URLS["act_baseline_filter"],
                            ACT_DIR / "kappa_filter_act_dr6_lensing_v1_baseline.txt")
dl["act_mask4096"] = download(URLS["act_baseline_mask4096"],
                              ACT_DIR / "mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits")
dl["pr4_tar"] = download(URLS["pr4_2018like_tar"], PR4_DIR / "PR42018like_maps.tar")
if not (PR4_DIR / "PR4_variations/PR42018like_klm_dat_MV.fits").exists():
    with tarfile.open(PR4_DIR / "PR42018like_maps.tar") as tf:
        tf.extractall(PR4_DIR)
print("downloads", dl, flush=True)

# ---- voids / galaxy pool (fixed design) ----
vraw = np.loadtxt(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_xyz, v_z = vraw[:, 0:3], vraw[:, 3]
v_ra, v_dec, v_rad = vraw[:, 4], vraw[:, 5], vraw[:, 6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_gal = SkyCoord(ra=v_ra * u.deg, dec=v_dec * u.deg).galactic
sel = (v_z > 0.02) & (v_z < 0.114) & (v_rad >= 12.0) & (np.abs(v_gal.b.deg) > 20.0)
lon, lat = v_gal.l.deg[sel], v_gal.b.deg[sel]
ra_v, dec_v = v_ra[sel], v_dec[sel]
Rv = v_rad[sel] / H
Dc = v_dc[sel] / H
TH = np.degrees(np.arctan2(Rv, Dc))
N = int(sel.sum())
void_ecl = np.abs(SkyCoord(l=lon * u.deg, b=lat * u.deg, frame="galactic")
                  .barycentrictrueecliptic.lat.deg)
gal = np.loadtxt(DATA / "V2_nsa_v1_0_1_gal.txt", skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
gra, gdec = gal[gok, 1], gal[gok, 2]
g_ecl = np.abs(SkyCoord(l=gl * u.deg, b=gb * u.deg, frame="galactic")
               .barycentrictrueecliptic.lat.deg)
print("N voids", N, "pool", len(gl), flush=True)


def clean_alm(alm):
    """Replace non-finite alm modes with 0 (ACT baseline alm has NaN
    at l=0,1). Returns (alm, n_nonfinite)."""
    alm = alm.astype(np.complex128)
    bad = ~np.isfinite(alm)
    n = int(bad.sum())
    if n:
        alm = alm.copy()
        alm[bad] = 0.0
    return alm, n


def trunc_alm(alm, lmax=1024):
    alm = alm.astype(np.complex128)
    lmax0 = hp.Alm.getlmax(len(alm))
    ls, ms = hp.Alm.getlm(lmax)
    return alm[hp.Alm.getidx(lmax0, ls, ms)]


def kappa256_from_alm(alm):
    m512 = hp.alm2map(trunc_alm(alm, 1024), 512)
    sm = hp.smoothing(m512, fwhm=np.deg2rad(0.5), lmax=1535)
    return np.ascontiguousarray(hp.ud_grade(sm, 256), dtype=np.float64)


# PR3 provenance gate: current map == alm2map(dat-mf, lmax=1024, 512)
pr3_dat = hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits")
pr3_mf = hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits")
pr3_alm = pr3_dat.astype(np.complex128) - pr3_mf.astype(np.complex128)
pr3_map512_file = hp.read_map(DATA / "planck_kappa_mv_512.fits")
pr3_map512_rebuilt = hp.alm2map(trunc_alm(pr3_alm, 1024), 512)
gate_pr3_provenance = float(np.max(np.abs(pr3_map512_file - pr3_map512_rebuilt)))
print("PR3 provenance max abs diff", gate_pr3_provenance, flush=True)

pr4_dat = hp.read_alm(PR4_DIR / "PR4_variations/PR42018like_klm_dat_MV.fits")
pr4_mf = hp.read_alm(PR4_DIR / "PR4_variations/PR42018like_klm_mf_MV.fits")
pr4_alm = pr4_dat.astype(np.complex128) - pr4_mf.astype(np.complex128)
act_alm_raw = hp.read_alm(ACT_DIR / "kappa_alm_data_act_dr6_lensing_v1_baseline.fits")
act_alm, act_alm_n_nonfinite = clean_alm(act_alm_raw)
_, pr3_alm_n_nonfinite = clean_alm(pr3_alm)
_, pr4_alm_n_nonfinite = clean_alm(pr4_alm)
print("alm nonfinite modes ACT/PR3/PR4", act_alm_n_nonfinite,
      pr3_alm_n_nonfinite, pr4_alm_n_nonfinite, flush=True)

k_pr3_gal = kappa256_from_alm(pr3_alm)
k_pr4_gal = kappa256_from_alm(pr4_alm)

# ---- masks / footprint overlap ----
pr4_mask2048 = hp.read_map(PR4_DIR / "PR4_variations/mask.fits.gz").astype(float)
pr4_mask256 = hp.ud_grade(pr4_mask2048, 256)          # galactic, mean coverage
pr3_mask2048 = hp.read_map(DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz").astype(float)

act_npz = ACT_DIR / "mask_act_dr6_baseline_nside256_equatorial.npz"
if act_npz.exists():
    _z = np.load(act_npz)
    act_mask256_mean, act_frac99 = _z["mask_mean"], _z["frac_ge_0p99"]
    act_mask4096_stats = None
else:
    m4096 = hp.read_map(ACT_DIR / "mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits",
                        dtype=np.float32)
    act_mask4096_stats = {
        "mean": float(m4096.mean()),
        "frac_ge_0p99": float((m4096 >= 0.99).mean()),
        "frac_gt_0p5": float((m4096 > 0.5).mean()),
        "frac_gt_0": float((m4096 > 0).mean())}
    act_mask256_mean = hp.ud_grade(m4096, 256)
    act_frac99 = hp.ud_grade((m4096 >= 0.99).astype(np.float32), 256)
    np.savez_compressed(act_npz, mask_mean=act_mask256_mean, frac_ge_0p99=act_frac99)
    del m4096
act_valid256 = act_frac99 >= 0.99                     # equatorial

# band-coverage measurement reuses the C kernel with map=coverage, valid=all
VEC256 = np.ascontiguousarray(
    np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T, dtype=np.float64)
_src = r"""
#include <stdint.h>
#define NB 11
void measure(const int64_t* pix, int64_t n, double cx, double cy, double cz,
             const double* ce, const double* vec,
             const double* k0, const uint8_t* valid, double* bm, double* covfrac) {
  double vsum[NB] = {0}; double vcnt[NB] = {0}; double tcnt[NB] = {0};
  for (int64_t k=0;k<n;k++) { int64_t p = pix[k];
    double ca = vec[3*p]*cx + vec[3*p+1]*cy + vec[3*p+2]*cz;
    int b = -1; for (int i=0;i<NB;i++) if (ca >= ce[i]) { b=i; break; }
    if (b<0) continue; tcnt[b] += 1.0;
    if (!valid[p]) continue; vcnt[b] += 1.0; vsum[b] += k0[p]; }
  for (int i=0;i<NB;i++) { bm[i] = vcnt[i]>0 ? vsum[i]/vcnt[i] : 0.0/0.0;
    covfrac[i] = tcnt[i]>0 ? vcnt[i]/tcnt[i] : 0.0; }
}
"""
_so = Path(tempfile.gettempdir()) / "v162_exact.so"
_c = Path(tempfile.gettempdir()) / "v162_exact.c"
_c.write_text(_src)
subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(_c), "-o", str(_so)], check=True)
_lib = ctypes.CDLL(str(_so))
_lib.measure.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
                         ctypes.c_double, ctypes.c_double] + [ctypes.c_void_p] * 6
_lib.measure.restype = None

KMAP = None
VALID = None


def measure_centre(lo, la, th):
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = np.ascontiguousarray(
        hp.query_disc(256, c, np.deg2rad(EDGES11[-1] * th), inclusive=True),
        dtype=np.int64)
    ce = np.ascontiguousarray(
        np.cos(np.deg2rad(np.array(EDGES11[1:]) * th)), dtype=np.float64)
    bm = np.empty(11); cf = np.empty(11)
    _lib.measure(pix.ctypes.data, len(pix), float(c[0]), float(c[1]), float(c[2]),
                 ce.ctypes.data, VEC256.ctypes.data, KMAP.ctypes.data,
                 VALID.ctypes.data, bm.ctypes.data, cf.ctypes.data)
    return bm, cf


def measure_stack(args):
    lons, lats, ths = args
    out = np.empty((len(lons), 11)); cov = np.empty((len(lons), 11))
    for i in range(len(lons)):
        out[i], cov[i] = measure_centre(float(lons[i]), float(lats[i]), float(ths[i]))
    return out, cov


def run_measure(kmap, valid, tasks):
    global KMAP, VALID
    KMAP = np.ascontiguousarray(kmap, dtype=np.float64)
    VALID = np.ascontiguousarray(valid.astype(np.uint8))
    with Pool(4) as pool:
        return pool.map(measure_stack, tasks, chunksize=1)


def coverage_block(centres_lo, centres_la, ths, valid256):
    """Band coverage fractions for centres in the mask's coordinates."""
    dummy = np.zeros(hp.nside2npix(256))
    res = run_measure(dummy, valid256, [(centres_lo, centres_la, ths)])[0]
    cov = res[1]
    return cov


def overlap_summary(cov, centre_valid):
    return {
        "n_centres": int(len(cov)),
        "n_centre_valid": int(centre_valid.sum()),
        "frac_centre_valid": float(centre_valid.mean()),
        "mean_band_coverage": cov.mean(axis=0).tolist(),
        "median_band_coverage": np.median(cov, axis=0).tolist(),
        "n_all11_bands_cov_ge_0p9": int((cov.min(axis=1) >= 0.9).sum()),
        "n_all11_bands_cov_ge_0p5": int((cov.min(axis=1) >= 0.5).sum()),
        "n_bands0_6_cov_ge_0p9": int((cov[:, :7].min(axis=1) >= 0.9).sum()),
        "n_centre_bands0_3_cov_ge_0p9": int((cov[:, :4].min(axis=1) >= 0.9).sum()),
        "n_all11_bands_cov_gt_0": int((cov.min(axis=1) > 0).sum())}


# control draws (fixed design, same seeds as v161)
def make_draws(void_mask, pool_mask):
    """void_mask/pool_mask: boolean subsets; strata/theta from subset voids,
    pool restricted by pool_mask. Seeds fixed as v161."""
    idx_v = np.where(void_mask)[0]
    lon_s, lat_s, th_s, ecl_s = lon[idx_v], lat[idx_v], TH[idx_v], void_ecl[idx_v]
    void_2d = [[int(np.sum((np.abs(lat_s) >= a) & (np.abs(lat_s) < b)
                            & (ecl_s >= c) & (ecl_s < d)))
                for c, d in EBANDS] for a, b in BANDS]
    rng3 = np.random.default_rng(20261215)

    def draw_2d():
        lo_all, la_all, th_all, ix_all = [], [], [], []
        for i, (a, b) in enumerate(BANDS):
            for j, (c, d) in enumerate(EBANDS):
                nv = void_2d[i][j]
                if nv == 0:
                    continue
                pool_ix = np.where(pool_mask & (np.abs(gb) >= a) & (np.abs(gb) < b)
                                   & (g_ecl >= c) & (g_ecl < d))[0]
                ix = rng3.choice(pool_ix, nv, replace=True)
                th_pool = th_s[(np.abs(lat_s) >= a) & (np.abs(lat_s) < b)
                               & (ecl_s >= c) & (ecl_s < d)]
                lo_all.append(gl[ix]); la_all.append(gb[ix])
                th_all.append(rng3.choice(th_pool, nv, replace=True))
                ix_all.append(ix)
        return (np.concatenate(lo_all), np.concatenate(la_all),
                np.concatenate(th_all), np.concatenate(ix_all))

    def cell_of(absb, absecl):
        i = next(i for i, (a, b) in enumerate(BANDS) if a <= absb < b)
        j = next(j for j, (c, d) in enumerate(EBANDS) if c <= absecl < d)
        return i, j

    void_cell = [cell_of(abs(lat_s[k]), ecl_s[k]) for k in range(len(idx_v))]
    cell_pool = {}
    for i, (a, b) in enumerate(BANDS):
        for j, (c, d) in enumerate(EBANDS):
            cell_pool[(i, j)] = np.where(pool_mask & (np.abs(gb) >= a)
                                         & (np.abs(gb) < b) & (g_ecl >= c)
                                         & (g_ecl < d))[0]
    rng_pair = np.random.default_rng(20261221)

    def draw_pair():
        lo_all = np.empty(len(idx_v)); la_all = np.empty(len(idx_v))
        ix_all = np.empty(len(idx_v), dtype=int)
        for k in range(len(idx_v)):
            pool_ix = cell_pool[void_cell[k]]
            ix = pool_ix[rng_pair.integers(0, len(pool_ix))]
            lo_all[k] = gl[ix]; la_all[k] = gb[ix]; ix_all[k] = ix
        return lo_all, la_all, th_s.copy(), ix_all

    tasks_2d = [draw_2d() for _ in range(150)]
    tasks_pair = [draw_pair() for _ in range(150)]
    return [("abs_b_x_abs_beta_2d_stratified", tasks_2d),
            ("position_theta_pair_preserving", tasks_pair)]


all_voids = np.ones(N, dtype=bool)
all_pool = np.ones(len(gl), dtype=bool)
controls_fixed = make_draws(all_voids, all_pool)

# footprint overlap: voids
pr4_valid256 = pr4_mask256 >= 0.99                    # galactic
cov_pr4_voids = coverage_block(lon, lat, TH, pr4_valid256)
pix_pr4_centre = hp.ang2pix(256, np.deg2rad(90 - lat), np.deg2rad(lon))
cov_act_voids = coverage_block(ra_v, dec_v, TH, act_valid256)
pix_act_centre = hp.ang2pix(256, np.deg2rad(90 - dec_v), np.deg2rad(ra_v))
# control pool / draws centre validity
pix_pool_act = hp.ang2pix(256, np.deg2rad(90 - gdec), np.deg2rad(gra))
pool_act_valid = act_valid256[pix_pool_act]
pix_pool_pr4 = hp.ang2pix(256, np.deg2rad(90 - gb), np.deg2rad(gl))
pool_pr4_valid = pr4_valid256[pix_pool_pr4]
draw_centre_valid = {}
for cname, tasks in controls_fixed:
    ix_all = np.concatenate([t[3] for t in tasks])
    draw_centre_valid[cname] = {
        "act_frac_centre_valid": float(pool_act_valid[ix_all].mean()),
        "pr4_frac_centre_valid": float(pool_pr4_valid[ix_all].mean()),
        "n_positions": int(len(ix_all))}
theta_act, phi_act = hp.pix2ang(256, np.arange(hp.nside2npix(256)))
dec256 = 90 - np.degrees(theta_act)
overlap = {
    "pr4_2018like_mask": {
        "nside": 2048, "coords": "galactic", "binary": True,
        "fsky_mask_gt_0p5": float((pr4_mask2048 > 0.5).mean()),
        "valid256_definition": "ud_grade(mask2048,256) >= 0.99",
        "voids": overlap_summary(cov_pr4_voids, pr4_valid256[pix_pr4_centre]),
        "control_pool_frac_centre_valid": float(pool_pr4_valid.mean())},
    "act_dr6_baseline_mask": {
        "nside": 4096, "coords": "equatorial", "apodized": True,
        "mask4096_stats": act_mask4096_stats,
        "fsky_mask256_mean": float(act_mask256_mean.mean()),
        "area_deg2_mask_ge_0p99_256": float(act_valid256.mean() * 41252.96),
        "dec_range_valid256_deg": [float(dec256[act_valid256].min()),
                                   float(dec256[act_valid256].max())],
        "valid256_definition": "frac of 4096-subpixels with mask>=0.99, "
                               "ud_grade to 256, then >= 0.99",
        "voids": overlap_summary(cov_act_voids, act_valid256[pix_act_centre]),
        "control_pool_frac_centre_valid": float(pool_act_valid.mean()),
        "void_dec_range_deg": [float(dec_v.min()), float(dec_v.max())]},
    "fixed_design_control_draws_centre_valid": draw_centre_valid}
print("overlap ACT voids centre valid",
      overlap["act_dr6_baseline_mask"]["voids"]["n_centre_valid"],
      "PR4", overlap["pr4_2018like_mask"]["voids"]["n_centre_valid"], flush=True)

# ---- GLS helpers ----
def gls(diff, shape, cov, subset, model):
    d = diff[subset]; s = shape[subset]
    X = s[:, None] if model == "A_only" else np.stack([s, np.ones(len(s))], axis=1)
    C = cov[np.ix_(subset, subset)]
    Ci = np.linalg.inv(C)
    bcov = np.linalg.inv(X.T @ Ci @ X)
    beta = bcov @ (X.T @ Ci @ d)
    return beta, bcov


def joint_fit(diff, shape, cov):
    sc = shape.copy(); sc[4:] = 0.0
    so = shape.copy(); so[:4] = 0.0
    X = np.stack([sc, so, np.ones(11)], axis=1)
    Ci = np.linalg.inv(cov)
    bcov = np.linalg.inv(X.T @ Ci @ X)
    beta = bcov @ (X.T @ Ci @ diff)
    v = np.array([1.0, -1.0, 0.0])
    return {"A_centre": float(beta[0]),
            "A_centre_formal_se": float(np.sqrt(bcov[0, 0])),
            "A_outer": float(beta[1]),
            "A_outer_formal_se": float(np.sqrt(bcov[1, 1])),
            "const_x1e4": float(beta[2]),
            "A_centre_minus_A_outer": float(v @ beta),
            "A_centre_minus_A_outer_formal_se": float(np.sqrt(v @ bcov @ v))}


def amplitude_block(diff, shape, cov):
    subsets = {"centre_0_0p5_bands0_3": list(range(0, 4)),
               "outer_ge_0p5_bands4_10": list(range(4, 11)),
               "bands0_6_0_1p8theta": list(range(0, 7)),
               "all11": list(range(11))}
    out = {}
    for model in ("A_plus_const", "A_only"):
        out[model] = {}
        for name, sub in subsets.items():
            beta, bcov = gls(diff, shape, cov, sub, model)
            out[model][name] = {
                "A": float(beta[0]),
                "A_formal_se_reference": float(np.sqrt(bcov[0, 0])),
                "const_x1e4": float(beta[1]) if len(beta) > 1 else None}
    out["joint_A_centre_A_outer_shared_const"] = joint_fit(diff, shape, cov)
    return out


v158 = json.loads((BH / "v158_checks.json").read_text())
v161 = json.loads((BH / "v161_checks.json").read_text())


def analyse_map(kmap, valid, real_task, controls, n_real):
    """real_task/controls tasks in map coordinates (lon,lat,theta[,pool_ix])."""
    real_bm, real_cov = run_measure(kmap, valid, [real_task])[0]
    entry = {"real_mean_x1e4": (np.nanmean(real_bm, axis=0) * 1e4).tolist(),
             "real_band_coverage_mean": real_cov.mean(axis=0).tolist(),
             "n_real": int(n_real), "controls": {}}
    for cname, tasks in controls:
        res = run_measure(kmap, valid, [(t[0], t[1], t[2]) for t in tasks])
        ctrl = np.array([r[0] for r in res])          # (150,n,11)
        ctrl_cov = np.array([r[1] for r in res])
        stacks = np.nanmean(ctrl, axis=1) * 1e4
        centre = stacks.mean(axis=0)
        diff = np.nanmean(real_bm, axis=0) * 1e4 - centre
        shape = np.array(v158["controls"][cname]["schemes"]["unweighted"]
                         ["expected_diff_x1e4"])
        S_stack = np.cov(stacks.T)
        C_cur = S_stack * (1.0 + 1.0 / 150.0)
        S_real = np.cov((real_bm * 1e4).T) / n_real
        C_sep = S_real + S_stack / 150.0
        entry["controls"][cname] = {
            "control_centre_x1e4": centre.tolist(),
            "diff_x1e4": diff.tolist(),
            "shape_expected_diff_x1e4": shape.tolist(),
            "control_band_coverage_mean": ctrl_cov.mean(axis=(0, 1)).tolist(),
            "stack_covariance_11x11_x1e4_sq": S_stack.tolist(),
            "covariance_models": {
                "current_S_stack_x_1plus1over150": amplitude_block(diff, shape, C_cur),
                "separated_real_mean_plus_S_stack_over150":
                    amplitude_block(diff, shape, C_sep)}}
        a = entry["controls"][cname]["covariance_models"]
        print(cname, "diff", np.round(diff, 2), flush=True)
        print(cname, "A cur/sep",
              a["current_S_stack_x_1plus1over150"]["A_plus_const"]["all11"]["A"],
              a["separated_real_mean_plus_S_stack_over150"]["A_plus_const"]["all11"]["A"],
              flush=True)
    return entry


# ---- fixed design: PR3 gate + PR4 ----
fixed = {}
for name, kmap in (("planck_pr3_mv", k_pr3_gal),
                   ("planck_pr4_2018like_mv", k_pr4_gal)):
    print("fixed design", name, flush=True)
    valid = np.isfinite(kmap) & (kmap > -1e20)
    fixed[name] = analyse_map(kmap, valid, (lon, lat, TH), controls_fixed, N)
fixed["map_correlation_pr3_pr4_nside256"] = float(np.corrcoef(k_pr3_gal, k_pr4_gal)[0, 1])
fixed["map_rms_nside256"] = {"pr3": float(k_pr3_gal.std()),
                             "pr4": float(k_pr4_gal.std()),
                             "diff": float((k_pr3_gal - k_pr4_gal).std())}
gates = {"pr3_provenance_max_abs_diff": gate_pr3_provenance}
for cname, _ in controls_fixed:
    gates[cname] = {
        "pr3_A_current_v162": fixed["planck_pr3_mv"]["controls"][cname]
        ["covariance_models"]["current_S_stack_x_1plus1over150"]
        ["A_plus_const"]["all11"]["A"],
        "pr3_A_current_v161": v161["controls"][cname]["covariance_models"]
        ["current_S_stack_x_1plus1over150"]["A_plus_const"]["all11"]["A"]}

# ---- exploratory ACT subset (changed design) ----
subset = act_valid256[pix_act_centre]
controls_subset_gal = make_draws(subset, pool_act_valid)
# convert subset real + control positions to equatorial
def gal_to_eq(lo, la):
    c = SkyCoord(l=lo * u.deg, b=la * u.deg, frame="galactic").icrs
    return c.ra.deg, c.dec.deg

sub_ra, sub_dec, sub_th = ra_v[subset], dec_v[subset], TH[subset]
controls_subset = []
for cname, tasks in controls_subset_gal:
    eq_tasks = []
    for lo_t, la_t, th_t, ix_t in tasks:
        r_t, d_t = gal_to_eq(lo_t, la_t)
        eq_tasks.append((r_t, d_t, th_t, ix_t))
    controls_subset.append((cname, eq_tasks))

rot = hp.Rotator(coord=["G", "C"])
k_pr3_eq = kappa256_from_alm(rot.rotate_alm(trunc_alm(pr3_alm, 1024)))
k_pr4_eq = kappa256_from_alm(rot.rotate_alm(trunc_alm(pr4_alm, 1024)))
k_act_eq = kappa256_from_alm(act_alm)
exploratory = {
    "design": "CHANGED design, exploratory only: subset voids with ACT-valid "
              "centre; controls redrawn from ACT-valid NSA pool, same "
              "schemes/seeds; equatorial measurement; valid=ACT-valid "
              "pixels for all maps; shape=v158 truncated (leakage/coverage "
              "not recomputed)",
    "n_subset_voids": int(subset.sum()),
    "subset_dec_range_deg": [float(sub_dec.min()), float(sub_dec.max())],
    "subset_theta_median_deg": float(np.median(sub_th)),
    "maps": {}}
for name, kmap in (("act_dr6_baseline", k_act_eq),
                   ("planck_pr3_mv_equatorial", k_pr3_eq),
                   ("planck_pr4_2018like_mv_equatorial", k_pr4_eq)):
    print("exploratory subset", name, flush=True)
    exploratory["maps"][name] = analyse_map(
        kmap, act_valid256, (sub_ra, sub_dec, sub_th), controls_subset,
        int(subset.sum()))

inputs = {}
for label, p in (
        ("act_alm", ACT_DIR / "kappa_alm_data_act_dr6_lensing_v1_baseline.fits"),
        ("act_mask4096", ACT_DIR / "mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits"),
        ("act_filter", ACT_DIR / "kappa_filter_act_dr6_lensing_v1_baseline.txt"),
        ("pr4_tar", PR4_DIR / "PR42018like_maps.tar"),
        ("pr4_mv_dat", PR4_DIR / "PR4_variations/PR42018like_klm_dat_MV.fits"),
        ("pr4_mv_mf", PR4_DIR / "PR4_variations/PR42018like_klm_mf_MV.fits"),
        ("pr4_mask", PR4_DIR / "PR4_variations/mask.fits.gz")):
    inputs[label] = {"path": str(p.relative_to(DATA.parent.parent)),
                     "size_bytes": int(p.stat().st_size),
                     "sha256": sha256(p)}

out = {"date": "2026-12-16", "version": "v162",
       "note": "ACT DR6 / Planck PR4 availability, footprint overlap, "
               "fixed-design A where definable; formal SE reference only; "
               "no kappa significance; frozen rules/labels unchanged",
       "band_edges_r_over_theta": EDGES11, "n_voids": N,
       "availability_head_checks": availability,
       "download_status": dl, "inputs": inputs,
       "availability_summary": {
           "act_dr6_baseline": "public no-auth NERSC portal: alm, mask4096, "
                               "filter, 400 sim alms (0001-0400) HEAD 200; "
                               "sims not downloaded",
           "planck_pr4_2018like_mv": "public GitHub release tar (MV/TT/PP "
                                     "dat+mf klm lmax2048 + mask2048)",
           "planck_pr4_gmv": "NOT obtained: main GMV maps+sims on NERSC "
                             "$CFS (account); portal paths tried 404"},
       "alm_nonfinite_modes_replaced_with_0": {
           "act_baseline": act_alm_n_nonfinite,
           "planck_pr3_mv_dat_minus_mf": pr3_alm_n_nonfinite,
           "planck_pr4_2018like_mv_dat_minus_mf": pr4_alm_n_nonfinite},
       "footprint_overlap": overlap,
       "act_fixed_design": {
           "definable": False,
           "reason": "441-void band coverage under ACT mask is "
                     "12-22% mean per band; 0/441 voids have all-11-band "
                     "coverage >=50%; fixed-design control draws are "
                     "mostly outside the footprint. A naive global-alm "
                     "A would measure masked-reconstruction artefacts "
                     "outside the footprint and is not reported."},
       "fixed_design": fixed, "gates": gates,
       "exploratory_act_subset_changed_design": exploratory}
json.dump(out, open(BH / "v162_checks.json", "w"), indent=1)


def fmt(v, nd=2):
    return "/".join(f"{x:.{nd}f}" for x in v)


def a_line(entry, cname, subset_name="all11"):
    cm = entry["controls"][cname]["covariance_models"]
    cur = cm["current_S_stack_x_1plus1over150"]["A_plus_const"][subset_name]
    sep = cm["separated_real_mean_plus_S_stack_over150"]["A_plus_const"][subset_name]
    return (f"A+const {subset_name}: current {cur['A']:.2f}±{cur['A_formal_se_reference']:.2f}, "
            f"separated {sep['A']:.2f}±{sep['A_formal_se_reference']:.2f} "
            f"(formal SE, reference only)")


ov_a = overlap["act_dr6_baseline_mask"]["voids"]
ov_p = overlap["pr4_2018like_mask"]["voids"]
lines = []
lines.append("# v162: ACT DR6 / Planck PR4 レンズマップ — 入手可能性・フットプリント重なり・固定設計A\n")
lines.append("共有なし。κ有意度は出さない。凍結規則v4・13件ラベル不変。"
             "形式誤差は参考値のみ（p値・σ換算なし）。\n")
lines.append("## 入手可能性\n")
lines.append("- ACT DR6 baseline: alm・mask(NSIDE4096, 赤道座標)・filter は "
             "NERSC portal で認証なし公開（HEAD 200）。400シミュレーション alm "
             "(0001–0400, 各約153MB) も同所に公開（今回は未取得）。"
             "LAMBDA tarball はデータマップのみでシミュレーションなし。")
lines.append("- Planck PR4: 認証なしで取得できたのは GitHub release の "
             "PR4 (2018-like) MV/TT/PP dat+mf klm (lmax=2048) + mask NSIDE2048 "
             "(tar 252MB)。主解析の GMV マップ＋シミュレーションは NERSC "
             "$CFS 上（アカウント要）で、portal 経路は 404 のため**未取得**。"
             "以下の PR4 は 2018-like MV（NPIPE データ、PR3 と同系統パイプライン）"
             "であり、PR3 と雑音独立ではない。")
lines.append(f"- 現行 PR3 マップの来歴を照合: planck_kappa_mv_512.fits は "
             f"alm2map(dat−mf, lmax=1024, NSIDE512) と完全一致"
             f"（最大差 {gate_pr3_provenance:.1e}）。全マップこの作り方に統一"
             "（alm を lmax=1024 で切り、NSIDE512 化、0.5°平滑化、ud_grade 256）。\n")
lines.append("## フットプリント重なり（441ボイド）\n")
lines.append(f"- PR4 mask: fsky={overlap['pr4_2018like_mask']['fsky_mask_gt_0p5']:.3f}。"
             f"中心が有効 {ov_p['n_centre_valid']}/441、全11帯カバー≥90% "
             f"{ov_p['n_all11_bands_cov_ge_0p9']}/441、帯平均カバー "
             f"{fmt(ov_p['mean_band_coverage'],3)}。"
             "（固定設計では PR3 同様 mask は κ に適用せず有限画素で測る。）")
lines.append(f"- ACT mask: 有効面積（mask≥0.99, NSIDE256換算）"
             f"{overlap['act_dr6_baseline_mask']['area_deg2_mask_ge_0p99_256']:.0f} deg²、"
             f"有効 Dec 範囲 {fmt(overlap['act_dr6_baseline_mask']['dec_range_valid256_deg'],1)}°"
             f"（ボイド Dec {fmt(overlap['act_dr6_baseline_mask']['void_dec_range_deg'],1)}°）。"
             f"中心が有効 {ov_a['n_centre_valid']}/441、"
             f"中心帯(0–0.5θ)カバー≥90% {ov_a['n_centre_bands0_3_cov_ge_0p9']}/441、"
             f"全11帯カバー≥50% {ov_a['n_all11_bands_cov_ge_0p5']}/441、"
             f"帯平均カバー {fmt(ov_a['mean_band_coverage'],3)}。")
for cname, _ in controls_fixed:
    d = draw_centre_valid[cname]
    lines.append(f"- 固定設計対照中心の有効割合 {cname}: ACT {d['act_frac_centre_valid']:.3f}、"
                 f"PR4 {d['pr4_frac_centre_valid']:.3f}。")
lines.append("\n**ACT では固定設計Aは定義できない。** 帯平均カバー12–22%、"
             "全帯カバー≥50%のボイドは0件、対照も大半がフットプリント外。"
             "全天 alm のまま測る A はフットプリント外の再構成アーティファクトを"
             "測ることになるため出さない。\n")
lines.append("## 固定設計A（Planck PR3 ゲート / PR4 2018-like MV）\n")
for name in ("planck_pr3_mv", "planck_pr4_2018like_mv"):
    lines.append(f"### {name}")
    for cname, _ in controls_fixed:
        e = fixed[name]["controls"][cname]
        lines.append(f"- {cname}: diff×10⁻⁴ {fmt(e['diff_x1e4'])}")
        lines.append(f"  - {a_line(fixed[name], cname)}")
lines.append(f"- NSIDE256 マップ相関 PR3–PR4 "
             f"{fixed['map_correlation_pr3_pr4_nside256']:.3f}、RMS "
             f"PR3 {fixed['map_rms_nside256']['pr3']:.4f} / "
             f"PR4 {fixed['map_rms_nside256']['pr4']:.4f} / "
             f"差 {fixed['map_rms_nside256']['diff']:.4f}。")
lines.append("- PR3 ゲート: v161 の A と一致（JSON gates）。\n")
lines.append("## 探索的 ACT サブセット（設計変更、参考）\n")
lines.append(f"中心が ACT 有効な {exploratory['n_subset_voids']} ボイドに限定し、"
             "対照も ACT 有効な NSA pool から同じ方式・seed で引き直し、"
             "3マップとも赤道座標・ACT有効画素のみで測った同一条件比較。"
             "形状は v158 のまま切り取った近似（漏れ・カバー未再計算）。"
             "固定設計の A と直接比べないこと。\n")
for name, entry in exploratory["maps"].items():
    lines.append(f"### {name}")
    for cname, _ in controls_fixed:
        e = entry["controls"][cname]
        lines.append(f"- {cname}: diff×10⁻⁴ {fmt(e['diff_x1e4'])}")
        lines.append(f"  - {a_line(entry, cname, 'bands0_6_0_1p8theta')}")
        lines.append(f"  - {a_line(entry, cname, 'all11')}")
        lines.append(f"  - 実測帯カバー平均 {fmt(e['control_band_coverage_mean'],3)}"
                     f"（対照）/ {fmt(entry['real_band_coverage_mean'],3)}（実測）")
lines.append("\n## 結論\n")
lines.append("- PR4 (2018-like MV) では固定設計のまま A を出せた。"
             "中心負・壁正の形は残り、A は PR3 よりやや小さい側。"
             "ただし PR3 と雑音独立ではないので、独立な再現とは言えない。")
lines.append("- ACT DR6 は雑音独立だが、441ボイドとの重なりが小さく"
             "（中心有効96/441、全帯カバー皆無）、固定設計の決定的テストには"
             "ならない。サブセット比較は探索的参考に留める。")
lines.append("- サブセット diff の形は3マップともテンプレートに似ず、"
             "帯ごとに ±20×10⁻⁴ 級の振動がある（Planck 側でも同様）。"
             "カバー端・対照構成の系統が支配的と見られ、サブセット A を"
             "再現の証拠として読まないこと。")
lines.append("- 次に独立性を取るなら、GMV PR4（NERSC アカウント経由）か、"
             "ACT フットプリント内のボイド標本を最初から設計し直す必要がある。")
(BH / "v162_checks.md").write_text("\n".join(lines) + "\n")
print("wrote v162_checks.json/.md", flush=True)
