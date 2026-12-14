"""v149: radial kappa profile, unified NSIDE256 (ChatGPT v148-A response).
No sharing. No kappa significance. Frozen rules/labels untouched.

Fix vs v148: outer bands (1.8-7 theta) no longer switch to NSIDE64
for theta>2.5deg nor stride-subsample pixels. All bands use the
NSIDE256 map. Inner bands (<1.8theta) exact pixel means (as v148).
Outer bands: area-uniform random points in each annulus (cosine
uniform), kappa value of the NSIDE256 pixel at each point,
stratified area-uniform points (20 rings x 100 sectors, jittered
within equal-area cells), 2000 points/band/centre, seeds recorded.
Convergence: real profile with 500/2000/8000 points and 3 seeds,
plus exact-pixel real outer bands as validation. Note iid sampling
per-void noise biases median of skewed far-band distribution;
stratification reduces but does not eliminate this (see report).
Discontinuity check: per-void outer-band values, v149 minus v148
method (recomputed for real voids), split by theta<=2.5 / >2.5deg
and near-boundary 2.0-2.5 vs 2.5-3.0deg.
Controls as v148: 2D stratified seed 20261215, footprint-matched
20261219, unstratified 20261210; 150 stacks each. Sampling seed
base 20261220 (+ stack index).
"""
from __future__ import annotations
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy import stats

BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
H = 0.674
EDGES = [0.0, 0.5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0]
BANDS = [(20, 30), (30, 45), (45, 60), (60, 90)]
EBANDS = [(0, 20), (20, 40), (40, 60), (60, 90)]
N_RING, N_PHI = 20, 100  # 2000 stratified points/band/centre
SEED_BASE = 20261220

vraw = np.loadtxt(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_xyz, v_z = vraw[:, 0:3], vraw[:, 3]
v_ra, v_dec, v_rad = vraw[:, 4], vraw[:, 5], vraw[:, 6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_gal = SkyCoord(ra=v_ra * u.deg, dec=v_dec * u.deg).galactic
sel = (v_z > 0.02) & (v_z < 0.114) & (v_rad >= 12.0) & (np.abs(v_gal.b.deg) > 20.0)
lon, lat = v_gal.l.deg[sel], v_gal.b.deg[sel]
Rv = v_rad[sel] / H
Dc = v_dc[sel] / H
TH = np.degrees(np.arctan2(Rv, Dc))
N = int(sel.sum())
void_ecl = np.abs(SkyCoord(l=lon * u.deg, b=lat * u.deg, frame="galactic")
                  .barycentrictrueecliptic.lat.deg)

k512 = hp.smoothing(hp.read_map(DATA / "planck_kappa_mv_512.fits"),
                    fwhm=np.deg2rad(0.5))
K256 = hp.ud_grade(k512, 256)
VALID256 = np.isfinite(K256) & (K256 > -1e20)
VEC256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T

gal = np.loadtxt(DATA / "V2_nsa_v1_0_1_gal.txt", skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
g_ecl = np.abs(SkyCoord(l=gl * u.deg, b=gb * u.deg, frame="galactic")
               .barycentrictrueecliptic.lat.deg)
occ64 = np.zeros(hp.nside2npix(64), bool)
occ64[hp.ang2pix(64, np.deg2rad(90.0 - gb), np.deg2rad(gl))] = True
_th256, _ph256 = hp.pix2ang(256, np.arange(hp.nside2npix(256)))
FP256 = occ64[hp.ang2pix(64, _th256, _ph256)]
K64 = hp.ud_grade(K256, 64)
VALID64 = np.isfinite(K64) & (K64 > -1e20)
VEC64 = np.array(hp.pix2vec(64, np.arange(hp.nside2npix(64)))).T


def inner_bands(lo, la, th):
    """Exact NSIDE256 bands 0-3 and mult-1 aperture for one centre."""
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = hp.query_disc(256, c, np.deg2rad(1.8 * th), inclusive=True)
    cosang = VEC256[pix] @ c
    vals, valid, fp = K256[pix], VALID256[pix], FP256[pix]
    cos_edges = np.cos(np.deg2rad(np.array(EDGES[:5]) * th))
    idx = np.searchsorted(-cos_edges[1:], -cosang, side="left")
    keep = idx < 4
    idx, vals, valid, fp = idx[keep], vals[keep], valid[keep], fp[keep]
    cnt = np.bincount(idx, minlength=4).astype(float)
    vsum = np.bincount(idx, weights=np.where(valid, vals, 0.0), minlength=4)
    vcnt = np.bincount(idx, weights=valid.astype(float), minlength=4)
    fpsum = np.bincount(idx, weights=fp.astype(float), minlength=4)
    with np.errstate(invalid="ignore", divide="ignore"):
        bm = np.where(vcnt > 0, vsum / np.maximum(vcnt, 1), np.nan)
        fpf = np.where(cnt > 0, fpsum / np.maximum(cnt, 1), np.nan)
        vf = np.where(cnt > 0, vcnt / np.maximum(cnt, 1), np.nan)
    c1 = np.cos(np.deg2rad(th))
    c14 = np.cos(np.deg2rad(1.4 * th)); c18 = np.cos(np.deg2rad(1.8 * th))
    ap = vals[cosang[keep] > c1].mean() - vals[
        (cosang[keep] <= c14) & (cosang[keep] > c18)].mean()
    return bm, cnt, fpf, vf, ap


def outer_bands_unified(lons, lats, ths, seed, n_ring=N_RING, n_phi=N_PHI):
    """Stratified area-uniform random points per outer band (equal-area
    cells in cosang x phi, jittered), NSIDE256 pixel values.
    Returns band_mean[:,4], fp_frac, valid_frac (sample fractions)."""
    rng = np.random.default_rng(seed)
    m = len(lons)
    th_rad = np.deg2rad(90.0 - lats)
    ph_rad = np.deg2rad(lons)
    c = np.stack([np.sin(th_rad) * np.cos(ph_rad),
                  np.sin(th_rad) * np.sin(ph_rad),
                  np.cos(th_rad)], axis=1)
    a = np.where(np.abs(c[:, 2:3]) < 0.9,
                 np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
    e1 = np.cross(a, c); e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(c, e1)
    bm = np.empty((m, 4)); fpf = np.empty((m, 4)); vf = np.empty((m, 4))
    for b in range(4):
        cos_lo = np.cos(np.deg2rad(EDGES[5 + b] * ths))[:, None, None]
        cos_hi = np.cos(np.deg2rad(EDGES[4 + b] * ths))[:, None, None]
        u = (np.arange(n_ring)[None, :, None]
             + rng.uniform(size=(m, n_ring, n_phi))) / n_ring
        cosang = cos_lo + (cos_hi - cos_lo) * u
        sinang = np.sqrt(np.maximum(0.0, 1.0 - cosang**2))
        phi = 2.0 * np.pi * (np.arange(n_phi)[None, None, :]
                             + rng.uniform(size=(m, n_ring, n_phi))) / n_phi
        pts = (cosang[:, :, :, None] * c[:, None, None, :]
               + (sinang * np.cos(phi))[:, :, :, None] * e1[:, None, None, :]
               + (sinang * np.sin(phi))[:, :, :, None] * e2[:, None, None, :])
        pix = hp.vec2pix(256, pts[:, :, :, 0].ravel(),
                         pts[:, :, :, 1].ravel(),
                         pts[:, :, :, 2].ravel()).reshape(m, -1)
        vals = K256[pix]; valid = VALID256[pix]; fp = FP256[pix]
        bm[:, b] = np.nanmean(np.where(valid, vals, np.nan), axis=1)
        fpf[:, b] = fp.mean(axis=1)
        vf[:, b] = valid.mean(axis=1)
    return bm, fpf, vf


def outer_bands_exact(args):
    """Exact NSIDE256 pixel outer-band means for one centre."""
    lo, la, th = args
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = hp.query_disc(256, c, np.deg2rad(7.0 * th), inclusive=True)
    cosang = VEC256[pix] @ c
    idx = np.searchsorted(-np.cos(np.deg2rad(np.array(EDGES[1:]) * th)),
                          -cosang, side="left")
    keep = idx < 8
    idx, vals = idx[keep], K256[pix[keep]]
    cnt = np.bincount(idx, minlength=8).astype(float)
    vsum = np.bincount(idx, weights=vals, minlength=8)
    return (vsum / np.maximum(cnt, 1))[4:]


def outer_bands_v148(lo, la, th):
    """v148 outer method for one centre (discontinuity comparison)."""
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    if th > 2.5:
        pix_o = hp.query_disc(64, c, np.deg2rad(7.0 * th), inclusive=True)
        cos_o = VEC64[pix_o] @ c
        outer = cos_o <= np.cos(np.deg2rad(1.8 * th))
        pix_out, cos_out = pix_o[outer], cos_o[outer]
        vals_out, valid_out = K64[pix_out], VALID64[pix_out]
    else:
        pix_all = hp.query_disc(256, c, np.deg2rad(7.0 * th), inclusive=True)
        cos_all = VEC256[pix_all] @ c
        outer = cos_all <= np.cos(np.deg2rad(1.8 * th))
        pix_out, cos_out = pix_all[outer], cos_all[outer]
        if len(pix_out) > 12000:
            st = int(np.ceil(len(pix_out) / 12000))
            pix_out, cos_out = pix_out[::st], cos_out[::st]
        vals_out, valid_out = K256[pix_out], VALID256[pix_out]
    cos_edges = np.cos(np.deg2rad(np.array(EDGES) * th))
    idx = np.searchsorted(-cos_edges[1:], -cos_out, side="left")
    keep = (idx >= 4) & (idx < 8)
    idx = idx[keep] - 4
    vals, valid = vals_out[keep], valid_out[keep]
    vsum = np.bincount(idx, weights=np.where(valid, vals, 0.0), minlength=4)
    vcnt = np.bincount(idx, weights=valid.astype(float), minlength=4)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(vcnt > 0, vsum / np.maximum(vcnt, 1), np.nan)


def _old_outer(args):
    return outer_bands_v148(*args)


def measure_stack(args):
    lons, lats, ths, seed = args
    m = len(lons)
    bm = np.empty((m, 8)); fpf = np.empty((m, 8)); vf = np.empty((m, 8))
    ap = np.empty(m)
    for i in range(m):
        bm[i, :4], _, fpf[i, :4], vf[i, :4], ap[i] = inner_bands(
            float(lons[i]), float(lats[i]), float(ths[i]))
    bm[:, 4:], fpf[:, 4:], vf[:, 4:] = outer_bands_unified(
        np.asarray(lons), np.asarray(lats), np.asarray(ths), seed)
    return bm, fpf, vf, ap


ESTIMATORS = {
    "mean": lambda x: np.nanmean(x, axis=0),
    "median": lambda x: np.nanmedian(x, axis=0),
    "trimmed_mean_5pct": lambda x: stats.trim_mean(
        x, 0.05, axis=0, nan_policy="omit"),
}

# ---- real ----
bm_r, fpf_r, vf_r, ap_r = measure_stack((lon, lat, TH, SEED_BASE))
real_est = {name: fn(bm_r) for name, fn in ESTIMATORS.items()}
real_ap = {name: float(fn(ap_r[:, None])[0]) for name, fn in ESTIMATORS.items()}
print("real aperture x1e4",
      {k: round(v * 1e4, 3) for k, v in real_ap.items()}, flush=True)
print("real band mean x1e4", np.round(real_est["mean"] * 1e4, 3), flush=True)

# convergence: seeds and sample size (real outer bands) + exact check
with Pool(4) as pool:
    exact_outer = np.array(pool.map(
        outer_bands_exact,
        [(float(lon[i]), float(lat[i]), float(TH[i])) for i in range(N)],
        chunksize=8))
print("exact real outer mean x1e4",
      np.round(exact_outer.mean(axis=0) * 1e4, 3),
      "median", np.round(np.median(exact_outer, axis=0) * 1e4, 3),
      flush=True)
conv = []
for n_ring, n_phi in [(10, 50), (20, 100), (40, 200)]:
    for s_ in [SEED_BASE, SEED_BASE + 1, SEED_BASE + 2]:
        obm, _, _ = outer_bands_unified(lon, lat, TH, s_,
                                        n_ring=n_ring, n_phi=n_phi)
        conv.append({"n_points_per_band": n_ring * n_phi, "seed": s_,
                     "real_outer_band_mean": obm.mean(axis=0).tolist(),
                     "real_outer_band_median":
                         np.median(obm, axis=0).tolist(),
                     "mean_error_vs_exact":
                         (obm.mean(axis=0) - exact_outer.mean(axis=0)).tolist(),
                     "median_error_vs_exact":
                         (np.median(obm, axis=0)
                          - np.median(exact_outer, axis=0)).tolist(),
                     "per_void_diff_std_vs_exact":
                         (obm - exact_outer).std(axis=0).tolist()})
        print("conv", n_ring * n_phi, s_,
              np.round(obm.mean(axis=0) * 1e4, 3),
              "medianerr", np.round(
                  (np.median(obm, axis=0)
                   - np.median(exact_outer, axis=0)) * 1e4, 3), flush=True)

# discontinuity: v149 - v148 per void, outer bands
with Pool(4) as pool:
    old_outer = np.array(pool.map(
        _old_outer,
        [(float(lon[i]), float(lat[i]), float(TH[i])) for i in range(N)],
        chunksize=16))
diff_outer = exact_outer - old_outer  # exact unified minus v148 method
groups = {
    "theta_le_2p5": TH <= 2.5,
    "theta_gt_2p5": TH > 2.5,
    "theta_2p0_to_2p5": (TH > 2.0) & (TH <= 2.5),
    "theta_2p5_to_3p0": (TH > 2.5) & (TH <= 3.0),
    "all": np.ones(N, bool),
}
disc = {}
for gname, g in groups.items():
    disc[gname] = {
        "n": int(g.sum()),
        "mean_diff_v149_minus_v148_outer_bands":
            diff_outer[g].mean(axis=0).tolist(),
        "median_diff": np.median(diff_outer[g], axis=0).tolist(),
        "std_diff": diff_outer[g].std(axis=0).tolist()}
    print(gname, int(g.sum()),
          np.round(diff_outer[g].mean(axis=0) * 1e4, 3), flush=True)

# ---- controls (draws identical to v148) ----
void_2d = [[int(np.sum((np.abs(lat) >= a) & (np.abs(lat) < b)
                        & (void_ecl >= c) & (void_ecl < d)))
            for c, d in EBANDS] for a, b in BANDS]
rng3 = np.random.default_rng(20261215)


def draw_2d():
    lo_all, la_all, th_all = [], [], []
    for i, (a, b) in enumerate(BANDS):
        for j, (c, d) in enumerate(EBANDS):
            nv = void_2d[i][j]
            if nv == 0:
                continue
            pool_ix = np.where((np.abs(gb) >= a) & (np.abs(gb) < b)
                               & (g_ecl >= c) & (g_ecl < d))[0]
            ix = rng3.choice(pool_ix, nv, replace=True)
            th_pool = TH[(np.abs(lat) >= a) & (np.abs(lat) < b)
                         & (void_ecl >= c) & (void_ecl < d)]
            lo_all.append(gl[ix]); la_all.append(gb[ix])
            th_all.append(rng3.choice(th_pool, nv, replace=True))
    return (np.concatenate(lo_all), np.concatenate(la_all),
            np.concatenate(th_all))


rng_fp = np.random.default_rng(20261219)
sin20 = np.sin(np.deg2rad(20.0))


def draw_fp():
    lo_l, la_l = [], []
    while sum(len(x) for x in lo_l) < N:
        m = 4 * N
        u = rng_fp.uniform(-1, 1, m)
        keep = np.abs(u) > sin20
        la_c = np.degrees(np.arcsin(u[keep]))
        lo_c = rng_fp.uniform(0, 360, keep.sum())
        inside = occ64[hp.ang2pix(64, np.deg2rad(90.0 - la_c),
                                  np.deg2rad(lo_c))]
        lo_l.append(lo_c[inside]); la_l.append(la_c[inside])
    return (np.concatenate(lo_l)[:N], np.concatenate(la_l)[:N],
            rng_fp.choice(TH, N, replace=True))


rng_u = np.random.default_rng(20261210)


def draw_unstrat():
    ix = rng_u.integers(0, len(gl), N)
    return gl[ix], gb[ix], rng_u.choice(TH, N, replace=True)


def run_control(draw_fn, pool, seed_offset):
    tasks = []
    for s in range(150):
        lo_s, la_s, th_s = draw_fn()
        tasks.append((lo_s, la_s, th_s, SEED_BASE + seed_offset + s))
    res = pool.map(measure_stack, tasks, chunksize=2)
    stack_est = {name: np.array([fn(r[0]) for r in res])
                 for name, fn in ESTIMATORS.items()}
    stack_ap = {name: np.array([fn(r[3][:, None])[0] for r in res])
                for name, fn in ESTIMATORS.items()}
    fp_m = np.mean([np.nanmean(r[1], axis=0) for r in res], axis=0)
    vf_m = np.mean([np.nanmean(r[2], axis=0) for r in res], axis=0)
    return stack_est, stack_ap, fp_m, vf_m


with Pool(4) as pool:
    ctrl_2d = run_control(draw_2d, pool, 1000)
    print("2D strat done", flush=True)
    ctrl_fp = run_control(draw_fp, pool, 2000)
    print("footprint-matched done", flush=True)
    ctrl_un = run_control(draw_unstrat, pool, 3000)
    print("unstratified done", flush=True)

v148_diff = {  # x1e-4, from v148 report, for comparison
    "abs_b_x_abs_beta_2d_stratified": {
        "mean": [-14.20, 2.09, 3.25, 3.38, -1.18, 1.94, 2.57, 2.32],
        "median": [-11.58, 0.08, 0.20, 5.55, -2.08, -0.48, -0.08, 3.65],
        "trimmed_mean_5pct":
            [-11.94, 2.76, 2.29, 3.37, -2.42, 0.65, 2.77, 2.12]},
    "footprint_matched": {
        "mean": [-14.82, 0.84, 2.56, 3.64, -0.72, 3.08, 2.18, 0.22],
        "median": [-10.03, 0.36, 0.54, 6.04, -2.37, -0.35, 0.23, 3.35],
        "trimmed_mean_5pct":
            [-11.41, 2.37, 1.90, 3.45, -2.41, 1.42, 2.55, 0.27]},
    "unstratified": {
        "mean": [-17.93, -1.29, 0.04, 1.30, -3.77, -0.96, -2.72, -5.47],
        "median": [-14.25, -2.52, -2.67, 3.46, -5.09, -2.95, -2.42, 0.35],
        "trimmed_mean_5pct":
            [-15.45, -0.37, -0.72, 1.10, -5.22, -2.30, -2.61, -5.71]},
}

out = {"date": "2026-12-14", "n_voids": N,
       "band_edges_r_over_theta": EDGES,
       "method": ("unified NSIDE256 all bands; inner <1.8theta exact; "
                  "outer stratified area-uniform points 2000/band/centre, "
                  "seed base 20261220; controls/seeds as v148"),
       "note": "no significance evaluation",
       "real": {name: {"band_values": real_est[name].tolist()}
                for name in ESTIMATORS},
       "real_aperture_mult1": real_ap,
       "real_footprint_area_fraction_per_band":
           np.nanmean(fpf_r, axis=0).tolist(),
       "real_valid_area_fraction_per_band":
           np.nanmean(vf_r, axis=0).tolist(),
       "convergence_real_outer": conv,
       "exact_real_outer_band_mean": exact_outer.mean(axis=0).tolist(),
       "exact_real_outer_band_median": np.median(exact_outer, axis=0).tolist(),
       "discontinuity_theta_2p5": disc,
       "controls": {}}
out["real"]["footprint_area_fraction_per_band"] = \
    out.pop("real_footprint_area_fraction_per_band")
out["real"]["valid_area_fraction_per_band"] = \
    out.pop("real_valid_area_fraction_per_band")

for cname, (stack_est, stack_ap, fp_m, vf_m) in [
        ("abs_b_x_abs_beta_2d_stratified", ctrl_2d),
        ("footprint_matched", ctrl_fp),
        ("unstratified", ctrl_un)]:
    entry = {"estimators": {},
             "footprint_area_fraction_per_band": fp_m.tolist(),
             "valid_area_fraction_per_band": vf_m.tolist(),
             "aperture_mult1_centre": {
                 name: float(stack_ap[name].mean()) for name in ESTIMATORS}}
    for name in ESTIMATORS:
        sm = stack_est[name]
        centre = sm.mean(axis=0)
        diff = real_est[name] - centre
        entry["estimators"][name] = {
            "control_centre": centre.tolist(),
            "control_centre_mc_se": (sm.std(axis=0) / np.sqrt(len(sm))).tolist(),
            "real_minus_centre": diff.tolist(),
            "v148_real_minus_centre_x1e4": v148_diff[cname][name],
            "change_from_v148_x1e4":
                (diff * 1e4 - np.array(v148_diff[cname][name])).tolist(),
            "n_stacks": int(len(sm))}
        print(cname, name, "diff x1e4", np.round(diff * 1e4, 3),
              "change", np.round(diff * 1e4
                                 - np.array(v148_diff[cname][name]), 3),
              flush=True)
    out["controls"][cname] = entry

(BH / "v149_radial_unified.json").write_text(json.dumps(out, indent=2))
print("saved")
