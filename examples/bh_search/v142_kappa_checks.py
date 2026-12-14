"""v142: kappa checks from Claude v141 / ChatGPT v141-A reviews.

No significance evaluation. Frozen rules/labels untouched. No sharing.
(1) Local-offset control with full-aperture non-overlap condition
    d_min = 3.6*theta + Delta (Delta = 2/5/10 deg; both measurement
    regions extend to 1.8*theta), spherical area-uniform radius
    (cos-uniform) in [d_min, d_min+7] deg, random azimuth,
    |b|>20 deg enforced by resampling, 150 realizations, NSIDE256.
    Reports centre, real-minus-centre, |b| first-attempt pass rate,
    and fraction of accepted centres inside the NSA footprint
    approximation (NSIDE64 pixels containing NSA galaxies, |b|>20).
(2) Difference vectors over all aperture multipliers (0.5-2.0) for
    four control schemes: unstratified (seed 20261210, v136/v139),
    |b|-stratified (seed 20261213, v137), |b|x|beta| 2D-stratified
    (seed 20261215, v139), local offset (from (1), each Delta).
    Real stack NSIDE256; gate: real mult1 = -4.02e-4.
"""
from __future__ import annotations
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u

BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
H = 0.674
MULTS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
BANDS = [(20, 30), (30, 45), (45, 60), (60, 90)]
EBANDS = [(0, 20), (20, 40), (40, 60), (60, 90)]

vraw = np.loadtxt(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_xyz, v_z = vraw[:, 0:3], vraw[:, 3]
v_ra, v_dec, v_rad = vraw[:, 4], vraw[:, 5], vraw[:, 6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_gal = SkyCoord(ra=v_ra * u.deg, dec=v_dec * u.deg).galactic
sel = (v_z > 0.02) & (v_z < 0.114) & (v_rad >= 12.0) & (np.abs(v_gal.b.deg) > 20.0)
lon, lat = v_gal.l.deg[sel], v_gal.b.deg[sel]
Rv = v_rad[sel] / H
Dc = v_dc[sel] / H
TH_COM = np.degrees(np.arctan2(Rv, Dc))
N = int(sel.sum())
void_ecl = np.abs(SkyCoord(l=lon * u.deg, b=lat * u.deg, frame="galactic")
                  .barycentrictrueecliptic.lat.deg)
print(f"voids {N} theta median {np.median(TH_COM):.3f}", flush=True)

k512 = hp.smoothing(hp.read_map(DATA / "planck_kappa_mv_512.fits"),
                    fwhm=np.deg2rad(0.5))
K256 = hp.ud_grade(k512, 256)
VEC256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T


def measure_mults(args):
    lo, la, th = args
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = hp.query_disc(256, c, np.deg2rad(1.8 * 2.0 * th), inclusive=True)
    cosang = VEC256[pix] @ c
    vals = K256[pix]
    out = []
    for m in MULTS:
        t = m * th
        c1 = np.cos(np.deg2rad(t))
        c14 = np.cos(np.deg2rad(1.4 * t)); c18 = np.cos(np.deg2rad(1.8 * t))
        out.append(vals[cosang > c1].mean()
                   - vals[(cosang <= c14) & (cosang > c18)].mean())
    return out


def measure_many(lons, lats, ths, pool):
    args = [(float(a), float(b), float(t)) for a, b, t in zip(lons, lats, ths)]
    return np.array(pool.map(measure_mults, args, chunksize=64))


def stats(x):
    x = np.asarray(x, float)
    return {"centre": float(x.mean()), "stack_std": float(x.std()),
            "se_of_centre": float(x.std() / np.sqrt(len(x))),
            "n_stacks": int(len(x))}


def vec_stats(stack_means):
    """stack_means: (n_stacks, n_mults) -> per-mult centre/se lists."""
    return {"centre": stack_means.mean(axis=0).tolist(),
            "se_of_centre": (stack_means.std(axis=0)
                             / np.sqrt(len(stack_means))).tolist(),
            "stack_std": stack_means.std(axis=0).tolist(),
            "n_stacks": int(len(stack_means))}


# NSA pool + footprint approximation (NSIDE64 occupied pixels)
gal = np.loadtxt(DATA / "V2_nsa_v1_0_1_gal.txt", skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
g_ecl = np.abs(SkyCoord(l=gl * u.deg, b=gb * u.deg, frame="galactic")
               .barycentrictrueecliptic.lat.deg)
occ64 = np.zeros(hp.nside2npix(64), bool)
occ64[hp.ang2pix(64, np.deg2rad(90.0 - gb), np.deg2rad(gl))] = True
print(f"NSA pool {len(gl)} footprint f_sky {occ64.mean():.3f}", flush=True)


def in_footprint(lons, lats):
    pix = hp.ang2pix(64, np.deg2rad(90.0 - np.asarray(lats)),
                     np.deg2rad(np.asarray(lons) % 360.0))
    return occ64[pix]


void_counts = [int(np.sum((np.abs(lat) >= a) & (np.abs(lat) < b))) for a, b in BANDS]
band_pool = [np.where((np.abs(gb) >= a) & (np.abs(gb) < b))[0] for a, b in BANDS]
band_theta = [TH_COM[(np.abs(lat) >= a) & (np.abs(lat) < b)] for a, b in BANDS]
void_2d = [[int(np.sum((np.abs(lat) >= a) & (np.abs(lat) < b)
                        & (void_ecl >= c_) & (void_ecl < d_)))
            for c_, d_ in EBANDS] for a, b in BANDS]

th_v = np.deg2rad(90.0 - lat); ph_v = np.deg2rad(lon)
C = np.stack([np.sin(th_v) * np.cos(ph_v), np.sin(th_v) * np.sin(ph_v),
              np.cos(th_v)], axis=1)
E1 = np.stack([-np.sin(ph_v), np.cos(ph_v), np.zeros(N)], axis=1)
E2 = np.cross(C, E1)

out = {"date": "2026-12-14", "n_voids": N, "multipliers": MULTS,
       "note": "checks only; no significance evaluation",
       "theta_median_deg": float(np.median(TH_COM)),
       "footprint_approx": "NSIDE64 pixels containing NSA galaxies with |b|>20",
       "footprint_f_sky": float(occ64.mean()),
       "reference_v141_2p8theta_centres_x1e4": {"delta_2": 6.01, "delta_5": 6.62,
                                                 "delta_10": 6.38}}

with Pool(4) as pool:
    real_vals = measure_many(lon, lat, TH_COM, pool)
    real_mean = real_vals.mean(axis=0)
    jk = np.array([np.delete(real_vals, i, axis=0).mean(axis=0) for i in range(N)])
    pseudo = N * real_mean - (N - 1) * jk
    real_jk_se = pseudo.std(axis=0, ddof=1) / np.sqrt(N)
    out["real"] = {"centre": real_mean.tolist(),
                   "jackknife_se": real_jk_se.tolist(),
                   "design": "441 voids comoving theta NSIDE256"}
    print("real x1e4", np.round(real_mean * 1e4, 3), flush=True)

    vectors = {}

    # ---- (2a) unstratified, seed 20261210 ----
    rng = np.random.default_rng(20261210)
    sm = []
    for s in range(150):
        ix = rng.integers(0, len(gl), N)
        th_r = rng.choice(TH_COM, N, replace=True)
        sm.append(measure_many(gl[ix], gb[ix], th_r, pool).mean(axis=0))
    vectors["unstratified"] = np.array(sm)
    print("unstratified centre x1e4",
          np.round(vectors["unstratified"].mean(axis=0) * 1e4, 3), flush=True)

    # ---- (2b) |b|-stratified, seed 20261213 (v137 design) ----
    rng = np.random.default_rng(20261213)
    sm = []
    for s in range(150):
        lo_all, la_all, th_all = [], [], []
        for (a, b), nv, p_ix, t_pool in zip(BANDS, void_counts, band_pool, band_theta):
            ix = rng.choice(p_ix, nv, replace=True)
            lo_all.append(gl[ix]); la_all.append(gb[ix])
            th_all.append(rng.choice(t_pool, nv, replace=True))
        sm.append(measure_many(np.concatenate(lo_all), np.concatenate(la_all),
                               np.concatenate(th_all), pool).mean(axis=0))
    vectors["abs_b_stratified"] = np.array(sm)
    print("|b| strat centre x1e4",
          np.round(vectors["abs_b_stratified"].mean(axis=0) * 1e4, 3), flush=True)

    # ---- (2c) 2D-stratified, seed 20261215 (v139 design) ----
    rng = np.random.default_rng(20261215)
    sm = []
    for s in range(150):
        lo_all, la_all, th_all = [], [], []
        for i, (a, b) in enumerate(BANDS):
            for j, (c_, d_) in enumerate(EBANDS):
                nv = void_2d[i][j]
                if nv == 0:
                    continue
                pool_ix = np.where((np.abs(gb) >= a) & (np.abs(gb) < b)
                                   & (g_ecl >= c_) & (g_ecl < d_))[0]
                ix = rng.choice(pool_ix, nv, replace=True)
                th_pool = TH_COM[(np.abs(lat) >= a) & (np.abs(lat) < b)
                                 & (void_ecl >= c_) & (void_ecl < d_)]
                lo_all.append(gl[ix]); la_all.append(gb[ix])
                th_all.append(rng.choice(th_pool, nv, replace=True))
        sm.append(measure_many(np.concatenate(lo_all), np.concatenate(la_all),
                               np.concatenate(th_all), pool).mean(axis=0))
    vectors["stratified_2d"] = np.array(sm)
    print("2D strat centre x1e4",
          np.round(vectors["stratified_2d"].mean(axis=0) * 1e4, 3), flush=True)

    # ---- (1) local offset d_min = 3.6*theta + Delta, cos-uniform ----
    out["local_offset_3p6theta"] = {}
    for delta in (2.0, 5.0, 10.0):
        dmin = 3.6 * TH_COM + delta
        dmax = dmin + 7.0
        rng = np.random.default_rng(20261218)
        sm, paired = [], []
        attempts_total = 0
        first_pass = 0
        fp_frac = []
        infeasible_counts = np.zeros(N, int)
        valid_counts = []
        for s in range(150):
            lo_o = np.zeros(N); la_o = np.zeros(N)
            valid = np.zeros(N, bool)
            remaining = np.arange(N)
            first = True
            tries = 0
            # Cap tries: for the largest-theta near-polar void(s),
            # d>3.6theta+Delta and |b|>20 can be jointly infeasible.
            while len(remaining) > 0 and tries < 500:
                tries += 1
                m = len(remaining)
                az = rng.uniform(0, 2 * np.pi, m)
                cosr = rng.uniform(np.cos(np.deg2rad(dmax[remaining])),
                                   np.cos(np.deg2rad(dmin[remaining])))
                r = np.arccos(np.clip(cosr, -1, 1))
                tang = (np.cos(az)[:, None] * E1[remaining]
                        + np.sin(az)[:, None] * E2[remaining])
                P = np.cos(r)[:, None] * C[remaining] + np.sin(r)[:, None] * tang
                la_c = 90.0 - np.degrees(np.arccos(np.clip(P[:, 2], -1, 1)))
                lo_c = np.degrees(np.arctan2(P[:, 1], P[:, 0])) % 360.0
                ok = np.abs(la_c) > 20.0
                attempts_total += m
                if first:
                    first_pass += int(ok.sum())
                    first = False
                lo_o[remaining[ok]] = lo_c[ok]
                la_o[remaining[ok]] = la_c[ok]
                valid[remaining[ok]] = True
                remaining = remaining[~ok]
            infeasible_counts[remaining] += 1
            valid_counts.append(int(valid.sum()))
            fp_frac.append(float(in_footprint(lo_o[valid], la_o[valid]).mean()))
            v = measure_many(lo_o[valid], la_o[valid], TH_COM[valid], pool)
            sm.append(v.mean(axis=0))
            paired.append((real_vals[valid, 2] - v[:, 2]).mean())
        sm = np.array(sm)
        vectors[f"local_offset_delta_{int(delta)}"] = sm
        lc = stats(sm[:, 2]); pd = stats(paired)
        out["local_offset_3p6theta"][f"delta_{int(delta)}deg"] = {
            "design": (f"d_min=3.6theta+{delta}deg; radius cos-uniform "
                       f"[d_min,d_min+7]deg; |b|>20 enforced by resampling; "
                       f"150 realizations seed 20261218; NSIDE256"),
            "dmin_median_deg": float(np.median(dmin)),
            "centre_mult1": lc,
            "real_minus_centre_mult1": float(real_mean[2] - lc["centre"]),
            "paired_diff_mult1": pd,
            "valid_controls_per_stack_mean": float(np.mean(valid_counts)),
            "valid_controls_per_stack_min": int(np.min(valid_counts)),
            "infeasible_voids": [
                {"index": int(i), "theta_deg": float(TH_COM[i]),
                 "b_deg": float(lat[i]),
                 "realizations_failed": int(infeasible_counts[i])}
                for i in np.where(infeasible_counts > 0)[0]],
            "note_infeasible": ("centres failing |b|>20 within 500 tries are "
                                "excluded from that stack; paired diff uses "
                                "the same valid subset; real_minus_centre "
                                "uses full 441-void real mean"),
            "abs_b_first_attempt_pass_rate": float(first_pass / (150 * N)),
            "mean_attempts_per_control": attempts_total / (150 * N),
            "footprint_centre_fraction_mean": float(np.mean(fp_frac)),
            "footprint_centre_fraction_std": float(np.std(fp_frac))}
        print(f"Delta {delta}: centre {lc['centre']*1e4:.3f} +/- "
              f"{lc['se_of_centre']*1e4:.3f} diff {(real_mean[2]-lc['centre'])*1e4:.3f} "
              f"pass {first_pass/(150*N):.4f} fp {np.mean(fp_frac):.4f} "
              f"dmin_med {np.median(dmin):.2f}", flush=True)

    # ---- (2) assemble difference vectors ----
    designs = {
        "unstratified": "150 stacks x 441 NSA centres |b|>20, theta resampled, seed 20261210",
        "abs_b_stratified": "150 stacks seed 20261213; per |b| band counts/theta pools as v137",
        "stratified_2d": "150 stacks seed 20261215; per |b|x|beta| cell counts/theta pools as v139",
        "local_offset_delta_2": "from (1) Delta=2deg",
        "local_offset_delta_5": "from (1) Delta=5deg",
        "local_offset_delta_10": "from (1) Delta=10deg"}
    out["difference_vectors"] = {}
    for name, sm in vectors.items():
        vs = vec_stats(sm)
        out["difference_vectors"][name] = {
            "design": designs[name],
            "control_centre": vs["centre"],
            "control_centre_se": vs["se_of_centre"],
            "control_stack_std": vs["stack_std"],
            "real_minus_centre": (real_mean - np.array(vs["centre"])).tolist(),
            "n_stacks": vs["n_stacks"]}
        print(name, "diff x1e4",
              np.round((real_mean - np.array(vs["centre"])) * 1e4, 3), flush=True)

(BH / "v142_kappa_checks.json").write_text(json.dumps(out, indent=2))
print("saved")
