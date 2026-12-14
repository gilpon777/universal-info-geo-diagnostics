"""v150: Claude v147 / ChatGPT v149-A review checks. No sharing.
No kappa significance. Frozen rules/labels untouched.

(1) Estimator response to injected theory shape (Claude v147 A-3.1):
    v147 stratified controls (same designs/seeds: |b| 20261213,
    |b|x|beta| 2D 20261215, 150 stacks, NSIDE256, comoving theta,
    aperture multipliers 0.5-2.0). Per-centre theory template
    T_i(m) = pref_{void(i)} * shape(m), where void(i) is the void
    whose theta was drawn for that centre, pref from v127/v128
    (1.5*Om*(H0/c)^2*(1+z)*Dc*(1-Dc/chi_s)*Rv, bias=1 empirical
    profile), shape(m) = disc-mean LOS integral (r<m) minus annulus
    mean (1.4m-1.8m), in Rv units. Inject A*T with A=1 and A=3 into
    per-centre control values; per stack and estimator (mean /
    median / trim5) compute estimator(injected)-estimator(control);
    response ratio = mean-over-stacks shift / (A * mean_T(m)) with
    mean_T over the 441 real voids. Also recovered amplitude from
    unweighted least-squares fit of shift(m) to mean_T(m).
    Note: a constant added to all centres shifts every estimator
    equally; the nontrivial response comes from the per-centre
    template amplitude distribution.
    Gates: real mult1 mean/median/trim = -4.02/+0.88/-1.10 x1e-4;
    mean_T(1.0) ~ -1.51e-4 (v128 compensated, bias=1);
    control centres/diffs at mult1 as v147.

(2) Position-theta pair-preserving control (ChatGPT v149-A A):
    each stack uses every real void exactly once: centre position
    drawn from NSA pool in the same |b|x|beta| cell as that void,
    theta = that void's own theta (theta multiset identical to
    real, cell counts exact). Seed 20261221, 150 stacks.
    Radial profile measured exactly as v149 (unified NSIDE256,
    inner <1.8theta exact, outer stratified area-uniform points
    2000/band/centre, sampling seed base 20261220+4000+stack).
    Conventional 2D-stratified control reproduced with v149 draws
    (seed 20261215, sampling seeds +1000+stack) as gate/comparison:
    centre-band mean diff -14.20 x1e-4 etc.
"""
from __future__ import annotations
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.cosmology import Planck18
from scipy import stats

BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
H = 0.674
MULTS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
EDGES = [0.0, 0.5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0]
BANDS = [(20, 30), (30, 45), (45, 60), (60, 90)]
EBANDS = [(0, 20), (20, 40), (40, 60), (60, 90)]
N_RING, N_PHI = 20, 100
SEED_BASE = 20261220

vraw = np.loadtxt(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_xyz, v_z = vraw[:, 0:3], vraw[:, 3]
v_ra, v_dec, v_rad = vraw[:, 4], vraw[:, 5], vraw[:, 6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_gal = SkyCoord(ra=v_ra * u.deg, dec=v_dec * u.deg).galactic
sel = (v_z > 0.02) & (v_z < 0.114) & (v_rad >= 12.0) & (np.abs(v_gal.b.deg) > 20.0)
lon, lat = v_gal.l.deg[sel], v_gal.b.deg[sel]
zz = v_z[sel]
Rv = v_rad[sel] / H
Dc = v_dc[sel] / H
TH = np.degrees(np.arctan2(Rv, Dc))
N = int(sel.sum())
void_ecl = np.abs(SkyCoord(l=lon * u.deg, b=lat * u.deg, frame="galactic")
                  .barycentrictrueecliptic.lat.deg)
assert len(np.unique(TH)) == N, "theta not unique; index recovery unsafe"
theta_to_void = {float(t): i for i, t in enumerate(TH)}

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

ESTIMATORS = {
    "mean": lambda x: np.mean(x, axis=0),
    "median": lambda x: np.median(x, axis=0),
    "trimmed_mean_5pct": lambda x: stats.trim_mean(x, 0.05, axis=0),
}

# ---------- theory template (v127/v128 profile, bias=1) ----------
PROF_R = np.array([0.0, 0.5, 0.8, 0.95, 1.07, 1.25, 1.6, 2.0])
PROF_G = np.array([0.007, 0.05, 0.25, 0.70, 1.55, 1.15, 1.02, 1.00])


def delta_of(x):
    return np.interp(x, PROF_R, PROF_G, left=PROF_G[0], right=1.0) - 1.0


def los_int(b, n=800):
    lmax = np.sqrt(max(4.0 - b * b, 0.0))
    if lmax == 0:
        return 0.0
    ls = np.linspace(-lmax, lmax, n)
    return np.trapezoid(delta_of(np.sqrt(b * b + ls * ls)), ls)


def band_mean_int(r1, r2, nb=81):
    bs = np.linspace(r1, r2, nb)
    ints = np.array([los_int(b) for b in bs])
    return np.trapezoid(ints * 2 * bs, bs) / (r2 * r2 - r1 * r1)


shape = np.array([band_mean_int(0.0, m) - band_mean_int(1.4 * m, 1.8 * m)
                  for m in MULTS])
H0 = Planck18.H0.value; Om = Planck18.Om0; c_light = 299792.458
chi_s = Planck18.comoving_distance(1100).value
pref = 1.5 * Om * (H0 / c_light) ** 2 * (1 + zz) * Dc * (1 - Dc / chi_s) * Rv
T_void = pref[:, None] * shape[None, :]          # (441, 6)
mean_T = T_void.mean(axis=0)
print("shape", np.round(shape, 4), flush=True)
print("mean_T x1e4", np.round(mean_T * 1e4, 3),
      "median_T x1e4", np.round(np.median(T_void, axis=0) * 1e4, 3),
      flush=True)


# ---------- aperture-multiplier measurement (v147) ----------
def measure_mults(args):
    lo, la, th = args
    cvec = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = hp.query_disc(256, cvec, np.deg2rad(1.8 * 2.0 * th), inclusive=True)
    cosang = VEC256[pix] @ cvec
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


# ---------- radial measurement (v149) ----------
def inner_bands(lo, la, th):
    cvec = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = hp.query_disc(256, cvec, np.deg2rad(1.8 * th), inclusive=True)
    cosang = VEC256[pix] @ cvec
    vals, valid = K256[pix], VALID256[pix]
    cos_edges = np.cos(np.deg2rad(np.array(EDGES[:5]) * th))
    idx = np.searchsorted(-cos_edges[1:], -cosang, side="left")
    keep = idx < 4
    idx, vals, valid = idx[keep], vals[keep], valid[keep]
    vsum = np.bincount(idx, weights=np.where(valid, vals, 0.0), minlength=4)
    vcnt = np.bincount(idx, weights=valid.astype(float), minlength=4)
    with np.errstate(invalid="ignore", divide="ignore"):
        bm = np.where(vcnt > 0, vsum / np.maximum(vcnt, 1), np.nan)
    ck = cosang[keep]
    ap = vals[ck > np.cos(np.deg2rad(th))].mean() - vals[
        (ck <= np.cos(np.deg2rad(1.4 * th)))
        & (ck > np.cos(np.deg2rad(1.8 * th)))].mean()
    return bm, ap


def outer_bands_unified(lons, lats, ths, seed):
    rng = np.random.default_rng(seed)
    m = len(lons)
    th_rad = np.deg2rad(90.0 - lats)
    ph_rad = np.deg2rad(lons)
    cvec = np.stack([np.sin(th_rad) * np.cos(ph_rad),
                     np.sin(th_rad) * np.sin(ph_rad),
                     np.cos(th_rad)], axis=1)
    a = np.where(np.abs(cvec[:, 2:3]) < 0.9,
                 np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
    e1 = np.cross(a, cvec); e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(cvec, e1)
    bm = np.empty((m, 4))
    for b in range(4):
        cos_lo = np.cos(np.deg2rad(EDGES[5 + b] * ths))[:, None, None]
        cos_hi = np.cos(np.deg2rad(EDGES[4 + b] * ths))[:, None, None]
        u_ = (np.arange(N_RING)[None, :, None]
              + rng.uniform(size=(m, N_RING, N_PHI))) / N_RING
        cosang = cos_lo + (cos_hi - cos_lo) * u_
        sinang = np.sqrt(np.maximum(0.0, 1.0 - cosang ** 2))
        phi = 2.0 * np.pi * (np.arange(N_PHI)[None, None, :]
                             + rng.uniform(size=(m, N_RING, N_PHI))) / N_PHI
        pts = (cosang[:, :, :, None] * cvec[:, None, None, :]
               + (sinang * np.cos(phi))[:, :, :, None] * e1[:, None, None, :]
               + (sinang * np.sin(phi))[:, :, :, None] * e2[:, None, None, :])
        pix = hp.vec2pix(256, pts[:, :, :, 0].ravel(), pts[:, :, :, 1].ravel(),
                         pts[:, :, :, 2].ravel()).reshape(m, -1)
        vals = K256[pix]; valid = VALID256[pix]
        bm[:, b] = np.nanmean(np.where(valid, vals, np.nan), axis=1)
    return bm


def measure_stack_radial(args):
    lons, lats, ths, seed = args
    m = len(lons)
    bm = np.empty((m, 8)); ap = np.empty(m)
    for i in range(m):
        bm[i, :4], ap[i] = inner_bands(float(lons[i]), float(lats[i]),
                                       float(ths[i]))
    bm[:, 4:] = outer_bands_unified(np.asarray(lons), np.asarray(lats),
                                    np.asarray(ths), seed)
    return bm, ap


# ---------- control draws ----------
void_counts = [int(np.sum((np.abs(lat) >= a) & (np.abs(lat) < b)))
               for a, b in BANDS]
void_2d = [[int(np.sum((np.abs(lat) >= a) & (np.abs(lat) < b)
                        & (void_ecl >= c) & (void_ecl < d)))
            for c, d in EBANDS] for a, b in BANDS]


def make_draw_bstrat(rng):
    def draw():
        lo_all, la_all, th_all = [], [], []
        for (a, b), nv in zip(BANDS, void_counts):
            pool_ix = np.where((np.abs(gb) >= a) & (np.abs(gb) < b))[0]
            ix = rng.choice(pool_ix, nv, replace=True)
            th_pool = TH[(np.abs(lat) >= a) & (np.abs(lat) < b)]
            lo_all.append(gl[ix]); la_all.append(gb[ix])
            th_all.append(rng.choice(th_pool, nv, replace=True))
        return (np.concatenate(lo_all), np.concatenate(la_all),
                np.concatenate(th_all))
    return draw


def make_draw_2d(rng):
    def draw():
        lo_all, la_all, th_all = [], [], []
        for i, (a, b) in enumerate(BANDS):
            for j, (c, d) in enumerate(EBANDS):
                nv = void_2d[i][j]
                if nv == 0:
                    continue
                pool_ix = np.where((np.abs(gb) >= a) & (np.abs(gb) < b)
                                   & (g_ecl >= c) & (g_ecl < d))[0]
                ix = rng.choice(pool_ix, nv, replace=True)
                th_pool = TH[(np.abs(lat) >= a) & (np.abs(lat) < b)
                             & (void_ecl >= c) & (void_ecl < d)]
                lo_all.append(gl[ix]); la_all.append(gb[ix])
                th_all.append(rng.choice(th_pool, nv, replace=True))
        return (np.concatenate(lo_all), np.concatenate(la_all),
                np.concatenate(th_all))
    return draw


# void cell index and NSA pool per cell (pair-preserving control)
def cell_of(absb, absecl):
    i = next(i for i, (a, b) in enumerate(BANDS) if a <= absb < b)
    j = next(j for j, (c, d) in enumerate(EBANDS) if c <= absecl < d)
    return i, j


void_cell = [cell_of(abs(lat[k]), void_ecl[k]) for k in range(N)]
cell_pool = {}
for i, (a, b) in enumerate(BANDS):
    for j, (c, d) in enumerate(EBANDS):
        cell_pool[(i, j)] = np.where((np.abs(gb) >= a) & (np.abs(gb) < b)
                                     & (g_ecl >= c) & (g_ecl < d))[0]


def make_draw_pair(rng):
    def draw():
        lo_all = np.empty(N); la_all = np.empty(N)
        for k in range(N):
            pool_ix = cell_pool[void_cell[k]]
            ix = pool_ix[rng.integers(0, len(pool_ix))]
            lo_all[k] = gl[ix]; la_all[k] = gb[ix]
        return lo_all, la_all, TH.copy()
    return draw


out = {"date": "2026-12-15", "n_voids": N,
       "note": "checks only; no significance evaluation"}

with Pool(4) as pool:
    # ----- real gates -----
    real_vals = measure_many(lon, lat, TH, pool)
    real_est = {name: fn(real_vals) for name, fn in ESTIMATORS.items()}
    print("real mult1 x1e4",
          {k: round(float(v[2] * 1e4), 3) for k, v in real_est.items()},
          flush=True)

    # ----- (1) injection into v147 controls -----
    inj = {"design": ("v147 controls/seeds, per-centre template "
                      "pref_void*shape(m), bias=1 profile; A=1,3; "
                      "response = estimator shift / (A*mean_T(m))"),
           "multipliers": MULTS,
           "shape_disc_minus_annulus": shape.tolist(),
           "mean_template_over_voids": mean_T.tolist(),
           "median_template_over_voids": np.median(T_void, axis=0).tolist(),
           "template_prefactor_stats": {
               "mean": float(pref.mean()), "median": float(np.median(pref)),
               "min": float(pref.min()), "max": float(pref.max())},
           "controls": {}}
    for cname, draw_fn in [
            ("abs_b_stratified",
             make_draw_bstrat(np.random.default_rng(20261213))),
            ("abs_b_x_abs_beta_2d_stratified",
             make_draw_2d(np.random.default_rng(20261215)))]:
        shifts = {A: {name: [] for name in ESTIMATORS} for A in (1.0, 3.0)}
        base_est = {name: [] for name in ESTIMATORS}
        drawn_mean_T = []
        for s in range(150):
            lo_s, la_s, th_s = draw_fn()
            v = measure_many(lo_s, la_s, th_s, pool)
            vidx = np.array([theta_to_void[float(t)] for t in th_s])
            T_s = T_void[vidx]
            drawn_mean_T.append(T_s.mean(axis=0))
            for name, fn in ESTIMATORS.items():
                base = fn(v)
                base_est[name].append(base)
                for A in (1.0, 3.0):
                    shifts[A][name].append(fn(v + A * T_s) - base)
        entry = {"estimators": {},
                 "drawn_mean_template": np.mean(drawn_mean_T, axis=0).tolist()}
        for name in ESTIMATORS:
            centre = np.mean(base_est[name], axis=0)
            e = {"control_centre": centre.tolist(),
                 "real_minus_centre": (real_est[name] - centre).tolist(),
                 "injection": {}}
            for A in (1.0, 3.0):
                sh = np.array(shifts[A][name])          # (150, 6)
                sh_mean = sh.mean(axis=0)
                resp = sh_mean / (A * mean_T)
                a_rec = float(sh_mean @ mean_T / (mean_T @ mean_T))
                e["injection"][f"A={A:g}"] = {
                    "estimator_shift_mean_over_stacks": sh_mean.tolist(),
                    "estimator_shift_stack_std": sh.std(axis=0).tolist(),
                    "response_ratio_per_multiplier": resp.tolist(),
                    "recovered_amplitude_ls_fit": a_rec,
                    "recovered_over_injected": a_rec / A}
                print(cname, name, "A", A, "resp",
                      np.round(resp, 3), "Arec/A", round(a_rec / A, 3),
                      flush=True)
            entry["estimators"][name] = e
            print(cname, name, "centre mult1 x1e4",
                  round(float(centre[2] * 1e4), 3), "diff mult1",
                  round(float((real_est[name][2] - centre[2]) * 1e4), 3),
                  flush=True)
        inj["controls"][cname] = entry
    out["estimator_injection_response"] = inj

    # ----- (2) radial: conventional 2D (v149 gate) vs pair-preserving --
    bm_r, ap_r = measure_stack_radial((lon, lat, TH, SEED_BASE))
    real_rad = {name: fn(bm_r) for name, fn in ESTIMATORS.items()}
    print("real radial mean x1e4", np.round(real_rad["mean"] * 1e4, 3),
          flush=True)

    def run_radial(draw_fn, seed_offset):
        tasks = []
        for s in range(150):
            lo_s, la_s, th_s = draw_fn()
            tasks.append((lo_s, la_s, th_s, SEED_BASE + seed_offset + s))
        res = pool.map(measure_stack_radial, tasks, chunksize=2)
        stack_est = {name: np.array([fn(r[0]) for r in res])
                     for name, fn in ESTIMATORS.items()}
        stack_ap = {name: np.array([fn(r[1][:, None])[0] for r in res])
                    for name, fn in ESTIMATORS.items()}
        return stack_est, stack_ap

    conv = run_radial(make_draw_2d(np.random.default_rng(20261215)), 1000)
    print("conventional 2D radial done", flush=True)
    pair = run_radial(make_draw_pair(np.random.default_rng(20261221)), 4000)
    print("pair-preserving radial done", flush=True)

rad = {"design": ("v149 radial measurement; conventional 2D seed "
                  "20261215 sampling +1000; pair-preserving seed "
                  "20261221 sampling +4000; 150 stacks each"),
       "band_edges_r_over_theta": EDGES,
       "real": {name: real_rad[name].tolist() for name in ESTIMATORS},
       "controls": {}}
diffs = {}
for cname, (stack_est, stack_ap) in [
        ("abs_b_x_abs_beta_2d_stratified_conventional", conv),
        ("position_theta_pair_preserving", pair)]:
    entry = {"estimators": {},
             "aperture_mult1_centre": {
                 name: float(stack_ap[name].mean()) for name in ESTIMATORS}}
    diffs[cname] = {}
    for name in ESTIMATORS:
        sm = stack_est[name]
        centre = sm.mean(axis=0)
        diff = real_rad[name] - centre
        diffs[cname][name] = diff
        entry["estimators"][name] = {
            "control_centre": centre.tolist(),
            "control_centre_mc_se":
                (sm.std(axis=0) / np.sqrt(len(sm))).tolist(),
            "real_minus_centre": diff.tolist(),
            "n_stacks": int(len(sm))}
        print(cname, name, "diff x1e4", np.round(diff * 1e4, 3), flush=True)
    rad["controls"][cname] = entry
rad["pair_minus_conventional_diff_x1e4"] = {
    name: ((diffs["position_theta_pair_preserving"][name]
            - diffs["abs_b_x_abs_beta_2d_stratified_conventional"][name])
           * 1e4).tolist() for name in ESTIMATORS}
for name in ESTIMATORS:
    print("pair-conv", name,
          np.round(rad["pair_minus_conventional_diff_x1e4"][name], 3),
          flush=True)
out["radial_pair_preserving_vs_conventional"] = rad

(BH / "v150_checks.json").write_text(json.dumps(out, indent=2))
print("saved")
