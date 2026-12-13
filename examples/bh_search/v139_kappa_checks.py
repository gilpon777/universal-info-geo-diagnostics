"""v139: kappa checks from Claude v137 / ChatGPT v137-A reviews.

No significance evaluation. Frozen rules/labels untouched. No sharing.
(1) Real kappa at NSIDE256 for all aperture multipliers, with control
    centres (v136 draws, seed 20261210) and real-minus-centre per mult.
(2) |b| x |beta| two-dimensional stratified control centre (mult 1.0):
    band table from v136 draws + control preserving void 2D counts.
(3) 2x2 factorial: centre (global / |b|-stratified) x theta
    (global / |b|-stratified), common random numbers, 150 stacks,
    mult 1.0, NSIDE256. Paired effect estimates.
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
print(f"voids {N}", flush=True)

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


def measure_one(args):
    lo, la, th = args
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = hp.query_disc(256, c, np.deg2rad(1.8 * th), inclusive=True)
    cosang = VEC256[pix] @ c
    vals = K256[pix]
    c1 = np.cos(np.deg2rad(th))
    c14 = np.cos(np.deg2rad(1.4 * th)); c18 = np.cos(np.deg2rad(1.8 * th))
    return vals[cosang > c1].mean() - vals[(cosang <= c14) & (cosang > c18)].mean()


def measure_many(lons, lats, ths, pool, fn=measure_mults):
    args = [(float(a), float(b), float(t)) for a, b, t in zip(lons, lats, ths)]
    return np.array(pool.map(fn, args, chunksize=64))


def stats(x):
    x = np.asarray(x, float)
    return {"centre": float(x.mean()), "stack_std": float(x.std()),
            "se_of_centre": float(x.std() / np.sqrt(len(x))),
            "n_stacks": int(len(x))}


gal = np.loadtxt(DATA / "V2_nsa_v1_0_1_gal.txt", skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
g_ecl = np.abs(SkyCoord(l=gl * u.deg, b=gb * u.deg, frame="galactic")
               .barycentrictrueecliptic.lat.deg)

void_counts = [int(np.sum((np.abs(lat) >= a) & (np.abs(lat) < b))) for a, b in BANDS]
band_pool = [np.where((np.abs(gb) >= a) & (np.abs(gb) < b))[0] for a, b in BANDS]
band_theta = [TH_COM[(np.abs(lat) >= a) & (np.abs(lat) < b)] for a, b in BANDS]

out = {"date": "2026-12-14", "n_voids": N,
       "note": "checks only; no significance evaluation"}

with Pool(4) as pool:
    # ---- (1) real all mults NSIDE256 + v136-draw control centres ----
    real_vals = measure_many(lon, lat, TH_COM, pool)
    real_mean = real_vals.mean(axis=0)
    # jackknife SE of real mean over voids (descriptive)
    jk = np.array([np.delete(real_vals, i, axis=0).mean(axis=0) for i in range(N)])
    pseudo = N * real_mean - (N - 1) * jk
    real_jk_se = pseudo.std(axis=0, ddof=1) / np.sqrt(N)

    rng = np.random.default_rng(20261210)
    draws = []
    for s in range(150):
        ix = rng.integers(0, len(gl), N)
        th_r = rng.choice(TH_COM, N, replace=True)
        draws.append((gl[ix], gb[ix], th_r))
    stack_means, per_centre_m1 = [], []
    for lo_s, la_s, th_s in draws:
        v = measure_many(lo_s, la_s, th_s, pool)
        stack_means.append(v.mean(axis=0))
        per_centre_m1.append(v[:, 2])
    stack_means = np.array(stack_means)
    centres = stack_means.mean(axis=0)
    se_centre = stack_means.std(axis=0) / np.sqrt(150)
    out["real_all_mults_nside256"] = {
        "design": "real 441 voids comoving theta NSIDE256; control = v136 draws seed 20261210, 150 stacks",
        "multipliers": MULTS,
        "real": real_mean.tolist(),
        "real_jackknife_se": real_jk_se.tolist(),
        "control_centre": centres.tolist(),
        "control_centre_se": se_centre.tolist(),
        "real_minus_centre": (real_mean - centres).tolist()}
    print("(1) real x1e4", real_mean * 1e4, "centre", centres * 1e4,
          "diff", (real_mean - centres) * 1e4, flush=True)

    # ---- (2a) 2D band table from same draws, mult 1.0 ----
    ecl_abs = []
    for lo_s, la_s, _ in draws:
        sc = SkyCoord(l=lo_s * u.deg, b=la_s * u.deg, frame="galactic")
        ecl_abs.append(np.abs(sc.barycentrictrueecliptic.lat.deg))
    table = []
    for a, b in BANDS:
        row = []
        for c_, d_ in EBANDS:
            means, counts = [], []
            for vals, ga, ea in zip(per_centre_m1,
                                    [np.abs(x[1]) for x in draws], ecl_abs):
                msk = (ga >= a) & (ga < b) & (ea >= c_) & (ea < d_)
                counts.append(int(msk.sum()))
                means.append(float(vals[msk].mean()) if msk.sum() else np.nan)
            ok = [v for v in means if np.isfinite(v)]
            row.append({"abs_b": [a, b], "abs_beta": [c_, d_],
                        "mean_centres_per_stack": float(np.mean(counts)),
                        **(stats(ok) if ok else {"centre": None})})
        table.append(row)
    void_2d = [[int(np.sum((np.abs(lat) >= a) & (np.abs(lat) < b)
                            & (void_ecl >= c_) & (void_ecl < d_)))
                for c_, d_ in EBANDS] for a, b in BANDS]
    print("(2a) void 2D counts", void_2d, flush=True)

    # ---- (2b) 2D-stratified control preserving void cell counts ----
    rng3 = np.random.default_rng(20261215)
    strat2d_means = []
    for s in range(150):
        lo_all, la_all, th_all = [], [], []
        for i, (a, b) in enumerate(BANDS):
            for j, (c_, d_) in enumerate(EBANDS):
                nv = void_2d[i][j]
                if nv == 0:
                    continue
                pool_ix = np.where((np.abs(gb) >= a) & (np.abs(gb) < b)
                                   & (g_ecl >= c_) & (g_ecl < d_))[0]
                ix = rng3.choice(pool_ix, nv, replace=True)
                th_pool = TH_COM[(np.abs(lat) >= a) & (np.abs(lat) < b)
                                 & (void_ecl >= c_) & (void_ecl < d_)]
                lo_all.append(gl[ix]); la_all.append(gb[ix])
                th_all.append(rng3.choice(th_pool, nv, replace=True))
        v = measure_many(np.concatenate(lo_all), np.concatenate(la_all),
                         np.concatenate(th_all), pool, fn=measure_one)
        strat2d_means.append(v.mean())
    s2 = stats(strat2d_means)
    out["stratified_2d_mult1"] = {
        "design": "150 stacks seed 20261215; per |b|x|beta| cell centre count = void count; centres NSA pool in cell; theta from voids in cell; NSIDE256 mult1",
        "abs_b_bands": BANDS, "abs_beta_bands": EBANDS,
        "void_cell_counts": void_2d,
        "band_table_from_v136_draws": table,
        "stratified_2d_centre": s2,
        "real_kappa_nside256_mult1": float(real_mean[2]),
        "real_minus_stratified_2d_centre": float(real_mean[2] - s2["centre"]),
        "unstratified_centre": float(centres[2])}
    print("(2b) 2D centre x1e4", s2["centre"] * 1e4, "+/-", s2["se_of_centre"] * 1e4,
          "diff", (real_mean[2] - s2["centre"]) * 1e4, flush=True)

    # ---- (3) 2x2 factorial, common random numbers ----
    rng4 = np.random.default_rng(20261214)
    cond = {"A_global_centre_global_theta": [],
            "B_strat_centre_global_theta": [],
            "C_global_centre_strat_theta": [],
            "D_strat_centre_strat_theta": []}
    for s in range(150):
        ix_g = rng4.integers(0, len(gl), N)
        th_g = rng4.choice(TH_COM, N, replace=True)
        lo_s, la_s, th_s = [], [], []
        for (a, b), nv, p_ix, t_pool in zip(BANDS, void_counts, band_pool, band_theta):
            ix = rng4.choice(p_ix, nv, replace=True)
            lo_s.append(gl[ix]); la_s.append(gb[ix])
            th_s.append(rng4.choice(t_pool, nv, replace=True))
        lo_s = np.concatenate(lo_s); la_s = np.concatenate(la_s)
        th_s = np.concatenate(th_s)
        combos = {
            "A_global_centre_global_theta": (gl[ix_g], gb[ix_g], th_g),
            "B_strat_centre_global_theta": (lo_s, la_s, th_g),
            "C_global_centre_strat_theta": (gl[ix_g], gb[ix_g], th_s),
            "D_strat_centre_strat_theta": (lo_s, la_s, th_s)}
        for name, (lo_c, la_c, th_c) in combos.items():
            v = measure_many(lo_c, la_c, th_c, pool, fn=measure_one)
            cond[name].append(v.mean())
    A = np.array(cond["A_global_centre_global_theta"])
    B = np.array(cond["B_strat_centre_global_theta"])
    C = np.array(cond["C_global_centre_strat_theta"])
    D = np.array(cond["D_strat_centre_strat_theta"])
    effects = {
        "centre_stratification_effect": ((B - A) + (D - C)) / 2,
        "theta_stratification_effect": ((C - A) + (D - B)) / 2,
        "interaction": D - B - C + A,
        "D_minus_A_total": D - A}
    out["factorial_2x2_mult1"] = {
        "design": "150 stacks seed 20261214 common random numbers; mult1 NSIDE256; stratified = |b| band counts/theta pools as v137",
        "conditions": {k: stats(v) for k, v in cond.items()},
        "paired_effects": {k: stats(v) for k, v in effects.items()}}
    print("(3)", {k: (round(v["centre"] * 1e4, 3), round(v["se_of_centre"] * 1e4, 3))
                  for k, v in out["factorial_2x2_mult1"]["conditions"].items()}, flush=True)
    print("(3) effects", {k: (round(v["centre"] * 1e4, 3), round(v["se_of_centre"] * 1e4, 3))
                          for k, v in out["factorial_2x2_mult1"]["paired_effects"].items()}, flush=True)

(BH / "v139_kappa_checks.json").write_text(json.dumps(out, indent=2))
print("saved")
