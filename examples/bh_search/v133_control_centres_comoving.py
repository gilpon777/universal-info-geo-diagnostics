"""v133: kappa/gamma control centres with comoving theta (2026-12-13).

Same designs/seeds as kappa_controls_corrected.py (control A v2 saved
centres; local-shift seed 20261113) and gamma_stage1.py (footprint
randoms 150 at NSIDE256 seed 20261210; RA+2deg shift), with
theta_comoving = arctan(Rv/Dc) replacing theta_current =
arctan(Rv/(Dc/(1+z))) everywhere theta enters (measurement aperture;
local-shift offset distance; random theta assignment).  Current-theta
values recomputed/reproduced in the same run as gates.
No significance / common-amplitude evaluation here.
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
VV = BH.parent / "info_geo_diag/void_validation"
DATA = VV / "data"
H = 0.674

vraw = np.loadtxt(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_xyz, v_z = vraw[:, 0:3], vraw[:, 3]
v_ra, v_dec, v_rad = vraw[:, 4], vraw[:, 5], vraw[:, 6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_gal = SkyCoord(ra=v_ra * u.deg, dec=v_dec * u.deg).galactic
sel = (v_z > 0.02) & (v_z < 0.114) & (v_rad >= 12.0) & (np.abs(v_gal.b.deg) > 20.0)
ra, dec, zz = v_ra[sel], v_dec[sel], v_z[sel]
lon, lat = v_gal.l.deg[sel], v_gal.b.deg[sel]
Rv = v_rad[sel] / H
Dc = v_dc[sel] / H
TH = {"current": np.degrees(np.arctan2(Rv, Dc / (1.0 + zz))),
      "comoving": np.degrees(np.arctan2(Rv, Dc))}
N = int(sel.sum())
print(f"voids {N} theta median cur {np.median(TH['current']):.4f} "
      f"com {np.median(TH['comoving']):.4f}", flush=True)

# maps
kmap = hp.smoothing(hp.read_map(DATA / "planck_kappa_mv_512.fits"),
                    fwhm=np.deg2rad(0.5))
alm = hp.map2alm(kmap, lmax=1024)
ell = np.arange(1025)
factor = np.zeros(1025); ok = ell >= 2
factor[ok] = np.sqrt((ell[ok] + 2) * (ell[ok] - 1) / (ell[ok] * (ell[ok] + 1)))
q_map, u_map = hp.alm2map_spin([hp.almxfl(alm, factor), np.zeros_like(alm)],
                               512, 2, 1024)
g1_map, g2_map = -q_map, -u_map
MAPS = {512: (kmap, g1_map, g2_map)}
MAPS[256] = tuple(hp.ud_grade(m, 256) for m in MAPS[512])
GEOM = {}
for ns in (512, 256):
    vec = np.array(hp.pix2vec(ns, np.arange(hp.nside2npix(ns)))).T  # npix x 3
    zaxis = np.array([0.0, 0.0, 1.0])
    east = np.cross(zaxis, vec); east /= np.linalg.norm(east, axis=1)[:, None]
    north = np.cross(vec, east)
    GEOM[ns] = (vec, east, north)
print("maps ready", flush=True)


def measure_one(args):
    """(lon, lat, theta, nside, want_gamma) -> (comp, ann_t, ann_x)"""
    lo, la, th, ns, want_g = args
    k, g1, g2 = MAPS[ns]
    vec_all, east_all, north_all = GEOM[ns]
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = hp.query_disc(ns, c, np.deg2rad(1.8 * th), inclusive=True)
    p = vec_all[pix]
    cosang = p @ c
    vals = k[pix]
    c1 = np.cos(np.deg2rad(th))
    c14 = np.cos(np.deg2rad(1.4 * th)); c18 = np.cos(np.deg2rad(1.8 * th))
    comp = vals[cosang > c1].mean() - vals[(cosang <= c14) & (cosang > c18)].mean()
    if not want_g:
        return comp, np.nan, np.nan
    c08 = np.cos(np.deg2rad(0.8 * th)); c12 = np.cos(np.deg2rad(1.2 * th))
    m = (cosang <= c08) & (cosang > c12)
    pm, cosm = p[m], cosang[m]
    t = pm - np.outer(cosm, c); t /= np.linalg.norm(t, axis=1)[:, None]
    phi = np.arctan2(np.sum(t * north_all[pix][m], axis=1),
                     np.sum(t * east_all[pix][m], axis=1))
    gt = -g1[pix][m] * np.cos(2 * phi) - g2[pix][m] * np.sin(2 * phi)
    gx = g1[pix][m] * np.sin(2 * phi) - g2[pix][m] * np.cos(2 * phi)
    return comp, gt.mean(), gx.mean()


def measure_many(lons, lats, ths, ns, want_g, pool):
    args = [(float(a), float(b), float(t), ns, want_g)
            for a, b, t in zip(lons, lats, ths)]
    return np.array(pool.map(measure_one, args, chunksize=64))


def centre_stats(stack_means):
    stack_means = np.asarray(stack_means, float)
    return {"centre": float(stack_means.mean()),
            "stack_std": float(stack_means.std()),
            "se_of_centre": float(stack_means.std() / np.sqrt(len(stack_means))),
            "n_stacks": int(len(stack_means))}


out = {"date": "2026-12-13", "n_voids": N,
       "theta_deg_median": {k: float(np.median(v)) for k, v in TH.items()},
       "note": "control centres only; no significance or common amplitude"}

with Pool(4) as pool:
    # ---- 1. kappa control A v2 (saved centres, 200 stacks) ----
    d = np.load(VV / "kappa_stage2_controlA2_corrected.npz")
    assert np.allclose(d["theta"], TH["current"])
    cur_means = d["stack_comp"].mean(axis=1)
    # reproduction spot-check of fast cos-threshold measurement vs saved
    spot = measure_many(d["ctrl_l"][0, :100], d["ctrl_b"][0, :100],
                        TH["current"][:100], 512, False, pool)[:, 0]
    spot_diff = float(np.max(np.abs(spot - d["stack_comp"][0, :100])))
    com_vals = measure_many(d["ctrl_l"].ravel(), d["ctrl_b"].ravel(),
                            np.tile(TH["comoving"], 200), 512, False, pool)[:, 0]
    com_means = com_vals.reshape(200, N).mean(axis=1)
    out["kappa_controlA2"] = {
        "design": "200 stacks x 441 saved centres (kappa_controls_corrected.py), NSIDE512",
        "current": centre_stats(cur_means), "comoving": centre_stats(com_means),
        "paired_stack_delta": centre_stats(com_means - cur_means),
        "spot_check_max_abs_diff_vs_saved": spot_diff,
        "recorded_current_centre": 0.0003251936653734584}
    print("kappa A", out["kappa_controlA2"], flush=True)

    # ---- 2. kappa local-shift control (seed 20261113, 200 stacks) ----
    gal = np.loadtxt(DATA / "V2_nsa_v1_0_1_gal.txt", skiprows=1)
    cnt_map = np.zeros(hp.nside2npix(64))
    gpix = hp.ang2pix(64, np.deg2rad(90.0 - gal[:, 2]), np.deg2rad(gal[:, 1]))
    np.add.at(cnt_map, gpix, 1)

    def in_footprint(ra_, dec_):
        pix = hp.query_disc(64, hp.ang2vec(np.deg2rad(90.0 - dec_),
                                           np.deg2rad(ra_)),
                            np.deg2rad(1.0), inclusive=True)
        return cnt_map[pix].sum() >= 5

    base = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)
    shift = {}
    for label, th in TH.items():
        rng2 = np.random.default_rng(20261113)
        means, ns_ = [], []
        for s in range(200):
            ok_l, ok_b, ok_th = [], [], []
            for i in range(N):
                for _try in range(10):
                    pa = rng2.uniform(0, 360) * u.deg
                    dist = rng2.uniform(2.0, 4.0) * th[i] * u.deg
                    p = base[i].directional_offset_by(pa, dist)
                    if abs(p.galactic.b.deg) > 20 and in_footprint(p.ra.deg, p.dec.deg):
                        ok_l.append(p.galactic.l.deg); ok_b.append(p.galactic.b.deg)
                        ok_th.append(th[i]); break
            vals = measure_many(ok_l, ok_b, ok_th, 512, False, pool)[:, 0]
            means.append(vals.mean()); ns_.append(len(vals))
        shift[label] = (np.array(means), float(np.mean(ns_)))
        print("kappa shift", label, centre_stats(means), flush=True)
    out["kappa_local_shift"] = {
        "design": "200 stacks, offset 2-4 theta (theta definition applied to offset too), seed 20261113, NSIDE512",
        "current": {**centre_stats(shift["current"][0]),
                    "n_per_stack_mean": shift["current"][1]},
        "comoving": {**centre_stats(shift["comoving"][0]),
                     "n_per_stack_mean": shift["comoving"][1]},
        "recorded_current": {"centre": 0.0003218928604099777,
                             "stack_std": 0.000335179542327764}}

    # ---- 3. gamma footprint randoms (150, NSIDE256, seed 20261210) ----
    gra, gdec = gal[:, 1], gal[:, 2]
    g_gal = SkyCoord(ra=gra * u.deg, dec=gdec * u.deg).galactic
    gok = np.abs(g_gal.b.deg) > 20.0
    gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
    rand = {}
    ix_record = {}
    for label, th in TH.items():
        rng = np.random.default_rng(20261210)
        means = []
        ixs = []
        for s in range(150):
            ix = rng.integers(0, len(gl), N)
            th_r = rng.choice(th, N, replace=True)
            ixs.append(ix)
            vals = measure_many(gl[ix], gb[ix], th_r, 256, True, pool)
            means.append(vals.mean(axis=0))
        rand[label] = np.array(means)  # 150 x (comp, ann_t, ann_x)
        ix_record[label] = ixs
        print("gamma randoms", label, rand[label].mean(axis=0), flush=True)
    ix_identical = all(np.array_equal(a, b) for a, b in
                       zip(ix_record["current"], ix_record["comoving"]))
    out["gamma_footprint_randoms"] = {
        "design": "150 stacks x 441 NSA-galaxy centres |b|>20, theta resampled with replacement, NSIDE256, seed 20261210",
        "centres_identical_between_definitions": bool(ix_identical)}
    for j, key in enumerate(["kappa_comp", "gamma_ann_t", "gamma_ann_x"]):
        out["gamma_footprint_randoms"][key] = {
            "current": centre_stats(rand["current"][:, j]),
            "comoving": centre_stats(rand["comoving"][:, j]),
            "paired_stack_delta": centre_stats(rand["comoving"][:, j]
                                               - rand["current"][:, j])}
    out["gamma_footprint_randoms"]["recorded_current"] = {
        "kappa_comp_centre": 0.0003234135665861458,
        "gamma_ann_t_centre": -2.080034081536992e-05,
        "gamma_ann_t_stack_std": 0.000275807629126895}

    # ---- 4. gamma RA+2deg shift control (NSIDE512, single stack) ----
    sh_gal = SkyCoord(ra=((ra + 2.0) % 360.0) * u.deg, dec=dec * u.deg).galactic
    ok_sh = np.abs(sh_gal.b.deg) > 20.0
    out["gamma_ra_shift"] = {"design": "RA+2deg single stack, NSIDE512",
                             "n": int(ok_sh.sum())}
    for label, th in TH.items():
        vals = measure_many(sh_gal.l.deg[ok_sh], sh_gal.b.deg[ok_sh],
                            th[ok_sh], 512, True, pool)
        out["gamma_ra_shift"][label] = {
            "kappa_comp": float(vals[:, 0].mean()),
            "gamma_ann_t": float(vals[:, 1].mean()),
            "gamma_ann_x": float(vals[:, 2].mean())}
    out["gamma_ra_shift"]["recorded_current"] = {
        "kappa_comp": 1.8772685637374647e-05,
        "gamma_ann_t": 0.00017738869338174252}
    print("gamma shift", out["gamma_ra_shift"], flush=True)

for sec in ["kappa_controlA2", "kappa_local_shift"]:
    out[sec]["delta_comoving_minus_current"] = (
        out[sec]["comoving"]["centre"] - out[sec]["current"]["centre"])
for key in ["kappa_comp", "gamma_ann_t", "gamma_ann_x"]:
    s = out["gamma_footprint_randoms"][key]
    s["delta_comoving_minus_current"] = s["comoving"]["centre"] - s["current"]["centre"]

(BH / "v133_control_centres_comoving.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
