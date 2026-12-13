"""v131 theta-definition stack check (2026-12-13).

Recompute kappa compensated stack, gamma annulus A_gamma, and ISW
compensated aperture with theta_comoving = arctan(Rv/Dc) instead of
theta_current = arctan(Rv/(Dc/(1+z))).  Same 441-void selection,
centres (RA,Dec)->(l,b), maps, smoothing and estimators as
gamma_stage1.py / isw_stack_corrected.py.  Current-theta values are
recomputed in the same run as a reproduction gate.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "info_geo_diag/void_validation/data"
H = 0.674
NSIDE_K = 512
LMAX = 1024
BINS = np.array([0.0, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.75])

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
theta_cur = np.degrees(np.arctan2(Rv, Dc / (1.0 + zz)))
theta_com = np.degrees(np.arctan2(Rv, Dc))
N = int(sel.sum())
print(f"voids {N} theta median cur {np.median(theta_cur):.4f} com {np.median(theta_com):.4f} "
      f"ratio median {np.median(theta_com/theta_cur):.4f}", flush=True)

def jackknife(a):
    a = np.asarray(a, float); n = len(a)
    loo = (a.sum() - a) / (n - 1)
    var = (n - 1) / n * float(((loo - loo.mean()) ** 2).sum())
    return float(a.mean()), float(np.sqrt(var))

# ---------- kappa / gamma maps (gamma_stage1.py) ----------
kmap_raw = hp.read_map(DATA / "planck_kappa_mv_512.fits")
kmap = hp.smoothing(kmap_raw, fwhm=np.deg2rad(0.5))
alm = hp.map2alm(kmap, lmax=LMAX)
ell = np.arange(LMAX + 1)
factor = np.zeros(LMAX + 1); ok = ell >= 2
factor[ok] = np.sqrt((ell[ok] + 2) * (ell[ok] - 1) / (ell[ok] * (ell[ok] + 1)))
q_map, u_map = hp.alm2map_spin([hp.almxfl(alm, factor),
                                np.zeros_like(alm)], NSIDE_K, 2, LMAX)
g1_map, g2_map = -q_map, -u_map  # mapping fixed by bump test in gamma_stage1
print("kappa/gamma maps ready", flush=True)

npix = hp.nside2npix(NSIDE_K)
vec_all = np.array(hp.pix2vec(NSIDE_K, np.arange(npix)))
zaxis = np.array([0.0, 0.0, 1.0])
east = np.cross(np.broadcast_to(zaxis[:, None], vec_all.shape), vec_all, axis=0)
east /= np.linalg.norm(east, axis=0)
north = np.cross(vec_all, east, axis=0)

def stack_kg(lons, lats, ths):
    comp = np.empty(len(lons)); ann_t = np.empty(len(lons)); ann_x = np.empty(len(lons))
    prof_t = np.full((len(lons), len(BINS) - 1), np.nan)
    for i in range(len(lons)):
        c = hp.ang2vec(np.deg2rad(90.0 - lats[i]), np.deg2rad(lons[i]))
        pix = hp.query_disc(NSIDE_K, c, np.deg2rad(1.8 * ths[i]), inclusive=True)
        p = vec_all[:, pix]; cosang = c @ p
        rr = np.degrees(np.arccos(np.clip(cosang, -1, 1))) / ths[i]
        kv = kmap[pix]
        comp[i] = kv[rr < 1.0].mean() - kv[(rr >= 1.4) & (rr < 1.8)].mean()
        t = p - np.outer(c, cosang); t /= np.linalg.norm(t, axis=0)
        phi = np.arctan2(np.sum(t * north[:, pix], axis=0),
                         np.sum(t * east[:, pix], axis=0))
        gt = -g1_map[pix] * np.cos(2 * phi) - g2_map[pix] * np.sin(2 * phi)
        gx = g1_map[pix] * np.sin(2 * phi) - g2_map[pix] * np.cos(2 * phi)
        m = (rr >= 0.8) & (rr < 1.2)
        ann_t[i] = gt[m].mean(); ann_x[i] = gx[m].mean()
        for bi in range(len(BINS) - 1):
            mb = (rr >= BINS[bi]) & (rr < BINS[bi + 1])
            if mb.sum() > 0:
                prof_t[i, bi] = gt[mb].mean()
    return comp, ann_t, ann_x, prof_t

kg = {}
for label, th in [("current", theta_cur), ("comoving", theta_com)]:
    comp, ann_t, ann_x, prof_t = stack_kg(lon, lat, th)
    kg[label] = {"comp": comp, "ann_t": ann_t, "ann_x": ann_x, "prof_t": prof_t}
    print(label, "kappa comp", jackknife(comp), "gamma ann_t", jackknife(ann_t), flush=True)

# ---------- ISW (isw_stack_corrected.py) ----------
m = hp.read_map(str(DATA / "planck_smica_2048.fits"), field=0, verbose=False)
m = hp.ud_grade(m, 256)
m = hp.smoothing(m, fwhm=np.deg2rad(1.0), verbose=False)
m_uK = m * 1e6
NSIDE_I = 256
vec_i = np.array(hp.pix2vec(NSIDE_I, np.arange(hp.nside2npix(NSIDE_I))))
EDGES = np.array([0.0, 0.3, 0.5, 0.7, 0.85, 1.0, 1.25, 1.5, 2.0])

def isw_comp(lons, lats, ths, want_profile=False):
    comp = np.empty(len(lons))
    acc = np.zeros(len(EDGES) - 1); cnt = np.zeros(len(EDGES) - 1)
    for i in range(len(lons)):
        vec = hp.ang2vec(np.deg2rad(90.0 - lats[i]), np.deg2rad(lons[i]))
        pix = hp.query_disc(NSIDE_I, vec, np.deg2rad(2.0 * ths[i]), inclusive=True)
        cosang = vec_i[0, pix] * vec[0] + vec_i[1, pix] * vec[1] + vec_i[2, pix] * vec[2]
        rr = np.degrees(np.arccos(np.clip(cosang, -1, 1))) / ths[i]
        vals = m_uK[pix]
        comp[i] = vals[rr < 1.0].mean() - vals[(rr >= 1.4) & (rr < 1.8)].mean()
        if want_profile:
            for bi in range(len(EDGES) - 1):
                msk = (rr >= EDGES[bi]) & (rr < EDGES[bi + 1])
                if msk.sum() >= 3:
                    acc[bi] += vals[msk].mean(); cnt[bi] += 1
    if want_profile:
        return comp, acc / np.maximum(cnt, 1)
    return comp

# random centres: same generation / seed / consumption order as isw_stack_corrected.py
rng = np.random.default_rng(20261112)
ra_lo, ra_hi, dec_lo, dec_hi = ra.min(), ra.max(), dec.min(), dec.max()
NRAND = 200
rand_centres = []
rand_perm = []
for k in range(NRAND):
    ok_ra, ok_dec = [], []
    while len(ok_ra) < N:
        cra = rng.uniform(ra_lo, ra_hi, 2 * N)
        cdec = np.degrees(np.arcsin(rng.uniform(np.sin(np.deg2rad(dec_lo)),
                                                np.sin(np.deg2rad(dec_hi)), 2 * N)))
        cb = SkyCoord(ra=cra * u.deg, dec=cdec * u.deg).galactic.b.deg
        good = np.abs(cb) > 25.0
        ok_ra.extend(cra[good].tolist()); ok_dec.extend(cdec[good].tolist())
    cgal = SkyCoord(ra=np.array(ok_ra[:N]) * u.deg,
                    dec=np.array(ok_dec[:N]) * u.deg).galactic
    rand_centres.append((cgal.l.deg.copy(), cgal.b.deg.copy()))
    rand_perm.append(rng.permutation(N))  # same theta permutation for both definitions
print("random centres ready", flush=True)

isw = {}
for label, th in [("current", theta_cur), ("comoving", theta_com)]:
    comp, prof = isw_comp(lon, lat, th, want_profile=True)
    rand_means = np.array([isw_comp(cl, cb, th[perm]).mean()
                           for (cl, cb), perm in zip(rand_centres, rand_perm)])
    isw[label] = {"comp": comp, "prof": prof, "rand_means": rand_means}
    print(label, "ISW comp mean", comp.mean(), "rand mean/std",
          rand_means.mean(), rand_means.std(), "jackknife", jackknife(comp), flush=True)

def summ(a):
    mean, sig = jackknife(a)
    return {"mean": mean, "jackknife_sigma": sig, "per_void_std": float(np.std(a, ddof=1))}

out = {
    "date": "2026-12-13",
    "n_voids": N,
    "theta_deg": {
        "current_median": float(np.median(theta_cur)),
        "comoving_median": float(np.median(theta_com)),
        "ratio_comoving_over_current": {
            "median": float(np.median(theta_com / theta_cur)),
            "min": float(np.min(theta_com / theta_cur)),
            "max": float(np.max(theta_com / theta_cur))},
        "z_median": float(np.median(zz))},
    "estimators": {
        "kappa": "disc r<1 theta minus annulus 1.4-1.8 theta, Planck MV kappa NSIDE512, 0.5deg smoothing",
        "gamma": "mean gamma_t annulus 0.8-1.2 theta, E-mode from same kappa map",
        "isw": "disc r<1 theta minus annulus 1.4-1.8 theta, SMICA NSIDE256, 1deg smoothing, uK"},
    "kappa_comp": {k: summ(kg[k]["comp"]) for k in kg},
    "gamma_ann_t": {k: summ(kg[k]["ann_t"]) for k in kg},
    "gamma_ann_x": {k: summ(kg[k]["ann_x"]) for k in kg},
    "gamma_profile_bins": BINS.tolist(),
    "gamma_profile_t": {k: np.nanmean(kg[k]["prof_t"], axis=0).tolist() for k in kg},
    "isw_comp_uK": {},
    "recorded_current_values": {
        "kappa_comp_mean": -2.5554077119204184e-05, "kappa_jackknife_sigma": 0.000415636228251027,
        "gamma_ann_t_mean": -0.0005703207026272063, "gamma_jackknife_sigma": 0.00027024494141932894,
        "isw_comp_uK": 0.23156715166477781, "isw_random_std_uK": 1.1071486929788605,
        "isw_random_mean_uK": 0.24827439686780306},
}
for k in isw:
    s = summ(isw[k]["comp"])
    s["random_mean_uK"] = float(isw[k]["rand_means"].mean())
    s["random_std_uK"] = float(isw[k]["rand_means"].std())
    s["profile_uK"] = isw[k]["prof"].tolist()
    out["isw_comp_uK"][k] = s

# deltas comoving - current, in units of current sigma
for name, section, sigkey in [("kappa", "kappa_comp", "jackknife_sigma"),
                              ("gamma", "gamma_ann_t", "jackknife_sigma"),
                              ("isw", "isw_comp_uK", "random_std_uK")]:
    cur = out[section]["current"]; com = out[section]["comoving"]
    out[section]["delta_comoving_minus_current"] = com["mean"] - cur["mean"]
    out[section]["delta_over_current_sigma"] = (com["mean"] - cur["mean"]) / cur[sigkey]
    out[section]["ratio_comoving_over_current"] = com["mean"] / cur["mean"] if cur["mean"] != 0 else None
# paired per-void difference jackknife (same map/centres; not independent samples)
for name, a_cur, a_com in [("kappa_comp", kg["current"]["comp"], kg["comoving"]["comp"]),
                           ("gamma_ann_t", kg["current"]["ann_t"], kg["comoving"]["ann_t"]),
                           ("isw_comp_uK", isw["current"]["comp"], isw["comoving"]["comp"])]:
    dm, ds = jackknife(a_com - a_cur)
    out[name]["paired_delta_jackknife"] = {"mean": dm, "sigma": ds}

(HERE / "v131_theta_stack_check.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
