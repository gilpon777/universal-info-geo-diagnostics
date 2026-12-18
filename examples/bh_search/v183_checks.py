"""v183: control-pool verification + injection-only attenuation test.

No real kappa (Planck/ACT) is read. Only catalogue geometry, ACT mask
geometry, and a simulated simultaneous-injection map are used.
ChatGPT v182 review: v182 control pool = 1228 void centres, not
geometric random positions in the BOSS footprint.
"""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u

t0 = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
H = 0.674
EDGES = np.array([0, .125, .25, .375, .5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0])
NB = 7
rng = np.random.default_rng(20261219)

# ---- catalogue geometry ----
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
ACT253 = mask_from("act_bands0_6_ge90")
assert ACT253.sum() == 253
idx_real = np.where(ACT253)[0]

# ---- ACT mask geometry (equatorial NSIDE256) ----
act_npz = np.load(DATA / "act_dr6_lensing_v1/mask_act_dr6_baseline_nside256_equatorial.npz")
print("act mask keys", list(act_npz.keys()), flush=True)
act_mask256 = None
for k in act_npz.keys():
    arr = act_npz[k]
    if arr.size == hp.nside2npix(256):
        act_mask256 = arr.astype(float).ravel(); break
assert act_mask256 is not None
# galactic-coordinate version of ACT-valid pixels for pool generation:
# generate candidates in equatorial, convert to galactic for strata/injection
th256, ph256 = hp.pix2ang(256, np.arange(hp.nside2npix(256)))
ra_pix, dec_pix = np.degrees(ph256), 90 - np.degrees(th256)

# footprint approximation: NSIDE32 equatorial pixels containing any
# catalogue void, dilated by one neighbour ring
occ32 = np.zeros(hp.nside2npix(32), bool)
occ32[hp.ang2pix(32, np.deg2rad(90 - dec), np.deg2rad(ra))] = True
dil = occ32.copy()
for p in np.where(occ32)[0]:
    nb = hp.get_all_neighbours(32, p)
    dil[nb[nb >= 0]] = True
fp256 = dil[hp.ang2pix(32, th256, ph256)]
pool_pix = np.where(fp256 & (act_mask256 >= 0.99))[0]
print("geometric pool pixels", len(pool_pix), "fsky", len(pool_pix)/len(fp256), flush=True)

# candidate geometric positions: uniform in pool pixels (jitter within pixel)
NCAND = 120000
cand_pix = rng.choice(pool_pix, NCAND, replace=True)
# random direction near pixel centre (approx uniform: gaussian jitter 0.5 pix)
vec_c = np.array(hp.pix2vec(256, cand_pix)).T
jit = rng.normal(0, np.deg2rad(0.11), (NCAND, 3))
vec_c = vec_c + jit - np.sum(vec_c * jit, axis=1, keepdims=True) * vec_c
vec_c /= np.linalg.norm(vec_c, axis=1, keepdims=True)
cand_dec = 90 - np.degrees(np.arccos(np.clip(vec_c[:, 2], -1, 1)))
cand_ra = np.degrees(np.arctan2(vec_c[:, 1], vec_c[:, 0])) % 360
cand_gal = SkyCoord(ra=cand_ra * u.deg, dec=cand_dec * u.deg).galactic
cand_glon, cand_glat = cand_gal.l.deg, cand_gal.b.deg
cand_ecl = np.abs(SkyCoord(l=cand_glon * u.deg, b=cand_glat * u.deg,
                           frame="galactic").barycentrictrueecliptic.lat.deg)

# ---- strata cells ----
BB = [0, 20, 30, 45, 60, 90]; EB = [0, 20, 40, 60, 90]
def cell(absb, abse):
    i = np.searchsorted(BB, absb, side="right") - 1
    j = np.searchsorted(EB, abse, side="right") - 1
    return np.clip(i, 0, 4) * 4 + np.clip(j, 0, 3)
cell_real = cell(np.abs(glat[idx_real]), ecl[idx_real])
cell_voidpool = cell(np.abs(glat), ecl)
cell_cand = cell(np.abs(cand_glat), cand_ecl)

def draw_void_controls(nstack=20, seed=1):
    r = np.random.default_rng(seed)
    out = []
    for _ in range(nstack):
        lon = np.empty(len(idx_real)); lat = np.empty(len(idx_real))
        for n, c in enumerate(cell_real):
            pool = np.where(cell_voidpool == c)[0]
            if len(pool) == 0: pool = np.arange(1228)
            j = pool[r.integers(len(pool))]
            lon[n], lat[n] = glon[j], glat[j]
        out.append((lon, lat))
    return out

def draw_geo_controls(nstack=20, seed=2):
    r = np.random.default_rng(seed)
    by_cell = {c: np.where(cell_cand == c)[0] for c in range(20)}
    out = []; fallback = 0
    for _ in range(nstack):
        lon = np.empty(len(idx_real)); lat = np.empty(len(idx_real))
        for n, c in enumerate(cell_real):
            pool = by_cell[c]
            if len(pool) == 0:
                pool = np.arange(NCAND); fallback += 1
            j = pool[r.integers(len(pool))]
            lon[n], lat[n] = cand_glon[j], cand_glat[j]
        out.append((lon, lat))
    return out, fallback

# ---- injection map (simulated only) ----
PROF_R = np.array([0.0, 0.5, 0.8, 0.95, 1.07, 1.25, 1.6, 2.0])
PROF_G = np.array([0.007, 0.05, 0.25, 0.70, 1.55, 1.15, 1.02, 1.00])
S_C = (0.30 - 1.0) / (PROF_G[0] - 1.0)
g_boss = 1.0 + S_C * (PROF_G - 1.0)
def los_table(bias=2.0):
    btab = np.linspace(0, 2.0, 401); out = np.empty_like(btab)
    for i, b in enumerate(btab):
        lm = np.sqrt(max(4.0 - b * b, 0.0))
        if lm == 0: continue
        ls = np.linspace(-lm, lm, 400)
        x = np.sqrt(b * b + ls * ls)
        delta = (np.interp(x, PROF_R, g_boss, left=g_boss[0], right=1.0) - 1.0) / bias
        out[i] = np.trapezoid(delta, ls)
    return btab, out
btab, ltab = los_table()
# pref with v182 constants: Om=0.315 H0=67.4 chi_s=9346/0.674 Mpc
pref = (1.5 * 0.315 * (67.4 / 299792.458) ** 2 * (1 + z_b)
        * (dc_b / H) * (1 - (dc_b / H) / (9346 / H)) * (r_b / H))
VEC512 = np.array(hp.pix2vec(512, np.arange(hp.nside2npix(512)))).T
inj = np.zeros(hp.nside2npix(512))
for k in range(1228):
    c = hp.ang2vec(np.deg2rad(90 - glat[k]), np.deg2rad(glon[k]))
    pix = hp.query_disc(512, c, np.deg2rad(2.0 * theta_b[k]), inclusive=True)
    x = np.degrees(np.arccos(np.clip(VEC512[pix] @ c, -1, 1))) / theta_b[k]
    inj[pix] += pref[k] * np.interp(x, btab, ltab, left=ltab[0], right=0.0)
# operator variant A (v182): smoothing lmax1535; variant B: unify lmax1024
injA = hp.ud_grade(hp.smoothing(inj, fwhm=np.deg2rad(0.5), lmax=1535), 256)
alm_inj = hp.map2alm(inj, lmax=1024)
injB = hp.ud_grade(hp.smoothing(hp.alm2map(alm_inj, 512),
                                fwhm=np.deg2rad(0.5), lmax=1024), 256)
print("injection maps built", round(time.time() - t0, 1), flush=True)

VEC256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
def measure(lons, lats, ths, mp):
    out = np.full((len(lons), NB), np.nan)
    for i in range(len(lons)):
        c = hp.ang2vec(np.deg2rad(90 - lats[i]), np.deg2rad(lons[i]))
        pix = hp.query_disc(256, c, np.deg2rad(EDGES[NB] * ths[i]), inclusive=True)
        sep = np.degrees(np.arccos(np.clip(VEC256[pix] @ c, -1, 1))) / ths[i]
        band = np.searchsorted(EDGES[1:NB + 1], sep, side="right")
        ok = band < NB
        for b in range(NB):
            m = ok & (band == b)
            if m.any(): out[i, b] = mp[pix[m]].mean()
    return out

ths = theta_b[idx_real]
res = {}
for name, mp in [("lmax1535", injA), ("lmax1024", injB)]:
    real_bm = measure(glon[idx_real], glat[idx_real], ths, mp)
    real_stack = np.nanmean(real_bm, axis=0)
    entry = {"real_stack_x1e4": (real_stack * 1e4).tolist()}
    for cname, draws in [("void_centre", draw_void_controls()),
                         ("geometric", draw_geo_controls()[0])]:
        stacks = []
        for lon, lat in draws:
            stacks.append(np.nanmean(measure(lon, lat, ths, mp), axis=0))
        stacks = np.array(stacks)
        ctrl = stacks.mean(axis=0)
        entry[cname] = {
            "control_stack_x1e4": (ctrl * 1e4).tolist(),
            "control_stack_sd_x1e4": (stacks.std(axis=0, ddof=1) * 1e4).tolist(),
            "expected_diff_t_x1e4": ((real_stack - ctrl) * 1e4).tolist(),
        }
    # attenuation: fit t_void = alpha * t_geo + c (unweighted, descriptive)
    tv = np.array(entry["void_centre"]["expected_diff_t_x1e4"])
    tg = np.array(entry["geometric"]["expected_diff_t_x1e4"])
    A_mat = np.column_stack([tg, np.ones(NB)])
    coef, *_ = np.linalg.lstsq(A_mat, tv, rcond=None)
    entry["attenuation_alpha_void_vs_geo"] = float(coef[0])
    entry["attenuation_const_x1e4"] = float(coef[1])
    entry["band_ratio_void_over_geo"] = (tv / tg).tolist()
    res[name] = entry
    print(name, "t_geo", np.round(tg, 3), "t_void", np.round(tv, 3),
          "alpha", round(float(coef[0]), 4), flush=True)

# geometry comparison: void pool vs geometric candidates
geo_cmp = {
    "void_pool_absb_median": float(np.median(np.abs(glat))),
    "geo_cand_absb_median": float(np.median(np.abs(cand_glat))),
    "real253_absb_median": float(np.median(np.abs(glat[idx_real]))),
    "void_pool_dec_median": float(np.median(dec)),
    "geo_cand_dec_median": float(np.median(cand_dec)),
    "real253_theta_median_deg": float(np.median(ths)),
    "pool_pixels_fsky": float(len(pool_pix) / len(fp256)),
    "geo_fallback_count": int(draw_geo_controls(1)[1]),
}
out = {
    "version": "v183", "date": "2026-12-19",
    "real_kappa_read": False, "act_sims_fetched": False,
    "control_pool_verification": {
        "v182_design_section5": "pool = 1228 catalogue (void centre) positions",
        "v181_code": "draw_controls pools from catalogue indices in cell",
        "nsa_main_control_pool": "NSA galaxy positions (gl,gb), |b|x|beta| stratified (v148 draw_2d); footprint control geometric uniform in NSA-occupied NSIDE64 pixels; unstratified also galaxy positions",
        "nsa_implication": "NSA A was not measured against void-centre controls; main control is galaxy-position based, footprint control geometric. Galaxy positions trace overdense environments, a different (smaller, opposite-sign?) bias than void centres; v148 diffs agreed across the three controls within reported ranges.",
    },
    "geometry_comparison": geo_cmp,
    "injection_only": res,
    "warnings": [
        "injection map is simultaneous template only; no real kappa read",
        "geometric footprint is NSIDE32 occupied+dilated approximation, not official BOSS mask/random catalogue",
        "control stacks 20 (not 150) for attenuation estimate; stack sd reported",
        "theta pair-assigned from real voids in both control types",
        "ACT mask applied only via pool pixel selection; band coverage>=90% per-centre rejection not applied in this injection test",
        "attenuation alpha is unweighted descriptive fit over 7 bands",
    ],
    "input_sha256": {
        "boss_design_v182.md": hashlib.sha256((BH / "boss_design_v182.md").read_bytes()).hexdigest(),
        "catalogue": hashlib.sha256((DATA / "boss_voids/mao2017_mrt.txt").read_bytes()).hexdigest(),
    },
    "runtime_s": round(time.time() - t0, 1),
}
(BH / "v183_checks.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(geo_cmp, indent=1))
print("done", out["runtime_s"])
