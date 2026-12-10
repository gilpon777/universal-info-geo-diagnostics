"""ChatGPT v118-A への検証（2026-12-11）。

A. 座標オフセット式 vs SkyCoord separation の照合
B/C. ISW フットプリント整合ランダム（NSA 銀河位置、|b|>20）と経験的 p 値
D. γ 接線方向の幾何：旧式 t=p−c·cosθ と新式 t'=−(c−p·cosθ) で
   φ が不変であることの数値確認と、実測 A_γ の再計算
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u

HERE = Path(__file__).parent
DATA = HERE.parent / "info_geo_diag/void_validation/data"
H = 0.674
rng = np.random.default_rng(20261211)

vraw = np.loadtxt(str(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat"), skiprows=1)
v_xyz, v_z = vraw[:, 0:3], vraw[:, 3]
v_ra, v_dec, v_rad = vraw[:, 4], vraw[:, 5], vraw[:, 6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_gal = SkyCoord(ra=v_ra * u.deg, dec=v_dec * u.deg).galactic
sel = (v_z > 0.02) & (v_z < 0.114) & (v_rad >= 12.0) & (np.abs(v_gal.b.deg) > 20.0)
ra, dec, z = v_ra[sel], v_dec[sel], v_z[sel]
lon, lat = v_gal.l.deg[sel], v_gal.b.deg[sel]
Rv = v_rad[sel] / H
Dc = v_dc[sel] / H
theta = np.degrees(np.arctan2(Rv, Dc / (1.0 + z)))
N = int(sel.sum())

# ---- A. オフセット式の照合 ----
offset_formula = np.degrees(np.arccos(np.clip(
    np.sin(np.deg2rad(dec)) * np.sin(np.deg2rad(lat)) +
    np.cos(np.deg2rad(dec)) * np.cos(np.deg2rad(lat)) *
    np.cos(np.deg2rad(ra - lon)), -1, 1)))
wrong_pos = SkyCoord(l=ra * u.deg, b=dec * u.deg, frame="galactic")
true_pos = SkyCoord(l=lon * u.deg, b=lat * u.deg, frame="galactic")
offset_skycoord = wrong_pos.separation(true_pos).deg
print(f"A: offset median formula {np.median(offset_formula):.6f} deg, "
      f"SkyCoord {np.median(offset_skycoord):.6f} deg, "
      f"max |diff| {np.abs(offset_formula - offset_skycoord).max():.2e} deg")

# ---- B/C. ISW フットプリント整合ランダム ----
m = hp.read_map(str(DATA / "planck_smica_2048.fits"), field=0)
m = hp.smoothing(hp.ud_grade(m, 256), fwhm=np.deg2rad(1.0)) * 1e6
NSIDE_ISW = 256
ALLVEC256 = np.array(hp.pix2vec(NSIDE_ISW, np.arange(hp.nside2npix(NSIDE_ISW))))


def comp_stack(lons, lats, ths):
    comps = []
    for l_, b_, t_ in zip(lons, lats, ths):
        vec = hp.ang2vec(np.deg2rad(90.0 - b_), np.deg2rad(l_))
        pix = hp.query_disc(NSIDE_ISW, vec, np.deg2rad(1.8 * t_), inclusive=True)
        cosang = ALLVEC256[0, pix] * vec[0] + ALLVEC256[1, pix] * vec[1] \
            + ALLVEC256[2, pix] * vec[2]
        rr = np.degrees(np.arccos(np.clip(cosang, -1, 1))) / t_
        vals = m[pix]
        comps.append(vals[rr < 1.0].mean() - vals[(rr >= 1.4) & (rr < 1.8)].mean())
    return float(np.mean(comps))


gal = np.loadtxt(str(DATA / "V2_nsa_v1_0_1_gal.txt"), skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
NRAND = 200
rand_comp = []
for k in range(NRAND):
    ix = rng.integers(0, len(gl), N)
    rand_comp.append(comp_stack(gl[ix], gb[ix], rng.permutation(theta)))
    if (k + 1) % 50 == 0:
        print(f"  footprint randoms {k + 1}/{NRAND}", flush=True)
rand_comp = np.array(rand_comp)
real_comp = 0.23156715166477781
mu, sd = float(rand_comp.mean()), float(rand_comp.std())
p_emp = float((np.sum(np.abs(rand_comp - mu) >= abs(real_comp - mu)) + 1)
              / (NRAND + 1))
pct = float((rand_comp < real_comp).mean() * 100)
print(f"B/C: footprint randoms mean {mu:.4f} uK std {sd:.4f} uK; "
      f"real {real_comp:.4f}, delta {real_comp - mu:.4f} uK, "
      f"empirical p (vs random mean) {p_emp:.3f}, percentile {pct:.1f}")

# ---- D. γ 幾何の不変性 ----
# 数値確認：ランダムな中心・画素対で φ_old と φ_new を比較
def phi_pair(c, p):
    cosang = float(c @ p)
    east = np.cross([0, 0, 1.0], p)
    east /= np.linalg.norm(east)
    north = np.cross(p, east)
    t_old = p - c * cosang
    t_old /= np.linalg.norm(t_old)
    t_new = -(c - p * cosang)
    t_new /= np.linalg.norm(t_new)
    phi_old = np.arctan2(t_old @ north, t_old @ east)
    phi_new = np.arctan2(t_new @ north, t_new @ east)
    return phi_old, phi_new


max_dphi = 0.0
for _ in range(2000):
    c = rng.normal(size=3); c /= np.linalg.norm(c)
    if abs(c[2]) > 0.95:
        continue
    # 中心から最大 15° の画素
    e = rng.normal(size=3); e -= (e @ c) * c; e /= np.linalg.norm(e)
    ang = np.deg2rad(rng.uniform(0.1, 15.0))
    p = np.cos(ang) * c + np.sin(ang) * e
    po, pn = phi_pair(c, p)
    d = abs((po - pn + np.pi) % (2 * np.pi) - np.pi)
    max_dphi = max(max_dphi, d)
print(f"D: max |phi_old - phi_new| over random pairs = {max_dphi:.2e} rad")

# 実測 A_γ を新式で再計算
NSIDE = 512
kmap = hp.smoothing(hp.read_map(str(DATA / "planck_kappa_mv_512.fits")),
                    fwhm=np.deg2rad(0.5))
alm = hp.map2alm(kmap, lmax=1024)
ell = np.arange(1025)
factor = np.zeros(1025)
ok = ell >= 2
factor[ok] = np.sqrt((ell[ok] + 2) * (ell[ok] - 1) / (ell[ok] * (ell[ok] + 1)))
q_map, u_map = hp.alm2map_spin(
    [hp.almxfl(alm, factor), np.zeros_like(alm)], NSIDE, 2, 1024)
g1_map, g2_map = -q_map, -u_map
vec_all = np.array(hp.pix2vec(NSIDE, np.arange(hp.nside2npix(NSIDE))))
east_all = np.cross(np.broadcast_to(np.array([0.0, 0.0, 1.0])[:, None],
                                    vec_all.shape), vec_all, axis=0)
east_all /= np.linalg.norm(east_all, axis=0)
north_all = np.cross(vec_all, east_all, axis=0)


def ann_t_stack(use_new):
    ann = []
    for i in range(N):
        c = hp.ang2vec(np.deg2rad(90.0 - lat[i]), np.deg2rad(lon[i]))
        pix = hp.query_disc(NSIDE, c, np.deg2rad(1.8 * theta[i]), inclusive=True)
        p = vec_all[:, pix]
        cosang = c @ p
        rr = np.degrees(np.arccos(np.clip(cosang, -1, 1))) / theta[i]
        if use_new:
            t = -(c[:, None] - p * cosang)
        else:
            t = p - np.outer(c, cosang)
        t /= np.linalg.norm(t, axis=0)
        t_e = np.sum(t * east_all[:, pix], axis=0)
        t_n = np.sum(t * north_all[:, pix], axis=0)
        phi = np.arctan2(t_n, t_e)
        gt = -g1_map[pix] * np.cos(2 * phi) - g2_map[pix] * np.sin(2 * phi)
        ann.append(gt[(rr >= 0.8) & (rr < 1.2)].mean())
    return float(np.mean(ann))


ann_old = ann_t_stack(False)
ann_new = ann_t_stack(True)
print(f"D: A_gamma old formula {ann_old:.6e}, new formula {ann_new:.6e}, "
      f"diff {ann_new - ann_old:.2e}")

out = {
    "A_offset": {"median_formula_deg": float(np.median(offset_formula)),
                 "median_skycoord_deg": float(np.median(offset_skycoord)),
                 "max_abs_diff_deg": float(np.abs(offset_formula - offset_skycoord).max())},
    "BC_isw_footprint_randoms": {
        "n_stacks": NRAND, "mean_uK": mu, "std_uK": sd,
        "real_uK": real_comp, "delta_uK": real_comp - mu,
        "empirical_p_vs_random_mean": p_emp, "percentile": pct,
        "old_design_random_mean_uK": 0.24827439686780306,
        "old_design_random_std_uK": 1.1071486929788605},
    "D_gamma_geometry": {"max_abs_dphi_rad": float(max_dphi),
                         "A_gamma_old_formula": ann_old,
                         "A_gamma_new_formula": ann_new},
}
(HERE / "v119_checks.json").write_text(json.dumps(out, indent=2))
print("saved v119_checks.json")
