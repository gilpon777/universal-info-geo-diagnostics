"""ChatGPT v120–v123 査読への対応（2026-12-11）。

1. ISW 期待値の視線積分範囲を 10Rv → 20Rv / 50Rv へ拡張し収束確認。
   ボイドごとの期待信号分布も保存する。
2. 位置と θ の対応を保つ層別対照: マスク一様中心に対し、
   |b| 三分位の中で θ を置換割当する（v120 は全体置換）。
   1000回、測定は v120 と同一。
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
H, OM = 0.674, 0.315
C_KMS = 299792.458
rng = np.random.default_rng(20261211)

vraw = np.loadtxt(str(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat"), skiprows=1)
v_xyz, v_z = vraw[:, 0:3], vraw[:, 3]
v_ra, v_dec, v_rad = vraw[:, 4], vraw[:, 5], vraw[:, 6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_gal = SkyCoord(ra=v_ra * u.deg, dec=v_dec * u.deg).galactic
sel = (v_z > 0.02) & (v_z < 0.114) & (v_rad >= 12.0) & (np.abs(v_gal.b.deg) > 20.0)
z = v_z[sel]
Rv = v_rad[sel] / H
Dc = v_dc[sel] / H
theta = np.degrees(np.arctan2(Rv, Dc / (1.0 + z)))
absb = np.abs(v_gal.b.deg[sel])
N = int(sel.sum())

# ---- 1. LOS 積分範囲の拡張 ----
PROF_R = np.array([0.0, 0.5, 0.8, 0.95, 1.07, 1.25, 1.6, 2.0])
PROF_G = np.array([0.007, 0.05, 0.25, 0.70, 1.55, 1.15, 1.02, 1.00])
H0 = 100.0 * H
T_CMB = 2.7255e6
XS = np.linspace(0.0, 2.0, 201)


def isw_comp_uK(Rv_Mpc, z_l, bias=1.0, smax_mult=10.0):
    r = np.linspace(0.0, 3.0 * Rv_Mpc, 2001)
    delta = np.interp(r / Rv_Mpc, PROF_R, (PROF_G - 1.0) / bias,
                      left=(PROF_G[0] - 1.0) / bias, right=0.0)
    src = 1.5 * H0**2 * OM * (1.0 + z_l) * delta
    integ = np.concatenate([[0.0], np.cumsum(
        0.5 * (src[1:] * r[1:]**2 + src[:-1] * r[:-1]**2) * np.diff(r))])
    dphi = np.zeros_like(r)
    dphi[1:] = integ[1:] / r[1:]**2
    phi = -np.concatenate([np.cumsum(
        0.5 * (dphi[::-1][1:] + dphi[::-1][:-1]) * np.diff(r)), [0.0]])[::-1]
    I_total = integ[-1]
    phi = phi - I_total / r[-1]
    Ez = np.sqrt(OM * (1 + z_l)**3 + (1 - OM))
    Om_z = OM * (1 + z_l)**3 / Ez**2
    phidot_over_phi = H0 * Ez * (Om_z**0.55 - 1.0)
    a = 1.0 / (1.0 + z_l)
    smax = smax_mult * Rv_Mpc
    s = np.linspace(-smax, smax, 8001)
    prof_T = []
    for x in XS:
        rr_ = np.sqrt(s**2 + (x * Rv_Mpc)**2)
        phi_los = np.interp(rr_, r, phi, right=0.0)
        outside = rr_ > r[-1]
        phi_los = np.where(outside, -I_total / np.maximum(rr_, 1e-9), phi_los)
        prof_T.append((2.0 / C_KMS**2) * phidot_over_phi * a / C_KMS
                      * np.trapezoid(phi_los, s) * T_CMB)
    prof_T = np.array(prof_T)
    m_in = XS <= 1.0
    m_an = (XS >= 1.4) & (XS <= 1.8)
    return float(np.trapezoid(prof_T[m_in] * 2 * XS[m_in], XS[m_in])
                 - np.trapezoid(prof_T[m_an] * 2 * XS[m_an], XS[m_an])
                 / (1.8**2 - 1.4**2))


los = {}
per_void = None
for smax_mult in (10.0, 20.0, 50.0):
    vals = np.array([isw_comp_uK(Rv[i], z[i], smax_mult=smax_mult)
                     for i in range(N)])
    los[f"smax_{int(smax_mult)}Rv"] = {"mean_uK": float(vals.mean()),
                                       "median_uK": float(np.median(vals))}
    print(f"LOS {smax_mult}Rv: mean {vals.mean():.5f} "
          f"median {np.median(vals):.5f}", flush=True)
    if smax_mult == 10.0:
        per_void = vals
dist = {"mean_uK": float(per_void.mean()),
        "median_uK": float(np.median(per_void)),
        "q10_uK": float(np.quantile(per_void, 0.1)),
        "q90_uK": float(np.quantile(per_void, 0.9)),
        "min_uK": float(per_void.min()), "max_uK": float(per_void.max()),
        "per_void_uK": per_void.tolist()}
print("per-void dist:", {k: round(v, 4) for k, v in dist.items()
                         if k != "per_void_uK"})

# ---- 2. 層別対照（|b| 三分位内で θ 置換） ----
m256 = hp.smoothing(hp.ud_grade(
    hp.read_map(str(DATA / "planck_smica_2048.fits"), field=0), 256),
    fwhm=np.deg2rad(1.0)) * 1e6
m128 = hp.ud_grade(m256, 128)
ALLVEC = np.array(hp.pix2vec(128, np.arange(hp.nside2npix(128))))
REAL128 = 0.263687


def comp_stack(lons, lats, ths):
    comps = []
    for l_, b_, t_ in zip(lons, lats, ths):
        vec = hp.ang2vec(np.deg2rad(90.0 - b_), np.deg2rad(l_))
        pix = hp.query_disc(128, vec, np.deg2rad(1.8 * t_), inclusive=True)
        cosang = ALLVEC[0, pix] * vec[0] + ALLVEC[1, pix] * vec[1] \
            + ALLVEC[2, pix] * vec[2]
        rr = np.degrees(np.arccos(np.clip(cosang, -1, 1))) / t_
        vals = m128[pix]
        comps.append(vals[rr < 1.0].mean()
                     - vals[(rr >= 1.4) & (rr < 1.8)].mean())
    return float(np.mean(comps))


gal = np.loadtxt(str(DATA / "V2_nsa_v1_0_1_gal.txt"), skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
occupied = np.zeros(hp.nside2npix(64), dtype=bool)
occupied[hp.ang2pix(64, np.deg2rad(90.0 - gb), np.deg2rad(gl))] = True

# ボイド側の |b| 三分位境界と各層の θ
edges = np.quantile(absb, [1 / 3, 2 / 3])
void_layer = np.digitize(absb, edges)
theta_by_layer = [theta[void_layer == k] for k in range(3)]
counts = [len(t) for t in theta_by_layer]
print("layer counts", counts, "edges", edges)


def draw_centres():
    lons, lats = [], []
    while len(lons) < N:
        u1 = rng.uniform(-1, 1, 4 * N)
        phi_ = rng.uniform(0, 2 * np.pi, 4 * N)
        b = np.degrees(np.arcsin(u1))
        l = np.degrees(phi_) % 360.0
        pix = hp.ang2pix(64, np.deg2rad(90.0 - b), np.deg2rad(l))
        good = occupied[pix] & (np.abs(b) > 20.0)
        lons.extend(l[good].tolist())
        lats.extend(b[good].tolist())
    return np.array(lons[:N]), np.array(lats[:N])


draws = []
for k in range(1000):
    cl, cb = draw_centres()
    # 中心を |b| で層別し、各層の個数をボイド側と一致させるため
    # |b| 順に並べて層境界の個数で切る
    order_c = np.argsort(np.abs(cb))
    ths = np.empty(N)
    start = 0
    for layer in range(3):
        idx = order_c[start:start + counts[layer]]
        ths[idx] = rng.permutation(theta_by_layer[layer])
        start += counts[layer]
    draws.append(comp_stack(cl, cb, ths))
    if (k + 1) % 250 == 0:
        print(f"  stratified {k + 1}/1000", flush=True)
draws = np.array(draws)
mu, sd = float(draws.mean()), float(draws.std())
F = float((draws <= REAL128).mean())
strat = {"mean_uK": mu, "std_uK": sd,
         "delta_real_minus_mean_uK": REAL128 - mu,
         "p_two_tail": min(1.0, 2.0 * min(F, 1.0 - F)),
         "draws_uK": draws.tolist()}
print(f"stratified mask-uniform: mean {mu:.4f} std {sd:.4f} "
      f"p_two {strat['p_two_tail']:.3f} (v120 unstratified mean -0.152)")

out = {"los_convergence": los, "per_void_expected_distribution": dist,
       "stratified_control": strat}
(HERE / "v124_chatgpt_response.json").write_text(json.dumps(out, indent=2))
print("saved v124_chatgpt_response.json")
