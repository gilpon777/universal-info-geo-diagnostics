"""ChatGPT・Claude 両査読への対応（2026-12-11）。

1. 層別対照の修正: ボイド側 |b| 三分位境界を対照中心にも直接適用し、
   各層147件を確保するまで抽選を続ける（v124 は個数分割だった）。
   実測値も同じ comp_stack() で再計算する。
2. 期待信号分布の追加分析: 上位1/3/5件除外平均、Rv・z・θ との相関、
   大きさ別グループ。
3. 滑らかな補償シェル版プロファイル（中心部保持＋外側補償）の
   期待値比較。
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
lon_v, lat_v = v_gal.l.deg[sel], v_gal.b.deg[sel]
absb = np.abs(lat_v)
N = int(sel.sum())

m256 = hp.smoothing(hp.ud_grade(
    hp.read_map(str(DATA / "planck_smica_2048.fits"), field=0), 256),
    fwhm=np.deg2rad(1.0)) * 1e6
m128 = hp.ud_grade(m256, 128)
ALLVEC = np.array(hp.pix2vec(128, np.arange(hp.nside2npix(128))))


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


real_recomputed = comp_stack(lon_v, lat_v, theta)
print(f"real recomputed {real_recomputed:.6f} uK (fixed was 0.263687)")

gal = np.loadtxt(str(DATA / "V2_nsa_v1_0_1_gal.txt"), skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
occupied = np.zeros(hp.nside2npix(64), dtype=bool)
occupied[hp.ang2pix(64, np.deg2rad(90.0 - gb), np.deg2rad(gl))] = True

edges = np.quantile(absb, [1 / 3, 2 / 3])
void_layer = np.digitize(absb, edges)
counts = np.bincount(void_layer, minlength=3)
theta_by_layer = [theta[void_layer == k] for k in range(3)]
print("edges", edges, "counts", counts)


def draw_centres_by_edges():
    L, B = [[], [], []], [[], [], []]
    while any(len(L[k]) < counts[k] for k in range(3)):
        b = np.degrees(np.arcsin(rng.uniform(-1, 1, 4 * N)))
        l = rng.uniform(0, 360, 4 * N)
        pix = hp.ang2pix(64, np.deg2rad(90 - b), np.deg2rad(l))
        good = occupied[pix] & (np.abs(b) > 20)
        lay = np.digitize(np.abs(b), edges)
        for k in range(3):
            m = good & (lay == k)
            L[k] += l[m].tolist()
            B[k] += b[m].tolist()
    cl = np.concatenate([L[k][:counts[k]] for k in range(3)])
    cb = np.concatenate([B[k][:counts[k]] for k in range(3)])
    assert len(cl) == N
    assert (np.bincount(np.digitize(np.abs(cb), edges), minlength=3)
            == counts).all()
    return cl, cb


draws = []
layer_absb_stats = []
for k in range(1000):
    cl, cb = draw_centres_by_edges()
    ths = np.concatenate([rng.permutation(theta_by_layer[j])
                          for j in range(3)])
    draws.append(comp_stack(cl, cb, ths))
    if k == 0:
        lay = np.digitize(np.abs(cb), edges)
        for j in range(3):
            v = np.abs(cb[lay == j])
            layer_absb_stats.append(
                {"layer": j, "n": int(len(v)), "absb_min": float(v.min()),
                 "absb_max": float(v.max()), "absb_mean": float(v.mean()),
                 "absb_median": float(np.median(v))})
    if (k + 1) % 250 == 0:
        print(f"  stratified-fixed {k + 1}/1000", flush=True)
draws = np.array(draws)
mu, sd = float(draws.mean()), float(draws.std())
F = float((draws <= real_recomputed).mean())
strat = {"mean_uK": mu, "std_uK": sd,
         "delta_real_minus_mean_uK": real_recomputed - mu,
         "p_two_tail": min(1.0, 2.0 * min(F, 1.0 - F)),
         "edges_deg": edges.tolist(), "counts": counts.tolist(),
         "layer_absb_stats_first_draw": layer_absb_stats,
         "draws_uK": draws.tolist()}
print(f"stratified (same boundaries): mean {mu:.4f} std {sd:.4f} "
      f"p_two {strat['p_two_tail']:.3f}")

# ---- 期待信号分布の追加分析 ----
v124 = json.loads((HERE / "v124_chatgpt_response.json").read_text())
s = np.array(v124["per_void_expected_distribution"]["per_void_uK"])
order_s = np.argsort(s)  # 最も負が先頭
topk = {}
for k in (1, 3, 5, 10):
    topk[f"exclude_top{k}"] = float(np.delete(s, order_s[:k]).mean())
corr = {name: float(np.corrcoef(s, x)[0, 1])
        for name, x in [("Rv", Rv), ("z", z), ("theta", theta)]}
groups = {}
qs = np.quantile(Rv, [1 / 3, 2 / 3])
for j in range(3):
    m = np.digitize(Rv, qs) == j
    groups[f"Rv_tercile{j}"] = {
        "n": int(m.sum()), "Rv_mean_Mpc": float(Rv[m].mean()),
        "expected_mean_uK": float(s[m].mean()),
        "expected_median_uK": float(np.median(s[m]))}
print("topk", topk)
print("corr", corr)
print("groups", groups)

# ---- 滑らかな補償シェル ----
PROF_R = np.array([0.0, 0.5, 0.8, 0.95, 1.07, 1.25, 1.6, 2.0])
PROF_G = np.array([0.007, 0.05, 0.25, 0.70, 1.55, 1.15, 1.02, 1.00])
H0 = 100.0 * H
T_CMB = 2.7255e6
XS = np.linspace(0.0, 2.0, 201)


def isw_comp_shell(Rv_Mpc, z_l, shell=(1.2, 2.5), bias=1.0):
    r = np.linspace(0.0, 3.0 * Rv_Mpc, 3001)
    x = r / Rv_Mpc
    delta = np.interp(x, PROF_R, (PROF_G - 1.0) / bias,
                      left=(PROF_G[0] - 1.0) / bias, right=0.0)
    # 補償シェル: shell 区間に sin^2 窓で正の δ を加え体積積分ゼロへ
    lo, hi = shell
    win = np.where((x >= lo) & (x <= hi),
                   np.sin(np.pi * (x - lo) / (hi - lo))**2, 0.0)
    vol_delta = np.trapezoid(delta * r**2, r)
    vol_win = np.trapezoid(win * r**2, r)
    delta = delta - vol_delta / vol_win * win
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
    s_los = np.linspace(-10 * Rv_Mpc, 10 * Rv_Mpc, 8001)
    prof_T = []
    for xx in XS:
        rr_ = np.sqrt(s_los**2 + (xx * Rv_Mpc)**2)
        phi_los = np.interp(rr_, r, phi, right=0.0)
        outside = rr_ > r[-1]
        phi_los = np.where(outside, -I_total / np.maximum(rr_, 1e-9), phi_los)
        prof_T.append((2.0 / C_KMS**2) * phidot_over_phi * a / C_KMS
                      * np.trapezoid(phi_los, s_los) * T_CMB)
    prof_T = np.array(prof_T)
    m_in = XS <= 1.0
    m_an = (XS >= 1.4) & (XS <= 1.8)
    return float(np.trapezoid(prof_T[m_in] * 2 * XS[m_in], XS[m_in])
                 - np.trapezoid(prof_T[m_an] * 2 * XS[m_an], XS[m_an])
                 / (1.8**2 - 1.4**2))


shells = {}
for shell in [(1.2, 2.5), (1.0, 2.0), (1.5, 3.0), (2.0, 3.0)]:
    vals = np.array([isw_comp_shell(Rv[i], z[i], shell=shell)
                     for i in range(N)])
    shells[f"shell_{shell[0]}-{shell[1]}Rv"] = {
        "mean_uK": float(vals.mean()), "median_uK": float(np.median(vals))}
    print(shell, shells[f"shell_{shell[0]}-{shell[1]}Rv"])

out = {"real_recomputed_uK": real_recomputed,
       "real_fixed_uK": 0.263687,
       "stratified_same_boundaries": strat,
       "expected_topk_exclusion": topk,
       "expected_correlations": corr,
       "expected_by_Rv_tercile": groups,
       "smooth_shell_variants": shells}
(HERE / "v125_response.json").write_text(json.dumps(out, indent=2))
print("saved v125_response.json")
