"""CMB レンズ γ（接線シアー）ボイド重ね合わせ測定（2026-12-10）。

仕様: ~/workspace/bh_search/gamma_measurement_spec.md（実行前に固定）
公式: formula_sources.md 2026-12-10 の2行（κ=½∇²ψ 等、
      γ_E,lm = √[(l+2)(l−1)/(l(l+1))] κ_lm）

座標系: 入力マップは銀河座標。ボイド中心は (RA,Dec) から (l,b) へ
変換して使う（kappa_stage1 の座標誤りの訂正を含む。κ 補償値も
正位置で測り直す）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u

HERE = Path(__file__).resolve().parent
H, OM = 0.674, 0.315
H0_C = 100.0 * H / 299792.458
NSIDE = 512
LMAX = 1024
rng = np.random.default_rng(20261210)
PROF_R = np.array([0.0, 0.5, 0.8, 0.95, 1.07, 1.25, 1.6, 2.0])
PROF_G = np.array([0.007, 0.05, 0.25, 0.70, 1.55, 1.15, 1.02, 1.00])
BINS = np.array([0.0, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.75])

# ---------- ボイド選択（kappa_stage1 と同一、中心は銀河座標へ） ----------
vraw = np.loadtxt(HERE / "data/V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_xyz, v_z = vraw[:, 0:3], vraw[:, 3]
v_ra, v_dec, v_rad = vraw[:, 4], vraw[:, 5], vraw[:, 6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_gal = SkyCoord(ra=v_ra * u.deg, dec=v_dec * u.deg).galactic
sel = (v_z > 0.02) & (v_z < 0.114) & (v_rad >= 12.0) & (np.abs(v_gal.b.deg) > 20.0)
ra, dec, zz = v_ra[sel], v_dec[sel], v_z[sel]
lon, lat = v_gal.l.deg[sel], v_gal.b.deg[sel]
Rv = v_rad[sel] / H
Dc = v_dc[sel] / H
theta = np.degrees(np.arctan2(Rv, Dc / (1.0 + zz)))
N = int(sel.sum())
print(f"voids: {N}", flush=True)


# ---------- κ → γ 変換 ----------
def kappa_to_gamma(kmap_smooth):
    alm = hp.map2alm(kmap_smooth, lmax=LMAX)
    ell = np.arange(LMAX + 1)
    factor = np.zeros(LMAX + 1)
    ok = ell >= 2
    factor[ok] = np.sqrt((ell[ok] + 2) * (ell[ok] - 1) / (ell[ok] * (ell[ok] + 1)))
    alm_e = hp.almxfl(alm, factor)
    alm_b = np.zeros_like(alm_e)
    q_map, u_map = hp.alm2map_spin([alm_e, alm_b], NSIDE, 2, LMAX)
    return q_map, u_map


# ---------- 画素幾何（銀河座標の east/north 基底） ----------
def pixel_geometry(nside):
    npix = hp.nside2npix(nside)
    vec = np.array(hp.pix2vec(nside, np.arange(npix)))  # 3 x npix
    zaxis = np.array([0.0, 0.0, 1.0])
    east = np.cross(np.broadcast_to(zaxis[:, None], vec.shape), vec, axis=0)
    east /= np.linalg.norm(east, axis=0)
    north = np.cross(vec, east, axis=0)
    return vec, east, north


GEOM = {NSIDE: pixel_geometry(NSIDE)}


def stack_at(lons, lats, ths, kmap, g1, g2, nside=NSIDE):
    """各中心について κ 補償値、γ_t/γ_× 環平均、γ プロファイルを返す。"""
    if nside not in GEOM:
        GEOM[nside] = pixel_geometry(nside)
    vec_all, east_all, north_all = GEOM[nside]
    n = len(lons)
    comp = np.empty(n)
    ann_t = np.empty(n)
    ann_x = np.empty(n)
    ann_t_wide = np.empty(n)
    prof_t = np.full((n, len(BINS) - 1), np.nan)
    prof_x = np.full((n, len(BINS) - 1), np.nan)
    for i in range(n):
        c = hp.ang2vec(np.deg2rad(90.0 - lats[i]), np.deg2rad(lons[i]))
        pix = hp.query_disc(nside, c, np.deg2rad(1.8 * ths[i]), inclusive=True)
        p = vec_all[:, pix]
        cosang = c @ p
        rr = np.degrees(np.arccos(np.clip(cosang, -1, 1))) / ths[i]
        kvals = kmap[pix]
        comp[i] = kvals[rr < 1.0].mean() - kvals[(rr >= 1.4) & (rr < 1.8)].mean()
        # 中心から画素への接線方向（画素位置での east/north 成分）
        t = p - np.outer(c, cosang)
        t /= np.linalg.norm(t, axis=0)
        t_e = np.sum(t * east_all[:, pix], axis=0)
        t_n = np.sum(t * north_all[:, pix], axis=0)
        phi = np.arctan2(t_n, t_e)  # east 軸からの角度
        gt = -g1[pix] * np.cos(2 * phi) - g2[pix] * np.sin(2 * phi)
        gx = g1[pix] * np.sin(2 * phi) - g2[pix] * np.cos(2 * phi)
        m = (rr >= 0.8) & (rr < 1.2)
        ann_t[i] = gt[m].mean()
        ann_x[i] = gx[m].mean()
        mw = (rr >= 0.7) & (rr < 1.3)
        ann_t_wide[i] = gt[mw].mean()
        for bi in range(len(BINS) - 1):
            mb = (rr >= BINS[bi]) & (rr < BINS[bi + 1])
            if mb.sum() > 0:
                prof_t[i, bi] = gt[mb].mean()
                prof_x[i, bi] = gx[mb].mean()
    return {"comp": comp, "ann_t": ann_t, "ann_x": ann_x,
            "ann_t_wide": ann_t_wide, "prof_t": prof_t, "prof_x": prof_x}


def jackknife(a):
    n = len(a)
    loo = (a.sum() - a) / (n - 1)
    var = (n - 1) / n * float(((loo - loo.mean()) ** 2).sum())
    return float(a.mean()), float(np.sqrt(var))


def jackknife_cov(a, b):
    n = len(a)
    la = (a.sum() - a) / (n - 1)
    lb = (b.sum() - b) / (n - 1)
    cov = (n - 1) / n * float(((la - la.mean()) * (lb - lb.mean())).sum())
    return cov


# ---------- マップ ----------
kmap_raw = hp.read_map(HERE / "data/planck_kappa_mv_512.fits")
kmap = hp.smoothing(kmap_raw, fwhm=np.deg2rad(0.5))
q_map, u_map = kappa_to_gamma(kmap)
print("maps ready", flush=True)

# ---------- 合成バンプで Q/U ↔ γ1/γ2 対応を固定 ----------
# 正のガウスバンプ κ = A exp(-θ²/2σ²), σ=1°。解析的 γ_t = κ̄(<θ)-κ(θ)。
sig_deg, amp = 1.0, 0.01
th_pix, ph_pix = hp.pix2ang(NSIDE, np.arange(hp.nside2npix(NSIDE)))
c_bump = hp.ang2vec(np.deg2rad(90.0 - 40.0), np.deg2rad(180.0))
vec_all = GEOM[NSIDE][0]
cosang = c_bump @ vec_all
ang_deg = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
bump = amp * np.exp(-0.5 * (ang_deg / sig_deg) ** 2)
bump_s = hp.smoothing(bump, fwhm=np.deg2rad(0.5))
qb, ub = kappa_to_gamma(bump_s)
# 解析期待値（平滑化後の実効 σ で近似せず、bump_s の動径平均から直接）
rad = np.linspace(0.05, 3.0, 60)
kprof = np.array([bump_s[(ang_deg >= r - 0.05) & (ang_deg < r + 0.05)].mean()
                  for r in rad])
kbar = np.array([np.trapezoid(kprof[rad <= r] * rad[rad <= r], rad[rad <= r])
                 / (0.5 * r ** 2) if r > 0 else kprof[0] for r in rad])
gt_expect_ann = float(np.mean((kbar - kprof)[(rad >= 0.8) & (rad < 1.2)]))
# θ_v = 1° として環 0.8-1.2（=0.8-1.2°）で測る
combos = {"(Q,U)": (qb, ub), "(-Q,-U)": (-qb, -ub),
          "(Q,-U)": (qb, -ub), "(-Q,U)": (-qb, ub)}
combo_results = {}
for name, (g1t, g2t) in combos.items():
    r = stack_at([180.0], [40.0], [1.0], bump_s, g1t, g2t)
    combo_results[name] = {"ann_t": float(r["ann_t"][0]),
                           "ann_x": float(r["ann_x"][0])}
best = min(combo_results,
           key=lambda k: abs(combo_results[k]["ann_t"] - gt_expect_ann)
           + abs(combo_results[k]["ann_x"]))
print(f"bump test: expected ann_t {gt_expect_ann:.3e}; combos {combo_results}; "
      f"chosen {best}", flush=True)
signs = {"(Q,U)": (1, 1), "(-Q,-U)": (-1, -1),
         "(Q,-U)": (1, -1), "(-Q,U)": (-1, 1)}[best]
g1_map, g2_map = signs[0] * q_map, signs[1] * u_map

# ---------- 実測スタック ----------
real = stack_at(lon, lat, theta, kmap, g1_map, g2_map)
res = {}
for key in ["comp", "ann_t", "ann_x", "ann_t_wide"]:
    mean, sig = jackknife(real[key])
    res[key] = {"mean": mean, "jackknife_sigma": sig,
                "per_void_std": float(real[key].std(ddof=1))}
    print(f"{key}: {mean:.3e} +- {sig:.3e} (jackknife)", flush=True)
cov_kg = jackknife_cov(real["comp"], real["ann_t"])
corr_kg = cov_kg / (res["comp"]["jackknife_sigma"] * res["ann_t"]["jackknife_sigma"])
print(f"kappa-gamma jackknife cov {cov_kg:.3e}, corr {corr_kg:.3f}", flush=True)
prof_t_mean = np.nanmean(real["prof_t"], axis=0)
prof_x_mean = np.nanmean(real["prof_x"], axis=0)
prof_t_sig = np.array([jackknife(real["prof_t"][:, i][~np.isnan(real["prof_t"][:, i])])[1]
                       for i in range(len(BINS) - 1)])
print("prof_t", prof_t_mean, flush=True)
print("prof_x", prof_x_mean, flush=True)

# ---------- 位置ずらし対照 ----------
sh_gal = SkyCoord(ra=((ra + 2.0) % 360.0) * u.deg, dec=dec * u.deg).galactic
ok_sh = np.abs(sh_gal.b.deg) > 20.0
shift = stack_at(sh_gal.l.deg[ok_sh], sh_gal.b.deg[ok_sh], theta[ok_sh],
                 kmap, g1_map, g2_map)
print(f"shift control: comp {shift['comp'].mean():.3e}, "
      f"ann_t {shift['ann_t'].mean():.3e}, ann_x {shift['ann_x'].mean():.3e} "
      f"(n={ok_sh.sum()})", flush=True)

# ---------- フットプリント整合ランダム（NSIDE=256） ----------
NS_R = 256
kmap_r = hp.ud_grade(kmap, NS_R)
g1_r = hp.ud_grade(g1_map, NS_R)
g2_r = hp.ud_grade(g2_map, NS_R)
real_r = stack_at(lon, lat, theta, kmap_r, g1_r, g2_r, nside=NS_R)
print(f"real at NSIDE256: comp {real_r['comp'].mean():.3e}, "
      f"ann_t {real_r['ann_t'].mean():.3e}", flush=True)
gal = np.loadtxt(HERE / "data/V2_nsa_v1_0_1_gal.txt", skiprows=1)
gra, gdec = gal[:, 1], gal[:, 2]
g_gal = SkyCoord(ra=gra * u.deg, dec=gdec * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
NRAND = 150
rand_comp, rand_ann_t, rand_ann_x = [], [], []
for s in range(NRAND):
    ix = rng.integers(0, len(gl), N)
    th_r = rng.choice(theta, N, replace=True)
    r = stack_at(gl[ix], gb[ix], th_r, kmap_r, g1_r, g2_r, nside=NS_R)
    rand_comp.append(r["comp"].mean())
    rand_ann_t.append(r["ann_t"].mean())
    rand_ann_x.append(r["ann_x"].mean())
    if (s + 1) % 50 == 0:
        print(f"  randoms {s + 1}/{NRAND}", flush=True)
rand_comp = np.array(rand_comp)
rand_ann_t = np.array(rand_ann_t)
rand_ann_x = np.array(rand_ann_x)
rand_cov = float(np.cov(rand_comp, rand_ann_t)[0, 1])
rand_corr = float(np.corrcoef(rand_comp, rand_ann_t)[0, 1])
print(f"randoms: comp {rand_comp.mean():.3e}+-{rand_comp.std():.3e}, "
      f"ann_t {rand_ann_t.mean():.3e}+-{rand_ann_t.std():.3e}, "
      f"ann_x {rand_ann_x.mean():.3e}+-{rand_ann_x.std():.3e}, "
      f"corr {rand_corr:.3f}", flush=True)

# ---------- 注入・回収（理論プロファイル b=1.0、正位置） ----------
def kappa_profile(Rv_Mpc, z_l, Dc_lens, xs, bias=1.0):
    delta_m = (PROF_G - 1.0) / bias
    s = np.linspace(-2.5 * Rv_Mpc, 2.5 * Rv_Mpc, 801)
    out = []
    for x in xs:
        r = np.sqrt(s ** 2 + (x * Rv_Mpc) ** 2)
        d = np.interp(r / Rv_Mpc, PROF_R, delta_m)
        out.append(1.5 * OM * H0_C ** 2 * (1 + z_l) * Dc_lens * np.trapezoid(d, s))
    return np.array(out)


XS = np.linspace(0.0, 2.0, 201)
inj = kmap_raw.copy()
tmpl_ann_t = []
for i in range(N):
    prof = kappa_profile(Rv[i], zz[i], Dc[i], XS)
    vec = hp.ang2vec(np.deg2rad(90.0 - lat[i]), np.deg2rad(lon[i]))
    pix = hp.query_disc(NSIDE, vec, np.deg2rad(2.0 * theta[i]), inclusive=True)
    cosang = vec_all[0, pix] * vec[0] + vec_all[1, pix] * vec[1] + vec_all[2, pix] * vec[2]
    rr = np.degrees(np.arccos(np.clip(cosang, -1, 1))) / theta[i]
    inj[pix] += np.interp(rr, XS, prof, left=0.0, right=0.0)
    # テンプレート期待値 γ_t = κ̄(<x) - κ(x) の環平均（面積重み）
    kbar_x = np.array([np.trapezoid(prof[XS <= x] * XS[XS <= x], XS[XS <= x])
                       / (0.5 * x ** 2) if x > 0 else prof[0] for x in XS])
    gt_x = kbar_x - prof
    m = (XS >= 0.8) & (XS < 1.2)
    tmpl_ann_t.append(np.trapezoid(gt_x[m] * XS[m], XS[m])
                      / np.trapezoid(XS[m], XS[m]))
tmpl_ann_t_mean = float(np.mean(tmpl_ann_t))
inj_s = hp.smoothing(inj, fwhm=np.deg2rad(0.5))
qi, ui = kappa_to_gamma(inj_s)
inj_stack = stack_at(lon, lat, theta, inj_s, signs[0] * qi, signs[1] * ui)
rec_ann_t = float(inj_stack["ann_t"].mean() - real["ann_t"].mean())
rec_ann_x = float(inj_stack["ann_x"].mean() - real["ann_x"].mean())
rec_comp = float(inj_stack["comp"].mean() - real["comp"].mean())
print(f"injection: template ann_t {tmpl_ann_t_mean:.3e}, recovered {rec_ann_t:.3e}, "
      f"ratio {rec_ann_t / tmpl_ann_t_mean:.3f}; ann_x leakage {rec_ann_x:.3e}; "
      f"comp recovered {rec_comp:.3e}", flush=True)

out = {
    "n_voids": N,
    "coordinate_note": "centres converted (RA,Dec)->(l,b); kappa_stage1 stacked "
                       "at (RA,Dec) interpreted as (l,b), median offset 71 deg",
    "qu_to_gamma_mapping": best,
    "bump_test": {"expected_ann_t": gt_expect_ann, "combos": combo_results},
    "real": res,
    "profile_bins_r_over_Rv": BINS.tolist(),
    "profile_gamma_t": prof_t_mean.tolist(),
    "profile_gamma_t_jackknife_sigma": prof_t_sig.tolist(),
    "profile_gamma_x": prof_x_mean.tolist(),
    "kappa_gamma_jackknife": {"cov": cov_kg, "corr": float(corr_kg)},
    "shift_control": {"n": int(ok_sh.sum()),
                      "comp": float(shift["comp"].mean()),
                      "ann_t": float(shift["ann_t"].mean()),
                      "ann_x": float(shift["ann_x"].mean())},
    "randoms_footprint_nside256": {
        "n_stacks": NRAND,
        "comp_mean": float(rand_comp.mean()), "comp_std": float(rand_comp.std()),
        "ann_t_mean": float(rand_ann_t.mean()), "ann_t_std": float(rand_ann_t.std()),
        "ann_x_mean": float(rand_ann_x.mean()), "ann_x_std": float(rand_ann_x.std()),
        "kappa_gamma_cov": rand_cov, "kappa_gamma_corr": rand_corr,
        "real_comp_nside256": float(real_r["comp"].mean()),
        "real_ann_t_nside256": float(real_r["ann_t"].mean())},
    "injection": {"template_ann_t_mean": tmpl_ann_t_mean,
                  "recovered_ann_t": rec_ann_t,
                  "recovery_ratio_ann_t": float(rec_ann_t / tmpl_ann_t_mean),
                  "ann_x_leakage": rec_ann_x,
                  "recovered_comp": rec_comp},
}
np.savez(HERE / "gamma_stage1_per_void.npz",
         comp=real["comp"], ann_t=real["ann_t"], ann_x=real["ann_x"],
         prof_t=real["prof_t"], prof_x=real["prof_x"],
         lon=lon, lat=lat, theta=theta,
         rand_comp=rand_comp, rand_ann_t=rand_ann_t, rand_ann_x=rand_ann_x)
(HERE / "gamma_stage1_numbers.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
print("saved gamma_stage1_numbers.json / gamma_stage1_per_void.npz")
