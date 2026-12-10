"""γ 測定の検証チェック（2026-12-10、gamma_stage1 の後段）。

1. κ 動径プロファイルと恒等式 γ_t = κ̄(<r) − κ(r) の整合
2. テンプレート γ_t プロファイル形状との比較
3. 誤座標（旧 kappa_stage1 の位置）での γ スタック対照
4. B モード入力での ann_t ≈ 0 / ann_x ≠ 0 の確認（実装検証）
5. per-void ann_t の符号分布
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u

exec(open(Path(__file__).parent / "gamma_stage1.py").read().split(
    "# ---------- マップ ----------")[0])

kmap_raw = hp.read_map(HERE / "data/planck_kappa_mv_512.fits")
kmap = hp.smoothing(kmap_raw, fwhm=np.deg2rad(0.5))
q_map, u_map = kappa_to_gamma(kmap)
g1_map, g2_map = -q_map, -u_map  # bump test で確定した対応 (-Q,-U)

real = stack_at(lon, lat, theta, kmap, g1_map, g2_map)

# 1. κ プロファイル（同じビン）と恒等式
vec_all, east_all, north_all = GEOM[NSIDE]
kprof = np.full((N, len(BINS) - 1), np.nan)
for i in range(N):
    c = hp.ang2vec(np.deg2rad(90.0 - lat[i]), np.deg2rad(lon[i]))
    pix = hp.query_disc(NSIDE, c, np.deg2rad(1.8 * theta[i]), inclusive=True)
    cosang = c @ vec_all[:, pix]
    rr = np.degrees(np.arccos(np.clip(cosang, -1, 1))) / theta[i]
    for bi in range(len(BINS) - 1):
        mb = (rr >= BINS[bi]) & (rr < BINS[bi + 1])
        if mb.sum():
            kprof[i, bi] = kmap[pix][mb].mean()
kprof_mean = np.nanmean(kprof, axis=0)
centers = 0.5 * (BINS[:-1] + BINS[1:])
areas = BINS[1:] ** 2 - BINS[:-1] ** 2
kbar = np.cumsum(kprof_mean * areas) / (BINS[1:] ** 2)
gt_identity = kbar - kprof_mean
gt_measured = np.nanmean(real["prof_t"], axis=0)
print("kappa profile:", kprof_mean)
print("gamma_t measured:", gt_measured)
print("gamma_t from identity kbar-kappa:", gt_identity)

# 2. テンプレート γ_t プロファイル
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
tmpl_prof = []
for i in range(N):
    prof = kappa_profile(Rv[i], zz[i], Dc[i], XS)
    kbar_x = np.array([np.trapezoid(prof[XS <= x] * XS[XS <= x], XS[XS <= x])
                       / (0.5 * x ** 2) if x > 0 else prof[0] for x in XS])
    gt_x = kbar_x - prof
    tmpl_prof.append([gt_x[(XS >= BINS[bi]) & (XS < BINS[bi + 1])].mean()
                      for bi in range(len(BINS) - 1)])
tmpl_prof_mean = np.mean(tmpl_prof, axis=0)
print("template gamma_t profile:", tmpl_prof_mean)

# 3. 誤座標対照（RA,Dec を l,b として）
wrong = stack_at(ra, dec, theta, kmap, g1_map, g2_map)
for key in ["comp", "ann_t", "ann_x"]:
    mean, sig = jackknife(wrong[key])
    print(f"wrong-coord {key}: {mean:.3e} +- {sig:.3e}")

# 4. B モード入力
alm = hp.map2alm(kmap, lmax=LMAX)
ell = np.arange(LMAX + 1)
factor = np.zeros(LMAX + 1)
ok = ell >= 2
factor[ok] = np.sqrt((ell[ok] + 2) * (ell[ok] - 1) / (ell[ok] * (ell[ok] + 1)))
alm_b = hp.almxfl(alm, factor)
qb, ub = hp.alm2map_spin([np.zeros_like(alm_b), alm_b], NSIDE, 2, LMAX)
bmode = stack_at(lon, lat, theta, kmap, -qb, -ub)
for key in ["ann_t", "ann_x"]:
    mean, sig = jackknife(bmode[key])
    print(f"B-mode {key}: {mean:.3e} +- {sig:.3e} per-void std "
          f"{bmode[key].std(ddof=1):.3e}")

# 5. 符号分布
frac_neg = float((real["ann_t"] < 0).mean())
print(f"per-void ann_t negative fraction: {frac_neg:.3f} (n={N})")

out = {
    "kappa_profile": kprof_mean.tolist(),
    "gamma_t_measured": gt_measured.tolist(),
    "gamma_t_identity_from_kappa_profile": gt_identity.tolist(),
    "template_gamma_t_profile": tmpl_prof_mean.tolist(),
    "wrong_coord": {k: {"mean": jackknife(wrong[k])[0],
                        "jackknife_sigma": jackknife(wrong[k])[1]}
                    for k in ["comp", "ann_t", "ann_x"]},
    "bmode": {k: {"mean": jackknife(bmode[k])[0],
                  "jackknife_sigma": jackknife(bmode[k])[1],
                  "per_void_std": float(bmode[k].std(ddof=1))}
              for k in ["ann_t", "ann_x"]},
    "per_void_ann_t_negative_fraction": frac_neg,
}
(HERE / "gamma_stage1_checks.json").write_text(json.dumps(out, indent=2))
print("saved gamma_stage1_checks.json")
