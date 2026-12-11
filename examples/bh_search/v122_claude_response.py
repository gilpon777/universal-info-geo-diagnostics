"""Claude v120 考察への対応（2026-12-11、本人の承認済み）。

1. 旧矩形対照を |b|>20° で再実行（1000回）し、緯度条件の影響を
   フットプリント形状の影響と切り分ける。測定は v120 と同一。
2. 本サンプル（441ボイド）で期待される ΛCDM ISW 信号の見積もり。
   公式は formula_sources.md の ISW 行（2026-12-11 追加）:
   ΔT/T = (2/c²)∫Φ̇dt、∇²Φ = (3/2)H₀²Ω_m(1+z)δ、Φ̇/Φ = H(f−1)。
   δ プロファイルは κ 側と同一の経験プロファイル（PROF_G、bias=1）。
   球対称・線形近似の見積もりであり、模擬カタログによる厳密値ではない。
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
ra, dec, z = v_ra[sel], v_dec[sel], v_z[sel]
Rv = v_rad[sel] / H
Dc = v_dc[sel] / H
theta = np.degrees(np.arctan2(Rv, Dc / (1.0 + z)))
N = int(sel.sum())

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


# ---- 1. 矩形対照 |b|>20 ----
ra_lo, ra_hi, dec_lo, dec_hi = ra.min(), ra.max(), dec.min(), dec.max()
draws = []
for k in range(1000):
    ok_ra, ok_dec = [], []
    while len(ok_ra) < N:
        cra = rng.uniform(ra_lo, ra_hi, 2 * N)
        cdec = np.degrees(np.arcsin(rng.uniform(
            np.sin(np.deg2rad(dec_lo)), np.sin(np.deg2rad(dec_hi)), 2 * N)))
        cb = SkyCoord(ra=cra * u.deg, dec=cdec * u.deg).galactic.b.deg
        good = np.abs(cb) > 20.0
        ok_ra.extend(cra[good].tolist())
        ok_dec.extend(cdec[good].tolist())
    cgal = SkyCoord(ra=np.array(ok_ra[:N]) * u.deg,
                    dec=np.array(ok_dec[:N]) * u.deg).galactic
    draws.append(comp_stack(cgal.l.deg, cgal.b.deg, rng.permutation(theta)))
    if (k + 1) % 250 == 0:
        print(f"  rectangle |b|>20 {k + 1}/1000", flush=True)
draws = np.array(draws)
mu, sd = float(draws.mean()), float(draws.std())
F = float((draws <= REAL128).mean())
rect20 = {"mean_uK": mu, "std_uK": sd,
          "delta_real_minus_mean_uK": REAL128 - mu,
          "z_score": (REAL128 - mu) / sd,
          "percentile_of_real": F * 100,
          "p_two_tail": min(1.0, 2.0 * min(F, 1.0 - F)),
          "draws_uK": draws.tolist()}
print(f"rectangle |b|>20: mean {mu:.4f} std {sd:.4f} "
      f"delta {REAL128 - mu:.4f} p_two {rect20['p_two_tail']:.3f}", flush=True)

# ---- 2. ΛCDM ISW 期待信号 ----
PROF_R = np.array([0.0, 0.5, 0.8, 0.95, 1.07, 1.25, 1.6, 2.0])
PROF_G = np.array([0.007, 0.05, 0.25, 0.70, 1.55, 1.15, 1.02, 1.00])
H0 = 100.0 * H  # km/s/Mpc
T_CMB = 2.7255e6  # uK
XS = np.linspace(0.0, 2.0, 201)


def isw_comp_uK(Rv_Mpc, z_l, bias=1.0):
    """球対称 δ プロファイルから補償開口 ISW 信号 [µK] を見積もる。"""
    # δ(r) グリッド（共動 Mpc）
    r = np.linspace(0.0, 3.0 * Rv_Mpc, 1201)
    delta = np.interp(r / Rv_Mpc, PROF_R, (PROF_G - 1.0) / bias,
                      left=(PROF_G[0] - 1.0) / bias, right=0.0)
    # ポアソン: Φ'' + 2Φ'/r = (3/2) H0² Ωm (1+z) δ  [ (km/s)² / Mpc² ]
    src = 1.5 * H0**2 * OM * (1.0 + z_l) * delta
    # M(<r) 型積分: Φ'(r) = (1/r²)∫0^r src r'² dr'
    integ = np.concatenate([[0.0], np.cumsum(
        0.5 * (src[1:] * r[1:]**2 + src[:-1] * r[:-1]**2) * np.diff(r))])
    dphi = np.zeros_like(r)
    dphi[1:] = integ[1:] / r[1:]**2
    # Φ(∞)=0 として外側から積分
    phi = -np.concatenate([np.cumsum(
        0.5 * (dphi[::-1][1:] + dphi[::-1][:-1]) * np.diff(r)), [0.0]])[::-1]
    # 成長率と Φ̇/Φ
    Ez = np.sqrt(OM * (1 + z_l)**3 + (1 - OM))
    Om_z = OM * (1 + z_l)**3 / Ez**2
    f = Om_z**0.55
    Hz = H0 * Ez  # km/s/Mpc
    phidot_over_phi = Hz * (f - 1.0)  # 1/(Mpc/(km/s)) = km/s/Mpc 単位の率
    # 投影: ΔT/T (x) = (2/c²) ∫ Φ̇ dt、dt = a ds_comoving / c
    a = 1.0 / (1.0 + z_l)
    s = np.linspace(-3.0 * Rv_Mpc, 3.0 * Rv_Mpc, 1201)
    prof_T = []
    for x in XS:
        rr_ = np.sqrt(s**2 + (x * Rv_Mpc)**2)
        phi_los = np.interp(rr_, r, phi, right=0.0)
        integral = np.trapezoid(phi_los, s)  # (km/s)² Mpc
        dT_over_T = (2.0 / C_KMS**2) * phidot_over_phi * a / C_KMS * integral
        prof_T.append(dT_over_T * T_CMB)
    prof_T = np.array(prof_T)
    m_in = XS <= 1.0
    m_an = (XS >= 1.4) & (XS <= 1.8)
    return float(np.trapezoid(prof_T[m_in] * 2 * XS[m_in], XS[m_in])
                 - np.trapezoid(prof_T[m_an] * 2 * XS[m_an], XS[m_an])
                 / (1.8**2 - 1.4**2))


for bias in (1.0, 1.5, 2.0):
    vals = np.array([isw_comp_uK(Rv[i], z[i], bias) for i in range(N)])
    print(f"ISW expected comp (bias={bias}): mean {vals.mean():.4f} uK, "
          f"median {np.median(vals):.4f} uK", flush=True)
    if bias == 1.0:
        isw_vals = vals

out = {
    "rectangle_b20": rect20,
    "ra_range_deg": [float(ra_lo), float(ra_hi)],
    "dec_range_deg": [float(dec_lo), float(dec_hi)],
    "isw_expected": {
        "method": "spherical linear estimate, empirical delta profile, "
                  "bias=1 (sensitivity 1.5/2.0 in log)",
        "mean_comp_uK": float(isw_vals.mean()),
        "median_comp_uK": float(np.median(isw_vals)),
        "per_void_uK": isw_vals.tolist(),
    },
}
(HERE / "v122_claude_response.json").write_text(json.dumps(out, indent=2))
print("saved v122_claude_response.json")
