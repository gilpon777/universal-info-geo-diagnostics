"""ISW スタック再測定（2026-12-10）— 座標訂正版。

旧 isw_stack.py（info_geo_diag/void_validation/）は Planck SMICA マップ
（銀河座標）に対しボイド中心の赤道座標 (RA, Dec) をそのまま (l, b) として
重ねていた。γ 測定（gamma_stage1.py）で発見された κ と同じ取り違え。

本スクリプトは旧設計を一切変えず、中心座標だけを赤道→銀河へ変換する:
- ボイド選択・平滑化（Nside 256, 1 deg FWHM）・径方向ビン・補償開口
  （disc r<theta_v − annulus 1.4–1.8 theta_v）・ランダム対照200回
  （フットプリント内一様、|b|>25、theta 分布は置換）・乱数シードは旧と同一。
- 検証として旧の誤座標でも実中心スタックを再現し、旧値
  compensated = -0.1475 uK と一致するかを確認する。
結果は isw_corrected_numbers.json（機械可読）へ。
"""
import json
import numpy as np
import healpy as hp
from pathlib import Path
from astropy.coordinates import SkyCoord
import astropy.units as u

HERE = Path(__file__).parent
DATA = HERE.parent / "info_geo_diag/void_validation/data"
H = 0.674
rng = np.random.default_rng(20261112)  # 旧と同一シード

print("loading SMICA ...", flush=True)
m = hp.read_map(str(DATA / "planck_smica_2048.fits"), field=0, verbose=False)
m = hp.ud_grade(m, 256)
m = hp.smoothing(m, fwhm=np.deg2rad(1.0), verbose=False)
m_uK = m * 1e6
NSIDE = 256
print(f"map ready: nside={NSIDE}, rms={np.std(m_uK):.1f} uK", flush=True)

vraw = np.loadtxt(str(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat"), skiprows=1)
v_xyz, v_z = vraw[:, 0:3], vraw[:, 3]
v_ra, v_dec, v_rad = vraw[:, 4], vraw[:, 5], vraw[:, 6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_gal = SkyCoord(ra=v_ra * u.deg, dec=v_dec * u.deg).galactic
v_b = v_gal.b.deg

sel = (v_z > 0.02) & (v_z < 0.114) & (v_rad >= 12.0) & (np.abs(v_b) > 20.0)
ra, dec, z = v_ra[sel], v_dec[sel], v_z[sel]
lon, lat = v_gal.l.deg[sel], v_gal.b.deg[sel]   # 正しい中心（銀河座標）
Rv = v_rad[sel] / H
Dc = v_dc[sel] / H
Da = Dc / (1.0 + z)
theta = np.degrees(np.arctan2(Rv, Da))
N = int(sel.sum())
offset = np.degrees(np.arccos(np.clip(
    np.sin(np.deg2rad(dec)) * np.sin(np.deg2rad(lat)) +
    np.cos(np.deg2rad(dec)) * np.cos(np.deg2rad(lat)) *
    np.cos(np.deg2rad(ra - lon)), -1, 1)))
print(f"voids in stack: {N}, theta_v median {np.median(theta):.2f} deg, "
      f"coordinate offset median {np.median(offset):.1f} deg", flush=True)

EDGES = np.array([0.0, 0.3, 0.5, 0.7, 0.85, 1.0, 1.25, 1.5, 2.0])
CENT = 0.5 * (EDGES[:-1] + EDGES[1:])


def profile(lon_arr, lat_arr, th_arr):
    """中心は銀河座標 (l, b) [deg]。旧 profile() と同一の集計。"""
    acc = np.zeros(len(EDGES) - 1)
    cnt = np.zeros(len(EDGES) - 1)
    comp = []
    for l_, b_, t_ in zip(lon_arr, lat_arr, th_arr):
        vec = hp.ang2vec(np.deg2rad(90.0 - b_), np.deg2rad(l_))
        pix = hp.query_disc(NSIDE, vec, np.deg2rad(2.0 * t_), inclusive=True)
        vecs = hp.pix2vec(NSIDE, pix)
        cosang = vecs[0] * vec[0] + vecs[1] * vec[1] + vecs[2] * vec[2]
        rr = np.degrees(np.arccos(np.clip(cosang, -1, 1))) / t_
        vals = m_uK[pix]
        for i in range(len(EDGES) - 1):
            msk = (rr >= EDGES[i]) & (rr < EDGES[i + 1])
            if msk.sum() >= 3:
                acc[i] += vals[msk].mean()
                cnt[i] += 1
        disc = vals[rr < 1.0].mean()
        ann = vals[(rr >= 1.4) & (rr < 1.8)].mean()
        comp.append(disc - ann)
    return acc / np.maximum(cnt, 1), np.array(comp)


# 検証: 旧の誤座標 (RA, Dec) を (l, b) として再現
old_prof, old_comp = profile(ra, dec, theta)
print(f"wrong-coordinate control: compensated = {old_comp.mean():.4f} uK "
      f"(old record -0.1475)", flush=True)

real_prof, real_comp = profile(lon, lat, theta)
print("real (corrected) profile done", flush=True)

# ランダム対照: 旧と同じ生成（赤道フットプリント、|b|>25 棄却）、
# スタック位置だけ銀河座標へ変換。乱数の消費順序は旧と同一。
ra_lo, ra_hi = ra.min(), ra.max()
dec_lo, dec_hi = dec.min(), dec.max()
NRAND = 200
rand_prof = np.zeros((NRAND, len(EDGES) - 1))
rand_comp = np.zeros(NRAND)
for k in range(NRAND):
    ok_ra, ok_dec = [], []
    while len(ok_ra) < N:
        cra = rng.uniform(ra_lo, ra_hi, 2 * N)
        cdec = np.degrees(np.arcsin(rng.uniform(np.sin(np.deg2rad(dec_lo)),
                                                np.sin(np.deg2rad(dec_hi)), 2 * N)))
        cb = SkyCoord(ra=cra * u.deg, dec=cdec * u.deg).galactic.b.deg
        good = np.abs(cb) > 25.0
        ok_ra.extend(cra[good].tolist())
        ok_dec.extend(cdec[good].tolist())
    cgal = SkyCoord(ra=np.array(ok_ra[:N]) * u.deg,
                    dec=np.array(ok_dec[:N]) * u.deg).galactic
    rp, rc = profile(cgal.l.deg, cgal.b.deg, rng.permutation(theta))
    rand_prof[k] = rp
    rand_comp[k] = rc.mean()
    if (k + 1) % 50 == 0:
        print(f"random {k + 1}/{NRAND}", flush=True)

prof_mean = rand_prof.mean(axis=0)
prof_std = rand_prof.std(axis=0)
comp_real = real_comp.mean()
comp_std = rand_comp.std()
comp_p = (np.sum(np.abs(rand_comp) >= np.abs(comp_real)) + 1) / (NRAND + 1)

out = {
    "date": "2026-12-10",
    "correction": "void centres converted equatorial (RA,Dec) -> galactic (l,b); "
                  "old isw_stack.py stacked equatorial values as galactic",
    "design_unchanged": "selection, smoothing, bins, compensated aperture, "
                        "200 random controls, seed 20261112",
    "n_voids": N,
    "theta_median_deg": float(np.median(theta)),
    "coordinate_offset_median_deg": float(np.median(offset)),
    "bin_centers_r_over_Rv": CENT.tolist(),
    "profile_uK": real_prof.tolist(),
    "random_profile_mean_uK": prof_mean.tolist(),
    "random_profile_std_uK": prof_std.tolist(),
    "compensated_aperture_uK": float(comp_real),
    "compensated_random_std_uK": float(comp_std),
    "compensated_random_mean_uK": float(rand_comp.mean()),
    "compensated_p_two_sided": float(comp_p),
    "significance_sigma": float(comp_real / comp_std),
    "central_bin_uK": float(real_prof[0]),
    "central_bin_sigma": float(real_prof[0] / prof_std[0]),
    "per_void_comp_std_uK": float(real_comp.std()),
    "wrong_coordinate_control_compensated_uK": float(old_comp.mean()),
    "wrong_coordinate_control_profile_uK": old_prof.tolist(),
    "old_record_compensated_uK": -0.14754910278017203,
    "old_record_random_std_uK": 1.299265087488509,
}
(HERE / "isw_corrected_numbers.json").write_text(
    json.dumps(out, indent=2, ensure_ascii=False))
print(json.dumps(out, indent=2))
