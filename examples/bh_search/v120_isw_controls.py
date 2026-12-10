"""ChatGPT v119-A への対応（2026-12-11）: ISW 対照3種類の比較。

1. 矩形領域ランダム（旧設計、|b|>25°）
2. NSA 銀河位置からの抽選（密度重み付き、|b|>20°、v119 の方式）
3. 観測マスクのみの一様ランダム（本命）:
   NSA 銀河が1個以上入る HEALPix NSIDE=64 画素をフットプリント
   マスクとみなし、その中で一様抽選する（密度重みなしの近似。
   公式ランダムカタログは手元に無い）。
実測値も同じ関数で再計算し、保存値と照合する。
ランダムは各1000回、NSIDE=128（1°平滑化マップを落としたもの。
実測値の NSIDE 256/128 一致を先に確認する）。全抽選値を保存。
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

m256 = hp.smoothing(hp.ud_grade(
    hp.read_map(str(DATA / "planck_smica_2048.fits"), field=0), 256),
    fwhm=np.deg2rad(1.0)) * 1e6
m128 = hp.ud_grade(m256, 128)
MAPS = {256: (m256, np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256))))),
        128: (m128, np.array(hp.pix2vec(128, np.arange(hp.nside2npix(128)))))}


def comp_stack(lons, lats, ths, nside=128):
    m, allvec = MAPS[nside]
    comps = []
    for l_, b_, t_ in zip(lons, lats, ths):
        vec = hp.ang2vec(np.deg2rad(90.0 - b_), np.deg2rad(l_))
        pix = hp.query_disc(nside, vec, np.deg2rad(1.8 * t_), inclusive=True)
        cosang = allvec[0, pix] * vec[0] + allvec[1, pix] * vec[1] \
            + allvec[2, pix] * vec[2]
        rr = np.degrees(np.arccos(np.clip(cosang, -1, 1))) / t_
        vals = m[pix]
        comps.append(vals[rr < 1.0].mean() - vals[(rr >= 1.4) & (rr < 1.8)].mean())
    return float(np.mean(comps))


# 実測値の再計算と照合
real_256 = comp_stack(lon, lat, theta, nside=256)
real_128 = comp_stack(lon, lat, theta, nside=128)
saved = json.load(open(HERE / "isw_corrected_numbers.json"))[
    "compensated_aperture_uK"]
print(f"real recomputed NSIDE256 {real_256:.6f} uK (saved {saved:.6f}), "
      f"NSIDE128 {real_128:.6f} uK", flush=True)

# 銀河カタログとマスク
gal = np.loadtxt(str(DATA / "V2_nsa_v1_0_1_gal.txt"), skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
MASK_NSIDE = 64
occupied = np.zeros(hp.nside2npix(MASK_NSIDE), dtype=bool)
occupied[hp.ang2pix(MASK_NSIDE, np.deg2rad(90.0 - gb), np.deg2rad(gl))] = True
print(f"mask pixels occupied: {occupied.sum()} / {len(occupied)} "
      f"(f_sky {occupied.mean():.3f})", flush=True)

NRAND = 1000
ra_lo, ra_hi, dec_lo, dec_hi = ra.min(), ra.max(), dec.min(), dec.max()


def draw_rectangle():
    ok_ra, ok_dec = [], []
    while len(ok_ra) < N:
        cra = rng.uniform(ra_lo, ra_hi, 2 * N)
        cdec = np.degrees(np.arcsin(rng.uniform(
            np.sin(np.deg2rad(dec_lo)), np.sin(np.deg2rad(dec_hi)), 2 * N)))
        cb = SkyCoord(ra=cra * u.deg, dec=cdec * u.deg).galactic.b.deg
        good = np.abs(cb) > 25.0
        ok_ra.extend(cra[good].tolist())
        ok_dec.extend(cdec[good].tolist())
    cgal = SkyCoord(ra=np.array(ok_ra[:N]) * u.deg,
                    dec=np.array(ok_dec[:N]) * u.deg).galactic
    return cgal.l.deg, cgal.b.deg


def draw_galaxy_positions():
    ix = rng.integers(0, len(gl), N)
    return gl[ix], gb[ix]


def draw_mask_uniform():
    lons, lats = [], []
    while len(lons) < N:
        # 球面一様
        u1 = rng.uniform(-1, 1, 4 * N)
        phi = rng.uniform(0, 2 * np.pi, 4 * N)
        b = np.degrees(np.arcsin(u1))
        l = np.degrees(phi) % 360.0
        pix = hp.ang2pix(MASK_NSIDE, np.deg2rad(90.0 - b), np.deg2rad(l))
        good = occupied[pix] & (np.abs(b) > 20.0)
        lons.extend(l[good].tolist())
        lats.extend(b[good].tolist())
    return np.array(lons[:N]), np.array(lats[:N])


controls = {}
for name, draw in [("rectangle_old", draw_rectangle),
                   ("galaxy_position_density_weighted", draw_galaxy_positions),
                   ("mask_uniform", draw_mask_uniform)]:
    draws = []
    for k in range(NRAND):
        cl, cb = draw()
        draws.append(comp_stack(cl, cb, rng.permutation(theta)))
        if (k + 1) % 250 == 0:
            print(f"  {name} {k + 1}/{NRAND}", flush=True)
    draws = np.array(draws)
    mu, sd = float(draws.mean()), float(draws.std())
    p_emp = float((np.sum(np.abs(draws - mu) >= abs(real_128 - mu)) + 1)
                  / (NRAND + 1))
    controls[name] = {
        "mean_uK": mu, "std_uK": sd,
        "delta_real_minus_mean_uK": real_128 - mu,
        "empirical_p_vs_control_mean": p_emp,
        "percentile_of_real": float((draws < real_128).mean() * 100),
        "mean_first_half_uK": float(draws[:NRAND // 2].mean()),
        "mean_second_half_uK": float(draws[NRAND // 2:].mean()),
        "std_first_half_uK": float(draws[:NRAND // 2].std()),
        "std_second_half_uK": float(draws[NRAND // 2:].std()),
        "draws_uK": draws.tolist(),
    }
    print(f"{name}: mean {mu:.4f} std {sd:.4f} delta {real_128 - mu:.4f} "
          f"p {p_emp:.3f}", flush=True)

out = {
    "real_recomputed_nside256_uK": real_256,
    "real_recomputed_nside128_uK": real_128,
    "real_saved_uK": saved,
    "n_random_per_control": NRAND,
    "mask_nside": MASK_NSIDE,
    "mask_f_sky": float(occupied.mean()),
    "controls": controls,
}
(HERE / "v120_isw_controls.json").write_text(json.dumps(out, indent=2))
print("saved v120_isw_controls.json")
