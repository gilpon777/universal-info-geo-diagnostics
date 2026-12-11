"""ChatGPT v120-A への対応（2026-12-11）: ISW マスク解像度依存性。

NSA 銀河占有画素マスクを NSIDE=32/128 で再構築し、マスク一様対照を
各1000回実行して、v120 の NSIDE=64 結果と比較する。あわせて
v120 保存抽選値から両側 p 値（裾確率方式）・パーセンタイル・
標準化偏差を追加計算する。測定は v120 と同一（NSIDE=128 マップ、
補償開口、θ 置換）。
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
z = v_z[sel]
Rv = v_rad[sel] / H
Dc = v_dc[sel] / H
theta = np.degrees(np.arctan2(Rv, Dc / (1.0 + z)))
N = int(sel.sum())

m256 = hp.smoothing(hp.ud_grade(
    hp.read_map(str(DATA / "planck_smica_2048.fits"), field=0), 256),
    fwhm=np.deg2rad(1.0)) * 1e6
m128 = hp.ud_grade(m256, 128)
ALLVEC = np.array(hp.pix2vec(128, np.arange(hp.nside2npix(128))))
REAL128 = 0.263687  # v120 再計算値（NSIDE=128）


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


def stats(draws, real=REAL128):
    draws = np.array(draws)
    mu, sd = float(draws.mean()), float(draws.std())
    F = float((draws <= real).mean())
    return {
        "mean_uK": mu, "std_uK": sd,
        "delta_real_minus_mean_uK": real - mu,
        "z_score": (real - mu) / sd,
        "percentile_of_real": F * 100,
        "p_two_tail": min(1.0, 2.0 * min(F, 1.0 - F)),
        "p_abs_deviation": float(
            (np.sum(np.abs(draws - mu) >= abs(real - mu)) + 1)
            / (len(draws) + 1)),
    }


NRAND = 1000
out = {"mask_resolution": {}, "v120_controls_extra_stats": {}}
for mask_nside in (32, 128):
    occupied = np.zeros(hp.nside2npix(mask_nside), dtype=bool)
    occupied[hp.ang2pix(mask_nside, np.deg2rad(90.0 - gb),
                        np.deg2rad(gl))] = True

    def draw():
        lons, lats = [], []
        while len(lons) < N:
            u1 = rng.uniform(-1, 1, 4 * N)
            phi = rng.uniform(0, 2 * np.pi, 4 * N)
            b = np.degrees(np.arcsin(u1))
            l = np.degrees(phi) % 360.0
            pix = hp.ang2pix(mask_nside, np.deg2rad(90.0 - b),
                             np.deg2rad(l))
            good = occupied[pix] & (np.abs(b) > 20.0)
            lons.extend(l[good].tolist())
            lats.extend(b[good].tolist())
        return np.array(lons[:N]), np.array(lats[:N])

    draws = []
    for k in range(NRAND):
        cl, cb = draw()
        draws.append(comp_stack(cl, cb, rng.permutation(theta)))
        if (k + 1) % 250 == 0:
            print(f"  mask NSIDE{mask_nside} {k + 1}/{NRAND}", flush=True)
    entry = {"f_sky": float(occupied.mean()), **stats(draws),
             "draws_uK": draws}
    out["mask_resolution"][f"nside{mask_nside}"] = entry
    print(f"mask NSIDE{mask_nside}: f_sky {entry['f_sky']:.3f} "
          f"mean {entry['mean_uK']:.4f} std {entry['std_uK']:.4f} "
          f"p_two {entry['p_two_tail']:.3f}", flush=True)

v120 = json.loads((HERE / "v120_isw_controls.json").read_text())
for name, c in v120["controls"].items():
    out["v120_controls_extra_stats"][name] = stats(c["draws_uK"])
    print(name, {k: round(v, 4) for k, v in
                 out["v120_controls_extra_stats"][name].items()})

(HERE / "v121_isw_mask_resolution.json").write_text(json.dumps(out, indent=2))
print("saved v121_isw_mask_resolution.json")
