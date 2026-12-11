"""座標取り違え残件の再測定（2026-12-11、本人の承認済み）。

対照A v2（kappa_stage2_controlA2.py）と局所シフト対照
（kappa_stage1b.py の B）を、同一設計・同一シードのまま、
測定中心を赤道座標 (RA,Dec) から銀河座標 (l,b) へ変換してから
κ マップ（銀河座標）で測る形で再実行する。旧ファイルは上書きせず
*_corrected として保存する。プール選択・フットプリント判定など
赤道座標で正しい部分はそのまま。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
H = 0.674
NSIDE = 512
BINS = np.array([0.0, 0.5, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
NSTACK = 200

vraw = np.loadtxt(HERE / "data/V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_xyz, v_z = vraw[:, 0:3], vraw[:, 3]
v_ra, v_dec, v_rad = vraw[:, 4], vraw[:, 5], vraw[:, 6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_b = SkyCoord(ra=v_ra * u.deg, dec=v_dec * u.deg).galactic.b.deg
sel = (v_z > 0.02) & (v_z < 0.114) & (v_rad >= 12.0) & (np.abs(v_b) > 20.0)
ra, dec, zz = v_ra[sel], v_dec[sel], v_z[sel]
Rv = v_rad[sel] / H
Dc_cat = v_dc[sel] / H
theta = np.degrees(np.arctan2(Rv, Dc_cat / (1.0 + zz)))
absb = np.abs(v_b[sel])
N = int(sel.sum())

kmap_raw = hp.read_map(HERE / "data/planck_kappa_mv_512.fits", verbose=False)
kmap = hp.smoothing(kmap_raw, fwhm=np.deg2rad(0.5), verbose=False)
ALLVEC = np.array(hp.pix2vec(NSIDE, np.arange(hp.nside2npix(NSIDE))))


def measure_lb(lon, lat, th_):
    vec = hp.ang2vec(np.deg2rad(90.0 - lat), np.deg2rad(lon))
    pix = hp.query_disc(NSIDE, vec, np.deg2rad(2.0 * th_), inclusive=True)
    cosang = ALLVEC[0, pix] * vec[0] + ALLVEC[1, pix] * vec[1] + ALLVEC[2, pix] * vec[2]
    rr = np.degrees(np.arccos(np.clip(cosang, -1, 1))) / th_
    vals = kmap[pix]
    comp = float(vals[rr < 1.0].mean() - vals[(rr >= 1.4) & (rr < 1.8)].mean())
    prof = np.array([vals[(rr >= BINS[k]) & (rr < BINS[k + 1])].mean()
                     for k in range(8)])
    return comp, prof


# ============ 対照A v2（設計・シードは原スクリプトと同一） ============
rng = np.random.default_rng(20261115)
gal = np.loadtxt(HERE / "data/V2_nsa_v1_0_1_gal.txt", skiprows=1)
gra, gdec = gal[:, 1], gal[:, 2]
gvec = np.array(hp.ang2vec(np.deg2rad(90.0 - gdec), np.deg2rad(gra)))
gtree = cKDTree(gvec)

M = 2_000_000
u1, u2 = rng.random(M), rng.random(M)
pra = 360.0 * u1
pdec = np.degrees(np.arcsin(2.0 * u2 - 1.0))
pb = np.abs(SkyCoord(ra=pra * u.deg, dec=pdec * u.deg).galactic.b.deg)
keep = pb > 20.0
pra, pdec, pb = pra[keep], pdec[keep], pb[keep]
pvec = np.array(hp.ang2vec(np.deg2rad(90.0 - pdec), np.deg2rad(pra)))
d10, _ = gtree.query(pvec, k=10, workers=1)
keep2 = np.degrees(d10[:, -1]) < 0.75
pool_ra, pool_dec, pool_b = pra[keep2], pdec[keep2], pb[keep2]
pool_vec = pvec[keep2]
print(f"pool: {len(pool_ra)}", flush=True)
order = np.argsort(pool_b)
pool_ra, pool_dec, pool_b, pool_vec = pool_ra[order], pool_dec[order], pool_b[order], pool_vec[order]
use_count = np.zeros(len(pool_ra), dtype=int)

ctrl_ra = np.empty((NSTACK, N))
ctrl_dec = np.empty((NSTACK, N))
relax_log = []
MINSEP = np.sin(np.deg2rad(3.0) / 2.0) * 2.0
for s in range(NSTACK):
    targets = rng.permutation(absb)
    placed_vec = []
    slot_order = np.argsort([np.searchsorted(pool_b, t + 5.0) - np.searchsorted(pool_b, t - 5.0)
                             for t in targets])
    assign = np.empty(N, dtype=int)
    for i in slot_order:
        t = targets[i]
        lo = np.searchsorted(pool_b, t - 5.0)
        hi = np.searchsorted(pool_b, t + 5.0)
        cand = np.arange(lo, hi)
        cand = cand[use_count[cand] < 3]
        rng.shuffle(cand)
        chosen = -1
        for sep, tag in ((MINSEP, "3deg"), (MINSEP * 2 / 3, "2deg"), (MINSEP / 3, "1deg"), (0.0, "any")):
            for c in cand[:400]:
                if not placed_vec or np.min(np.linalg.norm(
                        np.array(placed_vec) - pool_vec[c], axis=1)) >= sep:
                    chosen = c
                    if tag != "3deg":
                        relax_log.append({"stack": s, "slot": int(i), "relaxed_to": tag})
                    break
            if chosen >= 0:
                break
        if chosen < 0:
            chosen = int(cand[0])
            relax_log.append({"stack": s, "slot": int(i), "relaxed_to": "forced"})
        assign[i] = chosen
        placed_vec.append(pool_vec[chosen])
        use_count[chosen] += 1
    ctrl_ra[s] = pool_ra[assign]
    ctrl_dec[s] = pool_dec[assign]
    if (s + 1) % 25 == 0:
        print(f"  draws {s + 1}/{NSTACK}", flush=True)

# 旧保存中心と一致するか（同一シード・同一設計の確認）
old = np.load(HERE / "kappa_stage2_controlA2.npz")
centres_identical = bool(np.array_equal(old["ctrl_ra"], ctrl_ra)
                         and np.array_equal(old["ctrl_dec"], ctrl_dec))
print(f"control centres identical to old run: {centres_identical}", flush=True)

# 測定は銀河座標へ変換してから
ctrl_gal = SkyCoord(ra=ctrl_ra.ravel() * u.deg,
                    dec=ctrl_dec.ravel() * u.deg).galactic
ctrl_l = ctrl_gal.l.deg.reshape(NSTACK, N)
ctrl_b = ctrl_gal.b.deg.reshape(NSTACK, N)
stack_comp = np.empty((NSTACK, N))
stack_prof = np.empty((NSTACK, N, 8))
for s in range(NSTACK):
    for i in range(N):
        c, p = measure_lb(ctrl_l[s, i], ctrl_b[s, i], theta[i])
        stack_comp[s, i] = c
        stack_prof[s, i] = p
    if (s + 1) % 25 == 0:
        print(f"  measured {s + 1}/{NSTACK}", flush=True)

np.savez(HERE / "kappa_stage2_controlA2_corrected.npz",
         stack_comp=stack_comp, stack_prof=stack_prof,
         ctrl_ra=ctrl_ra, ctrl_dec=ctrl_dec, ctrl_l=ctrl_l, ctrl_b=ctrl_b,
         theta=theta, zz=zz, Rv=Rv, absb=absb, bins=BINS)
stack_means = stack_comp.mean(axis=1)
slot_mean = stack_comp.mean(axis=0)
# 共分散 C（プロファイル8ビン、スタック平均ベクトルの共分散）
prof_means = stack_prof.mean(axis=1)
cov_C = np.cov(prof_means.T)
old_summary = json.loads((HERE / "kappa_stage2_controlA2.json").read_text())
summaryA = {
    "version": "A v2 corrected positions (centres converted to galactic l,b before measuring)",
    "centres_identical_to_old_run": centres_identical,
    "pool_size": int(len(pool_ra)),
    "n_relaxations": len(relax_log),
    "A_null_mean": float(stack_means.mean()),
    "A_null_se_stack": float(stack_means.std() / np.sqrt(NSTACK)),
    "A_null_se_slot_jackknife_proxy": float(slot_mean.std(ddof=1) / np.sqrt(N)),
    "A_stack_sigma": float(stack_means.std()),
    "profile_covariance_C": cov_C.tolist(),
    "old_wrong_position": {"A_null_mean": old_summary["A_null_mean"],
                           "A_stack_sigma": old_summary["A_stack_sigma"]},
}
(HERE / "kappa_stage2_controlA2_corrected.json").write_text(
    json.dumps(summaryA, indent=2))
print(json.dumps({k: v for k, v in summaryA.items()
                  if k != "profile_covariance_C"}, indent=2), flush=True)

# ============ 局所シフト対照（設計・シードは kappa_stage1b B と同一） ============
rng2 = np.random.default_rng(20261113)
# stage1b は B の前に A（単独注入）で rng を使っていない（決定的）ので、
# B の乱数列はシード直後から始まる。
cnt_map = np.zeros(hp.nside2npix(64))
gpix = hp.ang2pix(64, np.deg2rad(90.0 - gal[:, 2]), np.deg2rad(gal[:, 1]))
np.add.at(cnt_map, gpix, 1)


def in_footprint(ra_, dec_):
    pix = hp.query_disc(64, hp.ang2vec(np.deg2rad(90.0 - dec_), np.deg2rad(ra_)),
                        np.deg2rad(1.0), inclusive=True)
    return cnt_map[pix].sum() >= 5


base = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)
shift_means = []
shift_ns = []
for s in range(200):
    ok_l, ok_b, ok_th = [], [], []
    for i in range(N):
        for _try in range(10):
            pa = rng2.uniform(0, 360) * u.deg
            dist = rng2.uniform(2.0, 4.0) * theta[i] * u.deg
            p = base[i].directional_offset_by(pa, dist)
            if abs(p.galactic.b.deg) > 20 and in_footprint(p.ra.deg, p.dec.deg):
                ok_l.append(p.galactic.l.deg)
                ok_b.append(p.galactic.b.deg)
                ok_th.append(theta[i])
                break
    vals = [measure_lb(l_, b_, t_)[0] for l_, b_, t_ in zip(ok_l, ok_b, ok_th)]
    shift_means.append(float(np.mean(vals)))
    shift_ns.append(len(vals))
    if (s + 1) % 50 == 0:
        print(f"  shifted stacks {s + 1}/200", flush=True)
shift_means = np.array(shift_means)
old1b = json.loads((HERE / "kappa_stage1b_numbers.json").read_text())
summaryB = {
    "shifted_control_corrected": {
        "n_stacks": int(len(shift_means)),
        "mean": float(shift_means.mean()),
        "std": float(shift_means.std()),
        "n_per_stack_mean": float(np.mean(shift_ns)),
        "stack_means": shift_means.tolist(),
    },
    "old_wrong_position": old1b["shifted_control"],
}
(HERE / "kappa_stage1b_shifted_corrected.json").write_text(
    json.dumps(summaryB, indent=2))
print(json.dumps({k: (v if k == "old_wrong_position" else
                      {kk: vv for kk, vv in v.items() if kk != "stack_means"})
                  for k, v in summaryB.items()}, indent=2))

# N_req 再計算（3σ、μ_eff=1.12e-4、σ は正位置の対照スタック σ）
mu_eff = 1.12e-4
for name, sig in [("controlA2_corrected", summaryA["A_stack_sigma"]),
                  ("shifted_corrected", float(shift_means.std())),
                  ("old_random", 4.12e-4)]:
    n_req = N * (3.0 * sig / mu_eff) ** 2
    print(f"N_req(3sigma, {name}, sigma={sig:.3e}) = {n_req:.3e}")
print("done")
