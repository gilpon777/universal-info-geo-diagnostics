"""ChatGPT v121–v122 査読への対応（2026-12-11）。

1. 対照A v2 の離隔条件緩和806件の内訳と感度:
   同一シードで抽選フェーズだけ再実行して relax_log を復元し、
   保存済み stack_comp（正位置）で緩和スロット除外時の
   平均・σ・共分散C の変化を測る。
2. ΛCDM ISW 期待値の境界条件修正:
   経験プロファイルの体積積分はゼロでない（未補償成分）ため、
   Φ(3Rv)=0 は不当。外側に Φ(r) = -I/r（I = ∫src r²dr）の
   解析的尾を接続し、視線積分も拡張する。積分範囲 3/4/5 Rv の
   収束、補償プロファイル版、bias=1/1.5/2.0 を全て保存する。
公式は formula_sources.md の ISW 行（2026-12-11）。
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.spatial import cKDTree
import healpy as hp

HERE = Path(__file__).parent
VV = HERE.parent / "info_geo_diag/void_validation"
DATA = VV / "data"
H, OM = 0.674, 0.315
C_KMS = 299792.458

vraw = np.loadtxt(str(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat"), skiprows=1)
v_xyz, v_z = vraw[:, 0:3], vraw[:, 3]
v_ra, v_dec, v_rad = vraw[:, 4], vraw[:, 5], vraw[:, 6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_b = SkyCoord(ra=v_ra * u.deg, dec=v_dec * u.deg).galactic.b.deg
sel = (v_z > 0.02) & (v_z < 0.114) & (v_rad >= 12.0) & (np.abs(v_b) > 20.0)
ra, dec, z = v_ra[sel], v_dec[sel], v_z[sel]
Rv = v_rad[sel] / H
Dc = v_dc[sel] / H
theta = np.degrees(np.arctan2(Rv, Dc / (1.0 + z)))
absb = np.abs(v_b[sel])
N = int(sel.sum())
NSTACK = 200

# ---- 1. 緩和内訳（抽選フェーズ再実行、同一シード） ----
rng = np.random.default_rng(20261115)
gal = np.loadtxt(str(DATA / "V2_nsa_v1_0_1_gal.txt"), skiprows=1)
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
order = np.argsort(pool_b)
pool_ra, pool_dec, pool_b, pool_vec = (pool_ra[order], pool_dec[order],
                                       pool_b[order], pool_vec[order])
use_count = np.zeros(len(pool_ra), dtype=int)
relax_log = []
MINSEP = np.sin(np.deg2rad(3.0) / 2.0) * 2.0
for s in range(NSTACK):
    targets = rng.permutation(absb)
    placed_vec = []
    slot_order = np.argsort([np.searchsorted(pool_b, t + 5.0)
                             - np.searchsorted(pool_b, t - 5.0) for t in targets])
    for i in slot_order:
        t = targets[i]
        lo = np.searchsorted(pool_b, t - 5.0)
        hi = np.searchsorted(pool_b, t + 5.0)
        cand = np.arange(lo, hi)
        cand = cand[use_count[cand] < 3]
        rng.shuffle(cand)
        chosen = -1
        for sep, tag in ((MINSEP, "3deg"), (MINSEP * 2 / 3, "2deg"),
                         (MINSEP / 3, "1deg"), (0.0, "any")):
            for c in cand[:400]:
                if not placed_vec or np.min(np.linalg.norm(
                        np.array(placed_vec) - pool_vec[c], axis=1)) >= sep:
                    chosen = c
                    if tag != "3deg":
                        relax_log.append({"stack": s, "slot": int(i),
                                          "relaxed_to": tag})
                    break
            if chosen >= 0:
                break
        if chosen < 0:
            chosen = int(cand[0])
            relax_log.append({"stack": s, "slot": int(i),
                              "relaxed_to": "forced"})
        placed_vec.append(pool_vec[chosen])
        use_count[chosen] += 1
breakdown = dict(Counter(r["relaxed_to"] for r in relax_log))
print(f"relaxations total {len(relax_log)} breakdown {breakdown}", flush=True)

saved = np.load(VV / "kappa_stage2_controlA2_corrected.npz")
stack_comp, stack_prof = saved["stack_comp"], saved["stack_prof"]
relaxed_mask = np.zeros((NSTACK, N), dtype=bool)
for r in relax_log:
    relaxed_mask[r["stack"], r["slot"]] = True


def ctrl_stats(comp, prof, mask=None):
    if mask is None:
        means = comp.mean(axis=1)
        prof_means = prof.mean(axis=1)
    else:
        means = np.array([comp[s][~mask[s]].mean() for s in range(NSTACK)])
        prof_means = np.array([prof[s][~mask[s]].mean(axis=0)
                               for s in range(NSTACK)])
    cov = np.cov(prof_means.T)
    return {"null_mean": float(means.mean()),
            "stack_sigma": float(means.std()),
            "cov_C_trace": float(np.trace(cov)),
            "cov_C": cov.tolist()}


full = ctrl_stats(stack_comp, stack_prof)
excl = ctrl_stats(stack_comp, stack_prof, relaxed_mask)
print(f"full: mean {full['null_mean']:.4e} sigma {full['stack_sigma']:.4e}")
print(f"excl relaxed: mean {excl['null_mean']:.4e} "
      f"sigma {excl['stack_sigma']:.4e}")

# ---- 2. ISW 境界条件修正 ----
PROF_R = np.array([0.0, 0.5, 0.8, 0.95, 1.07, 1.25, 1.6, 2.0])
PROF_G = np.array([0.007, 0.05, 0.25, 0.70, 1.55, 1.15, 1.02, 1.00])
H0 = 100.0 * H
T_CMB = 2.7255e6
XS = np.linspace(0.0, 2.0, 201)

# プロファイル体積積分（x=r/Rv 単位、∫δ x² dx）
xg = np.linspace(0, 2.0, 20001)
dg = np.interp(xg, PROF_R, PROF_G - 1.0)
vol = float(np.trapezoid(dg * xg**2, xg))
vol_neg = float(np.trapezoid(np.minimum(dg, 0) * xg**2, xg))
vol_pos = float(np.trapezoid(np.maximum(dg, 0) * xg**2, xg))
print(f"profile volume integral: total {vol:.4f} neg {vol_neg:.4f} "
      f"pos {vol_pos:.4f}")


def isw_comp_uK(Rv_Mpc, z_l, bias=1.0, rmax_mult=3.0, tail=True,
                compensated=False):
    r = np.linspace(0.0, rmax_mult * Rv_Mpc, 2001)
    delta = np.interp(r / Rv_Mpc, PROF_R, (PROF_G - 1.0) / bias,
                      left=(PROF_G[0] - 1.0) / bias, right=0.0)
    if compensated:
        # 2Rv 以内に一様オフセットを引いて体積積分ゼロにする
        inside = r <= 2.0 * Rv_Mpc
        offset = (np.trapezoid(delta[inside] * r[inside]**2, r[inside])
                  / np.trapezoid(r[inside]**2, r[inside]))
        delta = delta.copy()
        delta[inside] -= offset
    src = 1.5 * H0**2 * OM * (1.0 + z_l) * delta
    integ = np.concatenate([[0.0], np.cumsum(
        0.5 * (src[1:] * r[1:]**2 + src[:-1] * r[:-1]**2) * np.diff(r))])
    dphi = np.zeros_like(r)
    dphi[1:] = integ[1:] / r[1:]**2
    phi = -np.concatenate([np.cumsum(
        0.5 * (dphi[::-1][1:] + dphi[::-1][:-1]) * np.diff(r)), [0.0]])[::-1]
    I_total = integ[-1]
    if tail:
        # Φ(rmax) = -I/rmax を接続（定数シフト）
        phi = phi - I_total / r[-1]
    Ez = np.sqrt(OM * (1 + z_l)**3 + (1 - OM))
    Om_z = OM * (1 + z_l)**3 / Ez**2
    f = Om_z**0.55
    phidot_over_phi = H0 * Ez * (f - 1.0)
    a = 1.0 / (1.0 + z_l)
    smax = 10.0 * Rv_Mpc if tail else rmax_mult * Rv_Mpc
    s = np.linspace(-smax, smax, 4001)
    prof_T = []
    for x in XS:
        rr_ = np.sqrt(s**2 + (x * Rv_Mpc)**2)
        phi_los = np.interp(rr_, r, phi, right=0.0)
        if tail:
            outside = rr_ > r[-1]
            phi_los = np.where(outside, -I_total / np.maximum(rr_, 1e-9),
                               phi_los)
        integral = np.trapezoid(phi_los, s)
        prof_T.append((2.0 / C_KMS**2) * phidot_over_phi * a / C_KMS
                      * integral * T_CMB)
    prof_T = np.array(prof_T)
    m_in = XS <= 1.0
    m_an = (XS >= 1.4) & (XS <= 1.8)
    return float(np.trapezoid(prof_T[m_in] * 2 * XS[m_in], XS[m_in])
                 - np.trapezoid(prof_T[m_an] * 2 * XS[m_an], XS[m_an])
                 / (1.8**2 - 1.4**2))


variants = {}
for name, kw in [
        ("old_no_tail_3Rv", dict(rmax_mult=3.0, tail=False)),
        ("tail_3Rv", dict(rmax_mult=3.0, tail=True)),
        ("tail_4Rv", dict(rmax_mult=4.0, tail=True)),
        ("tail_5Rv", dict(rmax_mult=5.0, tail=True)),
        ("compensated_tail_3Rv", dict(rmax_mult=3.0, tail=True,
                                      compensated=True))]:
    for bias in (1.0, 1.5, 2.0):
        vals = np.array([isw_comp_uK(Rv[i], z[i], bias=bias, **kw)
                         for i in range(N)])
        variants[f"{name}_bias{bias}"] = {
            "mean_uK": float(vals.mean()),
            "median_uK": float(np.median(vals))}
        print(f"{name} bias={bias}: mean {vals.mean():.4f} "
              f"median {np.median(vals):.4f}", flush=True)

out = {
    "controlA_relaxations": {"total": len(relax_log),
                             "breakdown": breakdown,
                             "full": full,
                             "excluding_relaxed_slots": excl},
    "profile_volume_integral": {"total": vol, "negative": vol_neg,
                                "positive": vol_pos},
    "isw_expected_variants": variants,
}
(HERE / "v123_chatgpt_response.json").write_text(json.dumps(out, indent=2))
print("saved v123_chatgpt_response.json")
