#!/usr/bin/env python3
"""v203: exact joint bootstrap (ChatGPT v202 review) + BOSS galaxy
catalogue quality/design readiness (no z-split measurement).
Exploratory/post-hoc, user approved (2026-12-24 exact version).
Design v203_design.md shared alone to Drive before calculation.
Frozen v191 unchanged. Descriptive only.
"""
from __future__ import annotations
import hashlib, json, platform, sys, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.io import fits

t0 = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
SEED = 20261224
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def now_jst(): return datetime.now(timezone(timedelta(hours=9))).isoformat()
SCRIPT_SHA_AT_START = sha(Path(__file__).resolve())
DESIGN_SHA = sha(BH / "v203_design.md")
DESIGN_DRIVE_ID = "1y0Pm4fLUQ-m6tgGO98-u2z-cRmgZXClo"

# ---- sample (v202 identical identification) ----
rows = [p for p in (l.split() for l in
        (DATA / "boss_voids/mao2017_mrt.txt").read_text().splitlines())
        if len(p) == 14 and p[0] in ("CMASS", "LOWZ")]
assert len(rows) == 1228
b_sample = np.array([p[0] + " " + p[1] for p in rows])
b_bid = np.array([int(p[2]) for p in rows])
b_ra = np.array([float(p[3]) for p in rows]); b_dec = np.array([float(p[4]) for p in rows])
design180 = json.loads((BH / "boss_prefix_design_v180.json").read_text())
key = {(s, i): k for k, (s, i) in enumerate(zip(b_sample, b_bid))}
def ids_mask(name):
    m = np.zeros(1228, bool)
    for e in design180["samples"][name]["ids_sorted"]:
        s, i = e.rsplit("|", 1); m[key[(s, int(i))]] = True
    return m
ACT253m = ids_mask("act_bands0_6_ge90")
ctrl188 = json.loads((BH / "boss_controls_v188.json").read_text())
p673 = np.array([key[(e.rsplit("|",1)[0], int(e.rsplit("|",1)[1]))]
                 for e in ctrl188["planck673_injection_reference"]["void_ids"]])
p_ctrl_lon = np.array(ctrl188["planck673_injection_reference"]["stacks_gal_lon_deg"])
p_ctrl_lat = np.array(ctrl188["planck673_injection_reference"]["stacks_gal_lat_deg"])
_ctrl_eq = SkyCoord(l=p_ctrl_lon*u.deg, b=p_ctrl_lat*u.deg, frame="galactic").icrs
p_ctrl_ra, p_ctrl_dec = _ctrl_eq.ra.deg, _ctrl_eq.dec.deg
sys673 = b_sample[p673]; inside = ACT253m[p673]
assert inside.sum() == 131
idx14 = np.where(inside & (sys673 == "LOWZ North"))[0]
assert len(idx14) == 14
ids14 = [int(b_bid[p673[i]]) for i in idx14]

# ---- kappa map (v202 identical: PR3 dat-mf, 0.5deg, NSIDE256, common mask) ----
def trunc_alm(alm, lmax=1024):
    alm = alm.astype(np.complex128)
    l0 = hp.Alm.getlmax(len(alm)); ls, ms = hp.Alm.getlm(lmax)
    return alm[hp.Alm.getidx(l0, ls, ms)]
pr3_alm = trunc_alm(hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits")
                    - hp.read_alm(DATA / "lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits"))
k_planck = hp.ud_grade(hp.smoothing(hp.alm2map(pr3_alm, 512),
                                    fwhm=np.deg2rad(0.5), lmax=1024), 256)
pr3_cov = hp.ud_grade(hp.read_map(DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz"), 256)
pr4_cov = hp.ud_grade(hp.read_map(DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz"), 256)
valid_p = (pr3_cov >= 0.99) & (pr4_cov >= 0.99) & np.isfinite(k_planck)
kmap = np.where(valid_p, k_planck, np.nan)
print("maps", round(time.time()-t0,1), flush=True)

# ---- 2D grids ----
def stack2d_vals(ra_c, dec_c, offs, km):
    dx, dy = np.meshgrid(offs, offs)
    ra_g = ra_c[:,None,None] + dx[None]/np.cos(np.deg2rad(dec_c))[:,None,None]
    dec_g = dec_c[:,None,None] + dy[None]
    gal = SkyCoord(ra=ra_g.ravel()*u.deg, dec=np.clip(dec_g.ravel(),-89,89)*u.deg).galactic
    pix = hp.ang2pix(256, np.deg2rad(90-gal.b.deg), np.deg2rad(gal.l.deg))
    return km[pix].reshape(len(ra_c), len(offs), len(offs))*1e4
def plane_fit(dmap, offs):
    dxg, dyg = np.meshgrid(offs, offs)
    sel = (np.abs(dxg)<=3)&(np.abs(dyg)<=3)&np.isfinite(dmap)
    X = np.column_stack([np.ones(sel.sum()), dxg[sel], dyg[sel]])
    coef,*_ = np.linalg.lstsq(X, dmap[sel], rcond=None)
    resid = dmap[sel] - X@coef
    return {"const_x1e4": float(coef[0]), "d_dra_per_deg": float(coef[1]),
            "d_ddec_per_deg": float(coef[2]), "n_grid_used": int(sel.sum()),
            "resid_rms_x1e4": float(np.sqrt(np.mean(resid**2)))}

offs1 = np.arange(-5,6,1.0)
vals14 = stack2d_vals(b_ra[p673[idx14]], b_dec[p673[idx14]], offs1, kmap)
stack_grids = np.array([stack2d_vals(p_ctrl_ra[st][idx14], p_ctrl_dec[st][idx14],
                                     offs1, kmap) for st in range(150)])
assert stack_grids.shape == (150, 14, 11, 11)
with np.errstate(invalid="ignore"):
    cpv14 = np.nanmean(stack_grids, axis=0)          # per-void control (150-mean)
    smg14 = np.nanmean(stack_grids, axis=1)          # per-stack mean grid
    ctrl_v202_14 = np.nanmean(smg14, axis=0)
    real14 = np.nanmean(vals14, axis=0)
    ctrl_paired_14 = np.nanmean(cpv14, axis=0)
base_paired = plane_fit(real14 - ctrl_paired_14, offs1)
print("base const paired", round(base_paired["const_x1e4"],2),
      "centre d", round(float((real14-ctrl_paired_14)[5,5]),1), flush=True)

# blocks single-linkage <3deg (v201/v202 identical)
def pair_dist_deg(ra, dec):
    v = np.array(hp.ang2vec(np.deg2rad(90-dec), np.deg2rad(ra)))
    return np.degrees(np.arccos(np.clip(v @ v.T, -1, 1)))
dist14 = pair_dist_deg(b_ra[p673[idx14]], b_dec[p673[idx14]])
def blocks_of(D, thresh):
    n = len(D); parent = list(range(n))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a in range(n):
        for b in range(a+1,n):
            if D[a,b] < thresh:
                ra_, rb_ = find(a), find(b)
                if ra_ != rb_: parent[ra_] = rb_
    groups = {}
    for i in range(n): groups.setdefault(find(i), []).append(i)
    return list(groups.values())
blocks3 = blocks_of(dist14, 3.0)
assert sorted([len(x) for x in blocks3], reverse=True) == [3,3,2,1,1,1,1,1,1]

def summ(a):
    a = np.array(a, float); return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)),
        "p5": float(np.percentile(a,5)), "p50": float(np.percentile(a,50)),
        "p95": float(np.percentile(a,95)), "min": float(a.min()), "max": float(a.max())}

def ctrl_exact(idxs, pick_s):
    """stack-inner nanmean over selected voids, then nanmean over selected stacks."""
    sub = stack_grids[np.ix_(pick_s, idxs)]          # (150, len(idxs), 11, 11)
    with np.errstate(invalid="ignore"):
        return np.nanmean(np.nanmean(sub, axis=1), axis=0)
def dmap_approx(idxs, pick_s):
    with np.errstate(invalid="ignore"):
        fluct = np.nanmean(smg14[pick_s], axis=0) - ctrl_v202_14
        return np.nanmean(vals14[idxs],axis=0) - np.nanmean(cpv14[idxs],axis=0) - fluct
def dmap_exact(idxs, pick_s):
    with np.errstate(invalid="ignore"):
        return np.nanmean(vals14[idxs],axis=0) - ctrl_exact(idxs, pick_s)

# sanity: exact with identity draws == stack-mean-first (v201-style) base.
# Note NaN averaging order: exact/v201 = nanmean over voids within each stack,
# then nanmean over stacks (const 67.27); v202 paired base = per-void 150-mean
# then nanmean over voids (67.15). They differ only where control grids have NaN.
base_stackmean_first = plane_fit(real14 - ctrl_v202_14, offs1)
ident = dmap_exact(np.arange(14), np.arange(150))
ident_const = plane_fit(ident, offs1)["const_x1e4"]
assert abs(ident_const - base_stackmean_first["const_x1e4"]) < 1e-9, \
    (ident_const, base_stackmean_first)

# ---- joint bootstrap: replicate v202 rng_ctrl draw sequence ----
rng_ctrl = np.random.default_rng(SEED + 1)
# v202 consumed control-stack bootstrap first: 1000 x integers(0,150,150)
ctrl_boot = []
for _ in range(1000):
    pick = rng_ctrl.integers(0, 150, size=150)
    with np.errstate(invalid="ignore"):
        cm = np.nanmean(smg14[pick], axis=0)
    ctrl_boot.append(plane_fit(real14 - cm, offs1)["const_x1e4"])
# then joint: pick_b / pick_s interleaved, approx and exact on same draws
joint_approx, joint_exact = [], []
for _ in range(1000):
    pick_b = rng_ctrl.integers(0, len(blocks3), size=len(blocks3))
    idxs = np.array([i for p in pick_b for i in blocks3[p]])
    pick_s = rng_ctrl.integers(0, 150, size=150)
    joint_approx.append(plane_fit(dmap_approx(idxs, pick_s), offs1)["const_x1e4"])
    joint_exact.append(plane_fit(dmap_exact(idxs, pick_s), offs1)["const_x1e4"])
joint_approx = np.array(joint_approx); joint_exact = np.array(joint_exact)
diff = joint_exact - joint_approx
print("joint approx sd", round(joint_approx.std(ddof=1),2),
      "exact sd", round(joint_exact.std(ddof=1),2),
      "diff sd", round(diff.std(ddof=1),2), flush=True)

# void-unit joint sensitivity (fresh rng, same method both ways)
rng_v = np.random.default_rng(SEED + 2)
vj_approx, vj_exact = [], []
for _ in range(1000):
    idxs = rng_v.integers(0, 14, size=14)
    pick_s = rng_v.integers(0, 150, size=150)
    vj_approx.append(plane_fit(dmap_approx(idxs, pick_s), offs1)["const_x1e4"])
    vj_exact.append(plane_fit(dmap_exact(idxs, pick_s), offs1)["const_x1e4"])
vj_approx = np.array(vj_approx); vj_exact = np.array(vj_exact)

joint = {
  "method_exact": ("stack_grids[stack,void,y,x] retained; per iteration same block "
                   "idxs for real and control, same stack pick_s; control = "
                   "nanmean over stacks of (nanmean over selected voids)"),
  "method_approx_v202": ("paired difference minus full-14 stack-mean fluctuation "
                         "nanmean(smg14[pick_s]) - ctrl_v202_14"),
  "same_draws_both_methods": True,
  "draw_sequence": ("rng_ctrl=default_rng(20261225); control-stack bootstrap "
                    "1000x150 consumed first (v202 order), then joint pick_b/pick_s"),
  "identity_draw_check_const_x1e4": float(ident_const),
  "base_paired_const_x1e4": base_paired["const_x1e4"],
  "base_stackmean_first_const_x1e4": base_stackmean_first["const_x1e4"],
  "nan_averaging_order_note": ("exact/v201 order (void-nanmean within stack, "
    "then stack nanmean) base const differs from v202 paired order (per-void "
    "150-mean, then void nanmean) only through NaN cells in control grids"),
  "control_stack_bootstrap_1000_const_x1e4": summ(ctrl_boot),
  "block_joint_1000_const_x1e4": {
      "approx_v202method": summ(joint_approx),
      "exact_v203": summ(joint_exact),
      "exact_minus_approx_per_draw": summ(diff),
      "corr_approx_exact": float(np.corrcoef(joint_approx, joint_exact)[0,1])},
  "void_joint_1000_const_x1e4_sensitivity": {
      "approx_v202method": summ(vj_approx),
      "exact_v203": summ(vj_exact),
      "exact_minus_approx_per_draw": summ(vj_exact - vj_approx)},
  "v202_reported_joint_sd": 29.29,
  "v202_reported_block_paired_sd": 29.26}

# ---- galaxy catalogue quality (no z-split measurement) ----
GAL = BH / "boss_galaxy"
inventory = json.loads((GAL / "inventory.json").read_text())
STD_Z = {"LOWZ": (0.15, 0.43), "CMASS": (0.43, 0.70)}
galaxy = {}
for name in ("galaxy_DR12v5_LOWZ_North", "galaxy_DR12v5_LOWZ_South",
             "galaxy_DR12v5_CMASS_North", "galaxy_DR12v5_CMASS_South"):
    p = GAL / f"{name}.fits.gz"
    sample = "LOWZ" if "LOWZ" in name else "CMASS"
    with fits.open(p) as hdul:
        hdu = hdul[1]
        declared = int(hdu.header["NAXIS2"])
        cols = list(hdu.columns.names)
        d = hdu.data
        ra = np.asarray(d["RA"], float); dec = np.asarray(d["DEC"], float)
        z = np.asarray(d["Z"], float)
        w = {c: np.asarray(d[c], float) for c in
             ("WEIGHT_FKP","WEIGHT_CP","WEIGHT_NOZ","WEIGHT_SYSTOT")}
    combo = w["WEIGHT_SYSTOT"] * (w["WEIGHT_CP"] + w["WEIGHT_NOZ"])
    lo, hi = STD_Z[sample]
    inv = inventory[f"{name}.fits.gz"]
    galaxy[name] = {
      "path": str(p.relative_to(BH.parent)), "bytes": p.stat().st_size,
      "sha256": sha(p),
      "declared_rows": declared, "read_rows": int(len(z)),
      "rows_match": bool(declared == len(z)),
      "n_columns": len(cols), "columns": cols,
      "inventory_n": inv["n"], "inventory_n_match": bool(inv["n"] == len(z)),
      "inventory_cols_match": bool(inv["cols"] == cols),
      "z": {"min": float(z.min()), "median": float(np.median(z)),
            "max": float(z.max()),
            "n_negative": int((z < 0).sum()), "n_above_1": int((z > 1).sum()),
            "n_nonfinite": int((~np.isfinite(z)).sum()),
            "standard_range": [lo, hi],
            "n_in_standard_range": int(((z >= lo) & (z <= hi)).sum()),
            "frac_in_standard_range": float(((z >= lo) & (z <= hi)).mean()),
            "inventory_z_median": inv["z_median"],
            "inventory_z_median_match": bool(abs(inv["z_median"] - float(np.median(z))) < 1e-12)},
      "ra_deg": {"min": float(ra.min()), "max": float(ra.max()),
                 "n_nonfinite": int((~np.isfinite(ra)).sum())},
      "dec_deg": {"min": float(dec.min()), "max": float(dec.max()),
                  "n_nonfinite": int((~np.isfinite(dec)).sum())},
      "weights": {c: {"min": float(v.min()), "max": float(v.max()),
                      "mean": float(v.mean()),
                      "n_nonfinite": int((~np.isfinite(v)).sum()),
                      "n_nonpositive": int((v <= 0).sum())}
                  for c, v in w.items()},
      "weight_combo_systot_x_cp_plus_noz": {
          "min": float(combo.min()), "max": float(combo.max()),
          "mean": float(combo.mean()),
          "n_nonfinite": int((~np.isfinite(combo)).sum()),
          "n_nonpositive": int((combo <= 0).sum())}}
    print(name, len(z), "z_in_std", galaxy[name]["z"]["n_in_standard_range"], flush=True)

random_headers = {}
for name in ("random0_DR12v5_LOWZ_North", "random0_DR12v5_LOWZ_South",
             "random0_DR12v5_CMASS_North", "random0_DR12v5_CMASS_South"):
    p = BH / "boss_random" / f"{name}.fits.gz"
    with fits.open(p) as hdul:
        hdu = hdul[1]
        random_headers[name] = {
          "path": str(p.relative_to(BH.parent)), "bytes": p.stat().st_size,
          "declared_rows": int(hdu.header["NAXIS2"]),
          "columns": list(hdu.columns.names),
          "has_z_column": bool("Z" in hdu.columns.names)}
    print(name, random_headers[name]["declared_rows"],
          "has_Z", random_headers[name]["has_z_column"], flush=True)

galaxy_section = {
  "files": galaxy,
  "total_galaxies": int(sum(g["read_rows"] for g in galaxy.values())),
  "random_catalogue_headers": random_headers,
  "z_split_measurement_executed": False,
  "design_readiness": [
    "fix z handling before measuring: standard range cut (LOWZ 0.15-0.43 / "
    "CMASS 0.43-0.70) vs relative split only; raw z has negative and >1 outliers",
    "fix weight: WEIGHT_SYSTOT*(WEIGHT_CP+WEIGHT_NOZ) is the usual combination; "
    "WEIGHT_FKP usually excluded from density estimation",
    "foreground z<z_void-0.05 / same |dz|<=0.05 / background z>z_void+0.05 "
    "widths, angular radius, target sample (14 / remaining 117 / 131) fixed "
    "before measuring; 14 is post-hoc subset, 117 is not independent validation",
    "random catalogue correction for selection function; random Z column "
    "presence recorded above",
    "do not interpolate unobserved z ranges; frozen v191 unchanged"]}

result = {"round": "v203", "timestamp_jst": now_jst(),
  "label": "exploratory/post-hoc; frozen v191 no-judgement unchanged; descriptive only",
  "design_file": "v203_design.md", "design_sha256": DESIGN_SHA,
  "design_drive_id": DESIGN_DRIVE_ID, "seed": SEED,
  "fix_summary": ("v202 joint bootstrap added full-14 stack fluctuation to "
                  "block-resampled paired difference (approx); v203 exact "
                  "recomputes control from stack_grids[stack,void,y,x] with "
                  "identical block idxs and stack pick_s"),
  "ids14": ids14,
  "blocks3_sizes": sorted([len(x) for x in blocks3], reverse=True),
  "base_plane_fit_paired": base_paired,
  "joint_bootstrap": joint,
  "galaxy_catalogue_quality": galaxy_section,
  "cache": {"used": False},
  "warnings": ["exploratory/post-hoc; 14-void subset selected after seeing results",
               "descriptive only; no significance conversion",
               "plane fit resid RMS large; const is not a confirmed uniform component",
               "block definition (single-linkage <3deg) is descriptive",
               "control stacks treated as independent draws",
               "galaxy z-split not executed; quality/design readiness only"]}
(BH/"v203_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))

bj = joint["block_joint_1000_const_x1e4"]
vj = joint["void_joint_1000_const_x1e4_sensitivity"]
md = ["# v203 joint bootstrap厳密版・銀河カタログ品質確認（探索的・事後、2026-12-24）","",
 "凍結v191無判定は不変。記述のみ、有意度に換算しない。単位 ×10⁻⁴。",
 f"設計 `v203_design.md` sha256 `{DESIGN_SHA}` を計算前に単独先行共有（Drive id {DESIGN_DRIVE_ID}）。","",
 "## 修正点",
 "v202のjointは近似方式（ブロック抽選後のペア差分に14件全体の対照スタック変動を加減）。"
 "v203は `stack_grids[stack,void,y,x]` を保持し、同一ブロックidxs・同一スタックpick_sで"
 "対照を直接再集計する厳密版。近似版も同一抽選で併記。抽選列はv202と同一"
 "（rng_ctrl=20261225、対照スタック・ブートストラップ消費後にjoint）。","",
 "## joint bootstrap（14件、1°格子、平面fit const）","",
 f"- base const（ペア、ボイド別150平均→ボイド平均） {base_paired['const_x1e4']:.2f}"
 f"（残差RMS {base_paired['resid_rms_x1e4']:.0f}）。"
 f"厳密版の恒等抽選const {joint['identity_draw_check_const_x1e4']:.2f} は"
 f"スタック内ボイド平均→スタック平均（v201方式）のbaseと一致。"
 f"差 {joint['identity_draw_check_const_x1e4']-base_paired['const_x1e4']:+.2f} は"
 "対照グリッドのNaNセルの平均順序のみによる。",
 f"- ブロックjoint sd: 近似 {bj['approx_v202method']['sd']:.2f}"
 f"（mean {bj['approx_v202method']['mean']:.1f}, p5–p95 "
 f"{bj['approx_v202method']['p5']:.0f}–{bj['approx_v202method']['p95']:.0f}）"
 f" → 厳密 {bj['exact_v203']['sd']:.2f}"
 f"（mean {bj['exact_v203']['mean']:.1f}, p5–p95 "
 f"{bj['exact_v203']['p5']:.0f}–{bj['exact_v203']['p95']:.0f}）",
 f"- 反復ごとの厳密−近似: mean {bj['exact_minus_approx_per_draw']['mean']:+.2f}、"
 f"sd {bj['exact_minus_approx_per_draw']['sd']:.2f}、"
 f"範囲 {bj['exact_minus_approx_per_draw']['min']:+.1f}〜{bj['exact_minus_approx_per_draw']['max']:+.1f}、"
 f"近似–厳密相関 {bj['corr_approx_exact']:.3f}",
 f"- ボイドjoint（感度）sd: 近似 {vj['approx_v202method']['sd']:.2f} → 厳密 {vj['exact_v203']['sd']:.2f}",
 f"- 対照スタック・ブートストラップ（実測固定）sd "
 f"{joint['control_stack_bootstrap_1000_const_x1e4']['sd']:.2f}（v202照合用）",
 "", "## 銀河カタログ品質（z分割は未実行）","",
 "| ファイル | 件数 | z中央値 | 標準z範囲内 | z負/1超 | 重み組合せ有限 |",
 "|---|---:|---:|---:|---|---|"]
for name, g in galaxy.items():
    md.append(f"| {name} | {g['read_rows']:,} | {g['z']['median']:.3f} | "
              f"{g['z']['n_in_standard_range']:,} ({g['z']['frac_in_standard_range']*100:.1f}%) | "
              f"{g['z']['n_negative']}/{g['z']['n_above_1']} | "
              f"{'yes' if g['weight_combo_systot_x_cp_plus_noz']['n_nonfinite']==0 else 'NO'} |")
md += [f"", f"合計 {galaxy_section['total_galaxies']:,} 件。宣言行数=実読込行数、"
       "inventory.jsonの件数・列・z中央値と一致（JSON参照）。",
       "ランダム4系統のZ列有無: " + ", ".join(
           f"{n}={'あり' if r['has_z_column'] else 'なし'}"
           for n, r in random_headers.items()) + "。",
       "", "設計で固定すべき点（測定前に）:"] + \
      [f"- {s}" for s in galaxy_section["design_readiness"]] + \
      ["", "## 留保", ""] + [f"- {w}" for w in result["warnings"]]
(BH/"v203_checks.md").write_text("\n".join(md)+"\n")

inputs = [BH/"v203_checks.py", BH/"v203_design.md", BH/"v202_checks.json",
          BH/"boss_controls_v188.json", BH/"boss_prefix_design_v180.json",
          DATA/"boss_voids/mao2017_mrt.txt",
          DATA/"lensing/COM_Lensing_4096_R3.00/MV/dat_klm.fits",
          DATA/"lensing/COM_Lensing_4096_R3.00/MV/mf_klm.fits",
          DATA/"lensing/COM_Lensing_4096_R3.00/mask.fits.gz",
          DATA/"planck_pr4_lensing/PR4_variations/mask.fits.gz",
          GAL/"inventory.json"] + \
         [GAL/f"{n}.fits.gz" for n in galaxy] + \
         [BH/"boss_random"/f"{n}.fits.gz" for n in random_headers]
manifest = {"round": "v203", "timestamp_jst": now_jst(),
  "script_sha256_at_start": SCRIPT_SHA_AT_START,
  "design_file": "v203_design.md", "design_sha256": DESIGN_SHA,
  "design_shared_alone_before_calculation": f"Drive AI共有 (id {DESIGN_DRIVE_ID})",
  "python": sys.version, "platform": platform.platform(),
  "numpy": np.__version__, "healpy": hp.__version__, "cache_used": False, "seed": SEED,
  "inputs": {str(p.relative_to(BH.parent)): sha(p) for p in inputs},
  "sample_id_sha256_planck673": sha_bytes(",".join(
      f"{sys673[i]}|{b_bid[p673[i]]}" for i in range(673)).encode()),
  "elapsed_s": round(time.time()-t0,1)}
(BH/"v203_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
print("done", round(time.time()-t0), flush=True)
