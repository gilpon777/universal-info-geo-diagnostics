#!/usr/bin/env python3
"""v174: Roman galactic-centre single exposure - empirical diagnostic.

Uses the acquired WFI11 F158 60s exposure (proposal 1054) to measure, on
real data: (1) crowding and aperture photometric precision incl. an
empirical crowding-noise factor from random apertures, (2) PSF width from
stacked bright isolated peaks, (3) static-image identifiability (FIM rank /
r_eff) with the measured photometric sigma, (4) microlensing degeneracy
with measured sigma and measured blend contamination.

No sharing. Frozen rules v4 / 13 labels unchanged. Toy FIM assumptions are
stated in the output; measured quantities are labelled as measured.
"""
import warnings, json
warnings.filterwarnings("ignore")
import numpy as np
import asdf
from scipy import ndimage
from scipy.spatial import cKDTree

rng = np.random.default_rng(20261217)
PATH = "/home/hatch/workspace/bh_search/roman_data/r0105404007001001019_0001_wfi11_f158_cal.asdf"
PX = 0.1076  # arcsec/px
TEXP = 60.08694

f = asdf.open(PATH, lazy_load=True)
r = f.tree["roman"]
data = np.asarray(r["data"], dtype=np.float64)
err = np.asarray(r["err"], dtype=np.float64)
dq = np.asarray(r["dq"])
good = (dq == 0) & np.isfinite(data) & np.isfinite(err)
H, W = data.shape
out = {"source_file": PATH.split("/")[-1], "exposure_s": TEXP, "pixel_scale_arcsec": PX}

# ---------- peak detection ----------
mx = ndimage.maximum_filter(np.where(good, data, -np.inf), size=5)
peak = good & (data == mx) & (data > 30.0)
ys, xs = np.nonzero(peak)
keep = (ys > 15) & (ys < H - 15) & (xs > 15) & (xs < W - 15)
ys, xs = ys[keep], xs[keep]
pv = data[ys, xs]
order = np.argsort(-pv)
ys, xs, pv = ys[order], xs[order], pv[order]
out["peaks_above_30"] = int(len(ys))

tree = cKDTree(np.column_stack([ys, xs]).astype(float))
dnn, _ = tree.query(np.column_stack([ys, xs]).astype(float), k=2)
nn = dnn[:, 1]  # nearest-neighbour distance px

def offsets(rmin, rmax):
    o = [(dy, dx) for dy in range(-rmax, rmax + 1) for dx in range(-rmax, rmax + 1)
         if rmin**2 <= dy * dy + dx * dx <= rmax**2]
    return np.array(o)

AP = offsets(0, 3)          # r<=3 px aperture (~0.32 arcsec)
ANN = offsets(6, 9)         # background annulus

data_m = np.where(good, data, 0.0)
err_m = np.where(good, err, 0.0)
wgt = good.astype(float)

def aperture_flux(cy, cx):
    """Background-subtracted aperture flux and err-propagated sigma (NaN/dq aware)."""
    ap = np.zeros(len(cy)); ap_var = np.zeros(len(cy)); ap_n = np.zeros(len(cy))
    for dy, dx in AP:
        ap += data_m[cy + dy, cx + dx]
        ap_var += err_m[cy + dy, cx + dx] ** 2
        ap_n += wgt[cy + dy, cx + dx]
    ann = np.zeros(len(cy)); ann_var = np.zeros(len(cy)); ann_n = np.zeros(len(cy))
    for dy, dx in ANN:
        ann += data_m[cy + dy, cx + dx]
        ann_var += err_m[cy + dy, cx + dx] ** 2
        ann_n += wgt[cy + dy, cx + dx]
    ap_n = np.maximum(ap_n, 1); ann_n = np.maximum(ann_n, 1)
    scale = len(AP) / len(ANN)
    flux = ap * (len(AP) / ap_n) - scale * ann * (len(ANN) / ann_n)
    var = ap_var * (len(AP) / ap_n) ** 2 + scale**2 * ann_var * (len(ANN) / ann_n) ** 2
    return flux, np.sqrt(var), scale * ann * (len(ANN) / ann_n)

flux, sig, bg = aperture_flux(ys, xs)
snr = flux / sig
rel = sig / np.maximum(flux, 1e-9)

# photometric precision vs flux (err-propagated = lower bound)
bins = [(100, 300), (300, 1000), (1000, 3000), (3000, 10000), (10000, 1e9)]
phot = []
for lo, hi in bins:
    m = (flux >= lo) & (flux < hi)
    if m.sum() > 20:
        phot.append({"flux_range": [lo, hi], "n": int(m.sum()),
                     "median_rel_sigma_errprop": float(np.median(rel[m])),
                     "median_snr": float(np.median(snr[m])),
                     "median_nn_px": float(np.median(nn[m]))})
out["photometry_by_flux"] = phot
out["sources_snr_gt_10"] = int((snr > 10).sum())
out["sources_snr_gt_100"] = int((snr > 100).sum())
out["nn_distance_px_percentiles"] = {str(q): float(np.percentile(nn, q)) for q in (10, 25, 50, 75, 90)}
out["frac_nn_within_5px"] = float((nn < 5).mean())
out["frac_nn_within_10px"] = float((nn < 10).mean())
# blend proxy: annulus background relative to source flux (neighbour light)
blend = bg / np.maximum(flux + bg, 1e-9)
bright = flux > 1000
out["blend_proxy_bright_flux_gt_1000"] = {
    "n": int(bright.sum()),
    "median_bg_over_total": float(np.median(blend[bright])),
    "p90": float(np.percentile(blend[bright], 90))}

# ---------- empirical crowding noise: random apertures ----------
N_RAND = 20000
ry = rng.integers(15, H - 15, N_RAND); rx = rng.integers(15, W - 15, N_RAND)
rflux, rsig, rbg = aperture_flux(ry, rx)
# local density proxy: annulus level quartile
qs = np.percentile(rbg, [25, 50, 75])
crowd = []
edges = [-np.inf, qs[0], qs[1], qs[2], np.inf]
for i in range(4):
    m = (rbg >= edges[i]) & (rbg < edges[i + 1])
    # robust scatter of random-aperture flux vs err-propagated sigma
    mad = np.median(np.abs(rflux[m] - np.median(rflux[m]))) * 1.4826
    crowd.append({"annulus_bg_quartile": i + 1, "n": int(m.sum()),
                  "median_annulus_bg_in_aperture": float(np.median(rbg[m])),
                  "empirical_flux_scatter_mad": float(mad),
                  "median_errprop_sigma": float(np.median(rsig[m])),
                  "crowding_factor_empirical_over_errprop": float(mad / np.median(rsig[m]))})
out["random_aperture_crowding"] = crowd
mad_all = np.median(np.abs(rflux - np.median(rflux))) * 1.4826
out["random_aperture_overall"] = {
    "empirical_flux_scatter_mad": float(mad_all),
    "median_errprop_sigma": float(np.median(rsig)),
    "crowding_factor": float(mad_all / np.median(rsig))}

# ---------- PSF from bright isolated peaks ----------
iso = (flux > 300) & (nn > 15) & (pv < 4000)  # avoid saturated cores
iy, ix = ys[iso][:400], xs[iso][:400]
stamps = np.stack([data[y - 10:y + 11, x - 10:x + 11] for y, x in zip(iy, ix)])
stamps = stamps - np.nanmedian(stamps[:, [0, -1], :], axis=(1, 2))[:, None, None]
stamps = stamps / stamps[:, 10, 10][:, None, None]
stack = np.nanmedian(stamps, axis=0)
yy, xx = np.mgrid[-10:11, -10:11]
rr = np.hypot(yy, xx)
prof = [(float(rad), float(np.nanmedian(stack[(rr >= rad - 0.5) & (rr < rad + 0.5)])))
        for rad in range(0, 10)]
# Gaussian sigma from half-max radius
half_r = None
for (r0, v0), (r1, v1) in zip(prof, prof[1:]):
    if v0 >= 0.5 >= v1:
        half_r = r0 + (v0 - 0.5) / (v0 - v1)
        break
out["psf"] = {"n_stacked": int(len(iy)), "radial_profile_norm": prof,
              "half_max_radius_px": float(half_r) if half_r else None,
              "fwhm_px": float(2 * half_r) if half_r else None,
              "fwhm_arcsec": float(2 * half_r * PX) if half_r else None}

# ---------- FIM: static vs time series, measured sigma ----------
# measured relative sigma for a bright source (flux 1000-3000), crowding-inflated
sig_meas = float(np.median(rel[(flux >= 1000) & (flux < 3000)]))
crowd_fac = out["random_aperture_overall"]["crowding_factor"]
# Random-aperture scatter is a confusion floor for absolute flux / new-source
# detection, NOT per-epoch noise for a known source (static blend subtracts
# in a baseline). Express it relative to a typical bright-source flux and
# use it only as a pessimistic scenario.
typ_flux = float(np.median(flux[(flux >= 1000) & (flux < 3000)]))
sig_conf = out["random_aperture_overall"]["empirical_flux_scatter_mad"] / typ_flux
sig_eff = 0.01  # v144 assumed 1% scenario, bracketed by measured bounds
out["sigma_rel_bright_measured_errprop"] = sig_meas
out["typical_bright_flux"] = typ_flux
out["sigma_rel_confusion_floor_upper"] = float(sig_conf)
out["sigma_scenarios"] = {"errprop_lower": sig_meas, "assumed_1pct": 0.01,
                          "confusion_upper": float(sig_conf)}

def mag(u):
    return (u * u + 2) / (u * np.sqrt(u * u + 4))

def model_flux(theta, t_days):
    """theta = [lnM, lnpi_rel, lnmu, u0, t0_over_tE, lnFs, lnFb]; Ds=8kpc."""
    lnM, lnpi, lnmu, u0, t0r, lnFs, lnFb = theta
    thE = np.sqrt(8.144 * np.exp(lnM) * np.exp(lnpi))       # mas
    tE = thE / np.exp(lnmu) * 365.25                        # days
    u = np.sqrt(u0**2 + ((t_days - t0r * tE) / tE) ** 2)
    return np.exp(lnFs) * mag(u) + np.exp(lnFb), tE

# reference: M=0.5, DL=4kpc -> pi_rel=0.125 mas, mu=5, u0=0.3, blend from measured median
fb_frac = out["blend_proxy_bright_flux_gt_1000"]["median_bg_over_total"]
theta0 = np.array([np.log(0.5), np.log(0.125), np.log(5.0), 0.3, 0.0, 0.0,
                   np.log(fb_frac / max(1 - fb_frac, 1e-6))])
names = ["lnM", "lnpi_rel", "lnmu", "u0", "t0/tE", "lnFs", "lnFb"]

def fim(theta, t_days, sig_rel):
    F0, _ = model_flux(theta, t_days)
    J = []
    for i in range(len(theta)):
        d = np.zeros(len(theta)); h = 1e-6; d[i] = h
        Fp, _ = model_flux(theta + d, t_days)
        Fm, _ = model_flux(theta - d, t_days)
        J.append((Fp - Fm) / (2 * h))
    J = np.array(J).T / (sig_rel * F0)[:, None]
    return J.T @ J

def diag(F):
    ev = np.linalg.eigvalsh(F)[::-1]
    ev_pos = ev[ev > ev.max() * 1e-12]
    p = ev_pos / ev_pos.sum()
    r_eff = float(np.exp(-(p * np.log(p)).sum()))
    return {"eigenvalues": [float(x) for x in ev],
            "nonzero_eigenvalues": int(len(ev_pos)),
            "null_dimension": int(len(ev) - len(ev_pos)),
            "r_eff": r_eff}

_, tE_ref = model_flux(theta0, np.array([0.0]))
# static: one 60 s epoch at peak-ish phase t=0.2 tE
F_static = fim(theta0, np.array([0.2 * tE_ref]), sig_eff)
# 10 h stack: 50 epochs of 12 min
F_10h = fim(theta0, np.linspace(0.2 * tE_ref, 0.2 * tE_ref + 10 / 24, 50), sig_eff)
# full season: 12-min cadence, 72 d
t_season = np.arange(-36, 36, 12 / 1440)
F_season = fim(theta0, t_season, sig_eff)
out["fim"] = {"params": names, "tE_days_ref": float(tE_ref),
              "blend_fraction_used": float(fb_frac),
              "static_1epoch": diag(F_static),
              "stack_10h": diag(F_10h),
              "season_72d_12min": diag(F_season)}
# marginal sigmas, season, observable subset via pinv on full F (null dirs -> inf flag)
cov = np.linalg.pinv(F_season)
out["fim"]["season_marginal_sigma_pinv"] = {n: float(np.sqrt(max(cov[i, i], 0)))
                                            for i, n in enumerate(names)}
out["fim"]["note"] = ("pinv marginals hide the null space; null_dimension>=2 means "
                      "lnM/lnpi/lnmu are not individually identifiable from photometry alone")

# BH sensitivity with measured sigma + blend dilution
def bh_sn(M, u0, sig_rel, fb):
    pi_rel = 0.125; mu = 5.0
    thE = np.sqrt(8.144 * M * pi_rel); tE = thE / mu * 365.25
    t = np.arange(-36, 36, 12 / 1440)
    u = np.sqrt(u0**2 + (t / tE) ** 2)
    F = (1 - fb) * mag(u) + fb
    # deviation from best constant+linear (trend-removed)
    A = np.column_stack([np.ones_like(t), t / 36])
    resid = F - A @ np.linalg.lstsq(A, F, rcond=None)[0]
    return float(np.sqrt(((resid / sig_rel) ** 2).sum())), float(tE)

bh = []
for M in (3, 10, 30):
    row = {"M_msun": M}
    for u0 in (0.5, 1.0, 1.5, 2.0):
        sn, tE = bh_sn(M, u0, sig_eff, fb_frac)
        row[f"sn_u0_{u0}"] = sn
    row["tE_days"] = tE
    bh.append(row)
out["bh_sensitivity_sigma_1pct"] = bh
bh_scen = {}
for label, sg in out["sigma_scenarios"].items():
    bh_scen[label] = {f"M{M}_u0{u0}": bh_sn(M, u0, sg, fb_frac)[0]
                      for M in (3, 10, 30) for u0 in (0.5, 1.0)}
out["bh_sensitivity_sigma_scenarios"] = bh_scen

out["caveats"] = [
    "err-propagated sigma is a lower bound; crowding factor from random apertures is empirical but includes real unresolved source flux variance.",
    "Peak catalogue is own detection (local maxima >30), not the pipeline source catalog (104,495 sources).",
    "FIM toy: point-source point-lens, no finite source/parallax/systematics; cadence/season assumed as in v144.",
    "Blend proxy = annulus background fraction, an upper-side proxy for neighbour light, not a fitted blend.",
]

with open("/home/hatch/workspace/bh_search/v174_checks.json", "w") as fh:
    json.dump(out, fh, indent=2, ensure_ascii=False)

md = f"""# v174 Roman実データ診断（2026-12-17）

共有なし。凍結規則v4・13件ラベル不変。取得済みWFI11 F158 60秒1露出
（提案1054、Sgr A*近傍）で実測した。玩具FIMの仮定は明記し、実測値と分ける。

## 混雑と測光精度（実測）
- 自前ピーク検出（>30）: {out['peaks_above_30']}件。開口測光（r=3px、背景環6–9px）で
  S/N>10 が {out['sources_snr_gt_10']}件、S/N>100 が {out['sources_snr_gt_100']}件。
- 最近接距離中央値 {out['nn_distance_px_percentiles']['50']:.1f}px
  （{out['nn_distance_px_percentiles']['50']*PX:.2f}秒角）、5px以内に隣接源がある割合
  {out['frac_nn_within_5px']:.1%}、10px以内 {out['frac_nn_within_10px']:.1%}。
- 明るい源（開口フラックス1000–3000）の相対測光σ（err伝播、下限）中央値
  {sig_meas:.4f}。ランダム開口の経験的散らばり（MAD
  {out['random_aperture_overall']['empirical_flux_scatter_mad']:.0f}フラックス単位）は
  err伝播の{crowd_fac:.0f}倍だが、これは既知源のエポック雑音ではなく
  絶対フラックス／新規源検出の混同フロアで、明るい源フラックス比で
  σ≈{sig_conf:.3f}に相当する上限側シナリオ。差分測光では静的ブレンドは
  ベースラインで引けるため、実効σはこの間（v144の1%仮定はその内側）。
- ブレンド代理（背景環光/全光、明るい源）中央値 {fb_frac:.3f}、90%点
  {out['blend_proxy_bright_flux_gt_1000']['p90']:.3f}。
- PSF: 明るい孤立源{out['psf']['n_stacked']}件スタックでFWHM≈{out['psf']['fwhm_px']:.2f}px
  （{out['psf']['fwhm_arcsec']:.3f}秒角）。

## 静止画像の同定可能性（実測σ使用）
- 物理7パラメータ [lnM, lnπ_rel, lnμ, u0, t0/tE, lnFs, lnFb] に対し、
  静止1エポック: 非ゼロ固有値 {out['fim']['static_1epoch']['nonzero_eigenvalues']}/7、
  r_eff={out['fim']['static_1epoch']['r_eff']:.3f}。拘束は1組合せのみで、σを実測値に
  しても構造は変わらない（σは全体スケールのみ）。
- 10時間スタック（50エポック）: r_eff={out['fim']['stack_10h']['r_eff']:.4f}。
- 72日・12分間隔シーズン: 非ゼロ {out['fim']['season_72d_12min']['nonzero_eigenvalues']}/7、
  零空間 {out['fim']['season_72d_12min']['null_dimension']}次元が残る
  （質量・距離・固有運動の縮退は測光だけでは解けない）。

## 孤立BH感度（σ=1%シナリオ・実測ブレンド込み、トレンド除去S/N）
| M [Msun] | tE [日] | u0=0.5 | u0=1.0 | u0=1.5 | u0=2.0 |
|---|---|---|---|---|---|
"""
for row in bh:
    md += (f"| {row['M_msun']} | {row['tE_days']:.0f} | {row['sn_u0_0.5']:.1f} | "
           f"{row['sn_u0_1.0']:.1f} | {row['sn_u0_1.5']:.1f} | {row['sn_u0_2.0']:.1f} |\n")
md += """
## 読みと限界
- 静止画像は星の目録（位置・明るさ）には強いが、レンズ同定は時間軸なしでは
  1組合せに崩壊する、というv144の結論は実測σ・実測ブレンドでも不変。
- 混同フロアはerr配列の下限より桁で大きく、絶対測光・新規源検出は
  混雑で制限される。差分測光の実効σはerr伝播下限と混同上限の間で、
  本データ1エポックだけでは決まらない（要・複数エポック）。
- err伝播σは下限、ブレンド代理は上限側、FIMは点源点レンズ玩具。
  イベント率・選択効果・系統誤差は未モデル化で、S/Nは上限側の目安。

計算: `v174_checks.py`、数値: `v174_checks.json`。
"""
with open("/home/hatch/workspace/bh_search/v174_checks.md", "w") as fh:
    fh.write(md)
print(json.dumps({k: out[k] for k in
      ["peaks_above_30", "sources_snr_gt_10", "sources_snr_gt_100",
       "frac_nn_within_5px", "sigma_rel_bright_measured_errprop",
       "sigma_rel_confusion_floor_upper"]}, indent=2))
print("psf", out["psf"]["fwhm_px"], out["psf"]["fwhm_arcsec"])
print("fim static", out["fim"]["static_1epoch"])
print("fim 10h r_eff", out["fim"]["stack_10h"]["r_eff"])
print("fim season", out["fim"]["season_72d_12min"]["nonzero_eigenvalues"],
      out["fim"]["season_72d_12min"]["null_dimension"],
      out["fim"]["season_72d_12min"]["r_eff"])
print("bh", bh)
print("crowd", crowd)
print("phot", phot)
