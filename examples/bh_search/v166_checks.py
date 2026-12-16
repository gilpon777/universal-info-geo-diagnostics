#!/usr/bin/env python3
"""v166: coverage resolution convergence for v163 BOSS x ACT overlap.
No kappa values are read. Frozen rules v4 / 13 labels unchanged. No sharing.

Definitions (fixed before looking at kappa; kappa never read):
- Strict valid at NSIDE N in {256,512,1024}: fraction of NSIDE4096 subpixels
  with ACT mask >= 0.99 is >= 0.99 (v162/v163 definition at 256).
  At NSIDE4096: mask >= 0.99 directly.
- Band coverage: pixel-centre assignment to the 11 v151-v163 bands
  (edges in units of theta = atan(Reff/Dc)); coverage = valid pixels /
  geometric pixels in band.
- Area-weighted coverage (256/512/1024): mean of subpixel valid fraction
  over band pixels (exact mask-area fraction within the pixel-centre band).
- NSIDE4096 coverage is computed for threshold candidates only
  (min band coverage at 1024 >= 0.70 for the relevant band set), which is
  where 243/51 membership can change; counts are then bounded/confirmed.
"""
import ctypes, hashlib, json, platform, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import healpy as hp
import astropy
from astropy.io import fits
from astropy.cosmology import FlatLambdaCDM

BASE = Path.home() / "workspace/info_geo_diag/void_validation/data"
MRT = BASE / "boss_voids/mao2017_mrt.txt"
ACT = BASE / "act_dr6_lensing_v1"
MASK4096 = ACT / "mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits"
NPZ256 = ACT / "mask_act_dr6_baseline_nside256_equatorial.npz"
EDGES = np.array([0, .125, .25, .375, .5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0])
NB = 11
ACT_MASK_URL = ("https://portal.nersc.gov/project/act/dr6_lensing_v1/maps/"
                "baseline/mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits")

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()

# ---------- catalogue ----------
rows = []
for line in MRT.read_text().splitlines():
    p = line.split()
    if len(p) == 14 and p[0] in ("CMASS", "LOWZ"):
        rows.append((f"{p[0]} {p[1]}", int(p[2]), float(p[3]), float(p[4]),
                     float(p[5]), float(p[8])))
assert len(rows) == 1228
sample = np.array([r[0] for r in rows]); ra = np.array([r[2] for r in rows])
dec = np.array([r[3] for r in rows]); z = np.array([r[4] for r in rows])
reff = np.array([r[5] for r in rows])  # Mpc/h

zz = np.linspace(0, 1.0, 20001)
Ez = np.sqrt(0.315 * (1 + zz) ** 3 + 0.685)
Dc_grid = 2997.92458 * np.concatenate([[0], np.cumsum(
    0.5 * (1 / Ez[1:] + 1 / Ez[:-1]) * np.diff(zz))])
Dc = np.interp(z, zz, Dc_grid)  # Mpc/h
theta = np.degrees(np.arctan(reff / Dc))
cosmo = FlatLambdaCDM(H0=100.0, Om0=0.315)  # Dc in Mpc == Mpc/h numerically
dc_check_z = [0.2, 0.4, 0.6, 0.8]
dc_astropy = [float(cosmo.comoving_distance(v).value) for v in dc_check_z]
dc_grid_vals = [float(np.interp(v, zz, Dc_grid)) for v in dc_check_z]

# ---------- derive frac1024 from 4096 mask, chunked (memmap) ----------
npix4096 = hp.nside2npix(4096); npix1024 = hp.nside2npix(1024)
cnt99 = np.zeros(npix1024); cnt95 = 0; cnt99_tot = 0; cnt50 = 0; cnt0 = 0
mask_sum = 0.0
with fits.open(MASK4096, memmap=True) as hdul:
    col = hdul[1].data["T"]  # (196608, 1024) float64, RING
    flat = col.reshape(-1)
    assert flat.size == npix4096
    CH = 4_000_000
    for s in range(0, npix4096, CH):
        idx = np.arange(s, min(s + CH, npix4096))
        vals = np.asarray(flat[idx], dtype=np.float64)
        b99 = vals >= 0.99
        cnt99_tot += int(b99.sum()); cnt95 += int((vals >= 0.95).sum())
        cnt50 += int((vals > 0.5).sum()); cnt0 += int((vals > 0).sum())
        mask_sum += float(vals.sum())
        th, ph = hp.pix2ang(4096, idx)
        p1024 = hp.ang2pix(1024, th, ph)
        cnt99 += np.bincount(p1024, weights=b99.astype(np.float64),
                              minlength=npix1024)
frac = {1024: (cnt99 / 16.0).astype(np.float32)}
frac[512] = hp.ud_grade(frac[1024], 512).astype(np.float32)
frac[256] = hp.ud_grade(frac[1024], 256).astype(np.float32)
_z = np.load(NPZ256)
frac256_npz_maxdiff = float(np.abs(frac[256] - _z["frac_ge_0p99"]).max())
valid = {ns: frac[ns] >= 0.99 for ns in (256, 512, 1024)}

# ---------- C kernel: band counts / valid counts / frac sums ----------
_src = r"""
#include <stdint.h>
#define NB 11
void measure(const int64_t* pix, int64_t n, double cx, double cy, double cz,
             const double* ce, const double* vec, const uint8_t* valid,
             const float* frac, double* tcnt, double* vcnt, double* fsum) {
  for (int i=0;i<NB;i++) tcnt[i]=vcnt[i]=fsum[i]=0.0;
  for (int64_t k=0;k<n;k++) { int64_t p = pix[k];
    double ca = vec[3*p]*cx + vec[3*p+1]*cy + vec[3*p+2]*cz;
    int b = -1; for (int i=0;i<NB;i++) if (ca >= ce[i]) { b=i; break; }
    if (b<0) continue; tcnt[b] += 1.0; fsum[b] += frac[p];
    if (valid[p]) vcnt[b] += 1.0; }
}
"""
_tmp = Path(tempfile.mkdtemp())
(_tmp / "k.c").write_text(_src)
subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(_tmp / "k.c"),
                "-o", str(_tmp / "k.so")], check=True)
lib = ctypes.CDLL(str(_tmp / "k.so"))
lib.measure.restype = None
lib.measure.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
                        ctypes.c_double, ctypes.c_double, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]

def coverage(ns):
    vec = np.ascontiguousarray(
        np.array(hp.pix2vec(ns, np.arange(hp.nside2npix(ns)))).T, dtype=np.float64)
    val = np.ascontiguousarray(valid[ns].astype(np.uint8))
    fr = np.ascontiguousarray(frac[ns], dtype=np.float32)
    tcnt = np.zeros((len(rows), NB)); vcnt = np.zeros_like(tcnt)
    fsum = np.zeros_like(tcnt)
    for i in range(len(rows)):
        c = hp.ang2vec(np.deg2rad(90 - dec[i]), np.deg2rad(ra[i]))
        pix = hp.query_disc(ns, c, np.deg2rad(EDGES[-1] * theta[i]),
                            inclusive=True).astype(np.int64)
        ce = np.cos(np.deg2rad(EDGES[1:] * theta[i]))
        # band b: cosang >= cos(edge[b+1]*theta) first match; outer edge incl.
        t = np.zeros(NB); v = np.zeros(NB); f = np.zeros(NB)
        lib.measure(pix.ctypes.data, len(pix), c[0], c[1], c[2],
                    ce.ctypes.data, vec.ctypes.data, val.ctypes.data,
                    fr.ctypes.data, t.ctypes.data, v.ctypes.data, f.ctypes.data)
        tcnt[i], vcnt[i], fsum[i] = t, v, f
    del vec
    cov = np.divide(vcnt, tcnt, out=np.zeros_like(vcnt), where=tcnt > 0)
    covw = np.divide(fsum, tcnt, out=np.zeros_like(fsum), where=tcnt > 0)
    pix_c = hp.ang2pix(ns, np.deg2rad(90 - dec), np.deg2rad(ra))
    return cov, covw, tcnt, valid[ns][pix_c]

res = {}
for ns in (256, 512, 1024):
    res[ns] = coverage(ns)
    print(ns, "done", flush=True)

def sel(cov):
    return {
        "n_centre_bands0_3_ge_0p9": int((cov[:, :4].min(1) >= 0.9).sum()),
        "n_bands0_6_ge_0p9": int((cov[:, :7].min(1) >= 0.9).sum()),
        "n_all11_ge_0p9": int((cov.min(1) >= 0.9).sum()),
        "n_all11_ge_0p5": int((cov.min(1) >= 0.5).sum()),
    }

def setdiff_stats(a, b):
    return {"n_a": int(a.sum()), "n_b": int(b.sum()),
            "n_both": int((a & b).sum()), "n_a_only": int((a & ~b).sum()),
            "n_b_only": int((b & ~a).sum()),
            "jaccard": float((a & b).sum() / max((a | b).sum(), 1))}

selections = {}
for name, sl in (("bands0_6_ge_0p9", slice(0, 7)), ("all11_ge_0p9", slice(0, 11)),
                 ("all11_ge_0p5", slice(0, 11))):
    thr = 0.5 if name.endswith("0p5") else 0.9
    selections[name] = {ns: res[ns][0][:, sl].min(1) >= thr for ns in res}

# ---------- NSIDE4096 candidates ----------
cand06 = np.where(res[1024][0][:, :7].min(1) >= 0.70)[0]
cand11 = np.where(res[1024][0].min(1) >= 0.70)[0]
cand = np.union1d(cand06, cand11)
cov4096 = {}
with fits.open(MASK4096, memmap=True) as hdul:
    flat = hdul[1].data["T"].reshape(-1)
    for i in cand:
        c = hp.ang2vec(np.deg2rad(90 - dec[i]), np.deg2rad(ra[i]))
        # bands0-6 candidates need only 1.8theta disc unless also cand11
        rmax = EDGES[-1] if i in set(cand11.tolist()) else EDGES[7]
        pix = hp.query_disc(4096, c, np.deg2rad(rmax * theta[i]), inclusive=True)
        tcnt = np.zeros(NB); vcnt = np.zeros(NB)
        ce = np.cos(np.deg2rad(EDGES[1:] * theta[i]))
        CH = 2_000_000
        for s in range(0, len(pix), CH):
            p = pix[s:s + CH]
            th, ph = hp.pix2ang(4096, p)
            ca = (np.cos(th) * c[2] + np.sin(th) *
                  (np.cos(ph) * c[0] + np.sin(ph) * c[1]))
            band = np.searchsorted(-ce, -ca)
            m = band < NB
            if not m.any():
                continue
            vals = np.asarray(flat[p[m]], dtype=np.float64)
            tcnt += np.bincount(band[m], minlength=NB)
            vcnt += np.bincount(band[m], weights=(vals >= 0.99).astype(float),
                                 minlength=NB)
        cov4096[int(i)] = (np.divide(vcnt, tcnt, out=np.zeros(NB),
                                     where=tcnt > 0), tcnt)
    print("4096 candidates", len(cand), flush=True)

def cov4096_sel(idxs, sl, thr=0.9):
    return int(sum(cov4096[int(i)][0][sl].min() >= thr for i in idxs))

# membership at 4096: candidates re-evaluated; non-candidates (<0.70 at 1024)
# counted as not selected (bound: see max |cov1024-cov4096| on candidates)
n06_4096 = cov4096_sel(cand06, slice(0, 7))
n11_4096 = cov4096_sel(cand11, slice(0, 11))
diff_cand06 = np.array([np.abs(cov4096[int(i)][0][:7] - res[1024][0][i, :7]).max()
                        for i in cand06])
diff_cand11 = np.array([np.abs(cov4096[int(i)][0] - res[1024][0][i]).max()
                        for i in cand11])

out = {
    "note": "coverage resolution convergence only; no kappa read; "
            "frozen v4/labels unchanged; not shared",
    "definitions": {
        "strict_valid": "frac of 4096 subpixels mask>=0.99 is >=0.99 "
                        "(4096: mask>=0.99)",
        "band_coverage": "pixel-centre assignment, valid/geometric pixels",
        "area_weighted_coverage": "mean subpixel valid fraction over band pixels",
        "theta": "atan(Reff[Mpc/h]/Dc[Mpc/h]) deg",
        "band_edges_theta": EDGES.tolist(),
        "act_area_note": "8715 deg2 is the strict mask>=0.99 valid256 area, "
                         "not the ACT DR6 usable area (~9400 deg2 in paper)"},
    "provenance": {
        "catalogue": {
            "name": "Mao et al. 2017 BOSS DR12 ZOBOV quality-cut (1228)",
            "file": "boss_voids/mao2017_mrt.txt",
            "source": "IOP MRT apjaa508et1_mrt.txt",
            "sha256": sha256(MRT), "size_bytes": MRT.stat().st_size,
            "columns": "Sample(A11) ID RAdeg DEdeg z NGal V Reff nmin delmin "
                       "r P Dbound; parsed fields: Sample=token0-1, ID=token2, "
                       "RAdeg=token3, DEdeg=token4, z=token5, Reff=token8",
            "units": "RAdeg/DEdeg deg J2000 weighted centre; z dimensionless; "
                     "Reff Mpc/h; V (Mpc/h)^3; Dbound Mpc/h",
            "full_10643_retrieved": False,
            "nadathur_dr11_8956_retrieved": False},
        "act_mask": {
            "file": "act_dr6_lensing_v1/"
                    "mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits",
            "url": ACT_MASK_URL, "version": "ACT DR6 lensing v1 baseline",
            "nside": 4096, "ordering": "RING", "coords": "equatorial",
            "sha256": sha256(MASK4096), "size_bytes": MASK4096.stat().st_size},
        "act_npz256": {
            "file": "act_dr6_lensing_v1/"
                    "mask_act_dr6_baseline_nside256_equatorial.npz",
            "sha256": sha256(NPZ256), "size_bytes": NPZ256.stat().st_size,
            "derived_from": "mask4096 ud_grade (v162); frac256 re-derived "
                            "in v166, max abs diff vs npz recorded below",
            "frac256_rederived_max_abs_diff": frac256_npz_maxdiff},
        "cosmology": {
            "model": "flat LCDM Om=0.315, Dc=(c/100) int dz/E(z) Mpc/h, "
                     "trapezoid dz grid 20001 pts z=0..1",
            "dc_check_z": dc_check_z, "dc_grid_mpc_h": dc_grid_vals,
            "dc_astropy_flat_lcdm_h0_100_mpc": dc_astropy,
            "dc_max_abs_diff_mpc_h": float(np.max(np.abs(
                np.array(dc_grid_vals) - np.array(dc_astropy))))},
        "environment": {
            "python": sys.version.split()[0], "platform": platform.platform(),
            "numpy": np.__version__, "healpy": hp.__version__,
            "astropy": astropy.__version__}},
    "mask_areas_deg2": {
        "mask4096_ge_0p99": cnt99_tot / npix4096 * 41252.96,
        "mask4096_ge_0p95": cnt95 / npix4096 * 41252.96,
        "mask4096_gt_0p5": cnt50 / npix4096 * 41252.96,
        "mask4096_gt_0": cnt0 / npix4096 * 41252.96,
        "mask4096_mean_x_fullsky": mask_sum / npix4096 * 41252.96,
        **{f"strict_valid_{ns}": float(valid[ns].mean() * 41252.96)
           for ns in (256, 512, 1024)}},
    "per_nside": {},
    "selection_stability": {},
    "coverage_differences": {},
    "nside4096_candidates": {
        "candidate_rule": "min coverage at 1024 >= 0.70 for relevant bands",
        "n_candidates_bands0_6": int(len(cand06)),
        "n_candidates_all11": int(len(cand11)),
        "n_bands0_6_ge_0p9_at_4096": n06_4096,
        "n_all11_ge_0p9_at_4096": n11_4096,
        "max_abs_cov_diff_1024_vs_4096_bands0_6_candidates":
            float(diff_cand06.max()) if len(diff_cand06) else None,
        "max_abs_cov_diff_1024_vs_4096_all11_candidates":
            float(diff_cand11.max()) if len(diff_cand11) else None,
        "note": "non-candidates (<0.70 at 1024) counted not selected; "
                "candidate max diff bounds the plausible jump"},
}
for ns in (256, 512, 1024):
    cov, covw, tcnt, centre_valid = res[ns]
    out["per_nside"][str(ns)] = {
        **sel(cov), "n_centre_valid": int(centre_valid.sum()),
        "area_weighted_selection": sel(covw),
        "mean_band_coverage": cov.mean(0).tolist(),
        "mean_band_coverage_area_weighted": covw.mean(0).tolist(),
        "band_pixel_count_median": np.median(tcnt, 0).tolist(),
        "band_pixel_count_min": tcnt.min(0).tolist(),
        "max_abs_binary_minus_area_weighted_cov":
            float(np.abs(cov - covw).max()),
        "rms_binary_minus_area_weighted_cov":
            float(np.sqrt(np.mean((cov - covw) ** 2))),
    }
for name in selections:
    out["selection_stability"][name] = {
        "256_vs_512": setdiff_stats(selections[name][256], selections[name][512]),
        "512_vs_1024": setdiff_stats(selections[name][512], selections[name][1024]),
        "256_vs_1024": setdiff_stats(selections[name][256], selections[name][1024]),
    }
for a, b in ((256, 512), (512, 1024), (256, 1024)):
    d = np.abs(res[a][0] - res[b][0])
    out["coverage_differences"][f"{a}_vs_{b}"] = {
        "max_abs_per_band": d.max(0).tolist(),
        "rms_per_band": np.sqrt(np.mean(d ** 2, 0)).tolist(),
        "max_abs_overall": float(d.max())}
# gate vs v163
assert out["per_nside"]["256"]["n_bands0_6_ge_0p9"] == 243
assert out["per_nside"]["256"]["n_all11_ge_0p9"] == 51
assert out["per_nside"]["256"]["n_centre_valid"] == 408
out["gate_v163_256_reproduced"] = True

Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))

pn = out["per_nside"]; ss = out["selection_stability"]
lines = [
    "# v166: 被覆率の解像度収束（v163-A査読対応、κ未参照）", "",
    "凍結規則v4・13件ラベル不変。共有なし。κの値は見ていない。", "",
    "## 定義",
    "- 厳密有効画素：4096部分画素のうちmask≥0.99の割合が≥0.99"
    "（4096ではmask≥0.99そのもの）。帯被覆率は画素中心割り当て。",
    "- 面積重み被覆率：帯内画素の部分画素有効割合の平均。",
    "- 8,715 deg²は厳格条件（mask≥0.99、valid256）の面積で、"
    "ACT DR6の利用可能面積（論文約9,400 deg²）ではない。", "",
    "## 件数の安定性", "",
    "| NSIDE | 中心有効 | 帯0–6≥90% | 全11帯≥90% | 全11帯≥50% |",
    "|---|---|---|---|---|",
]
for ns in ("256", "512", "1024"):
    v = pn[ns]
    lines.append(f"| {ns} | {v['n_centre_valid']} | {v['n_bands0_6_ge_0p9']} | "
                 f"{v['n_all11_ge_0p9']} | {v['n_all11_ge_0p5']} |")
c4 = out["nside4096_candidates"]
lines += [
    f"| 4096（候補{c4['n_candidates_bands0_6']}/{c4['n_candidates_all11']}件のみ再評価）"
    f" | – | {c4['n_bands0_6_ge_0p9_at_4096']} | {c4['n_all11_ge_0p9_at_4096']} | – |",
    "",
    f"- 帯0–6≥90%集合 256→1024：共通{ss['bands0_6_ge_0p9']['256_vs_1024']['n_both']}、"
    f"256のみ{ss['bands0_6_ge_0p9']['256_vs_1024']['n_a_only']}、"
    f"1024のみ{ss['bands0_6_ge_0p9']['256_vs_1024']['n_b_only']}、"
    f"Jaccard {ss['bands0_6_ge_0p9']['256_vs_1024']['jaccard']:.3f}。",
    f"- 全11帯≥90%集合 256→1024：共通{ss['all11_ge_0p9']['256_vs_1024']['n_both']}、"
    f"256のみ{ss['all11_ge_0p9']['256_vs_1024']['n_a_only']}、"
    f"1024のみ{ss['all11_ge_0p9']['256_vs_1024']['n_b_only']}、"
    f"Jaccard {ss['all11_ge_0p9']['256_vs_1024']['jaccard']:.3f}。",
    f"- 候補での|被覆率1024−4096|最大：帯0–6 "
    f"{c4['max_abs_cov_diff_1024_vs_4096_bands0_6_candidates']:.4f}、全11帯 "
    f"{c4['max_abs_cov_diff_1024_vs_4096_all11_candidates']:.4f}。"
    "1024で0.70未満の非候補は4096でも0.90に届かないとみなした。",
    f"- 二値厳密 vs 面積重み被覆率の最大差：256で"
    f"{pn['256']['max_abs_binary_minus_area_weighted_cov']:.4f}、1024で"
    f"{pn['1024']['max_abs_binary_minus_area_weighted_cov']:.4f}。",
    f"- 最内帯画素数中央値：256で{pn['256']['band_pixel_count_median'][0]:.0f}、"
    f"512で{pn['512']['band_pixel_count_median'][0]:.0f}、"
    f"1024で{pn['1024']['band_pixel_count_median'][0]:.0f}。",
    "",
    "## マスク面積（deg²）", "",
]
for k, v in out["mask_areas_deg2"].items():
    lines.append(f"- {k}: {v:,.1f}")
lines += [
    "", "## 来歴（要約、詳細はJSON）",
    f"- カタログSHA256 {out['provenance']['catalogue']['sha256'][:16]}…、"
    f"ACTマスク4096 SHA256 {out['provenance']['act_mask']['sha256'][:16]}…、"
    f"NPZ256 SHA256 {out['provenance']['act_npz256']['sha256'][:16]}…。",
    f"- ACTマスク取得元 {ACT_MASK_URL}（DR6 lensing v1 baseline）。",
    "- 列対応・単位・宇宙論検証（astropyとのDc最大差 "
    f"{out['provenance']['cosmology']['dc_max_abs_diff_mpc_h']:.2e} Mpc/h）・"
    "環境バージョンはJSONに記録。",
    "- v163の256件数（408/243/51）は再現ゲート通過。",
]
Path(__file__).with_suffix(".md").write_text("\n".join(lines) + "\n")
print(json.dumps({"per_nside": {k: {kk: v[kk] for kk in
      ("n_centre_valid", "n_bands0_6_ge_0p9", "n_all11_ge_0p9",
       "n_all11_ge_0p5")} for k, v in pn.items()},
      "4096": c4, "areas": out["mask_areas_deg2"]}, indent=1))
