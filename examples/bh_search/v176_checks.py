#!/usr/bin/env python3
"""v176: Roman WFI11 F158 two-epoch differential photometry.

Epoch1/2 = proposal 1054 dither points 0001/0002, same detector/filter/
exposure, ~101 s apart. Peak/aperture definitions identical to v174
(peak >30, 5x5 local max, aperture r<=3 px, annulus 6-9 px, dq==0 good)
for comparability. No sharing. Frozen rules v4 / 13 labels unchanged.
Measured sigma is short-baseline repeatability, not season stability.
"""
import warnings, json, hashlib, time
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import asdf
from scipy import ndimage
from scipy.spatial import cKDTree

t0 = time.time()
BH = Path(__file__).resolve().parent
DIR = BH / "roman_data"
P1 = DIR / "r0105404007001001019_0001_wfi11_f158_cal.asdf"
P2 = DIR / "r0105404007001001019_0002_wfi11_f158_cal.asdf"
PX = 0.1076
rng = np.random.default_rng(20261218)

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()

def mad_sigma(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0: return None
    return float(1.4826 * np.median(np.abs(x - np.median(x))))

def offsets(rmin, rmax):
    return np.array([(dy, dx) for dy in range(-rmax, rmax + 1)
                     for dx in range(-rmax, rmax + 1)
                     if rmin**2 <= dy*dy + dx*dx <= rmax**2])
AP = offsets(0, 3); ANN = offsets(6, 9)

class Epoch:
    def __init__(self, path):
        self.path = path
        f = asdf.open(path, lazy_load=True)
        r = f.tree["roman"]
        self.data_dtype = str(np.asarray(r["data"]).dtype)
        self.data = np.asarray(r["data"], dtype=np.float64)
        self.err = np.asarray(r["err"], dtype=np.float64)
        self.dq = np.asarray(r["dq"]); self.dq2 = np.asarray(r["dq2"])
        self.good = (self.dq == 0) & np.isfinite(self.data) & np.isfinite(self.err)
        self.H, self.W = self.data.shape
        self.data_m = np.where(self.good, self.data, 0.0)
        self.err_m = np.where(self.good, self.err, 0.0)
        self.wgt = self.good.astype(float)
        # peaks, v174 definition
        mx = ndimage.maximum_filter(np.where(self.good, self.data, -np.inf), size=5)
        peak = self.good & (self.data == mx) & (self.data > 30.0)
        ys, xs = np.nonzero(peak)
        keep = (ys > 15) & (ys < self.H - 15) & (xs > 15) & (xs < self.W - 15)
        ys, xs = ys[keep], xs[keep]
        pv = self.data[ys, xs]
        order = np.argsort(-pv)
        self.ys, self.xs, self.pv = ys[order], xs[order], pv[order]
        tree = cKDTree(np.column_stack([self.ys, self.xs]).astype(float))
        dnn, _ = tree.query(np.column_stack([self.ys, self.xs]).astype(float), k=2)
        self.nn = dnn[:, 1]
        self.flux, self.sig, self.bg, self.ap_n, self.ann_n = \
            self.aperture(self.ys, self.xs)
    def aperture(self, cy, cx, data_m=None):
        cy = np.asarray(cy, int); cx = np.asarray(cx, int)
        dm = self.data_m if data_m is None else data_m
        ap = np.zeros(len(cy)); ap_var = np.zeros(len(cy)); ap_n = np.zeros(len(cy))
        for dy, dx in AP:
            ap += dm[cy + dy, cx + dx]
            ap_var += self.err_m[cy + dy, cx + dx] ** 2
            ap_n += self.wgt[cy + dy, cx + dx]
        ann = np.zeros(len(cy)); ann_var = np.zeros(len(cy)); ann_n = np.zeros(len(cy))
        for dy, dx in ANN:
            ann += dm[cy + dy, cx + dx]
            ann_var += self.err_m[cy + dy, cx + dx] ** 2
            ann_n += self.wgt[cy + dy, cx + dx]
        ap_n_c = np.maximum(ap_n, 1); ann_n_c = np.maximum(ann_n, 1)
        scale = len(AP) / len(ANN)
        flux = ap * (len(AP) / ap_n_c) - scale * ann * (len(ANN) / ann_n_c)
        var = ap_var * (len(AP) / ap_n_c) ** 2 + \
            scale**2 * ann_var * (len(ANN) / ann_n_c) ** 2
        return flux, np.sqrt(var), scale * ann * (len(ANN) / ann_n_c), ap_n, ann_n
    def verify(self):
        d = self.data[np.isfinite(self.data)]
        vals, counts = np.unique(self.dq2, return_counts=True)
        top = sorted(zip(counts.tolist(), vals.tolist()), reverse=True)[:5]
        return {
            "file": self.path.name, "size_bytes": self.path.stat().st_size,
            "sha256": sha256(self.path), "shape": list(self.data.shape),
            "data_dtype": self.data_dtype,
            "dq_eq0_fraction": float((self.dq == 0).mean()),
            "dq2_eq0_fraction": float((self.dq2 == 0).mean()),
            "dq2_nonzero_count": int((self.dq2 != 0).sum()),
            "dq2_top_values_count_value": [[int(c), int(v)] for c, v in top],
            "finite_fraction": float(np.isfinite(self.data).mean()),
            "data_median": float(np.median(d)), "data_mean": float(d.mean()),
            "data_p99": float(np.percentile(d, 99)), "data_max": float(d.max()),
            "err_median": float(np.median(self.err[np.isfinite(self.err)])),
            "pixels_gt_4000_fraction": float((self.data > 4000).mean()),
            "pixels_gt_10000_fraction": float((self.data > 10000).mean()),
            "peaks_above_30": int(len(self.ys)),
            "sources_snr_gt_10": int((self.flux / self.sig > 10).sum()),
            "sources_snr_gt_100": int((self.flux / self.sig > 100).sum())}

print("loading epoch1", flush=True); e1 = Epoch(P1)
print("loading epoch2", flush=True); e2 = Epoch(P2)
out = {"note": "no sharing; frozen v4/13 labels unchanged; sigma = 101s-baseline repeatability",
       "epoch1": e1.verify(), "epoch2": e2.verify(),
       "mast": {"proposal": 1054, "t_min_mjd_epoch1": 61325.31042,
                "t_min_mjd_epoch2": 61325.31159, "dt_s_approx": 101,
                "centre_offset_deg": 0.0658,
                "centre_offset_px_at_0p1076": 0.0658 * 3600 / PX}}
# gate vs v174
v174 = json.loads((BH / "v174_checks.json").read_text())
out["gate_vs_v174_epoch1"] = {
    "peaks_v174": v174["peaks_above_30"], "peaks_v176": out["epoch1"]["peaks_above_30"],
    "snr10_v174": v174["sources_snr_gt_10"], "snr10_v176": out["epoch1"]["sources_snr_gt_10"],
    "snr100_v174": v174["sources_snr_gt_100"], "snr100_v176": out["epoch1"]["sources_snr_gt_100"]}
print("gate", out["gate_vs_v174_epoch1"], flush=True)

# ---------- alignment: pair-diff mode -> robust affine -> centroid refine ----------
# A pure translation is NOT sufficient: matched-peak residuals vary across
# the field by several px (scale/rotation/distortion between dithers).
# Fit epoch2 = A @ epoch1 + t iteratively on bright peaks, then refine
# with centroids of bright isolated matched peaks.
def centroids(e, ys, xs, half=3):
    cy = np.full(len(ys), np.nan); cx = np.full(len(ys), np.nan)
    yy, xx = np.mgrid[-half:half+1, -half:half+1]
    for i, (y, x) in enumerate(zip(ys, xs)):
        stamp = e.data[y-half:y+half+1, x-half:x+half+1].copy()
        g = e.good[y-half:y+half+1, x-half:x+half+1]
        bg = np.median(stamp[g]) if g.any() else 0.0
        w = np.where(g, np.clip(stamp - bg, 0, None), 0.0)
        if w.sum() <= 0: continue
        cy[i] = y + (w * yy).sum() / w.sum()
        cx[i] = x + (w * xx).sum() / w.sum()
    return cy, cx

def bright_subset(e, n=2000):
    m = (e.flux > 1000) & (e.pv < 4000) & (e.nn > 10)
    idx = np.where(m)[0][:n]
    return np.column_stack([e.ys[idx], e.xs[idx]]).astype(float), idx
b1, _ = bright_subset(e1); b2, _ = bright_subset(e2)
diffs = (b2[None, :, :] - b1[:, None, :]).reshape(-1, 2)
keys, counts = np.unique(np.round(diffs).astype(int), axis=0, return_counts=True)
mode = keys[np.argmax(counts)].astype(float)
print("pair-diff mode shift dy,dx =", mode, "count", counts.max(), flush=True)
tree2 = cKDTree(np.column_stack([e2.ys, e2.xs]).astype(float))

def fit_affine(src, dst):
    for _ in range(5):
        X = np.column_stack([src, np.ones(len(src))])
        coef, *_ = np.linalg.lstsq(X, dst, rcond=None)
        resid = dst - X @ coef
        r = np.hypot(resid[:, 0], resid[:, 1])
        keep = r < max(1.0, 4 * 1.4826 * np.median(np.abs(r - np.median(r))))
        if keep.sum() == len(src): break
        src, dst = src[keep], dst[keep]
    return coef[:2].T, coef[2], src, dst

sel_b = (e1.pv > 500) & (e1.pv < 4000)
pts_b = np.column_stack([e1.ys[sel_b], e1.xs[sel_b]]).astype(float)
A_mat = np.eye(2); t_vec = mode.copy(); n_aff = 0
for rad in (6, 5, 4, 3, 2.5, 2):
    pred_b = pts_b @ A_mat.T + t_vec
    dist_b, j_b = tree2.query(pred_b, k=1)
    m_b = (dist_b <= rad) & (e2.pv[j_b] > 300) & (e2.pv[j_b] < 5000)
    src_b = pts_b[m_b]
    dst_b = np.column_stack([e2.ys[j_b[m_b]], e2.xs[j_b[m_b]]]).astype(float)
    A_mat, t_vec, src_b, dst_b = fit_affine(src_b, dst_b)
    n_aff = len(src_b)
resid_b = dst_b - (src_b @ A_mat.T + t_vec)
print("affine A", A_mat, "t", t_vec, "n", n_aff, flush=True)
# centroid refinement on bright isolated matched peaks
idx1_all = np.where((e1.flux > 1000) & (e1.pv < 4000) & (e1.nn > 10))[0]
pred_iso = np.column_stack([e1.ys[idx1_all], e1.xs[idx1_all]]).astype(float) @ A_mat.T + t_vec
dist_iso, j_iso = tree2.query(pred_iso, k=1)
m_iso = dist_iso <= 2.0
idx1 = idx1_all[m_iso]; idx2 = j_iso[m_iso]
ok = (e2.flux[idx2] > 1000) & (e2.pv[idx2] < 4000) & (e2.nn[idx2] > 10)
idx1, idx2 = idx1[ok], idx2[ok]
c1y, c1x = centroids(e1, e1.ys[idx1], e1.xs[idx1])
c2y, c2x = centroids(e2, e2.ys[idx2], e2.xs[idx2])
fin = np.isfinite(c1y) & np.isfinite(c1x) & np.isfinite(c2y) & np.isfinite(c2x)
src_c = np.column_stack([c1y[fin], c1x[fin]])
dst_c = np.column_stack([c2y[fin], c2x[fin]])
A_mat, t_vec, src_c, dst_c = fit_affine(src_c, dst_c)
resid_c = dst_c - (src_c @ A_mat.T + t_vec)
centre1 = np.array([(e1.H - 1) / 2, (e1.W - 1) / 2])
shift = A_mat @ centre1 + t_vec - centre1   # shift at frame centre
H, W = e1.H, e1.W
# overlap: epoch1 pixels whose affine image lies inside epoch2 frame
corners = np.array([[0, 0], [0, W-1], [H-1, 0], [H-1, W-1]], float)
inv = np.linalg.inv(A_mat)
back = (corners - t_vec) @ inv.T
oy0 = max(0, int(np.floor(back[:, 0].min()))); oy1 = min(H, int(np.ceil(back[:, 0].max())) + 1)
ox0 = max(0, int(np.floor(back[:, 1].min()))); ox1 = min(W, int(np.ceil(back[:, 1].max())) + 1)
# exact overlap fraction on a coarse grid
gy, gx = np.mgrid[0:H:8, 0:W:8]
gp = np.column_stack([gy.ravel(), gx.ravel()]).astype(float) @ A_mat.T + t_vec
overlap_frac = float(((gp[:, 0] >= 0) & (gp[:, 0] < H) &
                      (gp[:, 1] >= 0) & (gp[:, 1] < W)).mean())
out["alignment"] = {
    "pair_difference_mode_shift_dy_dx_px": mode.tolist(),
    "pair_difference_mode_count": int(counts.max()),
    "pure_translation_insufficient": True,
    "affine_matrix_A": A_mat.tolist(), "affine_t_dy_dx_px": t_vec.tolist(),
    "affine_det": float(np.linalg.det(A_mat)),
    "affine_fit_bright_peak_n": int(n_aff),
    "centroid_matched_n": int(len(src_c)),
    "centroid_residual_mad_sigma_dy_dx_px":
        [mad_sigma(resid_c[:, 0]), mad_sigma(resid_c[:, 1])],
    "shift_at_frame_centre_dy_dx_px": shift.tolist(),
    "shift_magnitude_px": float(np.hypot(*shift)),
    "shift_magnitude_arcsec": float(np.hypot(*shift) * PX),
    "shift_magnitude_deg": float(np.hypot(*shift) * PX / 3600),
    "overlap_epoch1_bbox_y_range": [oy0, oy1],
    "overlap_epoch1_bbox_x_range": [ox0, ox1],
    "overlap_fraction_of_frame_grid": overlap_frac,
    "mast_centre_offset_deg": 0.0658,
    "note": "epoch2 = A@epoch1 + t; sign/axes depend on roll/WCS; magnitude compared only"}
print("alignment", out["alignment"], flush=True)

# ---------- differential photometry ----------
pred_all = np.column_stack([e1.ys, e1.xs]).astype(float) @ A_mat.T + t_vec
pred_y, pred_x = pred_all[:, 0], pred_all[:, 1]
dist_all, j_all = tree2.query(np.column_stack([pred_y, pred_x]), k=1)
in_overlap = (pred_y > 15) & (pred_y < H - 15) & (pred_x > 15) & (pred_x < W - 15)
matched = in_overlap & (dist_all <= 2.0)
i1 = np.where(matched)[0]; i2 = j_all[matched]
# (a) epoch1 peak + rounded shift
ay = np.round(pred_y[i1]).astype(int)
ax = np.round(pred_x[i1]).astype(int)
f1, s1, bg1, apn1, annn1 = e1.flux[i1], e1.sig[i1], e1.bg[i1], e1.ap_n[i1], e1.ann_n[i1]
f2a, s2a, bg2a, apn2a, annn2a = e2.aperture(ay, ax)
# (b) per-epoch centroid positions (rounded for integer aperture)
c1y_all, c1x_all = centroids(e1, e1.ys[i1], e1.xs[i1])
c2y_all, c2x_all = centroids(e2, e2.ys[i2], e2.xs[i2])
b1y = np.round(np.where(np.isfinite(c1y_all), c1y_all, e1.ys[i1])).astype(int)
b1x = np.round(np.where(np.isfinite(c1x_all), c1x_all, e1.xs[i1])).astype(int)
b2y = np.round(np.where(np.isfinite(c2y_all), c2y_all, e2.ys[i2])).astype(int)
b2x = np.round(np.where(np.isfinite(c2x_all), c2x_all, e2.xs[i2])).astype(int)
f1b, s1b, _, apn1b, _ = e1.aperture(b1y, b1x)
f2b, s2b, _, apn2b, _ = e2.aperture(b2y, b2x)

def frac_aperture(e, cy, cx):
    """Aperture r<=3 / annulus 6-9 at fractional centre (bilinear sampling)."""
    off = np.arange(-9, 10)
    oy, ox = np.meshgrid(off, off, indexing="ij")
    oy = oy.ravel(); ox = ox.ravel()
    r2 = oy**2 + ox**2; ap = r2 <= 9; ann = (r2 >= 36) & (r2 <= 81)
    out_f = np.full(len(cy), np.nan)
    ok = np.isfinite(cy) & np.isfinite(cx)
    idx = np.where(ok)[0]
    for s0 in range(0, len(idx), 4000):
        ii = idx[s0:s0+4000]
        Y = cy[ii, None] + oy[None, :]; X = cx[ii, None] + ox[None, :]
        vals = ndimage.map_coordinates(e.data_m, [Y.ravel(), X.ravel()],
                                       order=1, mode="constant").reshape(Y.shape)
        w = ndimage.map_coordinates(e.wgt, [Y.ravel(), X.ravel()],
                                    order=1, mode="constant").reshape(Y.shape)
        apsum = vals[:, ap].sum(1); apn = w[:, ap].sum(1)
        annsum = vals[:, ann].sum(1); annn = w[:, ann].sum(1)
        out_f[ii] = apsum * (ap.sum() / np.maximum(apn, 1)) - \
            (ap.sum() / ann.sum()) * annsum * (ann.sum() / np.maximum(annn, 1))
    return out_f
f1c = frac_aperture(e1, c1y_all, c1x_all)
f2c = frac_aperture(e2, c2y_all, c2x_all)

good_frac1 = apn1 / len(AP); good_frac2 = apn2a / len(AP)
base = (f1 > 0) & (f2a > 0) & (good_frac1 >= 0.9) & (good_frac2 >= 0.9)
sat = (e1.pv[i1] > 4000) | (e2.pv[i2] > 4000)
main = base & ~sat
out["matched_counts"] = {
    "epoch1_peaks": int(len(e1.ys)), "in_overlap_margin15": int(in_overlap.sum()),
    "matched_epoch2_peak_within2px": int(matched.sum()),
    "after_flux_positive_goodfrac0p9": int(base.sum()),
    "saturated_core_pv_gt4000_either": int((base & sat).sum()),
    "main_sample": int(main.sum())}
print(out["matched_counts"], flush=True)

def sigma_block(fa, fb, sa, sb, mask):
    fa, fb, sa, sb = fa[mask], fb[mask], sa[mask], sb[mask]
    if len(fa) == 0:
        return {"n": 0, "median_ratio_f2_over_f1": None,
                "sigma_eff_per_epoch_mad": None,
                "sigma_eff_per_epoch_mad_ratio_corrected": None,
                "median_errprop_sigma_per_epoch": None,
                "measured_over_errprop": None,
                "outlier_fraction_abs_d_gt_5mad": None,
                "outlier_fraction_abs_d_gt_0p1": None}
    mean = 0.5 * (fa + fb)
    d = (fb - fa) / mean
    ratio = fb / fa
    med_ratio = float(np.median(ratio))
    d_corr = (fb / med_ratio - fa) / (0.5 * (fb / med_ratio + fa))
    sd = mad_sigma(d); sd_corr = mad_sigma(d_corr)
    err_pred = np.sqrt(sa**2 + sb**2) / mean / np.sqrt(2)
    return {"n": int(mask.sum()),
            "median_ratio_f2_over_f1": med_ratio,
            "sigma_eff_per_epoch_mad": None if sd is None else float(sd / np.sqrt(2)),
            "sigma_eff_per_epoch_mad_ratio_corrected":
                None if sd_corr is None else float(sd_corr / np.sqrt(2)),
            "median_errprop_sigma_per_epoch": float(np.median(err_pred)),
            "measured_over_errprop": None if sd is None else
                float((sd / np.sqrt(2)) / float(np.median(err_pred))),
            "outlier_fraction_abs_d_gt_5mad": float((np.abs(d - np.median(d)) > 5 * sd).mean()) if sd else None,
            "outlier_fraction_abs_d_gt_0p1": float((np.abs(d) > 0.1).mean())}

BINS = [(100, 300), (300, 1000), (1000, 3000), (3000, 10000), (10000, 1e18)]
mean_a = 0.5 * (f1 + f2a)
diff = {"definitions": "a=affine-predicted position rounded; b=per-epoch centroid rounded; "
                       "sigma=MAD((f2-f1)/mean)/sqrt2",
        "by_flux_bin_a": [], "by_flux_bin_b": [], "by_flux_bin_c": [], "bright_crowding_a": {}, "bright_crowding_c": {}}
for lo, hi in BINS:
    m = main & (mean_a >= lo) & (mean_a < hi)
    row = {"flux_range": [lo, None if hi > 1e17 else hi]}
    row.update(sigma_block(f1, f2a, s1, s2a, m)); diff["by_flux_bin_a"].append(row)
    rowb = {"flux_range": [lo, None if hi > 1e17 else hi]}
    rowb.update(sigma_block(f1b, f2b, s1b, s2b, m)); diff["by_flux_bin_b"].append(rowb)
    rowc = {"flux_range": [lo, None if hi > 1e17 else hi]}
    rowc.update(sigma_block(f1c, f2c, s1, s2a, m & np.isfinite(f1c) & np.isfinite(f2c)))
    diff["by_flux_bin_c"].append(rowc)
# saturated sensitivity, bright+above
m_sat = base & sat & (mean_a >= 1000)
diff["saturated_included_sensitivity_flux_ge1000"] = sigma_block(f1, f2a, s1, s2a, m_sat)
diff["main_flux_ge1000"] = sigma_block(f1, f2a, s1, s2a, main & (mean_a >= 1000))
# crowding splits, bright 1000-3000
bright = main & (mean_a >= 1000) & (mean_a < 3000)
nn1 = e1.nn[i1]
for lab, m in [("nn_lt5px", bright & (nn1 < 5)),
               ("nn_5to10px", bright & (nn1 >= 5) & (nn1 < 10)),
               ("nn_ge10px", bright & (nn1 >= 10))]:
    diff["bright_crowding_a"][lab] = sigma_block(f1, f2a, s1, s2a, m)
    diff["bright_crowding_c"][lab] = sigma_block(
        f1c, f2c, s1, s2a, m & np.isfinite(f1c) & np.isfinite(f2c))
bg_bright = bg1[bright]
qs = np.percentile(bg_bright, [25, 50, 75])
edges = [-np.inf, qs[0], qs[1], qs[2], np.inf]
for q in range(4):
    m = bright & (bg1 >= edges[q]) & (bg1 < edges[q+1])
    diff["bright_crowding_a"][f"annulus_bg_quartile{q+1}"] = \
        sigma_block(f1, f2a, s1, s2a, m)
diff["bright_annulus_bg_quartile_edges"] = [float(x) for x in qs]
out["differential_photometry"] = diff
for r in diff["by_flux_bin_a"]: print(r, flush=True)

# ---------- artificial-star injection ----------
iso = (e1.flux > 300) & (e1.nn > 15) & (e1.pv < 4000)
iy, ix = e1.ys[iso][:400], e1.xs[iso][:400]
icy, icx = centroids(e1, iy, ix, half=10)
stamps = []
for y, x, cy, cx in zip(iy, ix, icy, icx):
    if not (np.isfinite(cy) and np.isfinite(cx)): continue
    st = e1.data[y-10:y+11, x-10:x+11].astype(float).copy()
    st -= np.median(np.concatenate([st[0], st[-1], st[:, 0], st[:, -1]]))
    st = ndimage.shift(st, shift=(y - cy, x - cx), order=1, mode="constant", cval=0.0)
    stamps.append(st / st[10, 10])
stamp = np.nanmedian(np.stack(stamps), axis=0)
stamp = np.nan_to_num(stamp)
stamp = np.clip(stamp, 0, None)
stamp_norm = stamp / stamp.sum()          # total flux = 1 over 21x21
ap_frac = float(stamp_norm[AP[:, 0] + 10, AP[:, 1] + 10].sum())
out["psf_stamp"] = {"n_stacked": int(len(stamps)),
                    "method": "bright isolated, centroid-subpixel-shifted (order1), median, clip>=0, sum-normalised",
                    "aperture_r3_fraction_of_stamp": ap_frac,
                    "peak_fraction": float(stamp_norm[10, 10])}
# separated random positions in overlap (grid jitter, spacing 40 px)
cells = [(y, x) for y in range(30, H - 30, 40) for x in range(30, W - 30, 40)]
rng.shuffle(cells)
py = np.array([c[0] for c in cells], float) + rng.uniform(-10, 10, len(cells))
px_ = np.array([c[1] for c in cells], float) + rng.uniform(-10, 10, len(cells))
pred_inj = np.column_stack([py, px_]) @ A_mat.T + t_vec
keep_inj = (pred_inj[:, 0] > 30) & (pred_inj[:, 0] < H - 30) & \
           (pred_inj[:, 1] > 30) & (pred_inj[:, 1] < W - 30)
py, px_ = py[keep_inj][:1200], px_[keep_inj][:1200]
pred_inj = np.column_stack([py, px_]) @ A_mat.T + t_vec
inj = {}
for F in (1000.0, 3000.0):
    rec = []
    for e, yy, xx in ((e1, py, px_), (e2, pred_inj[:, 0], pred_inj[:, 1])):
        iy_r = np.round(yy).astype(int); ix_r = np.round(xx).astype(int)
        before, _, _, _, _ = e.aperture(iy_r, ix_r)
        dm = e.data_m.copy()
        for y, x in zip(yy, xx):
            y0, x0 = int(np.round(y)), int(np.round(x))
            st = ndimage.shift(stamp_norm, shift=(y - y0, x - x0),
                               order=1, mode="constant", cval=0.0)
            dm[y0-10:y0+11, x0-10:x0+11] += F * st
        after, _, _, apn, _ = e.aperture(iy_r, ix_r, data_m=dm)
        rec.append((after - before) / F)
        del dm
    r1, r2 = rec
    d = r2 - r1
    inj[f"flux_{int(F)}"] = {
        "n_positions": int(len(py)),
        "recovered_over_input_epoch1_median": float(np.median(r1)),
        "recovered_over_input_epoch1_mad_sigma": mad_sigma(r1),
        "recovered_over_input_epoch2_median": float(np.median(r2)),
        "recovered_over_input_epoch2_mad_sigma": mad_sigma(r2),
        "epoch_difference_sigma_per_epoch_mad": float(mad_sigma(d) / np.sqrt(2)),
        "median_ratio_rec2_over_rec1": float(np.median(r2 / r1))}
    print("injection", F, inj[f"flux_{int(F)}"], flush=True)
out["artificial_star_injection"] = inj

# ---------- interpretation vs v174 ----------
bright_row = diff["by_flux_bin_a"][2]
sig_meas = bright_row["sigma_eff_per_epoch_mad_ratio_corrected"]
sn1 = {r["M_msun"]: r for r in v174["bh_sensitivity_sigma_1pct"]}
out["interpretation"] = {
    "v174_bounds_bright_1000_3000": {"errprop_lower": 0.0032209112470183284,
                                     "assumed_1pct": 0.01,
                                     "confusion_upper": 0.0944227226044992},
    "measured_sigma_eff_bright_ratio_corrected": sig_meas,
    "measured_over_errprop_lower": sig_meas / 0.0032209112470183284,
    "measured_over_assumed_1pct": sig_meas / 0.01,
    "measured_sigma_eff_bright_method_c_fractional_centroid":
        diff["by_flux_bin_c"][2]["sigma_eff_per_epoch_mad_ratio_corrected"],
    "measured_sigma_eff_bright_nn_ge10_method_c":
        diff["bright_crowding_c"]["nn_ge10px"]["sigma_eff_per_epoch_mad_ratio_corrected"],
    "injection_epoch_difference_sigma_per_epoch":
        inj["flux_1000"]["epoch_difference_sigma_per_epoch_mad"],
    "reading": "sigma is aperture-method and crowding dominated; errprop lower bound not reached with r<=3px aperture; isolated fractional-centroid ~1% level",
    "rescaled_sn_at_measured_sigma_scenario": {
        "M10_u0_0p5": sn1[10]["sn_u0_0.5"] * 0.01 / sig_meas,
        "M10_u0_1p0": sn1[10]["sn_u0_1.0"] * 0.01 / sig_meas,
        "note": "S/N scales 1/sigma at fixed toy model; rank/r_eff unchanged; no event-rate claim"}}
out["input_sha256"] = {P1.name: out["epoch1"]["sha256"], P2.name: out["epoch2"]["sha256"],
                       "v174_checks.json": sha256(BH / "v174_checks.json")}
out["warnings"] = [
    "101 s baseline: short-term repeatability only, not season-long stability",
    "same detector/filter/exposure; dither pixel-phase and flat-field sampling differences are included",
    "variable stars and cosmic rays inflate tails; robust MAD and outlier fractions reported",
    "own peak catalogue (local maxima >30), not pipeline source catalogue",
    "aperture positions are integer-rounded; centroid variant is sensitivity only",
    "saturated-core cut peak pixel >4000 either epoch (v174 PSF cut); sensitivity reported",
    "injection PSF stamp sum-normalised over 21x21; aperture captures only part, recovered/input <1 expected",
    "no event-rate claim; rescaled S/N is a toy scenario at bright-bin sigma"]
out["runtime_s"] = time.time() - t0
(BH / "v176_checks.json").write_text(json.dumps(out, indent=2))
json.loads((BH / "v176_checks.json").read_text())

def pct(x): return f"{x*100:.3f}%"
lines = ["# v176: Roman WFI11 F158 2エポック差分測光（σ実測）", "",
"共有なし。凍結規則v4・13件ラベル不変。提案1054ディザー0001/0002、同一検出器・フィルター・60.08694秒、約101秒差。ピーク・開口定義はv174と同一（>30、5×5局所最大、開口r≤3px、環6–9px、dq==0）。", "",
"## ファイル確認",
f"- epoch2 `{P2.name}`: {out['epoch2']['size_bytes']:,}バイト、SHA-256 `{out['epoch2']['sha256'][:16]}…`、{out['epoch2']['shape']} {out['epoch2']['data_dtype']}、dq==0割合{out['epoch2']['dq_eq0_fraction']:.4f}、dq2≠0は{out['epoch2']['dq2_nonzero_count']}画素、中央値{out['epoch2']['data_median']:.2f}、99%点{out['epoch2']['data_p99']:.1f}、最大{out['epoch2']['data_max']:.0f}、>4000画素割合{out['epoch2']['pixels_gt_4000_fraction']:.4f}。",
f"- gate epoch1: ピーク{out['epoch1']['peaks_above_30']:,}件（v174 {v174['peaks_above_30']:,}）、S/N>10 {out['epoch1']['sources_snr_gt_10']:,}件（v174 {v174['sources_snr_gt_10']:,}）。epoch2ピーク{out['epoch2']['peaks_above_30']:,}件。", "",
"## 位置合わせ",
f"- 純平行移動では不足（対応残差が視野内で数px変動）ため、明るいピークでアフィン変換 epoch2=A·epoch1+t を頑健フィットし、明るい孤立ピーク重心{out['alignment']['centroid_matched_n']}件で精密化。フレーム中心でのシフト dy={shift[0]:.1f}px、dx={shift[1]:.1f}px、大きさ{out['alignment']['shift_magnitude_px']:.1f}px={out['alignment']['shift_magnitude_deg']:.4f}°（MAST中心ずれ0.0658°と整合。符号はroll/WCS依存のため大きさのみ比較）。重心残差MAD σ dy/dx={out['alignment']['centroid_residual_mad_sigma_dy_dx_px'][0]:.3f}/{out['alignment']['centroid_residual_mad_sigma_dy_dx_px'][1]:.3f}px。重なりはフレームの約{out['alignment']['overlap_fraction_of_frame_grid']*100:.1f}%。", "",
"## 差分測光（主標本: 重なり内・対応・開口有効画素率≥0.9・飽和核除外）",
f"- 件数: epoch1ピーク{out['matched_counts']['epoch1_peaks']:,}→重なり内{out['matched_counts']['in_overlap_margin15']:,}→対応{out['matched_counts']['matched_epoch2_peak_within2px']:,}→主標本{out['matched_counts']['main_sample']:,}（飽和核除外{out['matched_counts']['saturated_core_pv_gt4000_either']:,}）。",
"- σ_eff = MAD((f2−f1)/平均)/√2（1エポック当たり、中央値比補正後）。方式a=アフィン予測位置（丸め）、b=各エポック重心位置（丸め）、c=各エポック重心の小数中心開口（双線形補間）。", "",
"| フラックス | n | 中央値比f2/f1 | σ_eff (a) | σ_eff (b) | σ_eff (c) | err伝播予測 | 実測(a)/err伝播 | 外れ値率(>5MAD) |",
"|---|---|---|---|---|---|---|---|---|"]
for ra, rb, rc in zip(diff["by_flux_bin_a"], diff["by_flux_bin_b"], diff["by_flux_bin_c"]):
    hi = ra["flux_range"][1]
    if ra['n'] == 0:
        lines.append(f"| {ra['flux_range'][0]}–∞ | 0 | - | - | - | - | - | - | - |")
    else:
        lines.append(f"| {ra['flux_range'][0]}–{hi if hi else '∞'} | {ra['n']:,} | {ra['median_ratio_f2_over_f1']:.5f} | {pct(ra['sigma_eff_per_epoch_mad_ratio_corrected'])} | {pct(rb['sigma_eff_per_epoch_mad_ratio_corrected'])} | {pct(rc['sigma_eff_per_epoch_mad_ratio_corrected'])} | {pct(ra['median_errprop_sigma_per_epoch'])} | {ra['measured_over_errprop']:.2f} | {ra['outlier_fraction_abs_d_gt_5mad']*100:.2f}% |")
lines += ["", "### 明るい源（1000–3000）の混雑度別（方式a）", ""]
for lab in ["nn_lt5px", "nn_5to10px", "nn_ge10px",
            "annulus_bg_quartile1", "annulus_bg_quartile2",
            "annulus_bg_quartile3", "annulus_bg_quartile4"]:
    r = diff["bright_crowding_a"][lab]
    rc_ = diff["bright_crowding_c"].get(lab)
    extra = f"、σ_eff(c)={pct(rc_['sigma_eff_per_epoch_mad_ratio_corrected'])}" if rc_ and rc_['n'] else ""
    lines.append(f"- {lab}: n={r['n']:,}、σ_eff(a)={pct(r['sigma_eff_per_epoch_mad_ratio_corrected'])}{extra}、err伝播{pct(r['median_errprop_sigma_per_epoch'])}、比{r['measured_over_errprop']:.2f}。")
_sat = diff['saturated_included_sensitivity_flux_ge1000']
lines += [(f"- 飽和核込み感度（フラックス≥1000）: n={_sat['n']:,}、σ_eff={pct(_sat['sigma_eff_per_epoch_mad_ratio_corrected'])}。"
           if _sat['n'] else
           "- 飽和核カット（ピーク画素>4000）は主標本で一度も発動しなかった（飽和画素はdq≠0で既に除外され、dq==0ピークのピーク画素は4000以下）。"), "",
"## 人工星注入",
f"- PSFスタンプ{out['psf_stamp']['n_stacked']}件スタック（重心サブピクセル合わせ、21×21和規格化、開口r≤3px捕捉率{ap_frac:.3f}）。重なり内{inj['flux_1000']['n_positions']}位置に同一フラックスを両エポック注入（シフトにより画素位相は異なる）、注入前後差で回収。"]
for F in (1000, 3000):
    r = inj[f"flux_{F}"]
    lines.append(f"- F={F}: 回収/入力 中央値 epoch1 {r['recovered_over_input_epoch1_median']:.3f}（MAD σ {r['recovered_over_input_epoch1_mad_sigma']:.4f}）、epoch2 {r['recovered_over_input_epoch2_median']:.3f}（{r['recovered_over_input_epoch2_mad_sigma']:.4f}）、エポック差σ/エポック={pct(r['epoch_difference_sigma_per_epoch_mad'])}。")
lines += ["", "## 読み",
f"- 明るい源1000–3000の実測σ_effは方式a（整数開口）{pct(sig_meas)}、方式c（小数中心開口）{pct(diff['by_flux_bin_c'][2]['sigma_eff_per_epoch_mad_ratio_corrected'])}、孤立側（最近接≥10px、方式c）{pct(diff['bright_crowding_c']['nn_ge10px']['sigma_eff_per_epoch_mad_ratio_corrected'])}。v174の下限（err伝播）0.322%にはr≤3px開口では届かず、仮定1%は典型的混雑では楽観側・孤立源ではほぼ妥当、混同上限9.442%よりは桁で小さい。σは開口方式と混雑度に支配されており（背景環四分位で1.93%→5.59%、方式a）、人工星注入のエポック差σ1.376%が画素位相・開口方式由来の床を示す。PSFフィット／差分画像ではさらに下がる余地があるが未実施。",
f"- 方式aのσを玩具S/Nに当てると（S/N∝1/σ、ランク・r_eff不変）M10 u0=0.5で{out['interpretation']['rescaled_sn_at_measured_sigma_scenario']['M10_u0_0p5']:.0f}、u0=1.0で{out['interpretation']['rescaled_sn_at_measured_sigma_scenario']['M10_u0_1p0']:.1f}（1%シナリオ170.6/17.5）。方式c・孤立源では1%シナリオに近い。イベント率は主張しない。",
"- ただし101秒差の短期再現性であり、シーズン長（72日）の安定性・系統誤差は別問題。同一検出器・フィルターで、ディザーによる画素位相・フラット場サンプリング差は含まれている。変光星・宇宙線は裾を膨らませるためMADと外れ値率を併記した。",
f"- 実行時間 {out['runtime_s']:.0f}秒。"]
(BH / "v176_checks.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print("DONE", round(time.time() - t0, 1))
