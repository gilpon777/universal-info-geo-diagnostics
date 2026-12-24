#!/usr/bin/env python3
"""v205: dz profile (20 bins) + annuli. Exploratory/post-hoc, user approved
2026-12-24. Design v205_design.md (with ChatGPT fixes) shared alone to
Drive before calculation. Frozen v191 unchanged. Descriptive only.
Weight WEIGHT_SYSTOT*(WEIGHT_CP+WEIGHT_NOZ-1), no FKP, random weight 1.
dz=z_gal-z_void, bins [-0.10,-0.09)...[0.09,0.10] left-inclusive.
Cumulative |dz|<w computed directly from raw, boundary counts saved,
bin-sum difference recorded. Annuli left-inclusive, final outer inclusive.
Comoving Mpc/h, Omega_m=0.315, Omega_L=0.685, H=0.674 (v204 cosmology).
kappa d0 taken from v204_checks.json per-void (same operator)."""
from __future__ import annotations
import gc, gzip as _gz, hashlib, json, platform, re as _re, sys, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np

t0 = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
SEED = 20261224
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 23), b""): h.update(c)
    return h.hexdigest()
def now_jst(): return datetime.now(timezone(timedelta(hours=9))).isoformat()
SCRIPT_SHA_AT_START = sha(Path(__file__).resolve())
DESIGN_SHA = sha(BH / "v205_design.md")
DESIGN_DRIVE_ID = "1KPF20T1k3krGdIwLr5BXmyDrjbOYEfC-"
print("start", now_jst(), "design", DESIGN_SHA[:12], flush=True)

# cosmology v204 identical, Mpc/h
zzg = np.concatenate([np.linspace(0, 2, 40001), np.linspace(2, 1100, 20001)[1:]])
Ez = np.sqrt(0.315 * (1 + zzg) ** 3 + 0.685)
Dc_grid = 2997.92458 * np.concatenate([[0], np.cumsum(
    0.5 * (1 / Ez[1:] + 1 / Ez[:-1]) * np.diff(zzg))])
def dc_of(z): return np.interp(z, zzg, Dc_grid)

# voids + groups + d0 from v204
v204 = json.loads((BH / "v204_checks.json").read_text())
pv = v204["per_void"]; assert len(pv) == 673
sys673 = np.array([r["system"] for r in pv])
void_ra = np.array([r["ra_deg"] for r in pv]); void_dec = np.array([r["dec_deg"] for r in pv])
void_z = np.array([r["z_void"] for r in pv]); void_th = np.array([r["theta_deg"] for r in pv])
d0 = np.array([r["d0_x1e4"] if r["d0_x1e4"] is not None else np.nan for r in pv])
inside = np.array([r["inside_act131"] for r in pv])
idx14 = np.where([r["lowz_north_inside14"] for r in pv])[0]
idx131 = np.where(inside)[0]
idx117 = np.array([i for i in idx131 if i not in set(idx14.tolist())])
idx542 = np.where(~inside)[0]
assert (len(idx14), len(idx117), len(idx131), len(idx542)) == (14, 117, 131, 542)
GROUPS = {"lowz_north_inside14": idx14, "inside_remaining117": idx117,
          "inside131": idx131, "outside542": idx542}
void_vec = np.stack([np.cos(np.deg2rad(void_dec))*np.cos(np.deg2rad(void_ra)),
                     np.cos(np.deg2rad(void_dec))*np.sin(np.deg2rad(void_ra)),
                     np.sin(np.deg2rad(void_dec))], axis=1)
kappa_check = {g: float(np.nanmean(d0[i])) for g, i in GROUPS.items()}
print("kappa d0 group means", kappa_check, flush=True)

SYSTEMS = ["LOWZ North", "LOWZ South", "CMASS North", "CMASS South"]
ZRANGE = {"LOWZ": (0.15, 0.43, True), "CMASS": (0.43, 0.70, False)}
def z_in_range(z, kind):
    lo, hi, lo_inc = ZRANGE[kind]
    return ((z >= lo) if lo_inc else (z > lo)) & (z <= hi)

def load_cat(path, kind, is_galaxy):
    fmt_map = {"D": ">f8", "E": ">f4", "J": ">i4", "K": ">i8",
               "I": ">i2", "B": "u1", "A": "S1", "L": "u1"}
    with _gz.open(path, "rb") as fh:
        def read_header():
            cards = {}
            while True:
                blk = fh.read(2880); assert len(blk) == 2880
                done = False
                for i in range(0, 2880, 80):
                    c = blk[i:i+80].decode("ascii", "replace")
                    if c.startswith("END"): done = True
                    elif c[8:10] == "= ":
                        cards[c[:8].strip()] = c[10:].split("/")[0].strip().strip("'").strip()
                if done: return cards
        hdr0 = read_header()
        bitpix = int(hdr0.get("BITPIX", 8)); naxis = int(hdr0.get("NAXIS", 0))
        size = abs(bitpix)//8
        for i in range(1, naxis+1): size *= int(hdr0.get(f"NAXIS{i}", 0))
        if naxis == 0: size = 0
        if size: fh.seek(((size+2879)//2880)*2880, 1)
        hdr = read_header()
        rowbytes = int(hdr["NAXIS1"]); nrows = int(hdr["NAXIS2"]); tfields = int(hdr["TFIELDS"])
        names, formats, offsets = [], [], []; off = 0
        for i in range(1, tfields+1):
            name = hdr[f"TTYPE{i}"]; form = hdr[f"TFORM{i}"]
            m = _re.match(r"(\d*)([DEJKIBAL])", form)
            repeat = int(m.group(1) or 1); dt = np.dtype(fmt_map[m.group(2)])
            names.append(name); formats.append((dt, (repeat,)) if repeat > 1 else dt)
            offsets.append(off); off += dt.itemsize*repeat
        assert off == rowbytes
        dtype = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": rowbytes})
        ra_l, dec_l, z_l, w_l = [], [], [], []; n_total = 0; remaining = nrows
        while remaining > 0:
            take = min(remaining, 1000000)
            buf = fh.read(take*rowbytes); assert len(buf) == take*rowbytes
            arr = np.frombuffer(buf, dtype=dtype); n_total += take; remaining -= take
            z = np.asarray(arr["Z"], dtype=np.float64); m = z_in_range(z, kind)
            if not m.any(): continue
            ra_l.append(np.asarray(arr["RA"][m], dtype=np.float64))
            dec_l.append(np.asarray(arr["DEC"][m], dtype=np.float64)); z_l.append(z[m])
            if is_galaxy:
                w_l.append(np.asarray(arr["WEIGHT_SYSTOT"][m], dtype=np.float64)
                           * (np.asarray(arr["WEIGHT_CP"][m], dtype=np.float64)
                              + np.asarray(arr["WEIGHT_NOZ"][m], dtype=np.float64) - 1.0))
    ra = np.concatenate(ra_l); dec = np.concatenate(dec_l); z = np.concatenate(z_l)
    w = np.concatenate(w_l) if is_galaxy else np.ones_like(z)
    m = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(w)
    ra, dec, z, w = ra[m], dec[m], z[m], w[m]
    order = np.argsort(dec); ra, dec, z, w = ra[order], dec[order], z[order], w[order]
    rar, decr = np.deg2rad(ra), np.deg2rad(dec)
    vec = np.stack([np.cos(decr)*np.cos(rar), np.cos(decr)*np.sin(rar), np.sin(decr)],
                   axis=1).astype(np.float32)
    return {"dec": dec, "z": z, "w": w, "vec": vec, "n_std": int(len(z)),
            "n_total": int(n_total), "sum_w_std": float(w.sum())}

# accumulators: [void, system, radial_set, dz_bin]
# radial sets: ann0..3, cum0.5, cum1.0
RADIAL = ["ann_0_0p5theta", "ann_0p5_1theta", "ann_1_1p5theta", "ann_1p5_2theta",
          "cum_0p5theta", "cum_1theta"]
ANN_EDGES = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
NB = 20; BIN_EDGES = np.round(-0.10 + 0.01*np.arange(21), 10)
CUM_W = [0.01, 0.02, 0.03, 0.05]
nv = 673
shape = (nv, 4, 6, NB)
gal_n = np.zeros(shape); gal_w = np.zeros(shape); gal_w2 = np.zeros(shape)
rnd_n = np.zeros(shape); expected = np.zeros(shape)
# cumulative direct: [void, system, radial_set, width]
cshape = (nv, 4, 6, len(CUM_W))
c_gal_n = np.zeros(cshape); c_gal_w = np.zeros(cshape); c_gal_w2 = np.zeros(cshape)
c_rnd_n = np.zeros(cshape); c_expected = np.zeros(cshape)
# boundary exact counts within cum1theta: [void, width, sign(-/+), gal/rnd]
bnd = np.zeros((nv, len(CUM_W), 2, 2))

def count_cat(cat, is_galaxy, alpha, sys_idx, hemi_idx):
    dec_sorted, z, w, vec = cat["dec"], cat["z"], cat["w"], cat["vec"]
    for vi in hemi_idx:
        th = void_th[vi]; rmax = 2.0*th
        lo = np.searchsorted(dec_sorted, void_dec[vi]-rmax)
        hi = np.searchsorted(dec_sorted, void_dec[vi]+rmax, side="right")
        if hi <= lo: continue
        dots = vec[lo:hi] @ void_vec[vi].astype(np.float32)
        cos_edges = np.cos(np.deg2rad(ANN_EDGES*th))  # decreasing
        # annulus id: angle in [e_i,e_{i+1}) <=> cos in (cos e_{i+1}, cos e_i]; final incl 2th
        ann = np.full(len(dots), -1, dtype=np.int8)
        ann[(dots <= cos_edges[0]) & (dots > cos_edges[1])] = 0
        ann[(dots <= cos_edges[1]) & (dots > cos_edges[2])] = 1
        ann[(dots <= cos_edges[2]) & (dots > cos_edges[3])] = 2
        ann[(dots <= cos_edges[3]) & (dots >= cos_edges[4])] = 3
        sel = ann >= 0
        if not sel.any(): continue
        ann = ann[sel]; dz = z[lo:hi][sel] - void_z[vi]; ws = w[lo:hi][sel]
        # dz bins left-inclusive, final incl +0.10
        bin_id = np.floor((dz + 0.10) / 0.01 + 1e-9).astype(int)
        bin_id = np.where(dz == 0.10, 19, bin_id)
        inbin = (bin_id >= 0) & (bin_id < NB)
        # radial sets per point: annulus, cum0.5 (ann0, angle<=0.5th incl boundary approx via ann<=0 plus exact edge in ann1? use dots)
        # cum sets computed from ann: cum0.5 = ann0; cum1 = ann0+ann1 (boundary angle exactly .5/1th falls in next annulus; negligible, noted)
        for rs, rmask in [(None, None)]:
            pass
        radial_masks = [ann == 0, ann == 1, ann == 2, ann == 3, ann == 0, ann <= 1]
        for ri, rmask in enumerate(radial_masks):
            m = rmask & inbin
            if m.any():
                b = bin_id[m]; ww = ws[m]
                if is_galaxy:
                    np.add.at(gal_n[vi, sys_idx, ri], b, 1.0)
                    np.add.at(gal_w[vi, sys_idx, ri], b, ww)
                    np.add.at(gal_w2[vi, sys_idx, ri], b, ww**2)
                else:
                    np.add.at(rnd_n[vi, sys_idx, ri], b, 1.0)
                    np.add.at(expected[vi, sys_idx, ri], b, alpha)
            for wi, width in enumerate(CUM_W):
                m2 = rmask & (np.abs(dz) < width)
                if not m2.any(): continue
                ww = ws[m2]
                if is_galaxy:
                    c_gal_n[vi, sys_idx, ri, wi] += m2.sum()
                    c_gal_w[vi, sys_idx, ri, wi] += ww.sum()
                    c_gal_w2[vi, sys_idx, ri, wi] += (ww**2).sum()
                else:
                    c_rnd_n[vi, sys_idx, ri, wi] += m2.sum()
                    c_expected[vi, sys_idx, ri, wi] += alpha*m2.sum()
        # boundary exact, within cum1theta (ann<=1)
        base = ann <= 1
        for wi, width in enumerate(CUM_W):
            for si, sgn in enumerate([-1, 1]):
                cnt = int((base & (dz == sgn*width)).sum())
                bnd[vi, wi, si, 0 if is_galaxy else 1] += cnt

cats = {}
for si, system in enumerate(SYSTEMS):
    kind, hemi = system.split()
    hemi_idx = np.where(np.array([s.split()[1] for s in sys673]) == hemi)[0]
    gp = BH / f"boss_galaxy/galaxy_DR12v5_{kind}_{hemi}.fits.gz"
    rp = BH / f"boss_random/random0_DR12v5_{kind}_{hemi}.fits.gz"
    gal = load_cat(gp, kind, True); rnd = load_cat(rp, kind, False)
    alpha = gal["sum_w_std"] / rnd["n_std"]
    cats[system] = {"gal_path": gp, "rnd_path": rp, "alpha": alpha,
                    "gal_meta": {k: gal[k] for k in ("n_std", "n_total", "sum_w_std")},
                    "rnd_meta": {k: rnd[k] for k in ("n_std", "n_total", "sum_w_std")}}
    print(system, gal["n_std"], rnd["n_std"], alpha, round(time.time()-t0, 1), flush=True)
    count_cat(gal, True, alpha, si, hemi_idx); del gal; gc.collect()
    print(system, "gal counted", round(time.time()-t0, 1), flush=True)
    count_cat(rnd, False, alpha, si, hemi_idx); del rnd; gc.collect()
    print(system, "rnd counted", round(time.time()-t0, 1), flush=True)

# aggregate over systems (hemisphere pair) -> [void, radial, bin]
def agg(a): return a.sum(axis=1)
G_n, G_w, G_w2, R_n, EXP = agg(gal_n), agg(gal_w), agg(gal_w2), agg(rnd_n), agg(expected)
CG_n, CG_w, CG_w2, CR_n, CEXP = agg(c_gal_n), agg(c_gal_w), agg(c_gal_w2), agg(c_rnd_n), agg(c_expected)

def delta_arr(gw, exp):
    return np.where(exp > 0, (gw-exp)/np.where(exp > 0, exp, 1.0), np.nan)
DELTA = delta_arr(G_w, EXP)          # [void, radial, bin]
CDELTA = delta_arr(CG_w, CEXP)       # [void, radial, width]

def summ(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    if len(a) == 0: return {"n": 0, "mean": None, "median": None}
    return {"n": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)),
            "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0}

def pooled(gw, exp):
    return float((gw.sum()-exp.sum())/exp.sum()) if exp.sum() > 0 else None

def obs_frac(vi, bi):
    lo, hi = void_z[vi]+BIN_EDGES[bi], void_z[vi]+BIN_EDGES[bi+1]
    ov = max(0.0, min(hi, 0.70)-max(lo, 0.15))
    return ov/0.01

# group profiles
profiles = {}
for g, idx in GROUPS.items():
    profiles[g] = {}
    for ri, rname in enumerate(RADIAL):
        bins = []
        for bi in range(NB):
            gw, exp = G_w[idx, ri, bi], EXP[idx, ri, bi]
            neff = np.where(G_w2[idx, ri, bi] > 0,
                            gw**2/np.where(G_w2[idx, ri, bi] > 0, G_w2[idx, ri, bi], 1), 0)
            bins.append({
                "dz_lo": float(BIN_EDGES[bi]), "dz_hi": float(BIN_EDGES[bi+1]),
                "delta_mean_pervoid": summ(DELTA[idx, ri, bi])["mean"],
                "delta_median_pervoid": summ(DELTA[idx, ri, bi])["median"],
                "delta_pooled": pooled(gw, exp),
                "n_voids_defined": int(np.isfinite(DELTA[idx, ri, bi]).sum()),
                "gal_n_total": float(G_n[idx, ri, bi].sum()),
                "gal_w_total": float(gw.sum()), "gal_w2_total": float(G_w2[idx, ri, bi].sum()),
                "neff_mean_pervoid": float(neff.mean()),
                "rnd_n_total": float(R_n[idx, ri, bi].sum()),
                "expected_total": float(exp.sum()),
                "expected_mean_pervoid": float(exp.mean()),
                "obs_frac_mean": float(np.mean([obs_frac(vi, bi) for vi in idx]))})
        profiles[g][rname] = bins

# cumulative direct + bin-sum reconciliation (cum1theta and cum0.5)
cum = {}
for g, idx in GROUPS.items():
    cum[g] = {}
    for ri, rname in enumerate(RADIAL):
        rows = []
        for wi, width in enumerate(CUM_W):
            nbins = int(round(2*width/0.01)); start = 10-nbins//2
            bs_gw = G_w[idx, ri, start:start+nbins].sum(axis=1)
            bs_exp = EXP[idx, ri, start:start+nbins].sum(axis=1)
            bs_delta = delta_arr(bs_gw, bs_exp)
            rows.append({
                "width": width,
                "direct_delta_mean": summ(CDELTA[idx, ri, wi])["mean"],
                "direct_delta_median": summ(CDELTA[idx, ri, wi])["median"],
                "direct_delta_pooled": pooled(CG_w[idx, ri, wi], CEXP[idx, ri, wi]),
                "binsum_delta_mean": summ(bs_delta)["mean"],
                "binsum_delta_pooled": pooled(bs_gw, bs_exp),
                "diff_mean_direct_minus_binsum": (
                    summ(CDELTA[idx, ri, wi])["mean"] - summ(bs_delta)["mean"]
                    if summ(CDELTA[idx, ri, wi])["mean"] is not None and summ(bs_delta)["mean"] is not None else None),
                "gal_n_direct_total": float(CG_n[idx, ri, wi].sum()),
                "gal_w_direct_total": float(CG_w[idx, ri, wi].sum()),
                "expected_direct_total": float(CEXP[idx, ri, wi].sum()),
                "gal_w_binsum_total": float(bs_gw.sum()),
                "expected_binsum_total": float(bs_exp.sum())})
        cum[g][rname] = rows

boundary = {}
for g, idx in GROUPS.items():
    boundary[g] = {str(w): {"gal_at_minus": float(bnd[idx, wi, 0, 0].sum()),
                            "gal_at_plus": float(bnd[idx, wi, 1, 0].sum()),
                            "rnd_at_minus": float(bnd[idx, wi, 0, 1].sum()),
                            "rnd_at_plus": float(bnd[idx, wi, 1, 1].sum())}
                   for wi, w in enumerate(CUM_W)}

# per-system profiles (cum1theta, pooled + mean) for voids in that hemisphere
per_system = {}
for si, system in enumerate(SYSTEMS):
    hemi = system.split()[1]
    hemi_idx = np.where(np.array([s.split()[1] for s in sys673]) == hemi)[0]
    d_sys = delta_arr(gal_w[:, si, 5, :], expected[:, si, 5, :])
    per_system[system] = {
        "alpha": cats[system]["alpha"],
        "bins_cum1theta": [{
            "dz_lo": float(BIN_EDGES[bi]),
            "delta_mean_pervoid_hemi_voids": summ(d_sys[hemi_idx, bi])["mean"],
            "delta_pooled_hemi_voids": pooled(gal_w[hemi_idx, si, 5, bi], expected[hemi_idx, si, 5, bi]),
            "gal_n_total": float(gal_n[hemi_idx, si, 5, bi].sum()),
            "expected_total": float(expected[hemi_idx, si, 5, bi].sum())} for bi in range(NB)]}
    # group x system pooled cum1
    per_system[system]["group_pooled_cum1theta"] = {
        g: [pooled(gal_w[idx, si, 5, bi], expected[idx, si, 5, bi]) for bi in range(NB)]
        for g, idx in GROUPS.items()}

# comoving distances per group median zv
comoving = {}
for g, idx in GROUPS.items():
    zv = float(np.median(void_z[idx]))
    comoving[g] = {"median_z_void": zv, "bins": [{
        "dz_lo": float(BIN_EDGES[bi]), "dz_hi": float(BIN_EDGES[bi+1]),
        "dchi_lo_mpc_h": float(dc_of(zv+BIN_EDGES[bi]) - dc_of(zv)),
        "dchi_hi_mpc_h": float(dc_of(zv+BIN_EDGES[bi+1]) - dc_of(zv)),
        "dchi_centre_mpc_h": float(dc_of(zv+(BIN_EDGES[bi]+BIN_EDGES[bi+1])/2) - dc_of(zv))}
        for bi in range(NB)]}

# correlations d0 vs delta (cum1, centre bins and cumulative widths)
def corr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3: return {"n": int(m.sum())}
    xx, yy = x[m], y[m]
    rx = np.argsort(np.argsort(xx)).astype(float); ry = np.argsort(np.argsort(yy)).astype(float)
    return {"n": int(m.sum()), "pearson_r": float(np.corrcoef(xx, yy)[0, 1]),
            "spearman_r": float(np.corrcoef(rx, ry)[0, 1])}
correlations = {}
for scope, idx in [("all673", np.arange(673)), ("inside131", idx131),
                   ("outside542", idx542), ("lowz14", idx14)]:
    correlations[scope] = {
        "cum1theta_bins": [corr(d0[idx], DELTA[idx, 5, bi]) for bi in range(NB)],
        "cum1theta_cumulative_widths": [corr(d0[idx], CDELTA[idx, 5, wi]) for wi in range(len(CUM_W))],
        "annuli_narrow_samez_absdz_le_0p02": None}
# annuli narrow same-z |dz|<=0.02 direct-ish: bins 8..11 is [-0.02,0.02); note boundary
for scope, idx in [("all673", np.arange(673)), ("inside131", idx131), ("lowz14", idx14)]:
    vals = []
    for ri in range(4):
        gw = G_w[idx, ri, 8:12].sum(axis=1); exp = EXP[idx, ri, 8:12].sum(axis=1)
        vals.append(corr(d0[idx], delta_arr(gw, exp)))
    correlations[scope]["annuli_narrow_samez_bins_m0p02_p0p02"] = vals

# centre asymmetry + summary shape numbers
shape_summary = {}
for g, idx in GROUPS.items():
    for ri, rname in [(4, "cum_0p5theta"), (5, "cum_1theta")]:
        prof = profiles[g][rname]
        means = [b["delta_mean_pervoid"] for b in prof]
        shape_summary.setdefault(g, {})[rname] = {
            "centre2_mean_of_bin_means": float(np.nanmean(means[9:11])),
            "left_centre_bin_m0p01_0": means[9], "right_centre_bin_0_p0p01": means[10],
            "asymmetry_right_minus_left": (means[10]-means[9]) if None not in means[9:11] else None,
            "peak_bin_dz_lo": float(BIN_EDGES[int(np.nanargmax([m if m is not None else -9 for m in means]))]),
            "peak_bin_mean": float(np.nanmax([m for m in means if m is not None]))}

per_void = []
for i in range(nv):
    rec = {"system": str(sys673[i]), "void_id": int(pv[i]["void_id"]),
           "z_void": float(void_z[i]), "theta_deg": float(void_th[i]),
           "inside_act131": bool(inside[i]), "lowz_north_inside14": bool(i in set(idx14.tolist())),
           "d0_x1e4": float(d0[i]) if np.isfinite(d0[i]) else None,
           "obs_frac_bins": [float(obs_frac(i, bi)) for bi in range(NB)]}
    for ri, rname in enumerate(RADIAL):
        rec[rname] = {
            "delta_bins": [float(DELTA[i, ri, bi]) if np.isfinite(DELTA[i, ri, bi]) else None for bi in range(NB)],
            "gal_n_bins": [float(x) for x in G_n[i, ri]],
            "gal_w_bins": [float(x) for x in G_w[i, ri]],
            "gal_w2_bins": [float(x) for x in G_w2[i, ri]],
            "rnd_n_bins": [float(x) for x in R_n[i, ri]],
            "expected_bins": [float(x) for x in EXP[i, ri]],
            "cum_delta_direct": [float(CDELTA[i, ri, wi]) if np.isfinite(CDELTA[i, ri, wi]) else None for wi in range(len(CUM_W))],
            "cum_gal_w_direct": [float(x) for x in CG_w[i, ri]],
            "cum_expected_direct": [float(x) for x in CEXP[i, ri]]}
    per_void.append(rec)

result = {"round": "v205", "timestamp_jst": now_jst(),
          "label": "exploratory/post-hoc; frozen v191 unchanged; descriptive only",
          "design_file": "v205_design.md", "design_sha256": DESIGN_SHA,
          "design_drive_id": DESIGN_DRIVE_ID, "seed": SEED,
          "definitions": {
              "dz": "z_gal-z_void; negative foreground, positive background",
              "bins": "20 bins width0.01 [-0.10,0.10], left-inclusive, final incl +0.10; dz=0 in [0,0.01)",
              "cumulative": "|dz|<0.01/0.02/0.03/0.05 direct from raw; bin-sum diff recorded",
              "annuli": "[0,0.5th),[0.5,1th),[1,1.5th),[1.5,2th] left-inclusive final outer incl",
              "cum_radii_note": "cum0.5=ann0, cum1=ann0+ann1; angle exactly 0.5/1theta falls in next annulus",
              "weight": "WEIGHT_SYSTOT*(WEIGHT_CP+WEIGHT_NOZ-1); no FKP; random weight 1",
              "alpha": "per system, v204 definition, not re-estimated per bin",
              "comoving": "Mpc/h, Omega_m0.315 Omega_L0.685 H0.674; RSD included, observed redshift space",
              "d0_source": "v204_checks.json per-void Planck kappa centre d"},
          "catalogues": {s: {"alpha": cats[s]["alpha"], **cats[s]["gal_meta"],
                             "rnd_n_std": cats[s]["rnd_meta"]["n_std"],
                             "rnd_n_total": cats[s]["rnd_meta"]["n_total"]} for s in SYSTEMS},
          "kappa_d0_group_means_x1e4": kappa_check,
          "bin_edges_dz": [float(x) for x in BIN_EDGES],
          "group_profiles": profiles, "cumulative": cum, "boundary_counts_cum1theta": boundary,
          "per_system": per_system, "comoving_mpc_h": comoving,
          "correlations_d0_vs_delta": correlations, "shape_summary": shape_summary,
          "per_void": per_void, "cache": "not used",
          "warnings": ["exploratory/post-hoc; 14 post-selected, 117 remainder not independent",
                       "descriptive only, no significance/p",
                       "dz is observed redshift space incl RSD; not physical distance",
                       "galaxy biased tracer; unobserved z not interpolated, missing not zero",
                       "many bins/annuli/groups: all published, peak descriptive"]}
(BH / "v205_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
print("json written", round(time.time()-t0, 1), flush=True)

def fmt(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.{nd}f}"
md = ["# v205 Δzプロファイル＋環帯（探索的・事後、2026-12-24）", "",
      "凍結v191無判定不変。記述のみ。設計追記版を計算前にDrive単独先行共有"
      f"（id {DESIGN_DRIVE_ID}、sha256 `{DESIGN_SHA}`）。", "",
      "## Δzプロファイル δ平均（cum1θ、ボイド別平均）", "",
      "| Δzビン | 14件 | 残り117件 | 内側131件 | 外側542件 | 14件期待値/件 |",
      "|---|---|---|---|---|---:|"]
for bi in range(NB):
    row = [f"[{BIN_EDGES[bi]:+.2f},{BIN_EDGES[bi+1]:+.2f})" + ("含む" if bi == 19 else "")]
    for g in GROUPS:
        row.append(fmt(profiles[g]["cum_1theta"][bi]["delta_mean_pervoid"]))
    row.append(f"{profiles['lowz_north_inside14']['cum_1theta'][bi]['expected_mean_pervoid']:.1f}")
    md.append("| " + " | ".join(row) + " |")
md += ["", "## Δzプロファイル δ平均（cum0.5θ）", "",
       "| Δzビン | 14件 | 残り117件 | 内側131件 | 外側542件 |", "|---|---|---|---|---|"]
for bi in range(NB):
    row = [f"[{BIN_EDGES[bi]:+.2f},{BIN_EDGES[bi+1]:+.2f})"]
    for g in GROUPS:
        row.append(fmt(profiles[g]["cum_0p5theta"][bi]["delta_mean_pervoid"]))
    md.append("| " + " | ".join(row) + " |")
md += ["", "## 累積（直接集計、cum1θ）δ平均 / ビン合算との差", "",
       "| 幅 | 14件 | 残り117件 | 内側131件 | 外側542件 | 14件差 |", "|---|---|---|---|---|---:|"]
for wi, w in enumerate(CUM_W):
    row = [f"|Δz|<{w}"]
    for g in GROUPS:
        row.append(fmt(cum[g]["cum_1theta"][wi]["direct_delta_mean"]))
    row.append(fmt(cum["lowz_north_inside14"]["cum_1theta"][wi]["diff_mean_direct_minus_binsum"], 4))
    md.append("| " + " | ".join(row) + " |")
md += ["", "境界値件数（cum1θ、14件）: " + json.dumps(boundary["lowz_north_inside14"], ensure_ascii=False)]
md += ["", "## 環帯 δ平均（狭同zビン合算[-0.02,+0.02)）", "",
       "| 環帯 | 14件 | 残り117件 | 内側131件 | 外側542件 |", "|---|---|---|---|---|"]
for ri in range(4):
    row = [RADIAL[ri]]
    for g, idx in GROUPS.items():
        gw = G_w[idx, ri, 8:12].sum(axis=1); exp = EXP[idx, ri, 8:12].sum(axis=1)
        row.append(fmt(summ(delta_arr(gw, exp))["mean"]))
    md.append("| " + " | ".join(row) + " |")
md += ["", "## 形状要約", "", "```json",
       json.dumps(shape_summary, ensure_ascii=False, indent=1), "```",
       "", "## 留保", ""] + [f"- {w}" for w in result["warnings"]]
(BH / "v205_checks.md").write_text("\n".join(md) + "\n")

inputs = [BH / "v205_checks.py", BH / "v205_design.md", BH / "v204_checks.json"]
for s in SYSTEMS:
    inputs += [cats[s]["gal_path"], cats[s]["rnd_path"]]
manifest = {"round": "v205", "timestamp_jst": now_jst(),
            "script_sha256_at_start": SCRIPT_SHA_AT_START,
            "design_file": "v205_design.md", "design_sha256": DESIGN_SHA,
            "design_shared_alone_before_calculation": f"Drive AI共有 (id {DESIGN_DRIVE_ID})",
            "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "cache_used": False, "seed": SEED,
            "inputs": {str(p.relative_to(BH.parent)): sha(p) for p in inputs},
            "elapsed_s": round(time.time()-t0, 1)}
(BH / "v205_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
print("done", round(time.time()-t0), flush=True)
