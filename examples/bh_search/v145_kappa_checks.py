"""v145: Claude v143 / ChatGPT v143-A checks. No significance. No sharing.
(1) Paired inside/outside footprint diff, same void subset per realization.
(2) index 215/382 info; median, trimmed, inverse-variance weighted mean.
Inverse-variance: per-void variance proxy = var_disc/n_disc + var_ann/n_ann
from NSIDE256 pixels (correlated pixels; proxy only, stated)."""
from __future__ import annotations
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy import stats

BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
H = 0.674
vraw = np.loadtxt(DATA / "V2_VIDE-nsa_v1_0_1_zobovoids.dat", skiprows=1)
v_xyz, v_z = vraw[:, 0:3], vraw[:, 3]
v_ra, v_dec, v_rad = vraw[:, 4], vraw[:, 5], vraw[:, 6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_gal = SkyCoord(ra=v_ra * u.deg, dec=v_dec * u.deg).galactic
sel = (v_z > 0.02) & (v_z < 0.114) & (v_rad >= 12.0) & (np.abs(v_gal.b.deg) > 20.0)
idx_sel = np.where(sel)[0]
lon, lat = v_gal.l.deg[sel], v_gal.b.deg[sel]
ra_s, dec_s, z_s = v_ra[sel], v_dec[sel], v_z[sel]
Rv = v_rad[sel] / H; Dc = v_dc[sel] / H
TH = np.degrees(np.arctan2(Rv, Dc)); N = int(sel.sum())
k512 = hp.smoothing(hp.read_map(DATA / "planck_kappa_mv_512.fits"), fwhm=np.deg2rad(0.5))
K256 = hp.ud_grade(k512, 256)
VEC256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T

def measure1(args):
    lo, la, th = args
    c = hp.ang2vec(np.deg2rad(90.0 - la), np.deg2rad(lo))
    pix = hp.query_disc(256, c, np.deg2rad(1.8 * th), inclusive=True)
    cosang = VEC256[pix] @ c; vals = K256[pix]
    d = vals[cosang > np.cos(np.deg2rad(th))]
    a = vals[(cosang <= np.cos(np.deg2rad(1.4 * th))) & (cosang > np.cos(np.deg2rad(1.8 * th)))]
    var = d.var() / len(d) + a.var() / len(a)
    return d.mean() - a.mean(), var

def measure_many(lons, lats, ths, pool):
    r = pool.map(measure1, [(float(a), float(b), float(t)) for a, b, t in zip(lons, lats, ths)], chunksize=64)
    return np.array([x[0] for x in r]), np.array([x[1] for x in r])

gal = np.loadtxt(DATA / "V2_nsa_v1_0_1_gal.txt", skiprows=1)
g_gal = SkyCoord(ra=gal[:, 1] * u.deg, dec=gal[:, 2] * u.deg).galactic
gok = np.abs(g_gal.b.deg) > 20.0
gl, gb = g_gal.l.deg[gok], g_gal.b.deg[gok]
occ64 = np.zeros(hp.nside2npix(64), bool)
occ64[hp.ang2pix(64, np.deg2rad(90.0 - gb), np.deg2rad(gl))] = True
def in_fp(lons, lats):
    return occ64[hp.ang2pix(64, np.deg2rad(90.0 - np.asarray(lats)), np.deg2rad(np.asarray(lons) % 360.0))]

th_v = np.deg2rad(90.0 - lat); ph_v = np.deg2rad(lon)
C = np.stack([np.sin(th_v)*np.cos(ph_v), np.sin(th_v)*np.sin(ph_v), np.cos(th_v)], axis=1)
E1 = np.stack([-np.sin(ph_v), np.cos(ph_v), np.zeros(N)], axis=1)
E2 = np.cross(C, E1)
out = {"date": "2026-12-14", "n_voids": N, "note": "checks only; no significance evaluation"}

with Pool(4) as pool:
    real, var = measure_many(lon, lat, TH, pool)
    w = 1.0 / var
    loo = np.array([np.delete(real, i).mean() for i in range(N)])
    out["real_mult1"] = {
        "mean": float(real.mean()), "median": float(np.median(real)),
        "trimmed_mean_5pct": float(stats.trim_mean(real, 0.05)),
        "trimmed_mean_10pct": float(stats.trim_mean(real, 0.10)),
        "inverse_variance_weighted_mean": float(np.sum(w*real)/np.sum(w)),
        "inv_var_note": "per-void pixel-scatter variance proxy; pixels correlated, proxy only",
        "loo_argmin": int(loo.argmin()), "loo_argmax": int(loo.argmax())}
    for i in (215, 382):
        out["real_mult1"][f"index_{i}"] = {
            "catalogue_row": int(idx_sel[i]), "ra_deg": float(ra_s[i]), "dec_deg": float(dec_s[i]),
            "l_deg": float(lon[i]), "b_deg": float(lat[i]), "z": float(z_s[i]),
            "theta_deg": float(TH[i]), "Rv_Mpc": float(Rv[i]), "real_value": float(real[i]),
            "loo_mean_excluding": float(loo[i])}
    print({k: (v*1e4 if isinstance(v, float) else v) for k, v in out["real_mult1"].items() if not isinstance(v, dict)}, flush=True)
    for i in (215, 382):
        d = out["real_mult1"][f"index_{i}"]
        print(i, "ra/dec", round(d["ra_deg"],2), round(d["dec_deg"],2), "b", round(d["b_deg"],2),
              "theta", round(d["theta_deg"],2), "real x1e4", round(d["real_value"]*1e4,2), flush=True)

    out["paired_inside_outside"] = {}
    for delta in (2.0, 5.0, 10.0):
        dmin = 3.6*TH + delta; dmax = dmin + 7.0
        rng = np.random.default_rng(20261218)
        pin, pout, nin, nout, cin, cout, rin, rout = [], [], [], [], [], [], [], []
        for s in range(150):
            lo_o = np.zeros(N); la_o = np.zeros(N); valid = np.zeros(N, bool)
            remaining = np.arange(N); tries = 0
            while len(remaining) > 0 and tries < 500:
                tries += 1; m_ = len(remaining)
                az = rng.uniform(0, 2*np.pi, m_)
                cosr = rng.uniform(np.cos(np.deg2rad(dmax[remaining])), np.cos(np.deg2rad(dmin[remaining])))
                r = np.arccos(np.clip(cosr, -1, 1))
                tang = np.cos(az)[:,None]*E1[remaining] + np.sin(az)[:,None]*E2[remaining]
                P = np.cos(r)[:,None]*C[remaining] + np.sin(r)[:,None]*tang
                la_c = 90.0 - np.degrees(np.arccos(np.clip(P[:,2], -1, 1)))
                lo_c = np.degrees(np.arctan2(P[:,1], P[:,0])) % 360.0
                ok = np.abs(la_c) > 20.0
                lo_o[remaining[ok]] = lo_c[ok]; la_o[remaining[ok]] = la_c[ok]
                valid[remaining[ok]] = True; remaining = remaining[~ok]
            v, _ = measure_many(lo_o[valid], la_o[valid], TH[valid], pool)
            fp = in_fp(lo_o[valid], la_o[valid]); rv = real[valid]
            pin.append((rv[fp]-v[fp]).mean()); pout.append((rv[~fp]-v[~fp]).mean())
            nin.append(int(fp.sum())); nout.append(int((~fp).sum()))
            cin.append(v[fp].mean()); cout.append(v[~fp].mean())
            rin.append(rv[fp].mean()); rout.append(rv[~fp].mean())
        def st(x):
            x = np.asarray(x); return {"mean": float(x.mean()), "se": float(x.std()/np.sqrt(len(x))), "stack_std": float(x.std())}
        rec = {"paired_diff_inside": st(pin), "paired_diff_outside": st(pout),
               "n_inside_mean": float(np.mean(nin)), "n_outside_mean": float(np.mean(nout)),
               "centre_inside": st(cin), "centre_outside": st(cout),
               "real_mean_inside_subset": st(rin), "real_mean_outside_subset": st(rout)}
        out["paired_inside_outside"][f"delta_{int(delta)}deg"] = rec
        print(f"Delta {delta}: paired_in {np.mean(pin)*1e4:.3f} paired_out {np.mean(pout)*1e4:.3f} "
              f"n_in {np.mean(nin):.1f} centre_in {np.mean(cin)*1e4:.3f} real_in {np.mean(rin)*1e4:.3f}", flush=True)

(BH / "v145_kappa_checks.json").write_text(json.dumps(out, indent=2))
print("saved")
