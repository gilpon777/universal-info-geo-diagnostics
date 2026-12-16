#!/usr/bin/env python3
"""v163: BOSS void catalogues vs ACT DR6 mask overlap counts only.
No kappa values are read. Frozen rules v4 / 13 labels unchanged.

Catalogues:
- Mao et al. 2017 (BOSS DR12, ZOBOV) quality-cut table, 1228 voids,
  IOP MRT apjaa508et1_mrt.txt. The full 10643-void version was hosted at
  lss.phy.vanderbilt.edu/voids (unreachable 2026-12-16) and CDS VizieR
  J/ApJ/835/161 (bot-blocked); not retrieved.
- Nadathur 2016 (BOSS DR11, 8956 voids) hosted at
  icg.port.ac.uk/stable/nadathur/voids (unreachable); not retrieved.
Overlap uses the v162 ACT valid256 definition (frac of NSIDE4096 subpixels
with mask>=0.99, ud_grade to 256, then >=0.99), equatorial coordinates.
theta = atan(Reff / Dc), Reff in Mpc/h, Dc comoving in Mpc/h
(flat LCDM Om=0.315; h cancels). 11 bands as v151-v162.
"""
import hashlib, json
from pathlib import Path
import numpy as np
import healpy as hp

BASE = Path.home() / "workspace/info_geo_diag/void_validation/data"
MRT = BASE / "boss_voids/mao2017_mrt.txt"
NPZ = BASE / "act_dr6_lensing_v1/mask_act_dr6_baseline_nside256_equatorial.npz"
EDGES = [0, .125, .25, .375, .5, 1.0, 1.4, 1.8, 2.5, 3.6, 5.0, 7.0]

rows = []
for line in MRT.read_text().splitlines():
    p = line.split()
    if len(p) == 14 and p[0] in ("CMASS", "LOWZ"):
        rows.append((f"{p[0]} {p[1]}", int(p[2]), float(p[3]), float(p[4]),
                     float(p[5]), float(p[8])))
assert len(rows) == 1228, len(rows)
sample = np.array([r[0] for r in rows]); ra = np.array([r[2] for r in rows])
dec = np.array([r[3] for r in rows]); z = np.array([r[4] for r in rows])
reff = np.array([r[5] for r in rows])  # Mpc/h

# comoving distance in Mpc/h: Dc = (c/100) * int dz/E(z), c/100 = 2997.92458
zz = np.linspace(0, 1.0, 20001)
Ez = np.sqrt(0.315 * (1 + zz) ** 3 + 0.685)
Dc_grid = 2997.92458 * np.concatenate([[0], np.cumsum(
    0.5 * (1 / Ez[1:] + 1 / Ez[:-1]) * np.diff(zz))])
Dc = np.interp(z, zz, Dc_grid)
theta = np.degrees(np.arctan(reff / Dc))

_z = np.load(NPZ)
valid256 = _z["frac_ge_0p99"] >= 0.99
vec = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T

cov = np.zeros((len(rows), 11))
for i in range(len(rows)):
    c = hp.ang2vec(np.deg2rad(90 - dec[i]), np.deg2rad(ra[i]))
    pix = hp.query_disc(256, c, np.deg2rad(EDGES[-1] * theta[i]), inclusive=True)
    cosang = vec[pix] @ c
    edges_cos = np.cos(np.deg2rad(np.array(EDGES[1:]) * theta[i]))
    band = np.searchsorted(-edges_cos, -cosang)  # 0..10 inside, 11 outside
    for b in range(11):
        m = band == b
        cov[i, b] = valid256[pix[m]].mean() if m.any() else 0.0

pix_c = hp.ang2pix(256, np.deg2rad(90 - dec), np.deg2rad(ra))
centre_valid = valid256[pix_c]

def summ(mask):
    c = cov[mask]
    return {
        "n": int(mask.sum()),
        "n_centre_valid": int(centre_valid[mask].sum()),
        "frac_centre_valid": float(centre_valid[mask].mean()),
        "mean_band_coverage": c.mean(axis=0).tolist(),
        "n_centre_bands0_3_cov_ge_0p9": int((c[:, :4].min(axis=1) >= 0.9).sum()),
        "n_bands0_6_cov_ge_0p9": int((c[:, :7].min(axis=1) >= 0.9).sum()),
        "n_all11_cov_ge_0p9": int((c.min(axis=1) >= 0.9).sum()),
        "n_all11_cov_ge_0p5": int((c.min(axis=1) >= 0.5).sum()),
        "n_all11_cov_gt_0": int((c.min(axis=1) > 0).sum()),
        "theta_deg_median": float(np.median(theta[mask])),
        "theta_deg_q10_q90": [float(np.quantile(theta[mask], q)) for q in (.1, .9)],
        "z_median": float(np.median(z[mask])),
        "reff_mpc_h_median": float(np.median(reff[mask])),
    }

out = {
    "note": "overlap counts only; no kappa read; frozen v4/labels unchanged",
    "catalogues": {
        "mao2017_dr12_quality_cut": {
            "n": 1228, "source": "IOP MRT apjaa508et1_mrt.txt",
            "sha256": hashlib.sha256(MRT.read_bytes()).hexdigest(),
            "full_10643_retrieved": False,
            "full_note": "Vanderbilt host unreachable; CDS VizieR bot-blocked (2026-12-16)"},
        "nadathur2016_dr11": {
            "n_published": 8956, "retrieved": False,
            "note": "icg.port.ac.uk/stable/nadathur/voids unreachable (2026-12-16)"}},
    "act_valid256_definition": "frac of 4096-subpixels mask>=0.99, ud_grade 256, >=0.99 (v162)",
    "act_area_deg2_valid256": float(valid256.mean() * 41252.96),
    "theta_definition": "atan(Reff[Mpc/h]/Dc[Mpc/h]), flat LCDM Om=0.315",
    "band_edges_theta": EDGES,
    "all": summ(np.ones(len(rows), bool)),
    "by_sample": {s: summ(sample == s) for s in sorted(set(sample))},
}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
a = out["all"]
print("n", a["n"], "centre_valid", a["n_centre_valid"],
      "bands0-6>=0.9", a["n_bands0_6_cov_ge_0p9"],
      "all11>=0.9", a["n_all11_cov_ge_0p9"],
      "all11>=0.5", a["n_all11_cov_ge_0p5"])
for s, v in out["by_sample"].items():
    print(s, v["n"], v["n_centre_valid"], v["n_bands0_6_cov_ge_0p9"],
          v["n_all11_cov_ge_0p5"])
print("theta median", a["theta_deg_median"], "mean cov",
      np.round(a["mean_band_coverage"], 3))
