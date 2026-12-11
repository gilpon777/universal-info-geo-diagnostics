"""Sensitivity of the v128 stream-void overlap to the angular-radius definition.

Current (v127/v128): theta = arctan(Rv / (Dc/(1+z)))   [comoving Rv over angular-diameter distance]
Alternative:         theta = arctan(Rv / Dc)           [comoving over comoving]
Formula source: ChatGPT v127 review relayed 2026-12-11 (message 992e044f-1c03-4cda-8c81-ad163fcc9671),
recorded as a systematic in muse_reply_2026-12-11_v128.md lines 19-25.
Same void selection, stream endpoints, 60-point tracks and RA-rotation control
(seed 20261211, 200 draws) as v128_response.py; only theta changes.
"""
import json
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u

H = 0.674
vraw = np.loadtxt('/home/hatch/workspace/info_geo_diag/void_validation/data/V2_VIDE-nsa_v1_0_1_zobovoids.dat', skiprows=1)
v_xyz, v_z = vraw[:, 0:3], vraw[:, 3]
v_ra, v_dec, v_rad = vraw[:, 4], vraw[:, 5], vraw[:, 6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_gal = SkyCoord(ra=v_ra * u.deg, dec=v_dec * u.deg).galactic
sel = (v_z > 0.02) & (v_z < 0.114) & (v_rad >= 12.0) & (np.abs(v_gal.b.deg) > 20.0)
zz = v_z[sel]; Rv = v_rad[sel] / H; Dc = v_dc[sel] / H
ra, dec = v_ra[sel], v_dec[sel]
void_c = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)

theta_current = np.degrees(np.arctan2(Rv, Dc / (1 + zz)))
theta_comoving = np.degrees(np.arctan2(Rv, Dc))

streams = [(299.0,-44.0,309.1,-34.4),(221.3,12.0,236.1,4.6),(199.0,0.9,231.7,10.7),(230.1,11.8,245.1,9.1),
(319.3,-35.3,331.6,-55.7),(322.6,-17.7,329.8,-16.1),(69.0,-13.5,87.1,-18.2),(36.8,-5.7,35.0,-14.9),
(328.5,-30.0,334.9,-45.2),(3.7,4.3,3.7,-9.7),(145.4,-25.8,149.2,-18.9),(326.3,-63.0,334.8,-58.6),
(42.9,-28.9,46.1,-18.8),(98.8,-49.8,102.8,-46.1),(217.6,7.6,235.8,8.0),(160.9,-31.6,162.5,-20.7),
(215.8,15.8,201.9,14.1),(322.7,-16.0,329.5,-18.7),(72.5,-50.1,95.2,-43.2),(46.5,-37.1,51.9,-34.5),
(174.2,-23.0,183.1,-12.0)]

def frac_inside(a1, d1, a2, d2, theta):
    v1 = np.array([np.cos(np.radians(d1))*np.cos(np.radians(a1)), np.cos(np.radians(d1))*np.sin(np.radians(a1)), np.sin(np.radians(d1))])
    v2 = np.array([np.cos(np.radians(d2))*np.cos(np.radians(a2)), np.cos(np.radians(d2))*np.sin(np.radians(a2)), np.sin(np.radians(d2))])
    om = np.arccos(np.clip(v1 @ v2, -1, 1)); ts = np.linspace(0, 1, 60)
    pts = (np.sin((1-ts)*om)[:, None]*v1 + np.sin(ts*om)[:, None]*v2) / np.sin(om)
    pra = np.degrees(np.arctan2(pts[:, 1], pts[:, 0])) % 360
    pdec = np.degrees(np.arcsin(pts[:, 2]))
    pc = SkyCoord(ra=pra * u.deg, dec=pdec * u.deg)
    seps = pc[:, None].separation(void_c[None, :]).deg
    return float(np.mean(np.min(seps / theta[None, :], axis=1) < 1.0))

out = {'n_voids': int(sel.sum()), 'n_streams': len(streams),
       'theta_median_deg': {'current': float(np.median(theta_current)),
                            'comoving': float(np.median(theta_comoving))},
       'theta_ratio_comoving_over_current': {
           'median': float(np.median(theta_comoving / theta_current)),
           'min': float(np.min(theta_comoving / theta_current)),
           'max': float(np.max(theta_comoving / theta_current))}}
for label, theta in [('current', theta_current), ('comoving', theta_comoving)]:
    real = [frac_inside(*s, theta) for s in streams]
    rng = np.random.default_rng(20261211)
    counts, means = [], []
    for _ in range(200):
        fr = []
        for s in streams:
            off = rng.uniform(0, 360)
            fr.append(frac_inside((s[0]+off) % 360, s[1], (s[2]+off) % 360, s[3], theta))
        counts.append(sum(f > 0.9 for f in fr)); means.append(np.mean(fr))
    out[label] = dict(real_fracs=real,
                      real_count_gt09=int(sum(f > 0.9 for f in real)),
                      real_mean_frac=float(np.mean(real)),
                      random_count_mean=float(np.mean(counts)),
                      random_count_max=int(max(counts)),
                      random_count_ge_real=int(sum(c >= sum(f > 0.9 for f in real) for c in counts)),
                      random_mean_frac=float(np.mean(means)), n_random=200)
    print(label, out[label]['real_count_gt09'], round(out[label]['real_mean_frac'], 4),
          'random count mean', round(out[label]['random_count_mean'], 3),
          'max', out[label]['random_count_max'],
          'ge_real', out[label]['random_count_ge_real'], '/200')
print('theta median current/comoving', out['theta_median_deg'])
print('real frac changes (comoving-current):',
      [round(c - a, 3) for a, c in zip(out['current']['real_fracs'], out['comoving']['real_fracs'])])
json.dump(out, open('/home/hatch/workspace/bh_search/v128_theta_sensitivity.json', 'w'), indent=1)
print('saved')
