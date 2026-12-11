import numpy as np, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord
import astropy.units as u

H = 0.674
vraw = np.loadtxt('/home/hatch/workspace/info_geo_diag/void_validation/data/V2_VIDE-nsa_v1_0_1_zobovoids.dat', skiprows=1)
v_xyz, v_z = vraw[:, 0:3], vraw[:, 3]
v_ra, v_dec, v_rad = vraw[:, 4], vraw[:, 5], vraw[:, 6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_gal = SkyCoord(ra=v_ra*u.deg, dec=v_dec*u.deg).galactic
sel = (v_z > 0.02) & (v_z < 0.114) & (v_rad >= 12.0) & (np.abs(v_gal.b.deg) > 20.0)
ra, dec, zz = v_ra[sel], v_dec[sel], v_z[sel]
Rv = v_rad[sel]/H; Dc = v_dc[sel]/H
theta = np.degrees(np.arctan2(Rv, Dc/(1.0+zz)))
print('voids', len(ra), 'RA', ra.min(), ra.max(), 'Dec', dec.min(), dec.max(), 'theta med', np.median(theta))

streams = [
 ('Patuxent',299.0,-44.0,309.1,-34.4,9.6,'strong'),
 ('Yaqui',221.3,12.0,236.1,4.6,14.3,'strong'),
 ('Potomac',199.0,0.9,231.7,10.7,19.7,'strong'),
 ('Brazos',230.1,11.8,245.1,9.1,15.8,'strong'),
 ('Mfolozi',319.3,-35.3,331.6,-55.7,15.8,'strong'),
 ('Yahara',322.6,-17.7,329.8,-16.1,11.7,'strong'),
 ('Retaruke',69.0,-13.5,87.1,-18.2,31.5,'strong'),
 ('Phoenix ext.',36.8,-5.7,35.0,-14.9,12.7,'ext'),
 ('Ravi ext.',328.5,-30.0,334.9,-45.2,21.1,'ext'),
 ('SGP-S ext.',3.7,4.3,3.7,-9.7,11.3,'ext'),
 ('Allegheny',145.4,-25.8,149.2,-18.9,13.6,'additional'),
 ('Bandon',326.3,-63.0,334.8,-58.6,14.7,'additional'),
 ('Magothy',42.9,-28.9,46.1,-18.8,16.7,'additional'),
 ('Spiti',98.8,-49.8,102.8,-46.1,9.4,'additional'),
 ('Soan',217.6,7.6,235.8,8.0,17.4,'additional'),
 ('Skagit',160.9,-31.6,162.5,-20.7,13.1,'additional'),
 ('Schuylkill',215.8,15.8,201.9,14.1,21.5,'additional'),
 ('Skykomish',322.7,-16.0,329.5,-18.7,10.5,'additional'),
 ('Mula Mutha',72.5,-50.1,95.2,-43.2,9.1,'additional'),
 ('Anacostia',46.5,-37.1,51.9,-34.5,14.1,'additional'),
 ('Monongahela',174.2,-23.0,183.1,-12.0,12.8,'additional'),
]

void_c = SkyCoord(ra=ra*u.deg, dec=dec*u.deg)
results = []
for name, a1, d1, a2, d2, dist, kind in streams:
    # sample track great-circle-ish by slerp
    c1 = SkyCoord(ra=a1*u.deg, dec=d1*u.deg); c2 = SkyCoord(ra=a2*u.deg, dec=d2*u.deg)
    sep12 = c1.separation(c2).deg
    ts = np.linspace(0, 1, max(50, int(sep12*10)))
    # slerp in unit vectors
    v1 = np.array([np.cos(np.radians(d1))*np.cos(np.radians(a1)), np.cos(np.radians(d1))*np.sin(np.radians(a1)), np.sin(np.radians(d1))])
    v2 = np.array([np.cos(np.radians(d2))*np.cos(np.radians(a2)), np.cos(np.radians(d2))*np.sin(np.radians(a2)), np.sin(np.radians(d2))])
    om = np.arccos(np.clip(v1@v2, -1, 1))
    pts = (np.sin((1-ts)*om)[:,None]*v1 + np.sin(ts*om)[:,None]*v2)/np.sin(om)
    pra = np.degrees(np.arctan2(pts[:,1], pts[:,0])) % 360
    pdec = np.degrees(np.arcsin(pts[:,2]))
    pc = SkyCoord(ra=pra*u.deg, dec=pdec*u.deg)
    # separation to nearest void centre, normalised by that void theta
    seps = pc[:, None].separation(void_c[None, :]).deg
    ratio = seps / theta[None, :]
    j = np.argmin(ratio, axis=1)
    min_ratio = ratio[np.arange(len(ts)), j]
    frac_inside = float(np.mean(min_ratio < 1.0))
    k = int(np.argmin(min_ratio))
    results.append(dict(name=name, kind=kind, dist_kpc=dist, track_deg=float(sep12),
                        frac_track_inside_void=float(frac_inside),
                        min_ratio=float(min_ratio[k]),
                        nearest_void=dict(ra=float(ra[j[k]]), dec=float(dec[j[k]]),
                                          z=float(zz[j[k]]), theta_deg=float(theta[j[k]]),
                                          sep_deg=float(seps[k, j[k]]))))
    print(name, kind, 'track', round(sep12,1), 'frac_inside', round(frac_inside,3), 'min_ratio', round(float(min_ratio[k]),2))

json.dump(results, open('/home/hatch/workspace/bh_search/overlay_streams_voids.json','w'), indent=1)

# plot Mollweide in RA/Dec
def wrap(x): return np.radians(((x+180) % 360) - 180)
fig = plt.figure(figsize=(13, 7))
ax = fig.add_subplot(111, projection='mollweide')
ax.scatter(-wrap(ra), np.radians(dec), s=14, c='tab:blue', alpha=0.55, label='voids 441 (z 0.02-0.114)')
for name, a1, d1, a2, d2, dist, kind in streams:
    col = 'tab:red' if kind=='strong' else ('tab:orange' if kind=='additional' else 'gray')
    v1 = np.array([np.cos(np.radians(d1))*np.cos(np.radians(a1)), np.cos(np.radians(d1))*np.sin(np.radians(a1)), np.sin(np.radians(d1))])
    v2 = np.array([np.cos(np.radians(d2))*np.cos(np.radians(a2)), np.cos(np.radians(d2))*np.sin(np.radians(a2)), np.sin(np.radians(d2))])
    om = np.arccos(np.clip(v1@v2, -1, 1)); ts = np.linspace(0, 1, 100)
    pts = (np.sin((1-ts)*om)[:,None]*v1 + np.sin(ts*om)[:,None]*v2)/np.sin(om)
    pra = np.degrees(np.arctan2(pts[:,1], pts[:,0])) % 360
    pdec = np.degrees(np.arcsin(pts[:,2]))
    x = -wrap(pra); x[np.abs(np.diff(x, prepend=x[0])) > np.pi] = np.nan
    ax.plot(x, np.radians(pdec), '-', color=col, lw=2 if kind=='strong' else 1.2, alpha=0.85)
    mid = SkyCoord(ra=a1*u.deg, dec=d1*u.deg).position_angle(SkyCoord(ra=a2*u.deg, dec=d2*u.deg))
    cmid = SkyCoord(ra=a1*u.deg, dec=d1*u.deg).directional_offset_by(mid, om/2*u.rad)
    ax.text(-wrap(np.array([cmid.ra.deg]))[0], np.radians(cmid.dec.deg), name, fontsize=7, color=col, ha='center')
ax.grid(True, alpha=0.3)
ax.set_title('Voids (441) x Wayfinding stream candidates (21)  RA/Dec Mollweide')
ax.legend(loc='lower left', fontsize=9)
fig.tight_layout()
fig.savefig('/home/hatch/workspace/bh_search/overlay_streams_voids.png', dpi=150)
print('saved png/json')
