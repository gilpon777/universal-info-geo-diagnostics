import numpy as np, json
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u

CLAIM_CEILING = ("事前固定: 実測が条件付き分布の上位でも中央でも、主張できるのは"
  "「重なりの多さがNSAフットプリント近似の形で説明できるか否か」まで。"
  "前景・背景の物理的関連とは主張しない。フットプリントは発見範囲そのものではない。")

def unit(ra, dec):
    r, d = np.radians(ra), np.radians(dec)
    return np.array([np.cos(d)*np.cos(r), np.cos(d)*np.sin(r), np.sin(d)])

def signed_along(p, v1, v2):
    """signed angle from v1 toward v2 for point p projected on great circle"""
    n = np.cross(v1, v2); n /= np.linalg.norm(n)
    t = np.cross(n, v1)  # tangent at v1 toward v2
    proj = p - (p @ n) * n; proj /= np.linalg.norm(proj)
    return np.degrees(np.arctan2(proj @ t, proj @ v1))

# synthetic test
v1, v2 = unit(200, 10), unit(220, 10)
arc = np.degrees(np.arccos(np.clip(v1 @ v2, -1, 1)))
tests = {}
for label, (ra, dec) in dict(on_arc_mid=(210, 10.4), mirror_side=(190, 10.4),
                             extension=(230, 10.4), start=(200, 10), end=(220, 10)).items():
    a = signed_along(unit(ra, dec), v1, v2)
    tests[label] = dict(signed_angle_deg=float(a), inside_0_arc=bool(0 <= a <= arc))
assert tests['on_arc_mid']['inside_0_arc'] and not tests['mirror_side']['inside_0_arc']
assert not tests['extension']['inside_0_arc']
print('synthetic tests pass', tests)

H = 0.674
vraw = np.loadtxt('/home/hatch/workspace/info_geo_diag/void_validation/data/V2_VIDE-nsa_v1_0_1_zobovoids.dat', skiprows=1)
v_xyz, v_z, v_ra, v_dec, v_rad = vraw[:,0:3], vraw[:,3], vraw[:,4], vraw[:,5], vraw[:,6]
v_dc = np.linalg.norm(v_xyz, axis=1)
b = SkyCoord(ra=v_ra*u.deg, dec=v_dec*u.deg).galactic.b.deg
sel = (v_z>0.02)&(v_z<0.114)&(v_rad>=12.0)&(np.abs(b)>20.0)
ra, dec, zz = v_ra[sel], v_dec[sel], v_z[sel]
Rv, Dc = v_rad[sel]/H, v_dc[sel]/H
theta_com = np.degrees(np.arctan2(Rv, Dc))
theta_old = np.degrees(np.arctan2(Rv, Dc/(1+zz)))
print('voids', len(ra), 'theta_com med', np.median(theta_com))

gal = np.loadtxt('/home/hatch/workspace/info_geo_diag/void_validation/data/V2_nsa_v1_0_1_gal.txt', skiprows=1)
gra, gdec = gal[:,1], gal[:,2]

streams = [
 ('Patuxent',299.0,-44.0,309.1,-34.4),('Yaqui',221.3,12.0,236.1,4.6),
 ('Potomac',199.0,0.9,231.7,10.7),('Brazos',230.1,11.8,245.1,9.1),
 ('Mfolozi',319.3,-35.3,331.6,-55.7),('Yahara',322.6,-17.7,329.8,-16.1),
 ('Retaruke',69.0,-13.5,87.1,-18.2),('Phoenix ext.',36.8,-5.7,35.0,-14.9),
 ('Ravi ext.',328.5,-30.0,334.9,-45.2),('SGP-S ext.',3.7,4.3,3.7,-9.7),
 ('Allegheny',145.4,-25.8,149.2,-18.9),('Bandon',326.3,-63.0,334.8,-58.6),
 ('Magothy',42.9,-28.9,46.1,-18.8),('Spiti',98.8,-49.8,102.8,-46.1),
 ('Soan',217.6,7.6,235.8,8.0),('Skagit',160.9,-31.6,162.5,-20.7),
 ('Schuylkill',215.8,15.8,201.9,14.1),('Skykomish',322.7,-16.0,329.5,-18.7),
 ('Mula Mutha',72.5,-50.1,95.2,-43.2),('Anacostia',46.5,-37.1,51.9,-34.5),
 ('Monongahela',174.2,-23.0,183.1,-12.0)]

def sample_points(half_width):
    """per-stream RA/Dec sample arrays; band rows at perpendicular offsets"""
    out = []
    for name, a1, d1, a2, d2 in streams:
        v1, v2 = unit(a1,d1), unit(a2,d2)
        om = np.arccos(np.clip(v1@v2,-1,1))
        n = max(20, int(np.degrees(om)/0.1))
        ts = np.linspace(0,1,n)
        pts = (np.sin((1-ts)*om)[:,None]*v1 + np.sin(ts*om)[:,None]*v2)/np.sin(om)
        # verify signed along-angle within [0, arc]
        nrm = np.cross(v1,v2); nrm/=np.linalg.norm(nrm)
        rows = [pts]
        if half_width > 0:
            for s in (-1,1):
                off = np.radians(half_width)*s
                rows.append(pts*np.cos(off) + np.cross(nrm, pts)*np.sin(off))
        allp = np.vstack(rows)
        pra = np.degrees(np.arctan2(allp[:,1], allp[:,0])) % 360
        pdec = np.degrees(np.arcsin(np.clip(allp[:,2],-1,1)))
        out.append((name, pra, pdec, n))
    return out

def run(nside, theta, half_width):
    npix = hp.nside2npix(nside)
    void_mask = np.zeros(npix, bool)
    for r_, d_, t_ in zip(ra, dec, theta):
        pix = hp.query_disc(nside, hp.ang2vec(np.radians(90-d_), np.radians(r_)), np.radians(t_))
        void_mask[pix] = True
    fp_mask = np.zeros(npix, bool)
    fp_mask[hp.ang2pix(nside, np.radians(90-gdec), np.radians(gra))] = True
    samples = sample_points(half_width)
    rots = np.arange(7200)*0.05
    fp_frac = np.zeros(7200); mean_ov = np.zeros(7200)
    cnt90 = np.zeros(7200,int); cnt80 = np.zeros(7200,int); cnt95 = np.zeros(7200,int)
    per_stream_real = {}
    for i, drot in enumerate(rots):
        ovs = []; fp_all = []
        for name, pra, pdec, n in samples:
            pix = hp.ang2pix(nside, np.radians(90-pdec), np.radians((pra+drot)%360))
            # overlap per centreline column: any band row inside
            inv = void_mask[pix].reshape(-1, n)
            ov = float(np.mean(inv.any(axis=0)))
            ovs.append(ov); fp_all.append(fp_mask[pix])
            if i == 0: per_stream_real[name] = ov
        ovs = np.array(ovs)
        fp_frac[i] = float(np.mean(np.concatenate(fp_all)))
        mean_ov[i] = ovs.mean()
        cnt90[i] = int(np.sum(ovs>=0.90)); cnt80[i] = int(np.sum(ovs>=0.80)); cnt95[i] = int(np.sum(ovs>=0.95))
    real_fp, real_mean, real90 = fp_frac[0], mean_ov[0], int(cnt90[0])
    cond = np.abs(fp_frac-real_fp) <= 0.05; width = 5
    if cond.sum() < 200:
        cond = np.abs(fp_frac-real_fp) <= 0.10; width = 10
    res = dict(nside=nside, half_width_deg=half_width,
        void_sky_frac=float(void_mask.mean()), footprint_sky_frac=float(fp_mask.mean()),
        real=dict(footprint_frac=float(real_fp), mean_overlap=float(real_mean),
                  count90=real90, count80=int(cnt80[0]), count95=int(cnt95[0]),
                  per_stream_overlap=per_stream_real),
        conditional=dict(width_points=width, n_rotations=int(cond.sum()),
            count90_mean=float(cnt90[cond].mean()), count90_std=float(cnt90[cond].std()),
            count90_max=int(cnt90[cond].max()),
            mean_overlap_mean=float(mean_ov[cond].mean()), mean_overlap_std=float(mean_ov[cond].std()),
            p_count90=float(np.mean(cnt90[cond]>=real90)),
            p_mean_overlap=float(np.mean(mean_ov[cond]>=real_mean))),
        unconditional=dict(count90_mean=float(cnt90.mean()), p_count90=float(np.mean(cnt90>=real90))),
        rotations=dict(drot_deg=rots.tolist(), footprint_frac=fp_frac.tolist(),
                       mean_overlap=mean_ov.tolist(), count90=cnt90.tolist()))
    return res

main = run(256, theta_com, 0.5)
sens = dict(centreline=run(256, theta_com, 0.0), old_theta=run(256, theta_old, 0.5),
            nside512=run(512, theta_com, 0.5))
for k in sens: sens[k].pop('rotations')
out = dict(claim_ceiling_preregistered=CLAIM_CEILING, synthetic_tests=tests,
           theta_comoving_median_deg=float(np.median(theta_com)), main=main, sensitivity=sens)
json.dump(out, open('/home/hatch/workspace/bh_search/v134_footprint_rotation.json','w'), indent=1)
m = main
print('real fp', m['real']['footprint_frac'], 'mean_ov', m['real']['mean_overlap'], 'cnt90', m['real']['count90'])
print('cond', m['conditional'])
for k,v in sens.items(): print(k, v['real']['count90'], v['conditional'])
