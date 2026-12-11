import numpy as np, json
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.cosmology import Planck18

PROF_R = np.array([0.0,0.5,0.8,0.95,1.07,1.25,1.6,2.0])
PROF_G = np.array([0.007,0.05,0.25,0.70,1.55,1.15,1.02,1.00])
def delta_of(x, bias=1.0):
    return (np.interp(x, PROF_R, PROF_G, left=PROF_G[0], right=1.0)-1.0)/bias
def los_int(b, bias=1.0, n=400):
    lmax = np.sqrt(max(4.0-b*b,0.0))
    if lmax == 0: return 0.0
    ls = np.linspace(-lmax, lmax, n)
    return np.trapezoid(delta_of(np.sqrt(b*b+ls*ls), bias), ls)
def disc_mean(bias=1.0, nb=21, nlos=400):
    bs = np.linspace(0,1,nb); ints = np.array([los_int(b,bias,nlos) for b in bs])
    return np.trapezoid(ints*2*bs, bs)
def ann_mean(bias=1.0, nb=21, nlos=400, r1=1.4, r2=1.8):
    bs = np.linspace(r1,r2,nb); ints = np.array([los_int(b,bias,nlos) for b in bs])
    return np.trapezoid(ints*2*bs, bs)/(r2*r2-r1*r1)

H0=Planck18.H0.value; Om=Planck18.Om0; c=299792.458; H=0.674
vraw=np.loadtxt('/home/hatch/workspace/info_geo_diag/void_validation/data/V2_VIDE-nsa_v1_0_1_zobovoids.dat',skiprows=1)
v_xyz,v_z=vraw[:,0:3],vraw[:,3]; v_ra,v_dec,v_rad=vraw[:,4],vraw[:,5],vraw[:,6]
v_dc=np.linalg.norm(v_xyz,axis=1)
v_gal=SkyCoord(ra=v_ra*u.deg,dec=v_dec*u.deg).galactic
sel=(v_z>0.02)&(v_z<0.114)&(v_rad>=12.0)&(np.abs(v_gal.b.deg)>20.0)
zz=v_z[sel]; Rv=v_rad[sel]/H; Dc=v_dc[sel]/H
chi_s=Planck18.comoving_distance(1100).value
pref=1.5*Om*(H0/c)**2*(1+zz)*Dc*(1-Dc/chi_s)*Rv
out={}
for bias in [0.7,0.8,1.0,1.2,1.5]:
    dm=disc_mean(bias); am=ann_mean(bias)
    out[f'bias{bias}']=dict(disc=float((pref*dm).mean()), compensated=float((pref*(dm-am)).mean()),
                            disc_int=float(dm), ann_int=float(am))
    print(bias, out[f'bias{bias}'])
for nb,nlos in [(21,200),(21,400),(41,800),(81,1600)]:
    dm=disc_mean(1.0,nb,nlos); am=ann_mean(1.0,nb,nlos)
    print('conv',nb,nlos,'disc',float((pref*dm).mean()),'comp',float((pref*(dm-am)).mean()))
    out[f'conv{nb}_{nlos}']=dict(disc=float((pref*dm).mean()),compensated=float((pref*(dm-am)).mean()))
# A with compensated kappa template bias=1
meas=np.array([-3.51e-4,-5.49e-4,0.416]); sig=np.array([4.16e-4,2.70e-4,1.154])
for label,kt in [('disc',out['bias1.0']['disc']),('compensated',out['bias1.0']['compensated'])]:
    tmpl=np.array([kt,-2.35e-4,-0.079]); C=np.diag(sig**2); C[0,1]=C[1,0]=0.51*sig[0]*sig[1]; Ci=np.linalg.inv(C)
    A=(tmpl@Ci@meas)/(tmpl@Ci@tmpl); sA=1/np.sqrt(tmpl@Ci@tmpl)
    print(label,'kappa',kt,'A',A,'+-',sA)
    out[label+'_A']=dict(A=float(A),sA=float(sA))

# stream random control: rotate each track in RA by random offset, keep Dec/length
ra,dec= v_ra[sel],v_dec[sel]
theta=np.degrees(np.arctan2(Rv, Dc/(1+zz)))
void_c=SkyCoord(ra=ra*u.deg,dec=dec*u.deg)
streams=[(299.0,-44.0,309.1,-34.4),(221.3,12.0,236.1,4.6),(199.0,0.9,231.7,10.7),(230.1,11.8,245.1,9.1),
(319.3,-35.3,331.6,-55.7),(322.6,-17.7,329.8,-16.1),(69.0,-13.5,87.1,-18.2),(36.8,-5.7,35.0,-14.9),
(328.5,-30.0,334.9,-45.2),(3.7,4.3,3.7,-9.7),(145.4,-25.8,149.2,-18.9),(326.3,-63.0,334.8,-58.6),
(42.9,-28.9,46.1,-18.8),(98.8,-49.8,102.8,-46.1),(217.6,7.6,235.8,8.0),(160.9,-31.6,162.5,-20.7),
(215.8,15.8,201.9,14.1),(322.7,-16.0,329.5,-18.7),(72.5,-50.1,95.2,-43.2),(46.5,-37.1,51.9,-34.5),
(174.2,-23.0,183.1,-12.0)]
def frac_inside(a1,d1,a2,d2):
    v1=np.array([np.cos(np.radians(d1))*np.cos(np.radians(a1)),np.cos(np.radians(d1))*np.sin(np.radians(a1)),np.sin(np.radians(d1))])
    v2=np.array([np.cos(np.radians(d2))*np.cos(np.radians(a2)),np.cos(np.radians(d2))*np.sin(np.radians(a2)),np.sin(np.radians(d2))])
    om=np.arccos(np.clip(v1@v2,-1,1)); ts=np.linspace(0,1,60)
    pts=(np.sin((1-ts)*om)[:,None]*v1+np.sin(ts*om)[:,None]*v2)/np.sin(om)
    pra=np.degrees(np.arctan2(pts[:,1],pts[:,0]))%360; pdec=np.degrees(np.arcsin(pts[:,2]))
    pc=SkyCoord(ra=pra*u.deg,dec=pdec*u.deg)
    seps=pc[:,None].separation(void_c[None,:]).deg
    return float(np.mean(np.min(seps/theta[None,:],axis=1)<1.0))
real=[frac_inside(*s) for s in streams]
print('real frac>0.9 count', sum(f>0.9 for f in real), 'mean frac', np.mean(real))
rng=np.random.default_rng(20261211)
counts=[]; means=[]
for i in range(200):
    fr=[frac_inside((s[0]+rng.uniform(0,360))%360,s[1],(s[2]+rng.uniform(0,0))%360,s[3]) if False else None for s in streams]
    fr=[]
    for s in streams:
        off=rng.uniform(0,360)
        fr.append(frac_inside((s[0]+off)%360,s[1],(s[2]+off)%360,s[3]))
    counts.append(sum(f>0.9 for f in fr)); means.append(np.mean(fr))
print('random RA-rotation: count>0.9 mean',np.mean(counts),'max',max(counts),'mean frac',np.mean(means))
out['stream_control']=dict(real_count_gt09=int(sum(f>0.9 for f in real)),real_mean_frac=float(np.mean(real)),
    random_count_mean=float(np.mean(counts)),random_count_max=int(max(counts)),random_mean_frac=float(np.mean(means)),n_random=200)
json.dump(out,open('/home/hatch/workspace/bh_search/v128_response.json','w'),indent=1)
print('saved')
