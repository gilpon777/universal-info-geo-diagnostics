import numpy as np, json
from astropy.coordinates import SkyCoord
import astropy.units as u
# Pre-registered criterion (fixed before computing):
# If NSA galaxy density ratio on-track/control is within [0.8,1.25] or
# deviates <2 sigma (Poisson), foreground selection effect is below
# sensitivity of this test. Gaia star density: not on hand -> not fetched.
streams=[('Patuxent',299.0,-44.0,309.1,-34.4),('Yaqui',221.3,12.0,236.1,4.6),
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
gal=np.loadtxt('/home/hatch/workspace/info_geo_diag/void_validation/data/V2_nsa_v1_0_1_gal.txt',skiprows=1)
gra,gdec,gz=gal[:,1],gal[:,2],gal[:,3]
sel=(gz>0.02)&(gz<0.114); gra,gdec=gra[sel],gdec[sel]
print('NSA galaxies z-cut',len(gra))
def unit(ra,dec):
    r,d=np.radians(ra),np.radians(dec)
    return np.stack([np.cos(d)*np.cos(r),np.cos(d)*np.sin(r),np.sin(d)],axis=-1)
gxyz=unit(gra,gdec)
def count_band(a1,d1,a2,d2,half=0.5):
    v1,v2=unit(np.array([a1]),np.array([d1]))[0],unit(np.array([a2]),np.array([d2]))[0]
    n=np.cross(v1,v2); n/=np.linalg.norm(n)
    # angular distance to great circle and along-track position
    dist=np.degrees(np.arcsin(np.abs(gxyz@n)))
    proj=gxyz-(gxyz@n)[:,None]*n; proj/=np.linalg.norm(proj,axis=1)[:,None]
    ang=np.degrees(np.arccos(np.clip(proj@v1,-1,1)))
    length=np.degrees(np.arccos(np.clip(v1@v2,-1,1)))
    return int(np.sum((dist<half)&(ang<=length))),float(length)
rows=[]
for name,a1,d1,a2,d2 in streams:
    on,length=count_band(a1,d1,a2,d2)
    ctrls=[count_band(a1,d1+off,a2,d2+off)[0] for off in (2,3,-2,-3,4,-4)]
    rows.append(dict(name=name,length_deg=length,on_track=on,controls=ctrls,
                     control_mean=float(np.mean(ctrls))))
    print(name,'len',round(length,1),'on',on,'ctrl mean',round(np.mean(ctrls),1),ctrls)
tot_on=sum(r['on_track'] for r in rows); tot_ctrl=np.mean([sum(r['controls'][i] for r in rows) for i in range(6)])
print('total on',tot_on,'control mean total',tot_ctrl,'ratio',tot_on/tot_ctrl if tot_ctrl else None)
# only streams with any NSA coverage (control mean >0)
cov=[r for r in rows if r['control_mean']>0]
on2=sum(r['on_track'] for r in cov); ct2=np.mean([sum(r['controls'][i] for r in cov) for i in range(6)])
print('covered streams',len(cov),'on',on2,'ctrl',ct2,'ratio',on2/ct2 if ct2 else None,
      'poisson sigma approx',abs(on2-ct2)/np.sqrt(ct2) if ct2 else None)
json.dump(dict(rows=rows,total_on=tot_on,control_mean_total=float(tot_ctrl),
  covered=dict(n=len(cov),on=int(on2),control_mean=float(ct2),ratio=float(on2/ct2) if ct2 else None)),
  open('/home/hatch/workspace/bh_search/v130_foreground_selection.json','w'),indent=1)
