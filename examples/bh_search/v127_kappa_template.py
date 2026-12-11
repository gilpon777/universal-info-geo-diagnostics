import numpy as np, json
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.cosmology import Planck18

# kappa template from same empirical profile: kappa(theta) for spherical void
# kappa = (3 H0^2 Om / (2 c^2)) * (1+z) * integral delta * (chi_s-chi)/chi_s * chi dchi ... 
# For CMB source chi_s >> chi: kappa ~ (3/2) Om (H0/c)^2 (1+z) * Sigma / rho_crit-ish form:
# Use Sigma(b) = rho_m(z) * integral delta dl along LOS, kappa = Sigma / Sigma_crit,
# Sigma_crit = c^2/(4 pi G) * chi_s/(chi*(chi_s-chi)) in comoving terms approx.
# Simpler: kappa = (3 Om H0^2 / (2 c^2)) (1+z) chi (1-chi/chi_s) * <delta>_LOS_weighted * L_eff
# We compute per void: LOS integral of delta through profile at impact params in annulus matching
# kappa stack estimator: mean kappa inside theta_v disc minus? kappa stack used profile bins;
# mu_eff=1.12e-4 was expected stack amplitude. Here compute disc-mean kappa within Rv.
PROF_R = np.array([0.0,0.5,0.8,0.95,1.07,1.25,1.6,2.0])
PROF_G = np.array([0.007,0.05,0.25,0.70,1.55,1.15,1.02,1.00])
def delta_of(x, bias=1.0):
    g = np.interp(x, PROF_R, PROF_G, left=PROF_G[0], right=1.0)
    return (g-1.0)/bias

H0 = Planck18.H0.value; Om = Planck18.Om0; c = 299792.458
H = 0.674
vraw = np.loadtxt('/home/hatch/workspace/info_geo_diag/void_validation/data/V2_VIDE-nsa_v1_0_1_zobovoids.dat', skiprows=1)
v_xyz, v_z = vraw[:,0:3], vraw[:,3]; v_ra, v_dec, v_rad = vraw[:,4], vraw[:,5], vraw[:,6]
v_dc = np.linalg.norm(v_xyz, axis=1)
v_gal = SkyCoord(ra=v_ra*u.deg, dec=v_dec*u.deg).galactic
sel = (v_z>0.02)&(v_z<0.114)&(v_rad>=12.0)&(np.abs(v_gal.b.deg)>20.0)
zz = v_z[sel]; Rv = v_rad[sel]/H; Dc = v_dc[sel]/H
chi_s = Planck18.comoving_distance(1100).value
# LOS integral of delta at impact parameter b (in Rv units), path in Rv units
def los_int(b):
    lmax = np.sqrt(max(4.0-b*b,0.0))
    ls = np.linspace(-lmax, lmax, 400)
    r = np.sqrt(b*b+ls*ls)
    return np.trapezoid(delta_of(r), ls)
bs = np.linspace(0,1,21)
ints = np.array([los_int(b) for b in bs])
disc_mean_int = np.trapezoid(ints*2*bs, bs)  # area-weighted mean over disc
print('disc-mean LOS integral (Rv units):', disc_mean_int)
kappas=[]
for z,rv,dc in zip(zz,Rv,Dc):
    chi = dc  # comoving approx from catalogue distance
    pref = 1.5*Om*(H0/c)**2*(1+z)*chi*(1-chi/chi_s)  # 1/Mpc
    kappas.append(pref*disc_mean_int*rv)
kappas=np.array(kappas)
print('kappa disc-mean template: mean',kappas.mean(),'median',np.median(kappas))
# amplitude stats
meas=np.array([-3.51e-4,-5.49e-4,0.416]); sig=np.array([4.16e-4,2.70e-4,1.154])
for kt in [-1.12e-4, kappas.mean()]:
    tmpl=np.array([kt,-2.35e-4,-0.079])
    C=np.diag(sig**2); C[0,1]=C[1,0]=0.51*sig[0]*sig[1]; Ci=np.linalg.inv(C)
    A=(tmpl@Ci@meas)/(tmpl@Ci@tmpl); sA=1/np.sqrt(tmpl@Ci@tmpl)
    chi=lambda a:(meas-a*tmpl)@Ci@(meas-a*tmpl)
    print('kappa_tmpl',kt,'A',A,'+-',sA,'chi2_0',chi(0),'chi2_1',chi(1),'chi2_best',chi(A),'dchi2_0-best',chi(0)-chi(A))
json.dump(dict(kappa_disc_mean_mean=float(kappas.mean()),kappa_disc_mean_median=float(np.median(kappas)),
               disc_mean_los_integral=float(disc_mean_int)),
          open('/home/hatch/workspace/bh_search/v127_kappa_template.json','w'),indent=1)
