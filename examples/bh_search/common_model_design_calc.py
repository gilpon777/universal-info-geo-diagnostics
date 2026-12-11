import numpy as np

# Measured values and 1-sigma errors (correct positions, v117-v125)
# kappa: stack -0.26e-4, jackknife sigma 4.16e-4; control centre +3.25e-4
# gamma: -5.70e-4 +- 2.70e-4 ; ISW: +0.264 uK (NSIDE128), control centre -0.152, sigma 1.154
# Template predictions for empirical profile, bias=1:
# kappa mu_eff 1.12e-4 (sign: void kappa negative; template -1.12e-4)
# gamma template -2.35e-4 ; ISW -0.079 uK
meas = np.array([-0.26e-4 - 3.25e-4, -5.70e-4 - (-0.21e-4), 0.264 - (-0.152)])
# kappa/gamma centred on control means; ISW centred on mask-uniform control mean
sig = np.array([4.16e-4, 2.70e-4, 1.154])
tmpl = np.array([-1.12e-4, -2.35e-4, -0.079])
names = ['kappa', 'gamma', 'ISW']
for n, m, s, t in zip(names, meas, sig, tmpl):
    print(n, 'centred meas', m, 'sigma', s, 'template', t,
          'expected S/N', abs(t)/s, 'meas/template', m/t)
# covariance: kappa-gamma corr 0.51 (jackknife); ISW assumed uncorrelated (different map)
C = np.diag(sig**2)
C[0, 1] = C[1, 0] = 0.51 * sig[0] * sig[1]
Ci = np.linalg.inv(C)
A = (tmpl @ Ci @ meas) / (tmpl @ Ci @ tmpl)
sA = 1.0 / np.sqrt(tmpl @ Ci @ tmpl)
print('joint amplitude A =', A, '+-', sA, ' (A=1 is template)')
print('expected joint S/N for A=1:', 1.0/sA)
chi2 = (meas - A*tmpl) @ Ci @ (meas - A*tmpl)
print('chi2 at best A (dof=2):', chi2)
chi2_0 = meas @ Ci @ meas
print('chi2 at A=0 (dof=3):', chi2_0)
chi2_1 = (meas - tmpl) @ Ci @ (meas - tmpl)
print('chi2 at A=1 (dof=3):', chi2_1)
