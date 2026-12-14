#!/usr/bin/env python3
"""
Roman microlensing scan with information-geometric diagnostics (TOY MODEL).

User framing: "ないところにあるはず" (should-be-there but invisible: isolated BH /
planet companion seen only via trace) vs "あるところにある" (visible star field
in a short, static image). A static image has no time variation, so the trace
must be read from how identifiability collapses without the time axis.

PRE-FIXED DECISION CRITERIA (fixed before computing, 2026-12-14):
  C1 identifiability: r_eff >= n_par - 0.5  -> parameters identifiable
                      r_eff <= n_par - 1.5  -> degeneracy present
                      (in between: partial)
  C2 conditioning:    cond(FIM) > 1e4 -> ill-conditioned (scaling-dependent,
                      parameters are dimensionless logs / scaled quantities)
  C3 BH detectability: S/N of deviation-from-constant over one season
                      > 5 detectable, 3-5 marginal, < 3 not detectable;
                      if not detectable, report the u0 upper limit for S/N=5.
  C4 static collapse: r_eff(static, 1 epoch) <= 1.5 -> only ~1 parameter
                      combination is constrained by a static image.

ASSUMPTIONS (all explicit; toy model, not a Roman performance prediction):
  - Roman GBTDS-like: cadence 12 min, one season 72 d, near-IR.
  - Photometric precision: relative flux sigma = 1% per epoch (bright source),
    Gaussian, uncorrelated. Results scale as 1/sigma.
  - Point-source point-lens (PSPL) magnification A(u)=(u^2+2)/(u sqrt(u^2+4)),
    u(t)=sqrt(u0^2+((t-t0)/tE)^2).
  - Planet perturbation toy mapping: multiplicative Gaussian bump in A with
    amplitude a_p = sqrt(q) * exp(-(ln s)^2)   [assumed mapping]
    width     w   = sqrt(q) * tE
    centre    t_p = t0 + (s - 1/s) * tE * 0.5  [assumed mapping]
    This is NOT a binary-lens calculation; it only sets the scale/duration of
    a planetary anomaly so its Fisher content can be compared.
  - Physical parametrisation: tE = theta_E / mu_rel,
    theta_E[mas] = sqrt(8.144 * M[Msun] * pi_rel[mas]),
    pi_rel = 1/D_L[kpc] - 1/D_S[kpc], D_S = 8 kpc fixed.
    (kappa = 4G/(c^2 AU) = 8.144 mas/Msun; standard microlensing relation.)
  - Fiducial stellar lens: M=0.5 Msun, D_L=4 kpc, mu_rel=5 mas/yr
    -> theta_E=0.714 mas, tE=52.1 d. u0=0.3, q=1e-3 (Jupiter-like), s=1.2.
  - Isolated BH lens: M=10 Msun (also scan 3, 30), D_L=4 kpc, mu=5 mas/yr.
  - FIM = J^T Sigma^-1 J, J by central differences on ln A (relative flux).
    r_eff = exp(-sum p_i ln p_i), p_i = lambda_i / sum lambda (Shannon
    effective rank, as in UniversalInformationGeometricDiagnostics).
    Eigenvalues below 1e-14 * lambda_max are treated as zero for r_eff/cond
    reporting (cond reported as inf if a true null direction exists).
  - No blending, no finite source, no parallax, no systematics.
"""
import json
import numpy as np

CADENCE_D = 12.0 / 60.0 / 24.0      # 12 min
SEASON_D = 72.0
SIGMA_REL = 0.01                    # 1% relative flux per epoch
D_S_KPC = 8.0
KAPPA_MAS = 8.144                   # mas / Msun


def magnification(u):
    return (u**2 + 2.0) / (u * np.sqrt(u**2 + 4.0))


def light_curve(t, t0, u0, tE, q=None, s=None):
    u = np.sqrt(u0**2 + ((t - t0) / tE) ** 2)
    A = magnification(u)
    if q is not None:
        a_p = np.sqrt(q) * np.exp(-(np.log(s)) ** 2)
        w = np.sqrt(q) * tE
        t_p = t0 + (s - 1.0 / s) * tE * 0.5
        A = A * (1.0 + a_p * np.exp(-0.5 * ((t - t_p) / w) ** 2))
    return A


def fim(model, theta, steps):
    """FIM for ln A observables, sigma=SIGMA_REL, central differences."""
    theta = np.asarray(theta, float)
    cols = []
    for i, h in enumerate(steps):
        tp = theta.copy(); tp[i] += h
        tm = theta.copy(); tm[i] -= h
        cols.append((np.log(model(tp)) - np.log(model(tm))) / (2 * h))
    J = np.array(cols).T            # (n_epoch, n_par)
    F = J.T @ J / SIGMA_REL**2
    return F, J


def diagnostics(F):
    lam = np.linalg.eigvalsh(F)[::-1]
    lam_pos = lam[lam > 1e-14 * lam[0]]
    p = lam_pos / lam_pos.sum()
    r_eff = float(np.exp(-np.sum(p * np.log(p))))
    cond = float(lam[0] / lam[-1]) if lam[-1] > 1e-14 * lam[0] else float("inf")
    return {
        "eigenvalues": [float(x) for x in lam],
        "n_par": int(len(lam)),
        "n_nonzero_eig": int(len(lam_pos)),
        "r_eff": r_eff,
        "cond": cond,
        "sigma_per_eigendir": [float(1.0 / np.sqrt(x)) if x > 0 else None
                               for x in lam],
    }


def verdict_r(r_eff, n):
    if r_eff >= n - 0.5:
        return "identifiable (C1)"
    if r_eff <= n - 1.5:
        return "degeneracy present (C1)"
    return "partial (C1)"


def main():
    out = {"assumptions": {
        "cadence_min": 12, "season_d": SEASON_D, "sigma_rel": SIGMA_REL,
        "D_S_kpc": D_S_KPC, "toy_model": True},
        "criteria": {"C1": "r_eff>=n-0.5 identifiable; <=n-1.5 degeneracy",
                     "C2": "cond>1e4 ill-conditioned",
                     "C3": "BH S/N>5 detectable, <3 not; else u0 limit at S/N=5",
                     "C4": "r_eff(static)<=1.5 -> ~1 combination only"}}

    t = np.arange(0.0, SEASON_D, CADENCE_D)
    out["n_epochs_season"] = int(len(t))

    # ---- fiducial stellar lens ----
    M, D_L, mu = 0.5, 4.0, 5.0
    pi_rel = 1.0 / D_L - 1.0 / D_S_KPC
    theta_E = np.sqrt(KAPPA_MAS * M * pi_rel)
    tE = theta_E / mu * 365.25
    u0, q, s = 0.3, 1e-3, 1.2
    t0 = SEASON_D / 2.0
    out["fiducial"] = {"M_Msun": M, "D_L_kpc": D_L, "mu_mas_yr": mu,
                       "theta_E_mas": float(theta_E), "tE_d": float(tE),
                       "u0": u0, "q": q, "s": s}

    # ---- A: observable parametrisation [t0/tE, u0, ln tE, ln q, ln s] ----
    def model_A(th):
        return light_curve(t, th[0] * tE, th[1], np.exp(th[2]) * tE,
                           q=np.exp(th[3]), s=np.exp(th[4]))
    thA = [t0 / tE, u0, 0.0, np.log(q), np.log(s)]
    F_A, _ = fim(model_A, thA, [1e-4] * 5)
    dA = diagnostics(F_A)
    dA["params"] = ["t0/tE", "u0", "ln tE", "ln q", "ln s"]
    dA["verdict"] = verdict_r(dA["r_eff"], 5)
    # marginalised 1-sigma per parameter
    cov = np.linalg.inv(F_A)
    dA["sigma_marginal"] = {p: float(np.sqrt(cov[i, i]))
                            for i, p in enumerate(dA["params"])}
    out["A_observable_time_series"] = dA

    # ---- B: physical parametrisation [ln M, ln pi_rel, ln mu, u0, t0/tE, ln q]
    # tE depends only on (M*pi_rel)^0.5 / mu -> exact 2-dim null space expected
    def model_B(th):
        tE_b = np.sqrt(KAPPA_MAS * np.exp(th[0]) * np.exp(th[1])) \
            / np.exp(th[2]) * 365.25
        return light_curve(t, th[4] * tE, th[3], tE_b,
                           q=np.exp(th[5]), s=s)
    thB = [np.log(M), np.log(pi_rel), np.log(mu), u0, t0 / tE, np.log(q)]
    F_B, _ = fim(model_B, thB, [1e-5] * 6)
    dB = diagnostics(F_B)
    dB["params"] = ["ln M", "ln pi_rel", "ln mu", "u0", "t0/tE", "ln q"]
    dB["verdict"] = verdict_r(dB["r_eff"], 6)
    # null-space directions (smallest eigenvectors)
    w, V = np.linalg.eigh(F_B)
    dB["null_directions"] = [
        {p: float(V[i, k]) for i, p in enumerate(dB["params"])}
        for k in range(2)]
    out["B_physical_time_series"] = dB

    # ---- C: static image, 1 epoch (peak epoch), observable params ----
    t_static = np.array([t0])
    def model_C(th):
        return light_curve(t_static, th[0] * tE, th[1], np.exp(th[2]) * tE,
                           q=np.exp(th[3]), s=np.exp(th[4]))
    F_C, _ = fim(model_C, thA, [1e-4] * 5)
    dC = diagnostics(F_C)
    dC["params"] = dA["params"]
    dC["verdict_C4"] = ("~1 combination only (C4)" if dC["r_eff"] <= 1.5
                        else "more than 1 combination (C4 not met)")
    out["C_static_1epoch"] = dC

    # static with many stars? 1 epoch but N independent source stars sharing
    # lens params is unphysical for one lens; instead: 10-hour image stack =
    # 50 epochs over 10 h (the sorae article's 10 h), same params.
    t_10h = np.arange(0.0, 10.0 / 24.0, CADENCE_D) + t0
    def model_C2(th):
        return light_curve(t_10h, th[0] * tE, th[1], np.exp(th[2]) * tE,
                           q=np.exp(th[3]), s=np.exp(th[4]))
    F_C2, _ = fim(model_C2, thA, [1e-4] * 5)
    dC2 = diagnostics(F_C2)
    dC2["n_epochs"] = int(len(t_10h))
    dC2["verdict"] = verdict_r(dC2["r_eff"], 5)
    out["C2_static_10h_stack"] = dC2

    # ---- D: isolated BH lens, long event ----
    bh = {}
    for M_bh in (3.0, 10.0, 30.0):
        thE_bh = np.sqrt(KAPPA_MAS * M_bh * pi_rel)
        tE_bh = thE_bh / mu * 365.25
        row = {"theta_E_mas": float(thE_bh), "tE_d": float(tE_bh),
               "tE_over_season": float(tE_bh / SEASON_D)}
        for label, t0_bh in (("peak_in_season", SEASON_D / 2.0),
                             ("peak_1season_after", SEASON_D * 1.5)):
            sn, sn_dt = {}, {}
            # design matrix for unknown baseline flux + linear trend
            X = np.column_stack([np.ones_like(t),
                                 (t - t.mean()) / SEASON_D])
            XtX_inv = np.linalg.inv(X.T @ X)
            for u0_bh in (0.1, 0.3, 0.5, 1.0, 2.0):
                A = light_curve(t, t0_bh, u0_bh, tE_bh)
                dev = np.log(A) - np.log(A).mean()
                sn[str(u0_bh)] = float(np.sqrt(np.sum(dev**2)) / SIGMA_REL)
                y = np.log(A)
                resid = y - X @ (XtX_inv @ X.T @ y)
                sn_dt[str(u0_bh)] = float(
                    np.sqrt(np.sum(resid**2)) / SIGMA_REL)
            row[label] = {"sn_dev_from_const": sn,
                          "sn_detrended_const_linear": sn_dt}
        # u0 limit for S/N=5, peak in season (bisection)
        def sn_of(u0_bh):
            A = light_curve(t, SEASON_D / 2.0, u0_bh, tE_bh)
            dev = np.log(A) - np.log(A).mean()
            return float(np.sqrt(np.sum(dev**2)) / SIGMA_REL)
        lo, hi = 0.01, 50.0
        if sn_of(hi) < 5.0 < sn_of(lo):
            for _ in range(60):
                mid = np.sqrt(lo * hi)
                if sn_of(mid) > 5.0:
                    lo = mid
                else:
                    hi = mid
            row["u0_limit_sn5_peak_in_season"] = float(np.sqrt(lo * hi))
        bh[str(M_bh)] = row
    out["D_isolated_BH"] = bh

    # BH physical-param FIM (does time series break M/pi/mu degeneracy? no:
    # same tE-only dependence) -- report r_eff for M=10, u0=0.5
    tE_bh = bh["10.0"]["tE_d"]
    def model_BH(th):
        tE_x = np.sqrt(KAPPA_MAS * np.exp(th[0]) * np.exp(th[1])) \
            / np.exp(th[2]) * 365.25
        return light_curve(t, th[4] * tE_bh, th[3], tE_x)
    thBH = [np.log(10.0), np.log(pi_rel), np.log(mu), 0.5, 0.5]
    F_BH, _ = fim(model_BH, thBH, [1e-5] * 5)
    dBH = diagnostics(F_BH)
    dBH["params"] = ["ln M", "ln pi_rel", "ln mu", "u0", "t0/tE"]
    dBH["verdict"] = verdict_r(dBH["r_eff"], 5)
    out["D_BH_physical_fim"] = dBH

    with open("/home/hatch/workspace/bh_search/roman_microlens_scan.json",
              "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
