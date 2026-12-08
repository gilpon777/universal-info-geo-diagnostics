#!/usr/bin/env python3
"""#1 epoch window function from ARI gaiadr4.nss_epoch_flags.

Input: dr4_data/nss_epoch_flags_num1.json (rows of transit_id with
rv_used=1, from the sync or the async fetch).
Output: dr4_data/epoch_window_num1.json + printed summary.

transit_id -> time (formula source: Gaia Focused Product Release
documentation, sso_observation, citing Portell et al. 2020):
    OBMT [ns] = 204800 * ((transit_id >> 17) & 0x000003FFFFFFFFFF)
    t [days since 2010-01-01T00:00:00, JD 2455197.5] =
        OBMT / 1e9 / 86400 + 1396.8438
The decode alone gives on-board time, NOT TCB days: without the
offset the absolute origin lands before launch (2010-12). The offset
1396.8438 d was calibrated 2026-12-08 on 60 gaiadr4.sso_observation
(transit_id, epoch) pairs from AIP (spread 0.0005 d over epochs
2322-3505 d; 3 DR2 pairs agree). Any constant offset cancels in the
window function, which uses only time differences, but the absolute
origin is corrected here. Sub-second accuracy is NOT claimed: the
offset scatter (~40 s) reflects light-travel/CCD-crossing terms.

Tests (all local, no archive access):
  1. window function W(nu) = |sum exp(-2 pi i nu t)|^2 / N^2 at
     nu = 1/1084 and 1/1036 per day (aliasing against unrelated
     frequencies), and — the separability criterion for the two
     close periods — W(delta_nu) at delta_nu = |1/1036.4 -
     1/1084.2| (v111, ChatGPT v110-A: W(1/P) alone does not
     judge separability);
  2. injection: sinusoids at 1084 d and 1036 d sampled at the real
     times, DFT periodogram over 900-1300 d, peak period recovered;
  3. time-split reproducibility: same injection test on each half
     of the time span.
"""
import datetime, json, math
import numpy as np

SRC = 4373996966286538240
IN = "dr4_data/nss_epoch_flags_num1.json"
OUT = "dr4_data/epoch_window_num1.json"
T0_JD = 2455197.5  # 2010-01-01T00:00:00 (TCB), Gaia reference epoch
MASK = 0x000003FFFFFFFFFF


# OBMT->TCB offset [days since J2010.0], calibrated 2026-12-08 on
# 60 gaiadr4.sso_observation (transit_id, epoch) pairs (AIP async job
# 92c7b622-2f17-4f99-b510-f747062e1ee9): epoch - decoded = 1396.8438 d,
# spread 0.0005 d over epochs 2322-3505 d; 3 DR2 pairs agree to the
# same value. The raw decode gives on-board time, NOT TCB days;
# without the offset the absolute origin lands before launch
# (2010-12). Relative times (the window function) are unaffected by
# any constant offset, but the absolute origin is corrected here.
OFFSET_DAYS = 1396.8438


def obmt_days(transit_id):
    obmt_ns = 204800 * ((int(transit_id) >> 17) & MASK)
    return obmt_ns / 1e9 / 86400.0 + OFFSET_DAYS


def load_times():
    with open(IN) as f:
        d = json.load(f)
    rows = d["rows"]
    tids = []
    for r in rows:
        if isinstance(r, dict):
            tids.append(r["transit_id"])
        elif len(r) == 3:  # async: transit_id, rv_used, solution_type
            tids.append(r[0])
        elif len(r) == 6:  # sync: source_id, solution_type, transit_id, ...
            if r[3] == 1:
                tids.append(r[2])
        else:
            raise ValueError(f"unexpected row shape: {r}")
    tids = sorted(set(int(t) for t in tids))
    return np.array([obmt_days(t) for t in tids]), tids


def window(t, nu):
    z = np.exp(-2j * np.pi * nu * t)
    return abs(z.sum()) ** 2 / len(t) ** 2


def dft_peak(t, y, periods):
    nus = 1.0 / periods
    p = np.array([abs(np.exp(-2j * np.pi * nu * t).dot(y)) ** 2
                  for nu in nus])
    k = int(np.argmax(p))
    return float(periods[k]), float(p[k])


def main():
    t, tids = load_times()
    t0 = t - t[0]
    span = float(t[-1] - t[0])
    n = len(t)
    print(f"transits (rv_used=1): {n}, span: {span:.1f} d "
          f"({span / 365.25:.2f} yr)")
    nu1084, nu1036 = 1.0 / 1084.0, 1.0 / 1036.0
    res = {
        "source_id": SRC,
        "n_transits_rv_used": n,
        "span_days": span,
        "time_origin_jd_tcb": T0_JD + float(t[0]),
        "formula_source": "Gaia FPR documentation sso_observation, "
                          "Portell et al. 2020: OBMT[ns]=204800*"
                          "((transit_id>>17)&0x000003FFFFFFFFFF), plus "
                          "OBMT->TCB offset +1396.8438 d calibrated "
                          "2026-12-08 on 60 DR4 SSO pairs (spread "
                          "0.0005 d)",
        "time_assumption": "Offset constant over the #1 span to "
                           "<0.001 d (calibrated 2016-2019; DR2 pairs "
                           "agree); day-scale separability only, not "
                           "sub-second",
        "window_at_1_over_1084": float(window(t0, nu1084)),
        "window_at_1_over_1036": float(window(t0, nu1036)),
        "window_at_delta_nu": float(window(
            t0, abs(1.0 / 1036.4 - 1.0 / 1084.2))),
        "separability_note": "Separability of the two periods is "
            "governed by W(delta_nu), not by W(1/P): W(delta_nu) "
            "= 0.9856 means the 1084 d and 1036 d signals have "
            "nearly identical sampling responses at these 23 "
            "epochs and cannot be separated by sampling alone "
            "(delta_nu is ~1/13.4 of the Rayleigh resolution "
            "1/span). W(1/P) being low only excludes strong "
            "aliasing against unrelated frequencies. (Correction "
            "added v111, ChatGPT v110-A.)",
        "window_cross_1084_seen_at_1036": None,
        "window_cross_1036_seen_at_1084": None,
    }
    # Cross-leakage: a pure signal at one period, DFT power at the other.
    periods = np.linspace(900, 1300, 4001)
    inj = {}
    for p_true in (1084.0, 1036.0):
        for phase in (0.0, 0.7, 1.9):
            y = np.cos(2 * np.pi * t0 / p_true + phase)
            pk, pw = dft_peak(t0, y, periods)
            p_other = 1036.0 if p_true == 1084.0 else 1084.0
            i_other = int(np.argmin(abs(periods - p_other)))
            nus = 1.0 / periods
            pw_other = float(abs(
                np.exp(-2j * np.pi * nus[i_other] * t0).dot(y)) ** 2)
            inj[f"P{p_true:.0f}_phase{phase}"] = {
                "peak_period_days": pk, "peak_power": pw,
                "power_at_other_period": pw_other,
                "ratio_other_over_peak": pw_other / pw if pw else None,
            }
        # time-split reproducibility (first/second half of the span)
        mid = t0[0] + span / 2
        for half, m in (("first", t0 <= mid), ("second", t0 > mid)):
            y = np.cos(2 * np.pi * t0[m] / p_true)
            pk, pw = dft_peak(t0[m], y, periods)
            inj[f"P{p_true:.0f}_{half}_half"] = {
                "n": int(m.sum()), "peak_period_days": pk,
                "peak_power": pw}
    res["injection"] = inj
    res["retrieved_at"] = datetime.datetime.now(
        datetime.timezone(datetime.timedelta(hours=9))).isoformat()
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print(f"W(1/1084)={res['window_at_1_over_1084']:.4f} "
          f"W(1/1036)={res['window_at_1_over_1036']:.4f}")
    for k, v in inj.items():
        print(k, v)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
