#!/usr/bin/env python3
"""v214: execute the three designs in v214_memo.md.

Existing matrices/saved JSON only: no fetch, no simulations, no kappa
remeasurement, no sharing.  User approved 2026-12-27 (execute v214
three designs).  Exploratory/post-hoc and descriptive only; frozen
v191 no-judgement unchanged; no significance/p/sigma conversion.
Main condition remains canonical B (centre-first); these audits do
not replace it.

Design 1: within-slot missing-label permutation NN comparison
  (10,000 draws, seed 20261227 fixed in the memo).
Design 2: subpixel (NSIDE1024/2048) area-coverage quadrature audit
  of the NSIDE256 pixel-centre coverage.  The parent mask is binary
  at NSIDE256, so this cannot recover the true boundary position.
Design 3: theta-stratified / theta-matched missing-vs-clean slot
  term comparison for Planck/ACT x band0/aperture, plus LOSO
  composition sensitivity with null_B rebuilt under the same slot
  exclusion.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import healpy as hp
import numpy as np

t0 = time.time()
BH = Path(__file__).resolve().parent
WORKSPACE = BH.parent
SEED = 20261227
N_PERM = 10000
EXPECTED_NPZ_SHA = (
    "348a6b992c4754dbb77643493929796502acd42ab6f5f506151cd1b488f70386"
)
EXPECTED_MISSING_PER_SLOT = {
    "band0": [0, 1, 2, 0, 9, 0, 0, 0, 0, 0, 1, 4, 5, 2],
    "aperture0p5deg": [0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 2, 0, 0],
}
# Pre-fixed in v214_memo.md section 3: if >=10% of currently-missing
# cells move classification under subpixel coverage, describe the
# classification as discretisation-sensitive.
CLASS_MOVE_FRACTION_THRESHOLD = 0.10


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 23), b""):
            h.update(c)
    return h.hexdigest()


def now_jst() -> str:
    return datetime.now(timezone(timedelta(hours=9))).isoformat()


def rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(WORKSPACE.resolve()))
    except ValueError:
        return str(p)


def f(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def stats(a) -> dict:
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"n": 0}
    return {
        "n": int(len(a)),
        "mean": f(a.mean()),
        "sd_ddof1": f(a.std(ddof=1)) if len(a) > 1 else None,
        "median": f(np.median(a)),
        "q05": f(np.quantile(a, 0.05)),
        "q25": f(np.quantile(a, 0.25)),
        "q75": f(np.quantile(a, 0.75)),
        "q95": f(np.quantile(a, 0.95)),
        "min": f(a.min()),
        "max": f(a.max()),
    }


SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_SHA_AT_START = sha(SCRIPT_PATH)
INPUT_PATHS = {
    "design_memo": BH / "v214_memo.md",
    "matrices": BH / "v212_matrices.npz",
    "v212_checks_json": BH / "v212_checks.json",
    "v2131_audit_json": BH / "v2131_missingness_audit.json",
}
for name, p in INPUT_PATHS.items():
    assert p.exists(), f"missing input {name}: {p}"
INPUT_SHA = {name: sha(p) for name, p in INPUT_PATHS.items()}
assert INPUT_SHA["matrices"] == EXPECTED_NPZ_SHA, INPUT_SHA["matrices"]
print("start", now_jst(), "seed", SEED, flush=True)

d = np.load(INPUT_PATHS["matrices"])
v212 = json.loads(INPUT_PATHS["v212_checks_json"].read_text())
v2131 = json.loads(INPUT_PATHS["v2131_audit_json"].read_text())

idx = d["idx14"]
assert idx.shape == (14,)
theta = d["slot_theta_deg"][idx]
ra = d["ctrl_ra_deg"][:, idx]
dec = d["ctrl_dec_deg"][:, idx]
glon = d["ctrl_gal_lon_deg"][:, idx]
glat = d["ctrl_gal_lat_deg"][:, idx]
mask = d["common_mask_nside256_galactic"]
assert mask.shape == (hp.nside2npix(256),) and mask.dtype == bool
band_edges = d["band_edges_theta"]
assert band_edges[0] == 0.0 and band_edges[1] == 0.125

CONFIGS = {
    "band0": {
        "radius_deg_per_slot": 0.125 * theta,
        "radius_rule": "pixel/subpixel centre angle < 0.125*theta "
                       "(v212: searchsorted(EDGES, ang/theta, 'right')-1 == 0)",
        "cov": d["ctrl_coverage_bands"][:, idx, 0],
        "npix": d["ctrl_npix_bands"][:, idx, 0],
        "nvalid": d["ctrl_nvalid_bands"][:, idx, 0],
    },
    "aperture0p5deg": {
        "radius_deg_per_slot": np.full(14, 0.5),
        "radius_rule": "pixel/subpixel centre angle <= 0.5 deg (v212)",
        "cov": d["ctrl_coverage_aper"][:, idx],
        "npix": d["ctrl_npix_aper"][:, idx],
        "nvalid": d["ctrl_nvalid_aper"][:, idx],
    },
}
MAPS = {
    "planck_unified": {
        "band0": (d["planck_unified_real_bands"][idx, 0],
                  d["planck_unified_ctrl_bands"][:, idx, 0]),
        "aperture0p5deg": (d["planck_unified_real_aper"][idx],
                           d["planck_unified_ctrl_aper"][:, idx]),
    },
    "act_unified": {
        "band0": (d["act_unified_real_bands"][idx, 0],
                  d["act_unified_ctrl_bands"][:, idx, 0]),
        "aperture0p5deg": (d["act_unified_real_aper"][idx],
                           d["act_unified_ctrl_aper"][:, idx]),
    },
}

# ---------- input consistency gates ----------
gates = {}
for cname, cfg in CONFIGS.items():
    cov, npix, nvalid = cfg["cov"], cfg["npix"], cfg["nvalid"]
    assert cov.shape == (150, 14)
    assert (npix > 0).all()
    cov_recomputed = nvalid / npix
    max_cov_diff = float(np.abs(cov - cov_recomputed).max())
    assert max_cov_diff < 1e-12, (cname, max_cov_diff)
    missing_per_slot = (cov == 0).sum(axis=0).astype(int).tolist()
    assert missing_per_slot == EXPECTED_MISSING_PER_SLOT[cname], (
        cname, missing_per_slot)
    nan_agreement = {}
    for mname, mp in MAPS.items():
        x = mp[cname][1]
        agree = bool(np.array_equal(np.isnan(x), cov == 0))
        assert agree, (mname, cname)
        nan_agreement[mname] = agree
    gates[cname] = {
        "coverage_equals_nvalid_over_npix_max_abs_diff": max_cov_diff,
        "missing_per_slot_1based_order": missing_per_slot,
        "n_missing_total": int((cov == 0).sum()),
        "kappa_nan_iff_coverage_zero": nan_agreement,
    }
print("input gates ok", gates, flush=True)


def unit_vecs(ra_deg, dec_deg):
    ra_r = np.deg2rad(np.asarray(ra_deg, dtype=float))
    dec_r = np.deg2rad(np.asarray(dec_deg, dtype=float))
    return np.column_stack([
        np.cos(dec_r) * np.cos(ra_r),
        np.cos(dec_r) * np.sin(ra_r),
        np.sin(dec_r),
    ])


def nn_distances_deg(vecs):
    """Nearest-neighbour angular distance for each point (deg)."""
    vecs = np.asarray(vecs, dtype=float)
    if len(vecs) < 2:
        return np.array([])
    dots = np.clip(vecs @ vecs.T, -1.0, 1.0)
    ang = np.degrees(np.arccos(dots))
    np.fill_diagonal(ang, np.inf)
    return ang.min(axis=1)


def nn_summary_from_distances(dist):
    dist = np.asarray(dist, dtype=float)
    return {
        "n_points": int(len(dist)),
        "median_deg": f(np.median(dist)),
        "mean_deg": f(dist.mean()),
        "q25_deg": f(np.quantile(dist, 0.25)),
        "fraction_nn_zero": f((dist == 0).mean()),
        "n_nn_zero": int((dist == 0).sum()),
        "min_deg": f(dist.min()),
        "max_deg": f(dist.max()),
    }


# ---------- Design 1: within-slot label permutation ----------
print("design1 permutation", flush=True)
rng = np.random.default_rng(SEED)
design1 = {}
# Flat cell index r*14+i; precompute all pairwise angular distances.
all_vecs = unit_vecs(ra.ravel(), dec.ravel())
pair_ang = np.degrees(np.arccos(np.clip(all_vecs @ all_vecs.T, -1, 1)))


def nn_stats_for_flat_indices(flat_idx):
    flat_idx = np.asarray(flat_idx, dtype=int)
    sub = pair_ang[np.ix_(flat_idx, flat_idx)].copy()
    np.fill_diagonal(sub, np.inf)
    return nn_summary_from_distances(sub.min(axis=1))


for cname, cfg in CONFIGS.items():
    cov = cfg["cov"]
    missing = cov == 0
    per_slot_n = missing.sum(axis=0).astype(int)
    obs_flat = np.array([r * 14 + i for r, i in zip(*np.where(missing))])
    obs = nn_stats_for_flat_indices(obs_flat)
    # Reproduce v213.1 observed NN median (descriptive value only).
    ref_median = v2131["spatial"][cname]["missing_nn_deg"]["median"]
    assert abs(obs["median_deg"] - ref_median) < 1e-9, (
        cname, obs["median_deg"], ref_median)

    slot5 = 4  # 0-based; slot position 5 (1-based), 9 missing cells
    obs_slot5_flat = np.array(
        [r * 14 + slot5 for r in np.where(missing[:, slot5])[0]])
    obs_slot5 = nn_stats_for_flat_indices(obs_slot5_flat)

    perm_median = np.empty(N_PERM)
    perm_mean = np.empty(N_PERM)
    perm_q25 = np.empty(N_PERM)
    perm_frac_zero = np.empty(N_PERM)
    perm_slot5_median = np.empty(N_PERM)
    for k in range(N_PERM):
        chosen = []
        chosen_slot5 = None
        for i in range(14):
            if per_slot_n[i] == 0:
                continue
            rows = rng.choice(150, size=int(per_slot_n[i]), replace=False)
            flat = rows * 14 + i
            chosen.append(flat)
            if i == slot5:
                chosen_slot5 = flat
        flat_all = np.concatenate(chosen)
        s = nn_stats_for_flat_indices(flat_all)
        perm_median[k] = s["median_deg"]
        perm_mean[k] = s["mean_deg"]
        perm_q25[k] = s["q25_deg"]
        perm_frac_zero[k] = s["fraction_nn_zero"]
        perm_slot5_median[k] = nn_stats_for_flat_indices(
            chosen_slot5)["median_deg"]

    def perm_block(observed_value, perm_values):
        q05, q95 = np.quantile(perm_values, [0.05, 0.95])
        if observed_value < q05:
            position = "below_permutation_q05"
        elif observed_value > q95:
            position = "above_permutation_q95"
        else:
            position = "within_permutation_q05_q95"
        return {
            "observed": f(observed_value),
            "permutation_distribution": stats(perm_values),
            "fraction_permutation_le_observed_descriptive":
                f((perm_values <= observed_value).mean()),
            "fraction_permutation_ge_observed_descriptive":
                f((perm_values >= observed_value).mean()),
            "observed_position_vs_q05_q95": position,
        }

    per_stack_missing = missing.sum(axis=1)
    stack_hist = {
        str(int(k)): int((per_stack_missing == k).sum())
        for k in sorted(set(per_stack_missing.tolist()))
    }
    design1[cname] = {
        "n_missing": int(missing.sum()),
        "missing_per_slot_1based_order": per_slot_n.astype(int).tolist(),
        "permutation_rule": "within each slot, redraw that slot's missing "
                            "count without replacement from its 150 control "
                            "centres; slot counts/theta/coordinate pool held "
                            "fixed; stack co-missing structure not preserved",
        "n_permutations": N_PERM,
        "seed": SEED,
        "observed_nn": obs,
        "nn_median_deg": perm_block(obs["median_deg"], perm_median),
        "nn_mean_deg": perm_block(obs["mean_deg"], perm_mean),
        "nn_q25_deg": perm_block(obs["q25_deg"], perm_q25),
        "fraction_nn_zero": perm_block(obs["fraction_nn_zero"],
                                       perm_frac_zero),
        "slot5_only": {
            "slot_position_1based": 5,
            "n_missing": int(per_slot_n[slot5]),
            "observed_nn": obs_slot5,
            "nn_median_deg": perm_block(obs_slot5["median_deg"],
                                        perm_slot5_median),
        },
        "stack_co_missing_descriptive": {
            "n_stacks_with_any_missing": int((per_stack_missing > 0).sum()),
            "missing_slots_per_stack_histogram": stack_hist,
            "max_missing_slots_in_one_stack": int(per_stack_missing.max()),
        },
        "reading_rule_prefixed": "observed NN median near permutation centre "
                                 "= not especially clustered relative to the "
                                 "same-composition random placement "
                                 "(descriptive); lower = more clustered; "
                                 "higher = more dispersed. Missingness is "
                                 "determined by mask geometry, so clustering "
                                 "is a geometric consequence, not evidence "
                                 "of a kappa bias; no clustering does not "
                                 "negate geometric dependence. Fractions "
                                 "are descriptive, not p-values.",
    }
    print(cname, "obs NN median", obs["median_deg"],
          "perm median/q05/q95",
          design1[cname]["nn_median_deg"]["permutation_distribution"]["median"],
          design1[cname]["nn_median_deg"]["permutation_distribution"]["q05"],
          design1[cname]["nn_median_deg"]["permutation_distribution"]["q95"],
          flush=True)

# ---------- Design 2: subpixel area coverage ----------
print("design2 subpixel coverage", flush=True)


def subpixel_coverage(cname, nside_sub):
    """Area-coverage approx: valid fraction of subpixel centres in disk.

    Each subpixel inherits the NSIDE256 parent mask value of the parent
    pixel containing its centre (checked equivalent to nested-parent
    inheritance).  Disk membership uses the same centre-angle rule as
    v212 (band0 strict <0.125theta; aperture <=0.5deg).
    """
    cfg = CONFIGS[cname]
    radii = cfg["radius_deg_per_slot"]
    cov_sub = np.empty((150, 14))
    n_sub = np.empty((150, 14), dtype=int)
    n_valid_sub = np.empty((150, 14), dtype=int)
    for r in range(150):
        for i in range(14):
            centre = hp.ang2vec(np.deg2rad(90.0 - glat[r, i]),
                                np.deg2rad(glon[r, i]))
            radius = float(radii[i])
            pix = hp.query_disc(nside_sub, centre, np.deg2rad(radius),
                                inclusive=True)
            th, ph = hp.pix2ang(nside_sub, pix)
            vec = hp.ang2vec(th, ph)
            ang = np.degrees(np.arccos(np.clip(vec @ centre, -1, 1)))
            if cname == "band0":
                sel = ang < radius
            else:
                sel = ang <= radius
            assert sel.sum() > 0, (cname, nside_sub, r, i)
            parent = hp.ang2pix(256, th[sel], ph[sel])
            valid = mask[parent]
            n_sub[r, i] = int(sel.sum())
            n_valid_sub[r, i] = int(valid.sum())
            cov_sub[r, i] = valid.mean()
    return cov_sub, n_sub, n_valid_sub


design2 = {}
for cname, cfg in CONFIGS.items():
    cov = cfg["cov"]
    cov1024, n1024, nv1024 = subpixel_coverage(cname, 1024)
    cov2048, n2048, nv2048 = subpixel_coverage(cname, 2048)
    print(cname, "subpixel done", flush=True)

    def class_block(cov_sub, nside_sub):
        cur_missing = cov == 0
        cur_partial = (cov > 0) & (cov < 1)
        cur_full = cov == 1
        sub_missing = cov_sub == 0
        moved_missing_to_positive = int((cur_missing & ~sub_missing).sum())
        moved_positive_to_missing = int((~cur_missing & sub_missing).sum())
        return {
            "nside_subpixel": nside_sub,
            "current_minus_subpixel_coverage": stats(cov - cov_sub),
            "abs_current_minus_subpixel_coverage": stats(np.abs(cov - cov_sub)),
            "n_subpixel_centres_in_disk": stats(n_sub_global),
            "classification": {
                "current_missing_n": int(cur_missing.sum()),
                "current_partial_n": int(cur_partial.sum()),
                "current_full_n": int(cur_full.sum()),
                "subpixel_missing_n": int(sub_missing.sum()),
                "subpixel_partial_n": int(((cov_sub > 0) & (cov_sub < 1)).sum()),
                "subpixel_full_n": int((cov_sub == 1).sum()),
                "current_missing_to_subpixel_positive_n":
                    moved_missing_to_positive,
                "current_missing_to_subpixel_positive_fraction_of_current_missing":
                    f(moved_missing_to_positive / cur_missing.sum()),
                "current_positive_to_subpixel_missing_n":
                    moved_positive_to_missing,
                "current_partial_moving_by_ge_0p05_n":
                    int((cur_partial & (np.abs(cov - cov_sub) >= 0.05)).sum()),
                "current_full_to_subpixel_partial_n":
                    int((cur_full & (cov_sub < 1)).sum()),
                "current_partial_to_subpixel_full_n":
                    int((cur_partial & (cov_sub == 1)).sum()),
            },
            "slot_mean_coverage_current_minus_subpixel": [
                {
                    "slot_position_1based": i + 1,
                    "n_missing_current": int((cov[:, i] == 0).sum()),
                    "mean_coverage_current": f(cov[:, i].mean()),
                    "mean_coverage_subpixel": f(cov_sub[:, i].mean()),
                    "mean_difference_current_minus_subpixel":
                        f((cov[:, i] - cov_sub[:, i]).mean()),
                }
                for i in range(14)
            ],
        }

    n_sub_global = n1024
    block1024 = class_block(cov1024, 1024)
    n_sub_global = n2048
    block2048 = class_block(cov2048, 2048)
    frac_moved_2048 = block2048["classification"][
        "current_missing_to_subpixel_positive_fraction_of_current_missing"]
    design2[cname] = {
        "radius_rule": cfg["radius_rule"],
        "method": "subpixel centres inside the geometric disk; each inherits "
                  "the NSIDE256 binary parent-mask value. This improves "
                  "quadrature of the staircase-shaped mask region only; it "
                  "does not recover the true boundary position (that would "
                  "need the original high-resolution masks, separate "
                  "permission). Kappa values are not remeasured.",
        "nside1024": block1024,
        "nside2048": block2048,
        "convergence_1024_minus_2048_coverage": stats(cov1024 - cov2048),
        "abs_convergence_1024_minus_2048_coverage":
            stats(np.abs(cov1024 - cov2048)),
        "prefixed_threshold": {
            "missing_class_move_fraction_threshold":
                CLASS_MOVE_FRACTION_THRESHOLD,
            "fraction_at_nside2048": frac_moved_2048,
            "classification_discretisation_sensitive_by_prefixed_rule":
                bool(frac_moved_2048 >= CLASS_MOVE_FRACTION_THRESHOLD),
            "reading": ">=10% of current missing cells moving to positive "
                       "subpixel coverage => describe missingness conclusions "
                       "as under the NSIDE256 pixel-centre definition; "
                       "otherwise current classification is stable to "
                       "quadrature (descriptive).",
        },
    }
    print(cname, "missing->positive 1024/2048",
          block1024["classification"]
          ["current_missing_to_subpixel_positive_n"],
          block2048["classification"]
          ["current_missing_to_subpixel_positive_n"],
          "of", int((cov == 0).sum()), flush=True)

# ---------- Design 3: theta-matched slot comparison ----------
print("design3 slot comparison", flush=True)
slot_meta = {e["slot_index_in_131"]: e for e in v212["slot_metadata_131"]}
order_by_theta = np.argsort(theta, kind="stable")
small_theta_slots = sorted(order_by_theta[:7].astype(int).tolist())
large_theta_slots = sorted(order_by_theta[7:].astype(int).tolist())
theta_median = float(np.median(theta))


def slot_terms(y, x):
    """B slot terms y_i - nanmean_s(x_{s,i}), in kappa x1e4."""
    return (y - np.nanmean(x, axis=0)) * 1e4


def null_b_values(x, slots):
    """Table-A null_B with the given slot subset (LOO over stacks)."""
    slots = np.asarray(slots, dtype=int)
    xs = x[:, slots]
    finite = np.isfinite(xs)
    sums = np.nansum(xs, axis=0)
    counts = finite.sum(axis=0)
    # LOO control mean per (stack, slot); NaN where no other finite stack.
    loo_mean = np.where(
        (counts[None, :] - finite) > 0,
        (sums[None, :] - np.where(finite, xs, 0.0))
        / np.maximum(counts[None, :] - finite, 1),
        np.nan,
    )
    terms = xs - loo_mean
    return np.nanmean(terms, axis=1) * 1e4


def greedy_theta_pairs(missing_slots, clean_slots):
    """Global greedy no-reuse matching on |theta difference|.

    Repeatedly take the globally smallest remaining |dtheta| pair;
    ties broken by missing slot then clean slot (0-based positions).
    """
    candidates = sorted(
        (abs(float(theta[m] - theta[c])), int(m), int(c))
        for m in missing_slots for c in clean_slots
    )
    used_m, used_c, pairs = set(), set(), []
    for dtheta, m, c in candidates:
        if m in used_m or c in used_c:
            continue
        used_m.add(m)
        used_c.add(c)
        pairs.append((m, c, dtheta))
        if len(pairs) == min(len(missing_slots), len(clean_slots)):
            break
    pairs.sort(key=lambda p: p[0])
    return pairs


design3 = {
    "theta_deg_per_slot_1based_order": [f(v) for v in theta],
    "theta_median_deg": f(theta_median),
    "small_theta_group_slots_1based": [i + 1 for i in small_theta_slots],
    "large_theta_group_slots_1based": [i + 1 for i in large_theta_slots],
    "theta_group_rule": "seven smallest-theta slots vs seven largest-theta "
                        "slots (median split, no ties)",
    "pair_matching_rule": "global greedy no-reuse matching minimising "
                          "|theta_missing - theta_clean|; ties by missing "
                          "then clean slot position; pairs identical for "
                          "both maps within a statistic",
    "by_map_and_statistic": {},
}

# Slot terms for all four combinations first (position table reuses them).
terms_all = {}
for mname, mp in MAPS.items():
    terms_all[mname] = {}
    for cname in CONFIGS:
        y, x = mp[cname]
        terms_all[mname][cname] = slot_terms(y, x)

for mname, mp in MAPS.items():
    design3["by_map_and_statistic"][mname] = {}
    for cname, cfg in CONFIGS.items():
        y, x = mp[cname]
        cov = cfg["cov"]
        terms = terms_all[mname][cname]
        missing_slots = [i for i in range(14) if (cov[:, i] == 0).any()]
        clean_slots = [i for i in range(14) if not (cov[:, i] == 0).any()]
        d_b = float(terms.mean())
        # Reproduce v213.1 group means and S0 d_B.
        ref = v2131["statistics"][mname][cname]
        assert abs(d_b - ref["S0_current_B"]["d_B_x1e4"]) < 1e-9
        assert abs(float(terms[missing_slots].mean())
                   - ref["mean_slot_term_missing_slots_x1e4"]) < 1e-9
        assert abs(float(terms[clean_slots].mean())
                   - ref["mean_slot_term_clean_slots_x1e4"]) < 1e-9

        def group_block(slots):
            ms = [i for i in slots if i in missing_slots]
            cs = [i for i in slots if i in clean_slots]
            return {
                "slots_1based": [i + 1 for i in slots],
                "theta_deg": [f(theta[i]) for i in slots],
                "missing_slots_1based": [i + 1 for i in ms],
                "clean_slots_1based": [i + 1 for i in cs],
                "n_missing_slots": len(ms),
                "n_clean_slots": len(cs),
                "mean_term_missing_slots_x1e4":
                    f(terms[ms].mean()) if ms else None,
                "mean_term_clean_slots_x1e4":
                    f(terms[cs].mean()) if cs else None,
                "mean_term_missing_minus_clean_x1e4":
                    f(terms[ms].mean() - terms[cs].mean())
                    if ms and cs else None,
            }

        pairs = greedy_theta_pairs(missing_slots, clean_slots)
        pair_rows = []
        pair_diffs = []
        for m, c, dtheta in pairs:
            diff = float(terms[m] - terms[c])
            pair_diffs.append(diff)
            pair_rows.append({
                "missing_slot_1based": m + 1,
                "clean_slot_1based": c + 1,
                "theta_missing_deg": f(theta[m]),
                "theta_clean_deg": f(theta[c]),
                "abs_theta_difference_deg": f(dtheta),
                "term_missing_x1e4": f(terms[m]),
                "term_clean_x1e4": f(terms[c]),
                "term_difference_missing_minus_clean_x1e4": f(diff),
            })

        # LOSO composition sensitivity; null_B rebuilt per exclusion.
        loso_rows = []
        for i in range(14):
            keep = [j for j in range(14) if j != i]
            nb = null_b_values(x, keep)
            loso_rows.append({
                "excluded_slot_1based": i + 1,
                "d_B_x1e4": f(terms[keep].mean()),
                "null_B_sd_x1e4": f(nb.std(ddof=1)),
                "null_B_median_x1e4": f(np.median(nb)),
                "null_B_ge_dB_count": int((nb >= terms[keep].mean()).sum()),
                "n_stacks": int(len(nb)),
            })
            ref_loso = ref["S2_slot_contributions"][i]["leave_one_slot_out"]
            assert abs(loso_rows[-1]["d_B_x1e4"]
                       - ref_loso["d_B_x1e4"]) < 1e-9
            assert abs(loso_rows[-1]["null_B_sd_x1e4"]
                       - ref_loso["null_B_sd_x1e4"]) < 1e-9
        loso_d = np.array([r["d_B_x1e4"] for r in loso_rows])
        sign_changes = int((np.sign(loso_d) != np.sign(d_b)).sum()) \
            if d_b != 0 else None

        design3["by_map_and_statistic"][mname][cname] = {
            "d_B_x1e4": f(d_b),
            "slot_terms_x1e4_1based_order": [f(v) for v in terms],
            "missing_slots_1based": [i + 1 for i in missing_slots],
            "clean_slots_1based": [i + 1 for i in clean_slots],
            "theta_mean_missing_slots_deg":
                f(theta[missing_slots].mean()),
            "theta_mean_clean_slots_deg": f(theta[clean_slots].mean()),
            "overall": group_block(list(range(14))),
            "small_theta_group": group_block(small_theta_slots),
            "large_theta_group": group_block(large_theta_slots),
            "theta_matched_pairs": pair_rows,
            "pair_term_difference_missing_minus_clean_x1e4":
                stats(pair_diffs),
            "pair_abs_theta_difference_deg":
                stats([p[2] for p in pairs]),
            "leave_one_slot_out": {
                "rows": loso_rows,
                "d_B_range_x1e4": [f(loso_d.min()), f(loso_d.max())],
                "n_exclusions_changing_sign_vs_full_dB": sign_changes,
                "null_B_sd_range_x1e4": [
                    f(min(r["null_B_sd_x1e4"] for r in loso_rows)),
                    f(max(r["null_B_sd_x1e4"] for r in loso_rows)),
                ],
                "reading": "composition sensitivity only; excluding a slot "
                           "is not evidence that slot is anomalous and must "
                           "not replace the main B result",
            },
        }
        print(mname, cname, "dB", round(d_b, 3),
              "pair diff median",
              design3["by_map_and_statistic"][mname][cname]
              ["pair_term_difference_missing_minus_clean_x1e4"]["median"],
              "LOSO range", [round(float(loso_d.min()), 1),
                             round(float(loso_d.max()), 1)],
              flush=True)

# Position table (real slot positions from v212 slot metadata).
position_rows = []
for i in range(14):
    meta = slot_meta[int(idx[i])]
    assert abs(meta["theta_deg"] - float(theta[i])) < 1e-12
    position_rows.append({
        "slot_position_1based": i + 1,
        "slot_index_in_131": int(idx[i]),
        "catalogue_index": int(meta["catalogue_index"]),
        "void_id": int(meta["void_id"]),
        "ra_deg": f(meta["ra_deg"]),
        "dec_deg": f(meta["dec_deg"]),
        "gal_lon_deg": f(meta["gal_lon_deg"]),
        "gal_lat_deg": f(meta["gal_lat_deg"]),
        "theta_deg": f(theta[i]),
        "n_missing_band0": int((CONFIGS["band0"]["cov"][:, i] == 0).sum()),
        "n_missing_aperture0p5deg":
            int((CONFIGS["aperture0p5deg"]["cov"][:, i] == 0).sum()),
        "slot_terms_x1e4": {
            mname: {cname: f(terms_all[mname][cname][i])
                    for cname in CONFIGS}
            for mname in MAPS
        },
    })
design3["slot_position_table"] = position_rows
design3["reading_rule_prefixed"] = (
    "If a missing-vs-clean difference remains after theta matching, write "
    "only that a description not explained by theta composition alone "
    "remains; do not call it a causal effect of missingness (slot terms "
    "are real-position kappa minus control mean, while missingness is set "
    "by control-side mask geometry; no mechanism identified). If it "
    "vanishes, write that it is consistent with theta composition. "
    "Fourteen slots only; no spatial-correlation quantification. Main B "
    "unchanged either way."
)

result = {
    "round": "v214",
    "timestamp_jst": now_jst(),
    "label": "exploratory/post-hoc, descriptive only; frozen v191 "
             "no-judgement unchanged; no significance/p/sigma",
    "design_file": "v214_memo.md",
    "design_sha256": INPUT_SHA["design_memo"],
    "seed": SEED,
    "n_permutations": N_PERM,
    "inputs": {
        name: {"path": rel(p), "sha256": INPUT_SHA[name]}
        for name, p in INPUT_PATHS.items()
    },
    "definitions": {
        "main_condition": "canonical B (centre-first), unchanged",
        "missing_cell": "current NSIDE256 pixel-centre coverage == 0 "
                        "(kappa NaN in both maps, asserted)",
        "band0_disk": "centre angle < 0.125*theta",
        "aperture_disk": "centre angle <= 0.5 deg",
        "slot_term": "y_i - nanmean_s(x_{s,i}) in kappa x1e4; mean over "
                     "14 slots is d_B",
        "permutation_fractions": "descriptive placement in the permutation "
                                 "distribution, not p-values",
    },
    "input_gates": gates,
    "design1_nn_permutation": design1,
    "design2_subpixel_coverage": design2,
    "design3_theta_matched_slots": design3,
    "warnings": [
        "Permutation destroys stack co-missing structure; stack "
        "co-missing counts are reported alongside.",
        "Subpixel coverage improves quadrature of the NSIDE256 staircase "
        "mask region only; true boundary position is not recovered.",
        "Theta matching uses 14 slots; pair differences are descriptive "
        "and do not identify a missingness mechanism.",
        "LOSO movement is composition sensitivity, not slot anomaly "
        "evidence.",
    ],
}

OUT_JSON = BH / "v214_checks.json"
OUT_MD = BH / "v214_checks.md"
OUT_MANIFEST = BH / "v214_manifest.json"
OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

# ---------- markdown report (generated from the JSON values) ----------
def fmt(x, nd=3):
    if x is None:
        return "—"
    return f"{x:+.{nd}f}" if isinstance(x, float) and x != 0 else f"{x:.{nd}f}"


L = []
L.append("# v214: 3設計の実行結果（2026-12-27）\n")
L.append("既存 `v212_matrices.npz` と保存JSONのみ。新規取得・sim・κ再測定なし。"
         "探索的・事後、記述のみ。凍結v191無判定不変。有意度・p値・σへ変換しない。"
         "主条件は正準B（中心先行）を維持し、以下で置き換えない。\n")
L.append(f"seed={SEED}、置換{N_PERM:,}回。入力sha256はJSON/manifest参照。\n")

L.append("## 設計1: NN置換比較（スロット内ラベル置換）\n")
L.append("| 統計量 | 欠損n | 観測NN中央値 | 置換中央値 [q05, q95] | 位置 | "
         "スロット5観測 | スロット5置換中央値 [q05, q95] |")
L.append("|---|---:|---:|---|---|---:|---|")
for cname in CONFIGS:
    dd = design1[cname]
    pm = dd["nn_median_deg"]["permutation_distribution"]
    s5 = dd["slot5_only"]["nn_median_deg"]["permutation_distribution"]
    L.append(
        f"| {cname} | {dd['n_missing']} | {dd['observed_nn']['median_deg']:.3f}° | "
        f"{pm['median']:.3f}° [{pm['q05']:.3f}, {pm['q95']:.3f}] | "
        f"{dd['nn_median_deg']['observed_position_vs_q05_q95']} | "
        f"{dd['slot5_only']['observed_nn']['median_deg']:.3f}° | "
        f"{s5['median']:.3f}° [{s5['q05']:.3f}, {s5['q95']:.3f}] |")
L.append("\nNN平均・q25・NN=0割合の置換比較、スタック同時欠損の記述はJSON。"
         "置換はスロット別欠損数・θ構成・座標プールを保持するが、スタック内同時欠損構造は壊す"
         "（観測では1スタック当たり欠損は最大1件）。欠損はマスク幾何で決まるため、"
         "同じ構成の無作為配置より寄っていることは幾何の帰結として読み、κ偏りの証拠にはしない。\n")

L.append("## 設計2: サブピクセル面積被覆率\n")
L.append("| 統計量 | 現行欠損 | 1024で正へ移動 | 2048で正へ移動 | 移動割合(2048) | "
         "現行−2048被覆 中央値 [q05,q95] | 最大絶対差 | 1024−2048最大絶対差 | 判定 |")
L.append("|---|---:|---:|---:|---:|---|---:|---:|---|")
for cname in CONFIGS:
    dd = design2[cname]
    c1024 = dd["nside1024"]["classification"]
    c2048 = dd["nside2048"]["classification"]
    diff = dd["nside2048"]["current_minus_subpixel_coverage"]
    sens = dd["prefixed_threshold"][
        "classification_discretisation_sensitive_by_prefixed_rule"]
    L.append(
        f"| {cname} | {c2048['current_missing_n']} | "
        f"{c1024['current_missing_to_subpixel_positive_n']} | "
        f"{c2048['current_missing_to_subpixel_positive_n']} | "
        f"{dd['prefixed_threshold']['fraction_at_nside2048']:.3f} | "
        f"{diff['median']:+.4f} [{diff['q05']:+.4f}, {diff['q95']:+.4f}] | "
        f"{dd['nside2048']['abs_current_minus_subpixel_coverage']['max']:.4f} | "
        f"{dd['abs_convergence_1024_minus_2048_coverage']['max']:.4f} | "
        f"{'離散化敏感（事前固定10%基準）' if sens else '求積に対して安定'} |")
L.append("\nサブピクセル化はNSIDE256階段状マスク領域に対する求積精度の監査であり、"
         "境界の真の位置は復元できない。κ測定値そのものは変えていない。"
         "部分被覆の移動・スロット別平均被覆差はJSON。"
         "帯0の欠損分類は事前固定基準で離散化敏感であり、欠損に関する結論は"
         "「NSIDE256画素中心定義の下で」と限定する必要がある。開口は1/11=9.1%で"
         "基準の直下であり、あと1セル移動すれば基準を超えるため、安定の読みは"
         "件数に対して脆い。\n")

L.append("## 設計3: θを揃えたスロット比較\n")
L.append(f"θ中央値 {theta_median:.3f}°、小θ群スロット"
         f"{design3['small_theta_group_slots_1based']}、大θ群"
         f"{design3['large_theta_group_slots_1based']}（1始まり）。\n")
L.append("| マップ | 統計量 | d_B | 欠損−非欠損（全体） | 小θ群内 | 大θ群内 | "
         "θマッチペア差中央値 [範囲] | ペア数 | |Δθ|最大 | LOSO d_B範囲 | 符号変化 |")
L.append("|---|---|---:|---:|---:|---:|---|---:|---:|---|---:|")
for mname in MAPS:
    for cname in CONFIGS:
        e = design3["by_map_and_statistic"][mname][cname]
        pdiff = e["pair_term_difference_missing_minus_clean_x1e4"]
        L.append(
            f"| {mname} | {cname} | {e['d_B_x1e4']:+.2f} | "
            f"{fmt(e['overall']['mean_term_missing_minus_clean_x1e4'], 2)} | "
            f"{fmt(e['small_theta_group']['mean_term_missing_minus_clean_x1e4'], 2)}"
            f"（{e['small_theta_group']['n_missing_slots']}/"
            f"{e['small_theta_group']['n_clean_slots']}） | "
            f"{fmt(e['large_theta_group']['mean_term_missing_minus_clean_x1e4'], 2)}"
            f"（{e['large_theta_group']['n_missing_slots']}/"
            f"{e['large_theta_group']['n_clean_slots']}） | "
            f"{pdiff['median']:+.2f} [{pdiff['min']:+.2f}, {pdiff['max']:+.2f}] | "
            f"{pdiff['n']} | {e['pair_abs_theta_difference_deg']['max']:.3f}° | "
            f"[{e['leave_one_slot_out']['d_B_range_x1e4'][0]:+.1f}, "
            f"{e['leave_one_slot_out']['d_B_range_x1e4'][1]:+.1f}] | "
            f"{e['leave_one_slot_out']['n_exclusions_changing_sign_vs_full_dB']} |")
L.append("\n単位×10⁻⁴（θ・|Δθ|は度）。括弧内は群内の欠損/非欠損スロット数。"
         "ペア対応表・スロット位置表・LOSO詳細（null_B再構築含む）はJSON。"
         "帯0のθマッチングは小θの欠損スロットに対応する非欠損スロットが不足し、"
         "|Δθ|が1°を超えるペアを含むため、揃えた比較としては弱い。"
         "ACT帯0は両θ群・ペア中央値とも負側だが、Planck帯0はθ群で符号が逆転し、"
         "開口は2ペアで符号が割れる。したがってθ構成だけでは説明できない記述は"
         "ACT帯0に残る一方、全体として一貫した欠損スロット効果とは読めない。"
         "欠損の因果とは言わない。LOSOは構成感度であり特定スロットの異常証拠ではない。\n")
L.append("## 留保\n")
for w in result["warnings"]:
    L.append(f"- {w}")
L.append("")
OUT_MD.write_text("\n".join(L))

manifest = {
    "round": "v214",
    "timestamp_jst": now_jst(),
    "script": rel(SCRIPT_PATH),
    "script_sha256_at_start": SCRIPT_SHA_AT_START,
    "script_sha256_at_manifest": sha(SCRIPT_PATH),
    "design_file": rel(INPUT_PATHS["design_memo"]),
    "design_sha256": INPUT_SHA["design_memo"],
    "python": sys.version,
    "platform": platform.platform(),
    "numpy": np.__version__,
    "healpy": hp.__version__,
    "seed": SEED,
    "n_permutations": N_PERM,
    "fetch_or_sim": "none; existing matrices/saved JSON only",
    "inputs": [
        {"path": rel(p), "sha256": INPUT_SHA[name]}
        for name, p in INPUT_PATHS.items()
    ],
    "outputs": [
        {"path": rel(OUT_JSON), "sha256": sha(OUT_JSON)},
        {"path": rel(OUT_MD), "sha256": sha(OUT_MD)},
        {"path": rel(OUT_MANIFEST),
         "sha256": None,
         "note": "manifest itself; hash not self-recorded"},
    ],
    "generated_files": [rel(OUT_JSON), rel(OUT_MD), rel(OUT_MANIFEST)],
    "elapsed_s": f(time.time() - t0),
}
OUT_MANIFEST.write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
print("done", round(time.time() - t0, 1), "s", flush=True)
