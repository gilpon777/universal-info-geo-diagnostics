#!/usr/bin/env python3
"""v188: design fixation stage 1 (per-system controls + MANGLE).

User approved 2026-12-21. ACT kappa NOT opened, ACT sims NOT downloaded,
no Planck re-measurement (injection/geometry only). No sharing/upload here.

Order inside this script: .ply completeness verdict -> candidates ->
MANGLE rejection (complete files) -> control centre lists saved ->
freeze record written -> injection expected diff measured.
Freeze record is to be uploaded ALONE first by the parent agent.

Truncation verdict (Claude v187 review): 3 of 8 .ply files used in v187
were truncated at fetch time; re-fetched complete from NERSC portal
mirror after HEAD + prefix-hash check (2026-12-21). See PLY_SOURCE.
"""
from __future__ import annotations
import ctypes, hashlib, json, platform, re, subprocess, sys, tempfile, time
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import healpy as hp
import astropy, scipy
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.spatial import cKDTree

t0 = time.time()
BH = Path(__file__).resolve().parent
DATA = BH.parent / "info_geo_diag/void_validation/data"
RAND = BH / "boss_random"
GEOM = RAND / "geometry"
H = 0.674
EDGES = np.array([0, .125, .25, .375, .5, 1.0, 1.4, 1.8]); NB = 7
SEEDS = {"candidates_per_system": 2026122101, "act_draw": 2026122102,
         "planck_draw": 2026122103, "act_coverage_weighted_draw": 2026122104}
warnings = []
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

# ---------- .ply completeness verdict ----------
# Source sizes: HEAD Content-Length at
# https://portal.nersc.gov/project/cosmo/data/sdss/dr12/boss/lss/geometry/
# verified 2026-12-21. Truncated local copies kept in
# boss_random/geometry_truncated_v187/ (prefix hash-identical to remote).
PLY_SOURCE = {
    "allsky_bright_star_mask_pix.ply": 423410444,
    "badfield_mask_postprocess_pixs8.ply": 58570872,
    "badfield_mask_unphot_seeing_extinction_pixs8_dr12.ply": 473778577,
    "boss_geometry_2014_05_28.ply": 18147135,
    "boss_survey.ply": 6661,
    "bright_object_mask_rykoff_pix.ply": 112899,
    "centerpost_mask_dr12.ply": 787265,
    "collision_priority_mask_dr12.ply": 46030141}
ply_verdict = {}
for fn, src_size in PLY_SOURCE.items():
    p = GEOM / fn
    head = p.open("rb").readline().decode().split()
    header_n = int(head[0])
    data = p.read_bytes()
    poly_lines = data.count(b"\npolygon ") + (1 if data.startswith(b"polygon ") else 0)
    trunc = RAND / "geometry_truncated_v187" / fn
    ply_verdict[fn] = {
        "local_bytes": p.stat().st_size, "source_bytes_head": src_size,
        "size_matches_source": p.stat().st_size == src_size,
        "header_polygons": header_n, "polygon_lines": int(poly_lines),
        "count_matches_header": int(poly_lines) == header_n,
        "sha256": sha(p),
        "truncated_copy_bytes_v187": trunc.stat().st_size if trunc.exists() else None,
        "was_truncated_in_v187": trunc.exists()}
    del data
    print("ply", fn, ply_verdict[fn]["local_bytes"], "src", src_size,
          "polys", poly_lines, "/", header_n,
          "truncated_in_v187", trunc.exists(), flush=True)
assert all(v["size_matches_source"] and v["count_matches_header"]
           for v in ply_verdict.values()), "ply completeness gate failed"

# ---------- catalogue ----------
rows = []
for line in (DATA / "boss_voids/mao2017_mrt.txt").read_text().splitlines():
    p = line.split()
    if len(p) == 14 and p[0] in ("CMASS", "LOWZ"): rows.append(p)
assert len(rows) == 1228
sample = np.array([p[0] + " " + p[1] for p in rows])
bid = np.array([int(p[2]) for p in rows])
ra = np.array([float(p[3]) for p in rows]); dec = np.array([float(p[4]) for p in rows])
z_b = np.array([float(p[5]) for p in rows]); r_b = np.array([float(p[8]) for p in rows])
zzg = np.concatenate([np.linspace(0, 2, 40001), np.linspace(2, 1100, 20001)[1:]])
Ez = np.sqrt(0.315 * (1 + zzg) ** 3 + 0.685)
Dc_grid = 2997.92458 * np.concatenate([[0], np.cumsum(
    0.5 * (1 / Ez[1:] + 1 / Ez[:-1]) * np.diff(zzg))])
dc_b = np.interp(z_b, zzg, Dc_grid)
theta_b = np.degrees(np.arctan(r_b / dc_b))
gal = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).galactic
glon, glat = gal.l.deg, gal.b.deg
ecl = np.abs(SkyCoord(l=glon * u.deg, b=glat * u.deg, frame="galactic")
             .barycentrictrueecliptic.lat.deg)
design180 = json.loads((BH / "boss_prefix_design_v180.json").read_text())
key = {(s, i): k for k, (s, i) in enumerate(zip(sample, bid))}
def mask_from(name):
    m = np.zeros(1228, bool)
    for e in design180["samples"][name]["ids_sorted"]:
        s, i = e.rsplit("|", 1); m[key[(s, int(i))]] = True
    return m
ACT253 = mask_from("act_bands0_6_ge90"); MAIN673 = mask_from("planck_bands0_6_ge90")
SYSTEMS = ["CMASS North", "CMASS South", "LOWZ North", "LOWZ South"]
sys_id = np.array([SYSTEMS.index(s) for s in sample])
print("catalogue ok", Counter(sample.tolist()),
      "ACT253", Counter(sample[ACT253].tolist()),
      "Planck673", Counter(sample[MAIN673].tolist()), flush=True)

# ---------- footprints / coverage maps ----------
FILES = ["random0_DR12v5_CMASS_North", "random0_DR12v5_CMASS_South",
         "random0_DR12v5_LOWZ_North", "random0_DR12v5_LOWZ_South"]
cz = np.load(RAND / "random_occupancy256.npz", allow_pickle=True)
occ = {f: cz[f] for f in FILES}
foot_sys = [occ["random0_DR12v5_" + s.replace(" ", "_")] > 0 for s in SYSTEMS]
m4096 = hp.read_map(DATA / "act_dr6_lensing_v1/mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits")
act_cov256 = hp.ud_grade((m4096 >= 0.99).astype(np.float32), 256).astype(float)
del m4096
pr3_m2048 = hp.read_map(DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz")
common256 = hp.ud_grade(pr3_m2048, 256) >= 0.99
pr4_m2048 = hp.read_map(DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz")
common256 &= hp.ud_grade(pr4_m2048, 256) >= 0.99
VEC256 = np.array(hp.pix2vec(256, np.arange(hp.nside2npix(256)))).T
TREE256 = cKDTree(VEC256)
_basis = SkyCoord(l=[0, 90, 0] * u.deg, b=[0, 0, 90] * u.deg, frame="galactic").icrs
ROT_G2E = np.array([_basis.cartesian.x.value, _basis.cartesian.y.value,
                    _basis.cartesian.z.value])

# ---------- candidates (per-system, post-jitter footprint recheck) ----------
def make_candidates(foot, ncand, rng):
    pool = np.where(foot)[0]
    pix = rng.choice(pool, ncand, replace=True)
    vec = VEC256[pix].copy()
    jit = rng.normal(0, np.deg2rad(0.11), (ncand, 3))
    vec = vec + jit - np.sum(vec * jit, axis=1, keepdims=True) * vec
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    cdec = 90 - np.degrees(np.arccos(np.clip(vec[:, 2], -1, 1)))
    cra = np.degrees(np.arctan2(vec[:, 1], vec[:, 0])) % 360
    pix2 = hp.ang2pix(256, np.deg2rad(90 - cdec), np.deg2rad(cra))
    keep = foot[pix2]
    return cra[keep], cdec[keep], float(keep.mean())
def eq2gal_ecl(cra, cdec):
    lo = np.empty(len(cra)); la = np.empty(len(cra)); ec = np.empty(len(cra))
    for i in range(0, len(cra), 25000):
        g = SkyCoord(ra=cra[i:i+25000] * u.deg, dec=cdec[i:i+25000] * u.deg).galactic
        lo[i:i+25000] = g.l.deg; la[i:i+25000] = g.b.deg
        ec[i:i+25000] = np.abs(g.barycentrictrueecliptic.lat.deg)
    return lo, la, ec
BB = [0, 20, 30, 45, 60, 90]; EB = [0, 20, 40, 60, 90]
def cell(absb, abse):
    i = np.clip(np.searchsorted(BB, absb, side="right") - 1, 0, 4)
    j = np.clip(np.searchsorted(EB, abse, side="right") - 1, 0, 3)
    return i * 4 + j
rng_ps = np.random.default_rng(SEEDS["candidates_per_system"])
parts = []
for si, s in enumerate(SYSTEMS):
    cra, cdec, kf = make_candidates(foot_sys[si], 70000, rng_ps)
    clo, cla, cec = eq2gal_ecl(cra, cdec)
    parts.append({"lon": clo, "lat": cla, "cell": cell(np.abs(cla), cec),
                  "sys": np.full(len(clo), si), "ra": cra, "dec": cdec})
    print("candidates", s, len(clo), "post-jitter keep", round(kf, 4), flush=True)
CAND = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

# ---------- MANGLE (complete files, fast exact cap test) ----------
def parse_ply_fast(path):
    data = path.read_bytes()
    ncaps = np.array([int(x) for x in re.findall(rb"\(\s*(\d+) caps", data)],
                     dtype=np.int64)
    body = re.sub(rb"(?m)^polygon.*\n", b"", data[data.index(b"\npolygon "):])
    del data
    arr = np.fromstring(body, sep=" ")
    del body
    assert arr.size % 4 == 0 and arr.size // 4 == ncaps.sum(), \
        (path.name, arr.size // 4, ncaps.sum())
    return arr.reshape(-1, 4), ncaps
def _poly_vertices(caps, ncaps):
    """Polygon vertices from pairwise cap-boundary intersections, plus
    exact farthest edge-arc points from the vertex centroid, giving a
    bounding cap (centre, radius) per polygon. Needed because some
    masks (badfield postprocess) are half-plane intersections whose
    smallest cap is ~90 deg and useless as a spatial index.
    Validated against brute-force cap test on subsets (agreement up to
    boundary tolerance 1e-12)."""
    import itertools
    starts = np.concatenate([[0], np.cumsum(ncaps)[:-1]])
    centres = np.zeros((len(ncaps), 3)); radii = np.full(len(ncaps), np.pi)
    nvert = np.zeros(len(ncaps), int)
    for nc in sorted(set(ncaps.tolist())):
        if nc < 2:
            continue
        polys = np.where(ncaps == nc)[0]
        idx = starts[polys][:, None] + np.arange(nc)[None, :]
        C = caps[idx]
        verts = []
        for i, j in itertools.combinations(range(nc), 2):
            ni, nj = C[:, i, :3], C[:, j, :3]
            ai = 1 - np.abs(C[:, i, 3]); aj = 1 - np.abs(C[:, j, 3])
            g = np.sum(ni * nj, axis=1); det = 1 - g * g
            ok = np.abs(det) > 1e-12
            alpha = (ai - aj * g) / np.where(ok, det, 1)
            beta = (aj - ai * g) / np.where(ok, det, 1)
            base = alpha[:, None] * ni + beta[:, None] * nj
            rem = 1 - np.sum(base * base, axis=1); ok &= rem >= -1e-9
            cr = np.cross(ni, nj)
            cr /= np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-300)
            for sgn in (1, -1):
                v = base + sgn * np.sqrt(np.maximum(rem, 0))[:, None] * cr
                d = np.einsum("pk,pik->pi", v, C[:, :, :3]); cm = C[:, :, 3]
                sat = np.where(cm >= 0, d >= 1 - cm - 1e-9,
                               d <= 1 + cm + 1e-9).all(axis=1) & ok
                verts.append((polys[sat], v[sat]))
        vp = np.concatenate([a for a, b in verts])
        vv = np.concatenate([b for a, b in verts])
        cen = np.zeros((len(ncaps), 3)); np.add.at(cen, vp, vv)
        cnt = np.bincount(vp, minlength=len(ncaps)); nvert += cnt
        has = np.where(cnt > 0)[0]
        nn = np.linalg.norm(cen[has], axis=1, keepdims=True)
        good = nn[:, 0] > 1e-9; has = has[good]; cen[has] /= nn[good]
        ang = np.arccos(np.clip(np.sum(vv * cen[vp], axis=1), -1, 1))
        rad = np.zeros(len(ncaps)); np.maximum.at(rad, vp, ang)
        loc = {p_: k for k, p_ in enumerate(polys)}
        rows = np.array([loc[p_] for p_ in has if p_ in loc])
        if len(rows):
            Cc = C[rows]; cc = cen[polys[rows]]
            for i in range(nc):
                n = Cc[:, i, :3]; a = 1 - np.abs(Cc[:, i, 3])
                u = cc - np.sum(cc * n, axis=1, keepdims=True) * n
                un = np.linalg.norm(u, axis=1, keepdims=True)
                u = np.where(un > 1e-12, u / np.maximum(un, 1e-300), 0)
                x = a[:, None] * n - np.sqrt(np.maximum(1 - a * a, 0))[:, None] * u
                d = np.einsum("pk,pik->pi", x, Cc[:, :, :3]); cm = Cc[:, :, 3]
                sat = np.where(cm >= 0, d >= 1 - cm - 1e-9,
                               d <= 1 + cm + 1e-9).all(axis=1) & (un[:, 0] > 1e-12)
                angx = np.arccos(np.clip(np.sum(x * cc, axis=1), -1, 1))
                np.maximum.at(rad, polys[rows][sat], angx[sat])
        centres[has] = cen[has]; radii[has] = rad[has]
    return centres, radii, nvert
def points_in_polys_fast(pts, caps, ncaps):
    """Exact cap-intersection test (boundary tolerance 1e-12).
    Spatial index per polygon: min(smallest cap, vertex bounding cap);
    candidate pairs via KDTree in adaptive chunks bounded by estimated
    pair count, with active-point pruning."""
    starts = np.concatenate([[0], np.cumsum(ncaps)[:-1]])
    poly_id = np.repeat(np.arange(len(ncaps)), ncaps)
    cm = caps[:, 3]
    r = np.where(cm >= 0, np.arccos(np.clip(1 - cm, -1, 1)),
                 np.pi - np.arccos(np.clip(1 + cm, -1, 1)))
    min_r = np.minimum.reduceat(r, starts)
    is_min = r == min_r[poly_id]
    first = np.full(len(ncaps), len(caps), dtype=np.int64)
    ii = np.where(is_min)[0]
    np.minimum.at(first, poly_id[ii], ii)
    centre = caps[first, :3] * np.where(caps[first, 3] >= 0, 1.0, -1.0)[:, None]
    radius = min_r.copy()
    cen, rad, nv = _poly_vertices(caps, ncaps)
    use = (nv > 0) & (rad < radius)
    centre[use] = cen[use]
    radius[use] = rad[use] * 1.05 + np.deg2rad(0.002)
    chord = 2 * np.sin(np.minimum(radius, np.pi) / 2)
    frac = (1 - np.cos(np.minimum(radius, np.pi))) / 2
    order = np.argsort(-frac)
    inside = np.zeros(len(pts), bool)
    active = np.arange(len(pts)); tree = cKDTree(pts); last = len(pts)
    i = 0; npairs_tot = 0
    while i < len(order):
        j = i; est = 0.0
        while j < len(order) and j - i < 5000:
            est += frac[order[j]] * len(active)
            if est > 2e6 and j > i:
                break
            j += 1
        sel = order[i:j]; i = j
        if len(active) == 0:
            break
        lists = tree.query_ball_point(centre[sel], chord[sel])
        counts = np.array([len(x) for x in lists])
        if counts.sum():
            pair_poly = np.repeat(sel, counts)
            pair_pt = active[np.concatenate(lists).astype(np.int64)]
            npairs_tot += len(pair_pt)
            cnt = ncaps[pair_poly]
            exp = np.repeat(np.arange(len(pair_pt)), cnt)
            cap_idx = (np.arange(cnt.sum())
                       - np.repeat(np.cumsum(cnt) - cnt, cnt)
                       + np.repeat(starts[pair_poly], cnt))
            d = np.sum(pts[pair_pt[exp]] * caps[cap_idx, :3], axis=1)
            cm_e = caps[cap_idx, 3]
            ok = np.where(cm_e >= 0, d >= 1 - cm_e - 1e-12,
                          d <= 1 + cm_e + 1e-12)
            pair_ok = np.minimum.reduceat(ok.astype(np.int8),
                                          np.cumsum(cnt) - cnt) > 0
            inside[pair_pt[pair_ok]] = True
        if (~inside).sum() < 0.9 * last:
            active = np.where(~inside)[0]; last = len(active)
            if len(active):
                tree = cKDTree(pts[active])
    return inside, {"n_polygons": int(len(ncaps)), "n_caps": int(len(caps)),
                    "candidate_polygon_pairs": int(npairs_tot),
                    "method": "hybrid smallest-cap/vertex bounding-cap KDTree "
                              "index + exact cap test (tol 1e-12)"}
cand_pts = np.stack([np.cos(np.deg2rad(CAND["dec"])) * np.cos(np.deg2rad(CAND["ra"])),
                     np.cos(np.deg2rad(CAND["dec"])) * np.sin(np.deg2rad(CAND["ra"])),
                     np.sin(np.deg2rad(CAND["dec"]))], axis=1)
void_pts = np.stack([np.cos(np.deg2rad(dec)) * np.cos(np.deg2rad(ra)),
                     np.cos(np.deg2rad(dec)) * np.sin(np.deg2rad(ra)),
                     np.sin(np.deg2rad(dec))], axis=1)
mangle_files = {
    "acceptance_boss_geometry": "boss_geometry_2014_05_28.ply",
    "excl_centerpost": "centerpost_mask_dr12.ply",
    "excl_bright_object": "bright_object_mask_rykoff_pix.ply",
    "excl_badfield_postprocess": "badfield_mask_postprocess_pixs8.ply",
    "excl_collision_priority": "collision_priority_mask_dr12.ply",
    "excl_allsky_bright_star": "allsky_bright_star_mask_pix.ply"}
mangle = {}; accept = np.ones(len(cand_pts), bool)
for name, fn in mangle_files.items():
    caps, ncaps = parse_ply_fast(GEOM / fn)
    inside, info = points_in_polys_fast(cand_pts, caps, ncaps)
    vinside, _ = points_in_polys_fast(void_pts, caps, ncaps)
    info.update({"file": fn, "bytes": (GEOM / fn).stat().st_size,
                 "candidate_inside_frac": float(inside.mean()),
                 "void_centre_inside_frac": float(vinside.mean())})
    mangle[name] = info
    if name.startswith("acceptance"):
        accept &= inside
    else:
        accept &= ~inside
    print("mangle", name, info["n_polygons"],
          "cand inside", round(info["candidate_inside_frac"], 5),
          "void inside", round(info["void_centre_inside_frac"], 5),
          round(time.time() - t0, 1), flush=True)
    del caps, ncaps
mangle["not_parsed"] = {
    "badfield_mask_unphot_seeing_extinction_pixs8_dr12.ply": {
        "polygons_header": 1292937,
        "bytes": (GEOM / "badfield_mask_unphot_seeing_extinction_pixs8_dr12.ply").stat().st_size,
        "file_complete": True},
    "reason": "complete file (size=HEAD, lines=header) but 1.29M polygons "
              "not parsed in this design; exclusion set partial, "
              "acceptance is an upper bound"}
mangle["candidate_acceptance_frac_partial_mask"] = float(accept.mean())
mangle["candidate_n_before"] = int(len(accept))
mangle["candidate_n_after"] = int(accept.sum())
CAND_M = {k: v[accept] for k, v in CAND.items()}
print("candidates after MANGLE", accept.sum(), "/", len(accept),
      "acceptance", round(float(accept.mean()), 5), flush=True)

# ---------- control drawing (no fallback) ----------
def coverage_batch(lons, lats, ths, covmap, cov_frame):
    _la, _lo = np.deg2rad(lats), np.deg2rad(lons)
    cg = np.stack([np.cos(_la) * np.cos(_lo), np.cos(_la) * np.sin(_lo),
                   np.sin(_la)], axis=1)
    c = cg @ ROT_G2E.T if cov_frame == "eq" else cg
    rad = np.deg2rad(EDGES[NB] * ths)
    lists = TREE256.query_ball_point(c, 2 * np.sin(rad / 2))
    counts = np.array([len(x) for x in lists])
    pair = np.repeat(np.arange(len(lons)), counts)
    pix = np.concatenate(lists).astype(int) if counts.sum() else np.empty(0, int)
    ca = np.sum(VEC256[pix] * c[pair], axis=1)
    sep = np.degrees(np.arccos(np.clip(ca, -1, 1))) / ths[pair]
    band = np.searchsorted(EDGES[1:NB + 1], sep, side="right")
    ok = band < NB
    idx = pair[ok] * NB + band[ok]
    ssum = np.bincount(idx, weights=covmap[pix[ok]], minlength=len(lons) * NB)
    scnt = np.bincount(idx, minlength=len(lons) * NB)
    cov = np.where(scnt > 0, ssum / np.maximum(scnt, 1), 0.0).reshape(len(lons), NB)
    return cov
def draw_controls(sel, cand, covmap, seed, nstack=150, cov_frame="eq",
                  weights=None):
    idx = np.where(sel)[0]
    cells_real = cell(np.abs(glat[idx]), ecl[idx])
    pools = {}
    for c_ in range(20):
        for si in range(4):
            pools[(c_, si)] = np.where((cand["cell"] == c_) & (cand["sys"] == si))[0]
    needed = {(int(cells_real[n]), int(sys_id[idx[n]])) for n in range(len(idx))}
    empty = [k for k in needed if len(pools[k]) == 0]
    assert not empty, f"empty system x cell pools needed: {empty}"
    min_pool = int(min(len(pools[k]) for k in needed))
    r = np.random.default_rng(seed)
    stacks, rejects = [], 0
    tries_by_sys, rej_by_sys = Counter(), Counter()
    for _ in range(nstack):
        chosen = np.empty(len(idx), int); done = np.zeros(len(idx), bool)
        for _round in range(500):
            todo = np.where(~done)[0]
            if len(todo) == 0:
                break
            pick = np.empty(len(todo), int)
            for j, n in enumerate(todo):
                pool = pools[(cells_real[n], sys_id[idx[n]])]
                if weights is not None:
                    w = weights[pool].astype(float); w = w / w.sum()
                    pick[j] = pool[r.choice(len(pool), p=w)]
                else:
                    pick[j] = pool[r.integers(len(pool))]
            cov = coverage_batch(cand["lon"][pick], cand["lat"][pick],
                                 theta_b[idx[todo]], covmap, cov_frame)
            good = (cov >= 0.9).all(axis=1)
            for j, n in enumerate(todo):
                tries_by_sys[SYSTEMS[sys_id[idx[n]]]] += 1
                if not good[j]:
                    rej_by_sys[SYSTEMS[sys_id[idx[n]]]] += 1
            chosen[todo[good]] = pick[good]; done[todo[good]] = True
            rejects += int((~good).sum())
        assert done.all(), "coverage rejection exhausted"
        stacks.append(chosen.copy())
    info = {"rejects": int(rejects),
            "reject_rate": float(rejects / (rejects + nstack * len(idx))),
            "tries_by_system": dict(tries_by_sys),
            "rejects_by_system": dict(rej_by_sys),
            "reject_rate_by_system": {s: float(rej_by_sys[s] / max(tries_by_sys[s], 1))
                                      for s in SYSTEMS},
            "min_needed_pool_size": min_pool, "fallback_cell": 0}
    return stacks, info
st_act, info_act = draw_controls(ACT253, CAND_M, act_cov256, SEEDS["act_draw"])
st_pl, info_pl = draw_controls(MAIN673, CAND_M, common256.astype(float),
                               SEEDS["planck_draw"], cov_frame="gal")
print("drawn ACT/Planck reject rates", round(info_act["reject_rate"], 4),
      round(info_pl["reject_rate"], 4), round(time.time() - t0, 1), flush=True)

# ---------- save control centre lists ----------
def controls_payload(sel, stacks):
    idx = np.where(sel)[0]
    return {"n_voids": int(len(idx)), "n_stacks": len(stacks),
            "void_ids": [f"{sample[i]}|{int(bid[i])}" for i in idx],
            "void_system": [sample[i] for i in idx],
            "theta_deg": [round(float(theta_b[i]), 6) for i in idx],
            "stacks_ra_deg": [[round(float(CAND_M["ra"][c]), 6) for c in st]
                              for st in stacks],
            "stacks_dec_deg": [[round(float(CAND_M["dec"][c]), 6) for c in st]
                               for st in stacks],
            "stacks_gal_lon_deg": [[round(float(CAND_M["lon"][c]), 6) for c in st]
                                   for st in stacks],
            "stacks_gal_lat_deg": [[round(float(CAND_M["lat"][c]), 6) for c in st]
                                   for st in stacks]}
controls_doc = {
    "version": "v188", "date": "2026-12-21",
    "design": "boss_design_v188.md",
    "method": "per-system footprint + MANGLE acceptance/exclusion rejection "
              "(5 parsed exclusions, complete files; badfield unphot "
              "unparsed caveat), |b|x|beta| strata, theta pair-assigned, "
              "bands0-6 coverage>=90% rejection, post-jitter recheck",
    "seeds": SEEDS,
    "act253": controls_payload(ACT253, st_act),
    "planck673_injection_reference": controls_payload(MAIN673, st_pl),
    "draw_act253": info_act, "draw_planck673": info_pl,
    "candidate_acceptance_frac_partial_mask": float(accept.mean())}
(BH / "boss_controls_v188.json").write_text(
    json.dumps(controls_doc, ensure_ascii=False))
print("controls saved", (BH / "boss_controls_v188.json").stat().st_size, flush=True)

# ---------- freeze record (before injection measurement) ----------
JST = timezone(timedelta(hours=9))
def file_entry(p):
    p = Path(p)
    return {"path": str(p), "bytes": p.stat().st_size, "sha256": sha(p)}
freeze = {
    "version": "v188", "record": "boss_design_v188_freeze.json",
    "timestamp_jst": datetime.now(JST).isoformat(timespec="seconds"),
    "status": "design fixation stage 1; ACT kappa unopened; ACT sims not "
              "downloaded; freeze record to be uploaded ALONE first",
    "user_approval": "2026-12-21 per-system controls + MANGLE, then ACT sims",
    "seeds": SEEDS,
    "ply_truncation_verdict": ply_verdict,
    "hashes": {
        "design_md": file_entry(BH / "boss_design_v188.md"),
        "design_json": file_entry(BH / "boss_design_v188.json"),
        "catalogue_mao2017": file_entry(DATA / "boss_voids/mao2017_mrt.txt"),
        "design_v180_samples": file_entry(BH / "boss_prefix_design_v180.json"),
        "random_occupancy_cache": file_entry(RAND / "random_occupancy256.npz"),
        "control_centres": file_entry(BH / "boss_controls_v188.json"),
        "operator_code_v188_checks": file_entry(BH / "v188_checks.py"),
        "measure_kernel_c": file_entry(BH / "boss_measure_kernel.c"),
        "act_mask4096": file_entry(DATA / "act_dr6_lensing_v1/mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits"),
        "pr3_mask2048": file_entry(DATA / "lensing/COM_Lensing_4096_R3.00/mask.fits.gz"),
        "pr4_mask2048": file_entry(DATA / "planck_pr4_lensing/PR4_variations/mask.fits.gz"),
        **{f"random_{s}": file_entry(RAND / f"random0_DR12v5_{s}.fits.gz")
           for s in ["CMASS_North", "CMASS_South", "LOWZ_North", "LOWZ_South"]},
        **{f"geometry/{fn}": file_entry(GEOM / fn) for fn in PLY_SOURCE}},
    "environment": {"python": sys.version, "platform": platform.platform(),
                    "numpy": np.__version__, "healpy": hp.__version__,
                    "astropy": astropy.__version__, "scipy": scipy.__version__},
    "act_kappa_opened": False, "act_sims_downloaded": False}
(BH / "boss_design_v188_freeze.json").write_text(
    json.dumps(freeze, ensure_ascii=False, indent=1))
print("freeze written", freeze["timestamp_jst"], flush=True)

# ---------- injection map ----------
PROF_R = np.array([0.0, 0.5, 0.8, 0.95, 1.07, 1.25, 1.6, 2.0])
PROF_G = np.array([0.007, 0.05, 0.25, 0.70, 1.55, 1.15, 1.02, 1.00])
g_boss = 1.0 + (0.30 - 1.0) / (PROF_G[0] - 1.0) * (PROF_G - 1.0)
def los_table(bias=2.0):
    btab = np.linspace(0, 2.0, 401); out = np.zeros_like(btab)
    for i, b in enumerate(btab):
        lm = np.sqrt(max(4.0 - b * b, 0.0))
        if lm == 0:
            continue
        ls = np.linspace(-lm, lm, 400)
        x = np.sqrt(b * b + ls * ls)
        delta = (np.interp(x, PROF_R, g_boss, left=g_boss[0], right=1.0) - 1.0) / bias
        out[i] = np.trapezoid(delta, ls)
    return btab, out
btab, ltab = los_table()
pref = (1.5 * 0.315 * (67.4 / 299792.458) ** 2 * (1 + z_b)
        * (dc_b / H) * (1 - (dc_b / H) / (9346 / H)) * (r_b / H))
VEC512 = np.array(hp.pix2vec(512, np.arange(hp.nside2npix(512)))).T
inj = np.zeros(hp.nside2npix(512))
for k in range(1228):
    c = hp.ang2vec(np.deg2rad(90 - glat[k]), np.deg2rad(glon[k]))
    pix = hp.query_disc(512, c, np.deg2rad(2.0 * theta_b[k]), inclusive=True)
    x = np.degrees(np.arccos(np.clip(VEC512[pix] @ c, -1, 1))) / theta_b[k]
    inj[pix] += pref[k] * np.interp(x, btab, ltab, left=ltab[0], right=0.0)
inj256 = hp.ud_grade(hp.smoothing(hp.alm2map(hp.map2alm(inj, lmax=1024), 512),
                                  fwhm=np.deg2rad(0.5), lmax=1024), 256)
print("injection built", round(time.time() - t0, 1), flush=True)

# ---------- measurement kernel (standalone file) ----------
spath = Path(tempfile.gettempdir()) / "v188_kernel.so"
subprocess.run(["cc", "-O3", "-shared", "-fPIC",
                str(BH / "boss_measure_kernel.c"), "-o", str(spath)], check=True)
lib = ctypes.CDLL(str(spath))
lib.measure.argtypes = [ctypes.c_double] * 3 + [ctypes.c_void_p] * 8 \
    + [ctypes.c_int64] + [ctypes.c_void_p] * 5
lib.measure.restype = None
th256, ph256 = hp.pix2ang(256, np.arange(hp.nside2npix(256)))
_rs = [0]
for _i in range(1, len(th256)):
    if th256[_i] != th256[_i - 1]:
        _rs.append(_i)
_rs.append(len(th256))
RING_START = np.ascontiguousarray(_rs, dtype=np.int64); NRING = len(RING_START) - 1
RING_Z = np.ascontiguousarray(np.cos(th256[RING_START[:-1]]))
RING_PHI0 = np.ascontiguousarray(ph256[RING_START[:-1]])
RING_DPHI = np.ascontiguousarray(2 * np.pi / (RING_START[1:] - RING_START[:-1]))
VEC256C = np.ascontiguousarray(VEC256)
MAPS = np.ascontiguousarray(np.stack([inj256, inj256]))
VALID_COMMON = np.ascontiguousarray((common256 & np.isfinite(inj256)).astype(np.uint8))
def measure_centres(lons, lats, ths, valid=VALID_COMMON):
    n = len(lons); bm = np.empty((n, NB))
    pixbuf = np.empty(900000, dtype=np.int64); bandbuf = np.empty(900000, dtype=np.int32)
    er = np.deg2rad(EDGES)
    for i in range(n):
        c = hp.ang2vec(np.deg2rad(90 - lats[i]), np.deg2rad(lons[i]))
        ce = np.ascontiguousarray(np.cos(er[1:NB + 1] * ths[i]))
        b = np.empty(2 * NB); v = np.empty(NB); t = np.empty(NB)
        lib.measure(float(c[0]), float(c[1]), float(c[2]), ce.ctypes.data,
                    VEC256C.ctypes.data, MAPS.ctypes.data, valid.ctypes.data,
                    RING_START.ctypes.data, RING_Z.ctypes.data,
                    RING_PHI0.ctypes.data, RING_DPHI.ctypes.data, NRING,
                    b.ctypes.data, v.ctypes.data, t.ctypes.data,
                    pixbuf.ctypes.data, bandbuf.ctypes.data)
        bm[i] = b.reshape(2, NB)[0]
    return bm
def stack_delta(sel, stacks_idx):
    idx = np.where(sel)[0]
    real = measure_centres(glon[idx], glat[idx], theta_b[idx])
    real_stack = np.nanmean(real, axis=0)
    ctrl_all = [measure_centres(CAND_M["lon"][st], CAND_M["lat"][st],
                                theta_b[idx]) for st in stacks_idx]
    ctrl = np.array([np.nanmean(c, axis=0) for c in ctrl_all])
    per_sys, contrib, loso = {}, {}, {}
    for si, s in enumerate(SYSTEMS):
        m = sys_id[idx] == si
        if m.sum() == 0:
            continue
        rs = np.nanmean(real[m], axis=0)
        cs = np.array([np.nanmean(c[m], axis=0) for c in ctrl_all])
        d = (rs - cs.mean(axis=0)) * 1e4
        w = float(m.mean())
        per_sys[s] = {"n": int(m.sum()), "weight": w,
                      "real_stack_x1e4": (rs * 1e4).tolist(),
                      "ctrl_stack_x1e4": (cs.mean(axis=0) * 1e4).tolist(),
                      "delta_inj_x1e4": d.tolist()}
        contrib[s] = (w * d).tolist()
    comb = sum(np.array(contrib[s]) for s in contrib)
    for s in per_sys:
        rest = [x for x in per_sys if x != s]
        wsum = sum(per_sys[x]["weight"] for x in rest)
        loso[s] = (sum(per_sys[x]["weight"] * np.array(per_sys[x]["delta_inj_x1e4"])
                       for x in rest) / wsum).tolist()
    nan_info = {"real_nan_per_band": np.isnan(real).sum(axis=0).tolist(),
                "ctrl_nan_per_band_mean": np.mean(
                    [np.isnan(c).sum(axis=0) for c in ctrl_all], axis=0).tolist(),
                "note": "measurement valid set is Planck common mask (v187 "
                        "convention); ACT253 voids/controls outside it give "
                        "NaN band values, so nanmean denominators differ "
                        "per system and composition-weighted delta differs "
                        "from direct pooled delta. Composition-weighted is "
                        "the design main value; direct pooled is reported "
                        "for v187 comparison."}
    return {"nan_info": nan_info,
            "real_stack_x1e4": (real_stack * 1e4).tolist(),
            "ctrl_stack_x1e4": (ctrl.mean(axis=0) * 1e4).tolist(),
            "delta_inj_x1e4": ((real_stack - ctrl.mean(axis=0)) * 1e4).tolist(),
            "ctrl_stack_sd_x1e4": (ctrl.std(axis=0, ddof=1) * 1e4).tolist(),
            "n_stacks": len(stacks_idx), "per_system": per_sys,
            "per_system_contribution_x1e4": contrib,
            "composition_weighted_delta_inj_x1e4": comb.tolist(),
            "leave_one_system_out_delta_inj_x1e4": loso}
res_act = stack_delta(ACT253, st_act)
res_pl = stack_delta(MAIN673, st_pl)
print("ACT delta_inj centre", round(res_act["delta_inj_x1e4"][0], 3),
      "Planck673", round(res_pl["delta_inj_x1e4"][0], 3),
      round(time.time() - t0, 1), flush=True)

# ---------- coverage-weight alternative (official random pixel counts) ----------
cand_pix = hp.ang2pix(256, np.deg2rad(90 - CAND_M["dec"]),
                      np.deg2rad(CAND_M["ra"]))
occ_counts_sys = [occ["random0_DR12v5_" + s.replace(" ", "_")] for s in SYSTEMS]
w_cov = np.array([occ_counts_sys[CAND_M["sys"][i]][cand_pix[i]]
                  for i in range(len(cand_pix))], dtype=float)
st_cw, info_cw = draw_controls(ACT253, CAND_M, act_cov256,
                               SEEDS["act_coverage_weighted_draw"],
                               weights=np.maximum(w_cov, 1.0))
res_cw = stack_delta(ACT253, st_cw)
print("coverage-weighted ACT delta centre",
      round(res_cw["delta_inj_x1e4"][0], 3), flush=True)

# ---------- comparison vs v187 + gates ----------
v187 = json.loads((BH / "v187_checks.json").read_text())["results"]
cmp187 = {
    "act253_separate_truncated_mangle_not_applied": v187["act253_separate_vs_union"]["separate"]["t_x1e4"],
    "act253_union_mangle_rejection_truncated": v187["mangle"]["act253_t_mangle_rejection_partial"],
    "act253_union_occupancy": v187["mangle"]["act253_t_occupancy_union_seed0"],
    "planck673_separate": v187["planck673_separate_vs_union_injection_only"]["separate"]["t_x1e4"],
    "note": "v187 MANGLE values used truncated .ply files; v187 separate "
            "controls had no MANGLE rejection. Seeds differ; differences "
            "include Monte Carlo stack noise (ctrl sd/sqrt(150))."}
gates = {
    "ply_all_complete_size_and_count": all(
        v["size_matches_source"] and v["count_matches_header"]
        for v in ply_verdict.values()),
    "acceptance_void_centre_inside_frac_1": abs(
        mangle["acceptance_boss_geometry"]["void_centre_inside_frac"] - 1.0) < 1e-9,
    "no_empty_needed_pools_act": info_act["min_needed_pool_size"] > 0,
    "no_empty_needed_pools_planck": info_pl["min_needed_pool_size"] > 0,
    "fallback_cell_zero": info_act["fallback_cell"] == 0 and info_pl["fallback_cell"] == 0,
    "delta_inj_centre_negative_act": res_act["delta_inj_x1e4"][0] < 0,
    "delta_inj_wall_positive_act_band5": res_act["delta_inj_x1e4"][5] > 0,
    "composition_weighted_vs_direct_act_centre_diff_x1e4": float(
        res_act["composition_weighted_delta_inj_x1e4"][0]
        - res_act["delta_inj_x1e4"][0]),
    "composition_weighted_equals_direct_planck": bool(np.allclose(
        res_pl["composition_weighted_delta_inj_x1e4"],
        res_pl["delta_inj_x1e4"], atol=1e-6)),
    "act_kappa_opened": False, "act_sims_downloaded": False}
warnings += [
    "TRUNCATION: 3 .ply files in v187 were truncated; v188 uses complete refetched files (see ply_truncation_verdict)",
    "MANGLE exclusion partial: badfield unphot complete but unparsed; acceptance upper bound",
    "occupancy-pixel footprint is not exact MANGLE acceptance geometry",
    "delta_inj = injection expected diff (real-control), not a test statistic; do not call it t",
    "wall bands 4-6 not judgement-primary; leakage footprint-sensitive",
    "ACT forward verification, not independent confirmation; Planck exploratory A not re-measured here",
    "coverage-weighted alternative weights by official random counts per NSIDE256 pixel (completeness-weighted sensitivity, not main)"]
out = {"version": "v188", "date": "2026-12-21",
       "act_kappa_opened": False, "act_sims_downloaded": False,
       "ply_truncation_verdict": ply_verdict,
       "results": {"mangle": mangle,
                   "draw_act253": info_act, "draw_planck673": info_pl,
                   "act253": res_act, "planck673_injection_reference": res_pl,
                   "act253_coverage_weighted_alternative": {
                       "draw": info_cw, **res_cw},
                   "comparison_v187": cmp187, "gates": gates},
       "manifest": {"seeds": SEEDS,
                    "kernel_c_sha256": sha(BH / "boss_measure_kernel.c"),
                    "controls_sha256": sha(BH / "boss_controls_v188.json"),
                    "freeze_sha256": sha(BH / "boss_design_v188_freeze.json"),
                    "design_md_sha256": sha(BH / "boss_design_v188.md"),
                    "design_json_sha256": sha(BH / "boss_design_v188.json"),
                    "environment": freeze["environment"]},
       "warnings": warnings, "runtime_s": time.time() - t0}
(BH / "v188_checks.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))

def fmt(v, nd=2):
    return "[" + ", ".join(f"{x:.{nd}f}" for x in v) + "]"
L = ["# v188: 設計固定（別系統対照+MANGLE）— ACT sims前", "",
     "ACT κ未開封、ACT sims未取得、Planck再測定なし（注入・幾何のみ）。"
     "凍結規則v4・13件不変。有意度・共通振幅は保留。"
     "凍結記録 `boss_design_v188_freeze.json` は単独で先に共有する。", "",
     "## ⚠ .ply切断の裁定（最重要）", "",
     "v187で使った .ply 8件のうち**3件が取得時に切断されていた**。"
     "原URLのHEADで正サイズを確認し、ローカル分がリモート先頭部と"
     "ハッシュ一致を確かめてレジューム取得し、8件すべて完全化した"
     "（サイズ＝Content-Length、多角形行数＝ヘッダ件数）。", "",
     "| ファイル | v187ローカル | 正サイズ | ヘッダ多角形 | v187実在行 |",
     "|---|---:|---:|---:|---:|"]
for fn, v in ply_verdict.items():
    L.append(f"| {fn} | {v['truncated_copy_bytes_v187'] or v['local_bytes']} "
             f"| {v['source_bytes_head']} | {v['header_polygons']} "
             f"| {'切断' if v['was_truncated_in_v187'] else '完全'} |")
L += ["",
      "したがって v187 のMANGLE棄却値（Δ_inj中心−19.15、受入率97.87%）は"
      "**切断マスクによる値**であり、本v188で完全ファイルにより再生成した。"
      "badfield unphot はファイル完全だが未解析のため、除外は部分集合・"
      "受入率は上限のまま。", "",
      "## 対照生成（主対照）", "",
      f"- 候補 {mangle['candidate_n_before']} → MANGLE後 "
      f"{mangle['candidate_n_after']}（受入率 "
      f"{mangle['candidate_acceptance_frac_partial_mask']:.4f}、部分除外）",
      f"- ACT253 棄却率 {info_act['reject_rate']:.3f}（系統別 "
      + ", ".join(f"{s} {info_act['reject_rate_by_system'][s]:.3f}"
                  for s in SYSTEMS) + "）",
      f"- Planck673 棄却率 {info_pl['reject_rate']:.3f}",
      f"- 対照中心一覧 `boss_controls_v188.json`（各150スタック）", "",
      "## 注入期待差 Δ_inj（実−対照、×10⁻⁴、検定統計量ではない）", "",
      f"- ACT253 Δ_inj 直接プール {fmt(res_act['delta_inj_x1e4'])}",
      f"- ACT253 Δ_inj 構成重み合算（設計の主値） "
      f"{fmt(res_act['composition_weighted_delta_inj_x1e4'])}",
      "- 両者の差は測定valid集合（Planck共通マスク、v187慣行）外の"
      "NaN帯値によるnanmean分母の系統差。Planck673では一致する。",
      f"- ACT253 対照スタック（漏れ） {fmt(res_act['ctrl_stack_x1e4'])}",
      f"- Planck673 Δ_inj {fmt(res_pl['delta_inj_x1e4'])}（注入参照のみ）",
      f"- 被覆率重み代替（公式ランダム画素数）ACT253 Δ_inj "
      f"{fmt(res_cw['delta_inj_x1e4'])}", "",
      "### 系統別（ACT253）", "",
      "| 系統 | n | 重み | Δ_inj中心 | 寄与（重み×Δ中心） | LOSO Δ中心 |",
      "|---|---:|---:|---:|---:|---:|"]
for s in SYSTEMS:
    ps = res_act["per_system"][s]
    L.append(f"| {s} | {ps['n']} | {ps['weight']:.3f} "
             f"| {ps['delta_inj_x1e4'][0]:.2f} "
             f"| {res_act['per_system_contribution_x1e4'][s][0]:.2f} "
             f"| {res_act['leave_one_system_out_delta_inj_x1e4'][s][0]:.2f} |")
L += ["", "### 系統別（Planck673、注入参照）", "",
      "| 系統 | n | 重み | Δ_inj中心 | 寄与 | LOSO Δ中心 |",
      "|---|---:|---:|---:|---:|---:|"]
for s in SYSTEMS:
    ps = res_pl["per_system"][s]
    L.append(f"| {s} | {ps['n']} | {ps['weight']:.3f} "
             f"| {ps['delta_inj_x1e4'][0]:.2f} "
             f"| {res_pl['per_system_contribution_x1e4'][s][0]:.2f} "
             f"| {res_pl['leave_one_system_out_delta_inj_x1e4'][s][0]:.2f} |")
L += ["", "## v187との比較（中心帯）", "",
      f"- v187 別系統（MANGLEなし） {cmp187['act253_separate_truncated_mangle_not_applied'][0]:.2f}",
      f"- v187 和集合+MANGLE棄却（切断マスク） {cmp187['act253_union_mangle_rejection_truncated'][0]:.2f}",
      f"- v188 別系統+MANGLE棄却（完全マスク） {res_act['delta_inj_x1e4'][0]:.2f}",
      "- seedが異なるため差にはスタックのモンテカルロ誤差を含む。", "",
      "## ゲート", ""]
for k, v in gates.items():
    L.append(f"- {k}: {v}")
L += ["", "## 注意", ""] + [f"- {w}" for w in warnings] + \
     ["", f"実行時間 {out['runtime_s']:.0f}秒。"]
(BH / "v188_checks.md").write_text("\n".join(L) + "\n")
print("done", round(time.time() - t0, 1), flush=True)
