import numpy as np, json, itertools, re as _re
from scipy import ndimage

# Load corrected CIC PM simulation; capture final density field rho.
src = open('/home/hatch/workspace/bh_search/v135_pm_sim_corrected.py').read().split("if __name__")[0]
src = _re.sub(r'(?m)^    return out$', '    return out,rho', src)
exec(src)

def neighbor_offsets(rank):
    # rank 1 -> 6-neighborhood, 2 -> 18, 3 -> 26 (half set, lexicographically positive)
    offs = []
    for d in itertools.product((-1, 0, 1), repeat=3):
        if d == (0, 0, 0):
            continue
        if sum(abs(x) for x in d) > rank:
            continue
        if d < (0, 0, 0):
            continue
        offs.append(d)
    return offs

def periodic_components(mask, rank):
    structure = ndimage.generate_binary_structure(3, rank)
    lab, n = ndimage.label(mask, structure=structure)
    if n == 0:
        return 0, 0
    parent = list(range(n + 1))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    # Union labels that touch across periodic boundaries (np.roll wraps).
    for off in neighbor_offsets(rank):
        rolled = np.roll(lab, shift=off, axis=(0, 1, 2))
        both = (lab > 0) & (rolled > 0) & (lab != rolled)
        for a, b in zip(lab[both].ravel(), rolled[both].ravel()):
            union(int(a), int(b))
    counts = np.bincount(lab.ravel(), minlength=n + 1)
    sizes = {}
    for i in range(1, n + 1):
        r = find(i)
        sizes[r] = sizes.get(r, 0) + int(counts[i])
    vals = sorted(sizes.values(), reverse=True)
    return len(vals), vals[0]

rows = []
for rms0 in (0.0025, 0.005, 0.01, 0.02):
    for sk in (2.0, 4.0, 8.0):
        out, rho = run(N=32, rms0=rms0, sigma_k=sk, seed=20261212, steps=400, interp='cic')
        rec = dict(rms0=rms0, sigma_k=sk, N=32, steps=400, seed=20261212,
                   interp='cic', final_rms=out['final_rms'])
        for thr in (0.5, 0.2, 0.1):
            mask = rho < thr
            entry = dict(frac=float(mask.mean()), cells=int(mask.sum()))
            for rank, name in ((1, 'nb6'), (2, 'nb18'), (3, 'nb26')):
                pn, pm = periodic_components(mask, rank)
                entry[name] = dict(n_components=int(pn), largest_cells=int(pm),
                                   largest_frac=float(pm / 32**3))
            rec[f'thr{thr}'] = entry
        rows.append(rec)
        print(rec, flush=True)

json.dump(rows, open('/home/hatch/workspace/bh_search/v138_periodic_12cond.json', 'w'), indent=1)
print('saved')
