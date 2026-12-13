# Corrected-CIC 12-condition boundary scan (draft, not yet shared).
# Completes the user's 2026-12-13 instruction to remeasure the boundary scan
# with CIC; v132 used the half-grid-offset CIC, v135 verified 4 conditions.
# Uses the standalone corrected simulator from v135 (p=pos*N in both
# density assignment and force interpolation).
import json, sys
sys.path.insert(0, '/home/hatch/workspace/bh_search')
from v135_pm_sim_corrected import run

rows = []
for sigma_k in (2.0, 4.0, 8.0):
    for rms0 in (0.0025, 0.005, 0.01, 0.02):
        r = run(rms0=rms0, sigma_k=sigma_k, interp='cic')
        rows.append(r)
        print(rms0, sigma_k, round(r['final_rms'], 4),
              round(r['thr0.5']['frac'] * 100, 3),
              r['thr0.5']['largest_cells'], flush=True)
json.dump(rows, open('/home/hatch/workspace/bh_search/corrected_boundary_scan_2026-12-13.json', 'w'), indent=1)
print('saved', len(rows))
