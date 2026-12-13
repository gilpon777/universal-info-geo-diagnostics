import numpy as np, json
from scipy import ndimage
src=open('/home/hatch/workspace/bh_search/v135_pm_sim_corrected.py').read().split("if __name__")[0]
# capture final density by monkeypatching: rerun with modified return
import re as _re
src=_re.sub(r'(?m)^    return out$', '    return out,rho', src)
exec(src)
def periodic_components(mask):
    lab,n=ndimage.label(mask)
    parent=list(range(n+1))
    def find(x):
        while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b):
        ra,rb=find(a),find(b)
        if ra!=rb: parent[ra]=rb
    N=mask.shape[0]
    for ax in range(3):
        a=np.take(lab,0,axis=ax); b=np.take(lab,N-1,axis=ax)
        for x,y in zip(a.ravel(),b.ravel()):
            if x and y: union(int(x),int(y))
    sizes={}
    for i in range(1,n+1):
        r=find(i); sizes[r]=sizes.get(r,0)+int((lab==i).sum())
    vals=sorted(sizes.values(),reverse=True)
    return len(vals), vals[0] if vals else 0
rows=[]
for rms0,sk in [(0.01,4.0),(0.01,2.0),(0.02,4.0)]:
    out,rho=run(rms0=rms0,sigma_k=sk,interp='cic')
    rec=dict(rms0=rms0,sigma_k=sk)
    for thr in (0.5,0.2,0.1):
        mask=rho<thr
        lab,n=ndimage.label(mask)
        pn,pm=periodic_components(mask)
        rec[f'thr{thr}']=dict(plain_n=int(n),periodic_n=int(pn),periodic_max=int(pm))
    rows.append(rec); print(rec)
json.dump(rows,open('/home/hatch/workspace/bh_search/v136_periodic_connectivity.json','w'),indent=1)
print('saved')
