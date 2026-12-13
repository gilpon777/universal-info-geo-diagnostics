import numpy as np, json
src=open('/home/hatch/workspace/bh_search/v132_boundary_scan_cic.py').read().split('rows=[]')[0]
exec(src)
# synthetic: linear field f=x_node/N sampled at particles should track pos
N=32; field=np.zeros((N,N,N))
for i in range(N): field[i,:,:]=i/N
rng=np.random.default_rng(0); pos=rng.random((10000,3))
# replicate sample() CIC branch
p=pos*N; base=np.floor(p).astype(int); frac=p-base; out=np.zeros(len(pos))
for dx in (0,1):
    w=(frac[:,0] if dx else 1-frac[:,0])
    out+=w*field[(base[:,0]+dx)%N,0,0]
err=np.abs(out-pos[:,0]); err=np.minimum(err,1-err)
print('synthetic linear-field max err',float(err.max()))
rows=[]
for rms0,sk in [(0.01,4.0),(0.01,2.0),(0.005,2.0),(0.02,4.0)]:
    r=run(rms0=rms0,sigma_k=sk,interp='cic'); rows.append(r); print(r)
json.dump(rows,open('/home/hatch/workspace/bh_search/v133_cic_fix_check.json','w'),indent=1)
