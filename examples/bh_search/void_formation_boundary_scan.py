import numpy as np, json
N=32
k=np.fft.fftfreq(N,d=1/N); kx,ky,kz=np.meshgrid(k,k,k,indexing='ij')
k2=kx**2+ky**2+kz**2; k2[0,0,0]=1
def run(rms0, sigma_k, seed=20261212, steps=400):
    rng=np.random.default_rng(seed)
    pos=np.stack(np.meshgrid(*[np.arange(N)/N]*3,indexing='ij'),axis=-1).reshape(-1,3)
    white=rng.normal(size=(N,N,N))+1j*rng.normal(size=(N,N,N))
    filt=np.exp(-k2/(2*sigma_k**2)); filt[0,0,0]=0
    delta=np.fft.ifftn(white*filt).real; delta*=rms0/delta.std()
    dk=np.fft.fftn(delta)
    psi=np.stack([np.fft.ifftn(1j*kk*dk/k2/(2*np.pi)).real for kk in (kx,ky,kz)],axis=-1).reshape(-1,3)
    a0=0.02; pos=(pos+psi)%1.0; v=psi/a0; a=a0; da=(1-a0)/steps
    def cic(pos):
        grid=np.zeros((N,N,N)); p=pos*N; base=np.floor(p).astype(int); frac=p-base
        for dx in (0,1):
            for dy in (0,1):
                for dz in (0,1):
                    w=((frac[:,0] if dx else 1-frac[:,0])*(frac[:,1] if dy else 1-frac[:,1])*(frac[:,2] if dz else 1-frac[:,2]))
                    np.add.at(grid,((base[:,0]+dx)%N,(base[:,1]+dy)%N,(base[:,2]+dz)%N),w)
        return grid/(len(pos)/N**3)-1.0
    for s in range(steps):
        d=cic(pos); dk=np.fft.fftn(d); acc=np.empty_like(pos)
        idx=np.floor(pos*N).astype(int)%N
        for i,kk in enumerate((kx,ky,kz)):
            g=np.fft.ifftn(-1j*kk*dk/k2/(2*np.pi)).real
            acc[:,i]=-1.5*g[idx[:,0],idx[:,1],idx[:,2]]/a**2
        v=v+(acc-1.5/a*v)*da; pos=(pos+v*da)%1.0; a+=da
    d=cic(pos)
    return dict(rms0=rms0,sigma_k=sigma_k,final_rms=float(d.std()),
                frac_below_05=float(np.mean(1+d<0.5)),frac_below_02=float(np.mean(1+d<0.2)),
                frac_below_01=float(np.mean(1+d<0.1)))
rows=[]
for sigma_k in (2.0,4.0,8.0):
    for rms0 in (0.0025,0.005,0.01,0.02):
        r=run(rms0,sigma_k); rows.append(r); print(r)
json.dump(rows,open('/home/hatch/workspace/bh_search/void_formation_boundary_scan.json','w'),indent=1)
print('saved')
