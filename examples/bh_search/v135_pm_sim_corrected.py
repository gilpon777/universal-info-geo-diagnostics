# Corrected CIC PM simulation (standalone, reproducible). Density assignment and force interpolation share p=pos*N.
import numpy as np, json
from scipy import ndimage
def run(N=32,rms0=0.01,sigma_k=4.0,seed=20261212,steps=400,interp='ngp'):
    k=np.fft.fftfreq(N,d=1/N); kx,ky,kz=np.meshgrid(k,k,k,indexing='ij')
    k2=kx**2+ky**2+kz**2; k2[0,0,0]=1
    rng=np.random.default_rng(seed)
    pos=np.stack(np.meshgrid(*[np.arange(N)/N]*3,indexing='ij'),axis=-1).reshape(-1,3)
    white=rng.normal(size=(N,N,N))+1j*rng.normal(size=(N,N,N))
    filt=np.exp(-k2/(2*sigma_k**2)); filt[0,0,0]=0
    delta=np.fft.ifftn(white*filt).real; delta*=rms0/delta.std()
    dk=np.fft.fftn(delta)
    psi=np.stack([np.fft.ifftn(1j*kk*dk/k2/(2*np.pi)).real for kk in (kx,ky,kz)],axis=-1).reshape(-1,3)
    a=0.02; pos=(pos+psi)%1.0; v=psi/a; da=(1-a)/steps
    def cic_density(pos):
        grid=np.zeros((N,N,N)); p=pos*N; base=np.floor(p).astype(int); frac=p-base
        for dx in (0,1):
            for dy in (0,1):
                for dz in (0,1):
                    w=((frac[:,0] if dx else 1-frac[:,0])*(frac[:,1] if dy else 1-frac[:,1])*(frac[:,2] if dz else 1-frac[:,2]))
                    np.add.at(grid,((base[:,0]+dx)%N,(base[:,1]+dy)%N,(base[:,2]+dz)%N),w)
        return grid/(len(pos)/N**3)-1.0
    def sample(field,pos):
        if interp=='ngp':
            idx=np.floor(pos*N).astype(int)%N
            return field[idx[:,0],idx[:,1],idx[:,2]]
        p=pos*N; base=np.floor(p).astype(int); frac=p-base; out=np.zeros(len(pos))
        for dx in (0,1):
            for dy in (0,1):
                for dz in (0,1):
                    w=((frac[:,0] if dx else 1-frac[:,0])*(frac[:,1] if dy else 1-frac[:,1])*(frac[:,2] if dz else 1-frac[:,2]))
                    out+=w*field[(base[:,0]+dx)%N,(base[:,1]+dy)%N,(base[:,2]+dz)%N]
        return out
    for s in range(steps):
        d=cic_density(pos); dk=np.fft.fftn(d); acc=np.empty_like(pos)
        for i,kk in enumerate((kx,ky,kz)):
            g=np.fft.ifftn(-1j*kk*dk/k2/(2*np.pi)).real
            acc[:,i]=-1.5*sample(g,pos)/a**2
        v=v+(acc-1.5/a*v)*da; pos=(pos+v*da)%1.0; a+=da
    d=cic_density(pos); rho=1+d; out=dict(N=N,rms0=rms0,sigma_k=sigma_k,steps=steps,interp=interp,final_rms=float(d.std()))
    for thr in (0.5,0.2,0.1):
        mask=rho<thr
        lab,n=ndimage.label(mask)
        sizes=np.bincount(lab.ravel())[1:] if n else np.array([0])
        out[f'thr{thr}']=dict(frac=float(mask.mean()),n_components=int(n),
            largest_cells=int(sizes.max()),largest_frac=float(sizes.max()/N**3))
    return out


if __name__=='__main__':
    rows=[]
    for rms0,sk in [(0.01,4.0),(0.01,2.0),(0.005,2.0),(0.02,4.0)]:
        r=run(rms0=rms0,sigma_k=sk,interp='cic'); rows.append(r); print(r)
    json.dump(rows,open('/home/hatch/workspace/bh_search/v135_cic_reproducible.json','w'),indent=1)
    print('saved')
