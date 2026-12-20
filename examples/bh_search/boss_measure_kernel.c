/* boss_measure_kernel.c - band-mean measurement kernel extracted verbatim
   from v184_checks.py SRC (v188: standalone file, SHA256 in manifest). */

#include <stdint.h>
#include <string.h>
#include <math.h>
#define NB 7
#define NM 2
#define NPIX 786432
static int band_of(double ca, const double* ce){
  if (ca < ce[NB-1]) return -1;
  int lo=0, hi=NB-1;
  while (lo<hi){int mid=(lo+hi)/2; if(ca>=ce[mid]) hi=mid; else lo=mid+1;}
  return lo;
}
void measure(double cx,double cy,double cz,const double* ce,const double* vec,
  const double* maps,const uint8_t* valid,const int64_t* ring_start,
  const double* ring_z,const double* ring_phi0,const double* ring_dphi,
  int64_t nring,double* bm,double* vcnt,double* tcnt,
  int64_t* pixbuf,int* bandbuf){
  double cosR=ce[NB-1]; double sc=sqrt(cx*cx+cy*cy); double phi_c=atan2(cy,cx);
  int64_t n=0;
  for(int64_t r=0;r<nring;r++){
    int64_t start=ring_start[r]; int64_t np=ring_start[r+1]-start;
    double zr=ring_z[r]; double sr=sqrt(1.0-zr*zr);
    double A=cz*zr; double B=sc*sr; int64_t i0,cnt;
    if(A-B>=cosR){i0=0;cnt=np;}
    else if(A+B<cosR){continue;}
    else{
      double ratio=(cosR-A)/B; if(ratio<-1)ratio=-1; if(ratio>1)ratio=1;
      double dphi=ring_dphi[r];
      double rel=(phi_c-ring_phi0[r])/dphi; double half=acos(ratio)/dphi;
      i0=(int64_t)floor(rel-half)-1;
      int64_t i1=(int64_t)ceil(rel+half)+1; cnt=i1-i0+1;
      if(cnt>np){i0=0;cnt=np;}
    }
    for(int64_t k=0;k<cnt;k++){
      int64_t ii=(i0+k)%np; if(ii<0)ii+=np; int64_t p=start+ii;
      double ca=vec[3*p]*cx+vec[3*p+1]*cy+vec[3*p+2]*cz;
      int b=band_of(ca,ce); if(b<0)continue;
      pixbuf[n]=p; bandbuf[n]=b; n++;
    }
  }
  double sum[NM][NB]; memset(sum,0,sizeof(sum));
  for(int i=0;i<NB;i++){vcnt[i]=0;tcnt[i]=0;}
  for(int64_t k=0;k<n;k++){int64_t p=pixbuf[k];int b=bandbuf[k];tcnt[b]+=1.0;
    if(valid[p]){vcnt[b]+=1.0;for(int m=0;m<NM;m++)sum[m][b]+=maps[m*NPIX+p];}}
  for(int m=0;m<NM;m++)for(int i=0;i<NB;i++)
    bm[m*NB+i]=vcnt[i]>0?sum[m][i]/vcnt[i]:0.0/0.0;
}
