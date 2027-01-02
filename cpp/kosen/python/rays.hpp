#pragma once
// Shared kernel for Metal and CuPy/NVRTC. Stackless preorder BVH forest.
static constexpr const char* rays_source = R"GPU(
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define fabsf abs
#define fmaxf max
#define fminf min
#define DEV device
#define FN inline
#else
#define DEV
#define FN __device__ inline
#endif
struct V { float x,y,z; };
FN V loadv(DEV const float* a) { return V{a[0],a[1],a[2]}; }
FN V shift(V a,V b,float t) {return V{a.x+t*b.x,a.y+t*b.y,a.z+t*b.z};}
FN V cr(V a,V b){return V{a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
FN float dp(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
FN bool box_test(DEV const float* b,V o,V d,float best) {
  float lo=0, hi=best;
  for(int k=0;k<3;++k) {
    float v=k==0?d.x:(k==1?d.y:d.z);
    float p=k==0?o.x:(k==1?o.y:o.z);
    float eps=2.e-6f*(1.f+fabsf(p));
    float l=b[k]-p-eps,h=b[k+3]-p+eps;
    if(v==0){if(l>0 || h<0)return false;continue;}
    float a=l/v,c=h/v;
    lo=fmaxf(lo,fminf(a,c));hi=fminf(hi,fmaxf(a,c));
    if(lo>hi)return false;
  }
  return true;
}
#ifdef __METAL_VERSION__
kernel void rays(device const float *nodes [[buffer(0)]],device const float *tris [[buffer(1)]],
                 device const float *inputs [[buffer(2)]],device int *out [[buffer(3)]],
                 constant int4 &sizes [[buffer(4)]],constant float &eps [[buffer(5)]],
                 uint id [[thread_position_in_grid]]) {
  int nb=sizes.x, nt=sizes.y, nr=sizes.z, depth=sizes.w;
#else
extern "C" __global__ void rays(const float *nodes,const float *tris,const float *inputs,
                                 int *out,int nb,int nt,int nr,int depth,float eps) {
  int id=blockIdx.x*blockDim.x+threadIdx.x;
  if(id>=nr)return;
#endif
  V o=loadv(inputs+9*id),d=loadv(inputs+9*id+3);
  V low=loadv(inputs+9*id+6);
  int prev=-1;
  for(int step=0;step<depth;++step){
    int hit=-1;
    float best=3.4028234e38f;
    for(int a=0;a<nb;){
      DEV const float* b=nodes+9*a;
      if(!box_test(b,o,d,best)){
        int next=int(b[8]);a=(next>a && next<=nb)?next:nb;continue;
      }
      ++a;
      int j=int(b[6]),count=int(b[7]);
      if(j<0 || j>=nt || count<=0 || count>nt-j)continue;
      for(int k=j;k<j+count;++k){
        if(k==prev)continue;
        DEV const float* t=tris+12*k;
        V e=loadv(t+3),f=loadv(t+6),p=cr(d,f),s=shift(o,loadv(t),-1.f);
        s=shift(s,shift(low,loadv(t+9),-1.f),1.f);
        float det=dp(e,p);
        if(det==0)continue;
        float u=dp(s,p)/det;
        if(u<0 || u>1)continue;
        V q=cr(s,e);
        float v=dp(d,q)/det;
        if(v<0 || u+v>1)continue;
        float dist=dp(f,q)/det;
        if(dist>eps && dist<best){best=dist;hit=k;}
      }
    }
    out[step*nr+id]=hit;
    if(hit<0){
      for(int j=step+1;j<depth;++j)out[j*nr+id]=-1;
      break;
    }
    if(step+1<depth){
      DEV const float* t=tris+12*hit;
      V normal=cr(loadv(t+3),loadv(t+6));
      o=shift(o,d,best);
      d=shift(d,normal,-2.f*dp(normal,d)/dp(normal,normal));
      prev=hit;
    }
  }
}
)GPU";
