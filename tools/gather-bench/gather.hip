// Throw-away microbenchmark: host-pinned expert reads over PCIe, contiguous vs mask-gathered.
// Per expert (qwen4exp-like, 640 channels, 2560 hidden):
//   up   : 640 rows x ROWB bytes   (always read in full: it produces the mask)
//   gate : 640 rows x ROWB bytes   (row j read only if channel j kept)
//   dsc  : 102400 B scales of down (always read in full)
//   dcod : 640 channel-major code columns x DCB bytes (column j read only if kept)
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <algorithm>
#define CK(x) do{hipError_t e=(x); if(e){printf("%s:%d %s\n",__FILE__,__LINE__,hipGetErrorString(e)); exit(1);}}while(0)
constexpr int NCH=640, ROWB=1152, DCB=1280, NEXP=10, NL=48;
constexpr size_t DSB=102400;
constexpr size_t OFF_UP=0, OFF_GATE=(size_t)NCH*ROWB, OFF_DSC=2*(size_t)NCH*ROWB, OFF_DCOD=OFF_DSC+DSB;
constexpr size_t EXP_B=OFF_DCOD+(size_t)NCH*DCB;

__global__ void k_contig(const uint4* p, size_t n, uint32_t* out){
  uint32_t acc=0;
  for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x){uint4 v=p[i];acc^=v.x+v.y+v.z+v.w;}
  out[blockIdx.x*blockDim.x+threadIdx.x]=acc;
}
// mode 0: up(full)+gate(masked)+dsc+dcod(masked); 1: up only; 2: gate(masked)+dsc+dcod(masked)
__global__ void k_gather(const char* base, const uint8_t* mask, int mode, int bpe, uint32_t* out){
  int e=blockIdx.x/bpe, b=blockIdx.x%bpe;
  const char* ex=base+(size_t)e*EXP_B; const uint8_t* m=mask+e*NCH;
  int lane=threadIdx.x&31, w=threadIdx.x>>5, nw=blockDim.x>>5;
  uint32_t acc=0;
  for(int j=b*nw+w;j<NCH;j+=bpe*nw){
    if(mode!=2){const uint4* r=(const uint4*)(ex+OFF_UP+(size_t)j*ROWB);
      #pragma unroll
      for(int i=lane;i<ROWB/16;i+=32){uint4 v=r[i];acc^=v.x+v.y+v.z+v.w;}}
    if(mode!=1 && m[j]){
      const uint4* r=(const uint4*)(ex+OFF_GATE+(size_t)j*ROWB);
      #pragma unroll
      for(int i=lane;i<ROWB/16;i+=32){uint4 v=r[i];acc^=v.x+v.y+v.z+v.w;}
      const uint4* c=(const uint4*)(ex+OFF_DCOD+(size_t)j*DCB);
      #pragma unroll
      for(int i=lane;i<DCB/16;i+=32){uint4 v=c[i];acc^=v.x+v.y+v.z+v.w;}
    }
  }
  if(mode!=1){const uint4* s=(const uint4*)(ex+OFF_DSC);
    for(int i=b*blockDim.x+threadIdx.x;i<(int)(DSB/16);i+=bpe*blockDim.x){uint4 v=s[i];acc^=v.x+v.y+v.z+v.w;}}
  out[blockIdx.x*blockDim.x+threadIdx.x]=acc;
}
int main(){
  size_t total=(size_t)NL*NEXP*EXP_B; char* h; CK(hipHostMalloc(&h,total,hipHostMallocDefault));
  { std::mt19937 g(1); for(size_t i=0;i<total/4;i++) ((uint32_t*)h)[i]=g(); }
  uint32_t* out; CK(hipMalloc(&out,1<<24));
  float sp[]={0,0.2f,0.3f,0.4f,0.5f}; int bpes[]={8,16,32,64};
  hipEvent_t a,b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
  printf("expert bytes %.3f MB, layer %.2f MB, pinned %.2f GB\n",EXP_B/1e6,NEXP*EXP_B/1e6,total/1e9);
  auto timeit=[&](auto&& tok){ for(int i=0;i<3;i++)tok(); CK(hipDeviceSynchronize()); float best=1e9;
    for(int r=0;r<5;r++){CK(hipEventRecord(a)); for(int i=0;i<4;i++)tok(); CK(hipEventRecord(b)); CK(hipEventSynchronize(b)); float ms; CK(hipEventElapsedTime(&ms,a,b)); best=std::min(best,ms/4);} return best; };
  // V0 contiguous
  float t0=timeit([&]{for(int l=0;l<NL;l++) k_contig<<<1024,256>>>((const uint4*)(h+(size_t)l*NEXP*EXP_B),NEXP*EXP_B/16,out);});
  printf("V0 contiguous full read: %.2f ms/token = %.1f GB/s\n",t0,(double)NL*NEXP*EXP_B/1e6/t0);
  printf("%5s %4s %9s %9s %9s %9s %9s %9s\n","s","bpe","bytes%","V1 ms","V1 x","V2 ms","V2 x","ideal x");
  for(float s:sp){
    std::mt19937 g(7); std::vector<uint8_t> hm((size_t)NL*NEXP*NCH); double kept=0;
    for(auto&x:hm){x=(g()%10000)>=(uint32_t)(s*10000); kept+=x;} kept/=hm.size();
    uint8_t* dm; CK(hipMalloc(&dm,hm.size())); CK(hipMemcpy(dm,hm.data(),hm.size(),hipMemcpyHostToDevice));
    double by=(double)(NCH*ROWB+DSB)+kept*NCH*(ROWB+DCB); double frac=by/EXP_B;
    float b1=1e9,b2=1e9; int bp1=0,bp2=0;
    for(int bpe:bpes){
      float t1=timeit([&]{for(int l=0;l<NL;l++) k_gather<<<NEXP*bpe,256>>>(h+(size_t)l*NEXP*EXP_B,dm+(size_t)l*NEXP*NCH,0,bpe,out);});
      float t2=timeit([&]{for(int l=0;l<NL;l++){ const char* lb=h+(size_t)l*NEXP*EXP_B; const uint8_t* lm=dm+(size_t)l*NEXP*NCH;
        k_gather<<<NEXP*bpe,256>>>(lb,lm,1,bpe,out); k_gather<<<NEXP*bpe,256>>>(lb,lm,2,bpe,out);}});
      if(t1<b1){b1=t1;bp1=bpe;} if(t2<b2){b2=t2;bp2=bpe;}
    }
    printf("%5.2f %2d/%2d %8.1f%% %9.2f %9.2f %9.2f %9.2f %9.2f\n",s,bp1,bp2,100*frac,b1,t0/b1,b2,t0/b2,1/frac);
    CK(hipFree(dm));
  }
}
