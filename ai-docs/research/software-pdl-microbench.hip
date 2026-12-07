#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include <chrono>
#include <cstdio>
// dependent chain: kernel i reads x (written by kernel i-1), writes x. Optionally software-PDL: any-order launch,
// prefetch the weights, spin on the previous kernel's flag, then compute; last block of each kernel publishes its flag.
__global__ __launch_bounds__(128) void link(float* x, const float* __restrict__ w, int n,
                                           unsigned* flag_prev, unsigned gen_prev, unsigned* arr, unsigned* flag_self,
                                           unsigned gen_self, int nblocks, int use_flags){
  const int i=blockIdx.x*128+threadIdx.x;
  float wv = i<n ? w[i] : 0.f;           // "weights" prefetched before the wait
  if(use_flags && flag_prev && threadIdx.x==0){
    while(__hip_atomic_load(flag_prev,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT) < gen_prev) {}
  }
  __syncthreads();
  if(i<n) x[i]=x[i]*1.0001f+wv;
  if(use_flags){
    __syncthreads();
    if(threadIdx.x==0){
      __threadfence();
      unsigned old=atomicAdd(arr,1u);
      if(old==(unsigned)nblocks-1){ *arr=0; __hip_atomic_store(flag_self,gen_self,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT); }
    }
  }
}
static double now(){return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int main(){
  const int N=1400; const int nblocks=64, n=nblocks*128;
  float *x,*w; unsigned *flags,*arrs; hipMalloc(&x,n*4); hipMalloc(&w,n*4); hipMalloc(&flags,(N+2)*4); hipMalloc(&arrs,(N+2)*4);
  hipMemset(x,0,n*4); hipMemset(w,0,n*4); hipStream_t s; hipStreamCreate(&s);
  for(int mode=0;mode<3;mode++){ // 0 ordered no flags, 1 ordered + flags, 2 any-order + flags (software PDL)
    for(int rep=0;rep<6;rep++){
      hipMemset(flags,0,(N+2)*4); hipMemset(arrs,0,(N+2)*4); hipDeviceSynchronize();
      double t=now();
      for(int k=0;k<N;k++){
        unsigned* fp = k? flags+(k-1):nullptr; unsigned* fs=flags+k;
        if(mode==2 && k>0) hipExtLaunchKernelGGL(link,dim3(nblocks),dim3(128),0,s,nullptr,nullptr,hipExtAnyOrderLaunch,x,w,n,fp,1u,arrs+k,fs,1u,nblocks,1);
        else link<<<nblocks,128,0,s>>>(x,w,n,fp,1u,arrs+k,fs,1u,nblocks,mode?1:0);
      }
      hipStreamSynchronize(s);
      double us=now()-t;
      if(rep>=4) printf("mode %d (%s): %.0f us total, %.2f us/link\n",mode,mode==0?"ordered, no flags":mode==1?"ordered + flags":"any-order + flags (software PDL)",us,us/N);
    }
  }
  float h; hipMemcpy(&h,x,4,hipMemcpyDeviceToHost); printf("x0=%g\n",h);
}
