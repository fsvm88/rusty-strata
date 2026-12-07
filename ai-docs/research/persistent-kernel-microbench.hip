#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
// phase work: x[i] = x[i]*1.0001 + w[i] (reads previous phase's output: a true dependency across blocks via a shuffle of index)
__device__ __forceinline__ void work(float* x, const float* w, int n, int gi, int gn, int ph){
  for(int i=gi;i<n;i+=gn){ int j=(i*7+ph)%n; x[i]=x[j]*1.0001f+w[i]; }
}
__global__ void one(float* x, const float* w, int n, int ph){ work(x,w,n,blockIdx.x*blockDim.x+threadIdx.x,gridDim.x*blockDim.x,ph);} 
// grid barrier: atomic arrival + sense generation
__device__ __forceinline__ void gbar(unsigned* cnt, unsigned* gen, unsigned nblocks, unsigned& local){
  __syncthreads();
  if(threadIdx.x==0){
    __threadfence();
    unsigned g=local+1;
    if(atomicAdd(cnt,1u)==nblocks-1){ *cnt=0; __threadfence(); __hip_atomic_store(gen,g,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);} 
    else { while(__hip_atomic_load(gen,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_AGENT)<g){} }
    local=g;
  }
  __syncthreads();
}
__global__ void persist(float* x,const float* w,int n,int phases,unsigned* cnt,unsigned* gen){
  unsigned local=0;
  for(int ph=0;ph<phases;ph++){ work(x,w,n,blockIdx.x*blockDim.x+threadIdx.x,gridDim.x*blockDim.x,ph); gbar(cnt,gen,gridDim.x,local);} }
static double now(){return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int main(){
  const int P=1000;
  for(int nb: {NBL}){
    int n=nb*256; float *x,*w; unsigned *c,*g; hipMalloc(&x,n*4);hipMalloc(&w,n*4);hipMalloc(&c,4);hipMalloc(&g,4);
    hipMemset(x,0,n*4);hipMemset(w,0,n*4);
    for(int rep=0;rep<4;rep++){
      hipMemset(c,0,4);hipMemset(g,0,4);hipDeviceSynchronize();
      double t=now(); for(int p=0;p<P;p++) one<<<nb,256>>>(x,w,n,p); hipDeviceSynchronize(); double a=now()-t;
      t=now(); persist<<<nb,256>>>(x,w,n,P,c,g); hipDeviceSynchronize(); double b=now()-t;
      if(rep>=2) {printf("blocks %4d: separate launches %.2f us/phase, persistent+grid barrier %.2f us/phase\n",nb,a/P,b/P);fflush(stdout);}
    }
  }
}
