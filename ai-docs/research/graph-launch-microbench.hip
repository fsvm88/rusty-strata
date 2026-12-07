#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
__global__ void k(float* x, int n){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) x[i]=x[i]*1.0001f+1.0f; }
static double now(){return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int main(){
  float* d; hipMalloc(&d,1<<20); hipMemset(d,0,1<<20);
  hipStream_t s; hipStreamCreate(&s);
  const int N=1400; const int blocks[]={1,64,256};
  for(int b: blocks){
    for(int w=0;w<3;w++){ for(int i=0;i<N;i++) k<<<b,64,0,s>>>(d,b*64); hipStreamSynchronize(s);}
    double t=now(); for(int r=0;r<10;r++){ for(int i=0;i<N;i++) k<<<b,64,0,s>>>(d,b*64); hipStreamSynchronize(s);} double direct=(now()-t)/10;
    hipGraph_t g; hipGraphExec_t ge;
    hipStreamBeginCapture(s,hipStreamCaptureModeGlobal);
    for(int i=0;i<N;i++) k<<<b,64,0,s>>>(d,b*64);
    hipStreamEndCapture(s,&g); hipGraphInstantiate(&ge,g,nullptr,nullptr,0);
    for(int w=0;w<3;w++){hipGraphLaunch(ge,s);hipStreamSynchronize(s);}
    t=now(); for(int r=0;r<10;r++){ hipGraphLaunch(ge,s); hipStreamSynchronize(s);} double graph=(now()-t)/10;
    printf("blocks %3d: direct %.0f us (%.2f us/launch)  graph %.0f us (%.2f us/launch)\n",b,direct,direct/N,graph,graph/N);
  }
}
