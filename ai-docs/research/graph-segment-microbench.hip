#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <vector>
__global__ void k(float* x, int n){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) x[i]=x[i]*1.0001f+1.0f; }
static double now(){return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int main(){
  float* d; hipMalloc(&d,1<<22); hipMemset(d,0,1<<22);
  hipStream_t s; hipStreamCreate(&s);
  const int N=1400; const int b=64;
  for(int seg: {10,20,30,60,1400}){
    int nseg=N/seg; hipGraph_t g; hipGraphExec_t ge;
    hipStreamBeginCapture(s,hipStreamCaptureModeGlobal);
    for(int i=0;i<seg;i++) k<<<b,64,0,s>>>(d,b*64);
    hipStreamEndCapture(s,&g); hipGraphInstantiate(&ge,g,nullptr,nullptr,0);
    for(int w=0;w<3;w++){ for(int j=0;j<nseg;j++) hipGraphLaunch(ge,s); hipStreamSynchronize(s);}
    double t=now(); for(int r=0;r<10;r++){ for(int j=0;j<nseg;j++) hipGraphLaunch(ge,s); hipStreamSynchronize(s);} double tt=(now()-t)/10;
    printf("segment %4d nodes x %3d graph launches: %.0f us total (%.2f us/node)\n",seg,nseg,tt,tt/N);
  }
}
