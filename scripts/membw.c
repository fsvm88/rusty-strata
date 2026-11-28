#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>
static char* buf; static size_t per; static int ncpu; static int cpus[64]; static volatile int go, ready; static double secs[64];
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static void* work(void* a){
  long id=(long)a; cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[id],&s); pthread_setaffinity_np(pthread_self(),sizeof s,&s);
  memset(buf+id*per,(int)(id+1),per); const char* p=buf+id*per; __m256i acc=_mm256_setzero_si256();
  for(size_t i=0;i<per;i+=64) acc=_mm256_add_epi64(acc,_mm256_load_si256((const __m256i*)(p+i)));   // touch (first-touch pages)
  __sync_fetch_and_add(&ready,1); while(!go);
  double t0=now();
  for(int rep=0;rep<4;rep++){ __asm__ volatile("" ::: "memory"); for(size_t i=0;i<per;i+=256){
    __m256i a=_mm256_load_si256((const __m256i*)(p+i)),b=_mm256_load_si256((const __m256i*)(p+i+32)),c=_mm256_load_si256((const __m256i*)(p+i+64)),d=_mm256_load_si256((const __m256i*)(p+i+96));
    __m256i e=_mm256_load_si256((const __m256i*)(p+i+128)),f=_mm256_load_si256((const __m256i*)(p+i+160)),g=_mm256_load_si256((const __m256i*)(p+i+192)),h=_mm256_load_si256((const __m256i*)(p+i+224));
    acc=_mm256_add_epi64(acc,_mm256_add_epi64(_mm256_add_epi64(a,b),_mm256_add_epi64(c,d)));acc=_mm256_add_epi64(acc,_mm256_add_epi64(_mm256_add_epi64(e,f),_mm256_add_epi64(g,h)));} __asm__ volatile("" ::: "memory"); acc=_mm256_xor_si256(acc,_mm256_set1_epi64x(rep));}
  secs[id]=now()-t0; static volatile long long sinkv[256][4]; _mm256_storeu_si256((__m256i*)sinkv[id*4],acc); return 0;}
int main(int argc,char**argv){
  int n=argc-1; if(n<1)return 1; ncpu=n; for(int i=0;i<n;i++)cpus[i]=atoi(argv[i+1]);
  per=(size_t)1<<28; // 256 MiB per thread
  buf=aligned_alloc(4096,per*n); pthread_t th[64]; for(long i=0;i<n;i++)pthread_create(&th[i],0,work,(void*)i);
  while(ready<n); go=1; for(int i=0;i<n;i++)pthread_join(th[i],0);
  double mx=0; for(int i=0;i<n;i++) if(secs[i]>mx)mx=secs[i];
  printf("%2d threads: %.1f GB/s\n",n,(double)per*n*4/mx/1e9); return 0;}
