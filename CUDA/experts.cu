// Header-free NVRTC module. Each expert uses its original GGUF byte layout.
typedef unsigned char byte_t;
#ifdef CPU_CHECK
#define DEV inline
static float fp16(unsigned h){_Float16 v; unsigned short w=h; __builtin_memcpy(&v,&w,2);return v;}
#else
#define DEV __device__ __forceinline__
DEV float fp16(unsigned h){
    float v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"((unsigned short)h));
    return v;
}
DEV unsigned short halfbits(float v){
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}
#endif
DEV int u16(const byte_t *p){return p[0]+256*p[1];}
DEV float weight(const byte_t *p,int type,int index){
    int l=index&31,g=(index>>5)&7,b=index>>8;
    if(type==8){
        p+=34*(index>>5);
        return fp16(u16(p))*int((signed char)p[2+l]);
    }
    if(type==23){
        const int table[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        p+=136*b;
        int scale=((p[4+g/2]>>(4*(g&1)))&15)|(((u16(p+2)>>(2*g))&3)<<4);
        int q=p[8+16*g+(l&15)];
        return fp16(u16(p))*(scale-32)*table[l<16?q&15:q>>4];
    }
    if(type==14){
        p+=210*b;
        int n=g/4,r=g%4;
        int a=p[64*n+32*(r&1)+l];
        int q=(r<2?a&15:a>>4)|(((p[128+32*n+l]>>(2*r))&3)<<4);
        return fp16(u16(p+208))*int((signed char)p[192+8*n+2*r+l/16])*(q-32);
    }
    p+=(type==12?144:176)*b;
    const byte_t *s=p+4;
    int scale=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
    int mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
    int a=p[(type==12?16:48)+32*(g/2)+l];
    int q=(g&1)?a>>4:a&15;
    if(type==13)q|=((p[16+l]>>g)&1)<<4;
    return fp16(u16(p))*scale*q-fp16(u16(p+2))*mn;
}
#ifndef CPU_CHECK
struct Route {int token;float coeff;};
extern "C" __global__ void unpack(const byte_t *p,int type,int count,unsigned short *dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)dst[i]=halfbits(weight(p,type,i));
}
extern "C" __global__ void gather(const float *x,const Route *map,int d,unsigned short *dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<d)dst[blockIdx.y*d+i]=halfbits(x[map[blockIdx.y].token*d+i]);
}
DEV float silu(float x){return x/(1.0f+expf(-x));}
extern "C" __global__ void activate(const float *g,const float *u,int count,unsigned short *dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)dst[i]=halfbits(silu(g[i])*u[i]);
}
// Launches on one stream. Each expert has at most one assignment per token.
extern "C" __global__ void scatter(const float *y,const Route *map,int d,float *out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    Route m=map[blockIdx.y];
    if(i<d)out[m.token*d+i]+=m.coeff*y[blockIdx.y*d+i];
}
DEV float reduce(float x){
    for(int delta=16;delta;delta>>=1)x+=__shfl_down_sync(0xffffffff,x,delta);
    return x;
}
// 40-byte record shared with the Pascal staging code on x86-64.
struct Job { const byte_t *g,*u,*down; int gt,ut,dt; float coeff; };
static_assert(sizeof(Job)==40,"job layout mismatch");
extern "C" __global__ void gatevec(const Job *jobs,const float *x,int d,int f,float *hidden){
    int lane=threadIdx.x%32,r=blockIdx.x*4+threadIdx.x/32;
    const Job &job=jobs[blockIdx.y];
    float a=0,b=0;
    for(int i=lane;i<d;i+=32){
        a+=weight(job.g,job.gt,r*d+i)*x[i];
        b+=weight(job.u,job.ut,r*d+i)*x[i];
    }
    a=reduce(a);b=reduce(b);
    if(!lane)hidden[blockIdx.y*f+r]=silu(a)*b;
}
extern "C" __global__ void downvec(const Job *jobs,const float *hidden,int d,int f,float *out){
    int lane=threadIdx.x%32,r=blockIdx.x*4+threadIdx.x/32;
    const Job &job=jobs[blockIdx.y];
    float a=0;
    for(int i=lane;i<f;i+=32)a+=weight(job.down,job.dt,r*f+i)*hidden[blockIdx.y*f+i];
    a=reduce(a);
    if(!lane)out[blockIdx.y*d+r]=a*job.coeff;
}
extern "C" __global__ void combine(const float *partial,int count,int d,float *out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float sum=0;
    for(int j=0;j<count;j++)sum+=partial[j*d+i];
    out[i]=sum;
}
#endif
