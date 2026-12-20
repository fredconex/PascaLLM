// Included after experts.cu. Four independent warps per block.
#ifdef CPU_CHECK
#define LANES 1
DEV float warpSum(float x){return x;}
#else
#define LANES 32
DEV float warpSum(float x){return __shfl_sync(0xffffffff,reduce(x),0);}
#endif
DEV float logistic(float x){return 1.f/(1.f+expf(-x));}
extern "C" __global__ void toHalf(const float *x,unsigned short *y,int size){
    int i=blockIdx.x*128+threadIdx.x;
    if(i<size)y[i]=halfbits(x[i]);
}
extern "C" __global__ void hcNorm(const float *x,const float *weight,float *xn,
    unsigned short *packed,int d,int streams,float eps){
    int s=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    if(s>=streams || l>=LANES)return;
    int base=(blockIdx.y*streams+s)*d;
    float sum=0;
    for(int j=l;j<d;j+=LANES)sum+=x[base+j]*x[base+j];
    float inv=1.f/sqrtf(eps+warpSum(sum)/d);
    for(int j=l;j<d;j+=LANES){
        float a=x[base+j]*inv*weight[s*d+j];
        xn[base+j]=a;
        packed[base+j]=halfbits(a);
    }
}
extern "C" __global__ void hcPack(const float *x,unsigned short *y,float *inject,int rank,int streams){
    int t=blockIdx.y,j=blockIdx.x*128+threadIdx.x;
    if(j>=rank+streams)return;
    float v=x[t*(rank+streams)+j]/streams;
    if(j<rank)y[t*rank+j]=halfbits(silu(v));
    else inject[t*streams+j-rank]=2.f*logistic(v);
}
extern "C" __global__ void hcMix(const float *x,const float *g,float *y,int d,int streams){
    int t=blockIdx.y,j=blockIdx.x*128+threadIdx.x;
    if(j>=d)return;
    float v=0;
    for(int s=0;s<streams;s++){
        int i=(t*streams+s)*d+j;
        v+=x[i]*logistic(g[i]);
    }
    y[t*d+j]=v/streams;
}
// Keep history immutable until all convolutions have read it.
extern "C" __global__ void causal(const float *x,const float *w,const float *hist,float *y,
    int width,int row,int taps){
    int j=blockIdx.x*128+threadIdx.x,t=blockIdx.y;
    if(j>=width)return;
    float sum=0;
    for(int a=0;a<taps;a++){
        int k=t+a+1-taps;
        sum+=w[j*taps+a]*(k<0?hist[(t+a)*width+j]:x[k*row+j]);
    }
    y[t*width+j]=silu(sum);
}
extern "C" __global__ void history(const float *x,float *hist,int width,int row,int taps,int n){
    int j=blockIdx.x*128+threadIdx.x;
    if(j>=width)return;
    for(int a=0;a<taps-1;a++){
        int k=n+a+1-taps;
        hist[a*width+j]=k<0?hist[(n+a)*width+j]:x[k*row+j];
    }
}
extern "C" __global__ void qkNorm(float *x,int d,int nk,int width){
    int h=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    if(h>=2*nk || l>=LANES)return;
    x+=blockIdx.y*width+h*d;
    float sum=0;
    for(int i=l;i<d;i+=LANES)sum+=x[i]*x[i];
    float scale=1.f/sqrtf((warpSum(sum)+1.e-6f)*(h<nk?d:1));
    for(int i=l;i<d;i+=LANES)x[i]*=scale;
}
// One warp owns a value column. The transposed FP32 state stays in
// registers across the token tile. All lanes participate in both reductions.
extern "C" __global__ void deltaScan(const float *x,const float *ab,const float *bias,
    const float *a,float *state,float *out,int d,int nk,int nv,int n){
    int h=blockIdx.y,col=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    if(col>=d || l>=LANES)return;
    state+=(h*d+col)*d;
    float mem[128/LANES];
    for(int r=l;r<d;r+=LANES)mem[r/LANES]=state[r];
    for(int t=0;t<n;t++){
        const float *q=x+t*(2*nk+nv)*d+(h%nk)*d,*k=q+nk*d;
        float beta=logistic(ab[t*2*nv+h]),alpha=ab[t*2*nv+nv+h]+bias[h];
        float decay=expf(a[h]*(alpha>20.f?alpha:log1pf(expf(alpha))));
        float dot=0;
        for(int r=l;r<d;r+=LANES){
            mem[r/LANES]*=decay;
            dot+=mem[r/LANES]*k[r];
        }
        float delta=(x[(t*(2*nk+nv)+2*nk+h)*d+col]-warpSum(dot))*beta;
        float v=0;
        for(int r=l;r<d;r+=LANES){
            mem[r/LANES]+=k[r]*delta;
            v+=mem[r/LANES]*q[r];
        }
        v=warpSum(v);
        if(!l)out[(t*nv+h)*d+col]=v;
    }
    for(int r=l;r<d;r+=LANES)state[r]=mem[r/LANES];
}
extern "C" __global__ void outputGate(const float *x,const float *mixed,const float *norm,
    unsigned short *y,int d,int nk,int nv,float eps){
    int h=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32,t=blockIdx.y;
    if(h>=nv || l>=LANES)return;
    int base=(t*nv+h)*d;
    const float *z=mixed+(t*(2*nk+2*nv)+2*nk+nv+h)*d;
    float sum=0;
    for(int i=l;i<d;i+=LANES)sum+=x[base+i]*x[base+i];
    float inv=1.f/sqrtf(eps+warpSum(sum)/d);
    for(int i=l;i<d;i+=LANES)y[base+i]=halfbits(x[base+i]*inv*norm[i]*logistic(z[i]));
}
