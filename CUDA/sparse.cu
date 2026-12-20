// Layout matches TSparseConfig. Projections and pooled keys use FP32.
// The cache stores normalized rotated K and raw V in FP16.
struct SparseConfig {
    int d,h,kv,r,ih,id,pool,take,pos,n,stride,parts;
    float eps;
};
static_assert(sizeof(SparseConfig)==52,"sparse config ABI");
DEV void rotated(float *x,const float *norm,const float *rope,int d,int r,float eps){
    int l=threadIdx.x%32;
    float ss=0;
    for(int j=l;j<d;j+=LANES)ss+=x[j]*x[j];
    float inv=1.f/sqrtf(warpSum(ss)/d+eps);
    for(int j=l;j<r/2;j+=LANES){
        int k=j+r/2;
        float a=x[j]*inv*norm[j],b=x[k]*inv*norm[k];
        x[j]=a*rope[j]-b*rope[k];
        x[k]=b*rope[j]+a*rope[k];
    }
    for(int j=r+l;j<d;j+=LANES)x[j]*=inv*norm[j];
}
extern "C" __global__ void sparseStore(SparseConfig c,float *q,float *k,float *v,
    const float *norm,const float *rope,unsigned short *cache){
    int t=blockIdx.y,h=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    if(l>=LANES || h>=c.h+c.kv)return;
    rope+=(c.pos+t)*c.r;
    if(h<c.h){
        rotated(q+(t*c.h+h)*2*c.d,norm,rope,c.d,c.r,c.eps);
        return;
    }
    h-=c.h;
    int off=(t*c.kv+h)*c.d;
    rotated(k+off,norm+c.d,rope,c.d,c.r,c.eps);
#ifndef CPU_CHECK
    __syncwarp();
#endif
    cache+=((c.pos+t)*2*c.kv+h)*c.d;
    for(int j=l;j<c.d;j+=LANES){
        cache[j]=halfbits(k[off+j]);
        cache[c.kv*c.d+j]=halfbits(v[off+j]);
    }
}
// One warp owns each complete group. The previous partial group's raw
// keys occupy the prefix of raw. Preserve the new tail in a separate copy.
extern "C" __global__ void sparseIndex(SparseConfig c,float *iq,const float *raw,
    const float *norm,const float *rope,float *keys){
    int w=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    if(l>=LANES)return;
    norm+=2*c.d;
    if(w<c.n*c.ih){
        rotated(iq+w*c.id,norm,rope+(c.pos+w/c.ih)*c.r,c.id,c.r,c.eps);
        return;
    }
    w-=c.n*c.ih;
    int g=c.pos/c.pool+w;
    if(g>=(c.pos+c.n)/c.pool)return;
    keys+=g*c.id;
    for(int j=l;j<c.id;j+=LANES){
        float sum=0;
        for(int i=0;i<c.pool;i++)sum+=raw[(w*c.pool+i)*c.id+j];
        keys[j]=sum/c.pool;
    }
#ifndef CPU_CHECK
    __syncwarp();
#endif
    rotated(keys,norm+c.id,rope+g*c.pool*c.r,c.id,c.r,c.eps);
}
extern "C" __global__ void sparseScores(SparseConfig c,const float *iq,const float *keys,float *scores){
    int t=blockIdx.y,g=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    int count=(c.pos+t+1)/c.pool;
    if(l>=LANES || count<=c.take || g>=count)return;
    float score=0;
    for(int h=0;h<c.ih;h++){
        float a=0;
        for(int j=l;j<c.id;j+=LANES)a+=iq[(t*c.ih+h)*c.id+j]*keys[g*c.id+j];
        score+=fmaxf(0.f,warpSum(a));
    }
    if(!l)scores[t*c.stride+g]=score;
}
#ifdef CPU_CHECK
#define BLOCK 1
#define WARPS 1
#define BARRIER()
#define LOCAL
#else
#define BLOCK 128
#define WARPS 4
#define BARRIER() __syncthreads()
#define LOCAL __shared__
#endif
// Positive FP32 scores have the same order as their unsigned bit patterns.
// Find the exact threshold, then emit in position order, earlier ties first.
extern "C" __global__ void sparseChoose(SparseConfig c,const float *scores,int *chosen){
    int t=blockIdx.x,l=threadIdx.x,count=(c.pos+t+1)/c.pool;
    if(l>=BLOCK || count<=c.take)return;
    scores+=t*c.stride;
    chosen+=t*c.take;
    int need=c.take;
    unsigned threshold=0;
    for(int bit=30;bit>=0;--bit){
        unsigned test=threshold|(1u<<bit);
        int hits=0;
        for(int i=l;i<count;i+=BLOCK)hits+=(__float_as_uint(scores[i])>=test);
#ifndef CPU_CHECK
        LOCAL int sums[4];
        for(int j=16;j;j>>=1)hits+=__shfl_down_sync(0xffffffff,hits,j);
        if(!(l%32))sums[l/32]=hits;
        BARRIER();
        hits=sums[0]+sums[1]+sums[2]+sums[3];
        BARRIER();
#endif
        if(hits>=need)threshold=test;
    }
    if(!l){
        int ties=need,out=0;
        for(int i=0;i<count;i++)ties-=(__float_as_uint(scores[i])>threshold);
        for(int i=0;i<count && out<need;i++){
            unsigned s=__float_as_uint(scores[i]);
            if(s>threshold || (s==threshold && ties-->0))chosen[out++]=i;
        }
    }
}
DEV int attended(SparseConfig c,int t){
    int len=c.pos+t+1;
    return len/c.pool<=c.take?len:c.take*c.pool+len%c.pool;
}
// One block per query head and 128 selected keys. Store local max, weight
// sum and unnormalized values so the final reduction is stable across splits.
extern "C" __global__ void sparsePart(SparseConfig c,const float *q,const unsigned short *kv,
    const int *chosen,float *part){
    int b=blockIdx.x,t=blockIdx.y/c.h,h=blockIdx.y%c.h,l=threadIdx.x;
    int count=attended(c,t)-b*128;
    if(count<=0 || l>=BLOCK)return;
    if(count>128)count=128;
    LOCAL float logits[128];
    LOCAL int offsets[128];
    LOCAL float peak;
    q+=blockIdx.y*2*c.d;
    part+=(blockIdx.y*c.parts+b)*(c.d+2);
    int groups=(c.pos+t+1)/c.pool;
    for(int j=l/32;j<count;j+=WARPS){
        int i=b*128+j;
        int g=i/c.pool;
        if(groups>c.take)g=g<c.take?chosen[t*c.take+g]:groups;
        int off=((g*c.pool+i%c.pool)*2*c.kv+h/(c.h/c.kv))*c.d;
        float sum=0;
        for(int r=l%32;r<c.d;r+=LANES)sum+=q[r]*fp16(kv[off+r]);
        sum=warpSum(sum);
        if(!(l%32)){
            logits[j]=sum/sqrtf(float(c.d));
            offsets[j]=off+c.kv*c.d;
        }
    }
    BARRIER();
    if(l<LANES){
        float mx=-3.4e38f;
        for(int i=l;i<count;i+=LANES)mx=fmaxf(mx,logits[i]);
#ifndef CPU_CHECK
        for(int j=16;j;j>>=1)mx=fmaxf(mx,__shfl_down_sync(0xffffffff,mx,j));
#endif
        if(!l)peak=mx;
    }
    BARRIER();
    for(int j=l;j<count;j+=BLOCK)logits[j]=expf(logits[j]-peak);
    BARRIER();
    if(l<LANES){
        float sum=0;
        for(int i=l;i<count;i+=LANES)sum+=logits[i];
        sum=warpSum(sum);
        if(!l){part[c.d]=peak;part[c.d+1]=sum;}
    }
    for(int j=l;j<c.d;j+=BLOCK){
        float sum=0;
        for(int i=0;i<count;i++)sum+=logits[i]*fp16(kv[offsets[i]+j]);
        part[j]=sum;
    }
}
extern "C" __global__ void sparseMerge(SparseConfig c,const float *q,const float *part,unsigned short *ctx){
    int t=blockIdx.x/c.h,l=threadIdx.x;
    if(l>=BLOCK)return;
    int count=(attended(c,t)+127)/128;
    part+=blockIdx.x*c.parts*(c.d+2);
    float mx=-3.4e38f;
    for(int i=0;i<count;i++)mx=fmaxf(mx,part[i*(c.d+2)+c.d]);
    for(int j=l;j<c.d;j+=BLOCK){
        float den=0,v=0;
        for(int i=0;i<count;i++){
            const float *p=part+i*(c.d+2);
            float scale=expf(p[c.d]-mx);
            den+=p[c.d+1]*scale;
            v+=p[j]*scale;
        }
        ctx[blockIdx.x*c.d+j]=halfbits((v/den)*logistic(q[(blockIdx.x*2+1)*c.d+j]));
    }
}
