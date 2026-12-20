const ExpertSource: AnsiString =
'// Header-free NVRTC module. Each expert uses its original GGUF byte layout.'#10+
'typedef unsigned char byte_t;'#10+
'#ifdef CPU_CHECK'#10+
'#define DEV inline'#10+
'static float fp16(unsigned h){_Float16 v; unsigned short w=h; __builtin_memcpy(&v,&w,2);return v;}'#10+
'#else'#10+
'#define DEV __device__ __forceinline__'#10+
'DEV float fp16(unsigned h){'#10+
'    float v;'#10+
'    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"((unsigned short)h));'#10+
'    return v;'#10+
'}'#10+
'DEV unsigned short halfbits(float v){'#10+
'    unsigned short h;'#10+
'    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));'#10+
'    return h;'#10+
'}'#10+
'#endif'#10+
'DEV int u16(const byte_t *p){return p[0]+256*p[1];}'#10+
'DEV float weight(const byte_t *p,int type,int index){'#10+
'    int l=index&31,g=(index>>5)&7,b=index>>8;'#10+
'    if(type==8){'#10+
'        p+=34*(index>>5);'#10+
'        return fp16(u16(p))*int((signed char)p[2+l]);'#10+
'    }'#10+
'    if(type==23){'#10+
'        const int table[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};'#10+
'        p+=136*b;'#10+
'        int scale=((p[4+g/2]>>(4*(g&1)))&15)|(((u16(p+2)>>(2*g))&3)<<4);'#10+
'        int q=p[8+16*g+(l&15)];'#10+
'        return fp16(u16(p))*(scale-32)*table[l<16?q&15:q>>4];'#10+
'    }'#10+
'    if(type==14){'#10+
'        p+=210*b;'#10+
'        int n=g/4,r=g%4;'#10+
'        int a=p[64*n+32*(r&1)+l];'#10+
'        int q=(r<2?a&15:a>>4)|(((p[128+32*n+l]>>(2*r))&3)<<4);'#10+
'        return fp16(u16(p+208))*int((signed char)p[192+8*n+2*r+l/16])*(q-32);'#10+
'    }'#10+
'    p+=(type==12?144:176)*b;'#10+
'    const byte_t *s=p+4;'#10+
'    int scale=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);'#10+
'    int mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);'#10+
'    int a=p[(type==12?16:48)+32*(g/2)+l];'#10+
'    int q=(g&1)?a>>4:a&15;'#10+
'    if(type==13)q|=((p[16+l]>>g)&1)<<4;'#10+
'    return fp16(u16(p))*scale*q-fp16(u16(p+2))*mn;'#10+
'}'#10+
'#ifndef CPU_CHECK'#10+
'struct Route {int token;float coeff;};'#10+
'extern "C" __global__ void unpack(const byte_t *p,int type,int count,unsigned short *dst){'#10+
'    int i=blockIdx.x*blockDim.x+threadIdx.x;'#10+
'    if(i<count)dst[i]=halfbits(weight(p,type,i));'#10+
'}'#10+
'extern "C" __global__ void gather(const float *x,const Route *map,int d,unsigned short *dst){'#10+
'    int i=blockIdx.x*blockDim.x+threadIdx.x;'#10+
'    if(i<d)dst[blockIdx.y*d+i]=halfbits(x[map[blockIdx.y].token*d+i]);'#10+
'}'#10+
'DEV float silu(float x){return x/(1.0f+expf(-x));}'#10+
'extern "C" __global__ void activate(const float *g,const float *u,int count,unsigned short *dst){'#10+
'    int i=blockIdx.x*blockDim.x+threadIdx.x;'#10+
'    if(i<count)dst[i]=halfbits(silu(g[i])*u[i]);'#10+
'}'#10+
'// Launches on one stream. Each expert has at most one assignment per token.'#10+
'extern "C" __global__ void scatter(const float *y,const Route *map,int d,float *out){'#10+
'    int i=blockIdx.x*blockDim.x+threadIdx.x;'#10+
'    Route m=map[blockIdx.y];'#10+
'    if(i<d)out[m.token*d+i]+=m.coeff*y[blockIdx.y*d+i];'#10+
'}'#10+
'DEV float reduce(float x){'#10+
'    for(int delta=16;delta;delta>>=1)x+=__shfl_down_sync(0xffffffff,x,delta);'#10+
'    return x;'#10+
'}'#10+
'// 40-byte record shared with the Pascal staging code on x86-64.'#10+
'struct Job { const byte_t *g,*u,*down; int gt,ut,dt; float coeff; };'#10+
'static_assert(sizeof(Job)==40,"job layout mismatch");'#10+
'extern "C" __global__ void gatevec(const Job *jobs,const float *x,int d,int f,float *hidden){'#10+
'    int lane=threadIdx.x%32,r=blockIdx.x*4+threadIdx.x/32;'#10+
'    const Job &job=jobs[blockIdx.y];'#10+
'    float a=0,b=0;'#10+
'    for(int i=lane;i<d;i+=32){'#10+
'        a+=weight(job.g,job.gt,r*d+i)*x[i];'#10+
'        b+=weight(job.u,job.ut,r*d+i)*x[i];'#10+
'    }'#10+
'    a=reduce(a);b=reduce(b);'#10+
'    if(!lane)hidden[blockIdx.y*f+r]=silu(a)*b;'#10+
'}'#10+
'extern "C" __global__ void downvec(const Job *jobs,const float *hidden,int d,int f,float *out){'#10+
'    int lane=threadIdx.x%32,r=blockIdx.x*4+threadIdx.x/32;'#10+
'    const Job &job=jobs[blockIdx.y];'#10+
'    float a=0;'#10+
'    for(int i=lane;i<f;i+=32)a+=weight(job.down,job.dt,r*f+i)*hidden[blockIdx.y*f+i];'#10+
'    a=reduce(a);'#10+
'    if(!lane)out[blockIdx.y*d+r]=a*job.coeff;'#10+
'}'#10+
'extern "C" __global__ void combine(const float *partial,int count,int d,float *out){'#10+
'    int i=blockIdx.x*blockDim.x+threadIdx.x;'#10+
'    float sum=0;'#10+
'    for(int j=0;j<count;j++)sum+=partial[j*d+i];'#10+
'    out[i]=sum;'#10+
'}'#10+
'#endif'#10+
'// Included after experts.cu. Four independent warps per block.'#10+
'#ifdef CPU_CHECK'#10+
'#define LANES 1'#10+
'DEV float warpSum(float x){return x;}'#10+
'#else'#10+
'#define LANES 32'#10+
'DEV float warpSum(float x){return __shfl_sync(0xffffffff,reduce(x),0);}'#10+
'#endif'#10+
'DEV float logistic(float x){return 1.f/(1.f+expf(-x));}'#10+
'extern "C" __global__ void toHalf(const float *x,unsigned short *y,int size){'#10+
'    int i=blockIdx.x*128+threadIdx.x;'#10+
'    if(i<size)y[i]=halfbits(x[i]);'#10+
'}'#10+
'extern "C" __global__ void hcNorm(const float *x,const float *weight,float *xn,'#10+
'    unsigned short *packed,int d,int streams,float eps){'#10+
'    int s=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;'#10+
'    if(s>=streams || l>=LANES)return;'#10+
'    int base=(blockIdx.y*streams+s)*d;'#10+
'    float sum=0;'#10+
'    for(int j=l;j<d;j+=LANES)sum+=x[base+j]*x[base+j];'#10+
'    float inv=1.f/sqrtf(eps+warpSum(sum)/d);'#10+
'    for(int j=l;j<d;j+=LANES){'#10+
'        float a=x[base+j]*inv*weight[s*d+j];'#10+
'        xn[base+j]=a;'#10+
'        packed[base+j]=halfbits(a);'#10+
'    }'#10+
'}'#10+
'extern "C" __global__ void hcPack(const float *x,unsigned short *y,float *inject,int rank,int streams){'#10+
'    int t=blockIdx.y,j=blockIdx.x*128+threadIdx.x;'#10+
'    if(j>=rank+streams)return;'#10+
'    float v=x[t*(rank+streams)+j]/streams;'#10+
'    if(j<rank)y[t*rank+j]=halfbits(silu(v));'#10+
'    else inject[t*streams+j-rank]=2.f*logistic(v);'#10+
'}'#10+
'extern "C" __global__ void hcMix(const float *x,const float *g,float *y,int d,int streams){'#10+
'    int t=blockIdx.y,j=blockIdx.x*128+threadIdx.x;'#10+
'    if(j>=d)return;'#10+
'    float v=0;'#10+
'    for(int s=0;s<streams;s++){'#10+
'        int i=(t*streams+s)*d+j;'#10+
'        v+=x[i]*logistic(g[i]);'#10+
'    }'#10+
'    y[t*d+j]=v/streams;'#10+
'}'#10+
'// Keep history immutable until all convolutions have read it.'#10+
'extern "C" __global__ void causal(const float *x,const float *w,const float *hist,float *y,'#10+
'    int width,int row,int taps){'#10+
'    int j=blockIdx.x*128+threadIdx.x,t=blockIdx.y;'#10+
'    if(j>=width)return;'#10+
'    float sum=0;'#10+
'    for(int a=0;a<taps;a++){'#10+
'        int k=t+a+1-taps;'#10+
'        sum+=w[j*taps+a]*(k<0?hist[(t+a)*width+j]:x[k*row+j]);'#10+
'    }'#10+
'    y[t*width+j]=silu(sum);'#10+
'}'#10+
'extern "C" __global__ void history(const float *x,float *hist,int width,int row,int taps,int n){'#10+
'    int j=blockIdx.x*128+threadIdx.x;'#10+
'    if(j>=width)return;'#10+
'    for(int a=0;a<taps-1;a++){'#10+
'        int k=n+a+1-taps;'#10+
'        hist[a*width+j]=k<0?hist[(n+a)*width+j]:x[k*row+j];'#10+
'    }'#10+
'}'#10+
'extern "C" __global__ void qkNorm(float *x,int d,int nk,int width){'#10+
'    int h=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;'#10+
'    if(h>=2*nk || l>=LANES)return;'#10+
'    x+=blockIdx.y*width+h*d;'#10+
'    float sum=0;'#10+
'    for(int i=l;i<d;i+=LANES)sum+=x[i]*x[i];'#10+
'    float scale=1.f/sqrtf((warpSum(sum)+1.e-6f)*(h<nk?d:1));'#10+
'    for(int i=l;i<d;i+=LANES)x[i]*=scale;'#10+
'}'#10+
'// One warp owns a value column. The transposed FP32 state stays in'#10+
'// registers across the token tile. All lanes participate in both reductions.'#10+
'extern "C" __global__ void deltaScan(const float *x,const float *ab,const float *bias,'#10+
'    const float *a,float *state,float *out,int d,int nk,int nv,int n){'#10+
'    int h=blockIdx.y,col=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;'#10+
'    if(col>=d || l>=LANES)return;'#10+
'    state+=(h*d+col)*d;'#10+
'    float mem[128/LANES];'#10+
'    for(int r=l;r<d;r+=LANES)mem[r/LANES]=state[r];'#10+
'    for(int t=0;t<n;t++){'#10+
'        const float *q=x+t*(2*nk+nv)*d+(h%nk)*d,*k=q+nk*d;'#10+
'        float beta=logistic(ab[t*2*nv+h]),alpha=ab[t*2*nv+nv+h]+bias[h];'#10+
'        float decay=expf(a[h]*(alpha>20.f?alpha:log1pf(expf(alpha))));'#10+
'        float dot=0;'#10+
'        for(int r=l;r<d;r+=LANES){'#10+
'            mem[r/LANES]*=decay;'#10+
'            dot+=mem[r/LANES]*k[r];'#10+
'        }'#10+
'        float delta=(x[(t*(2*nk+nv)+2*nk+h)*d+col]-warpSum(dot))*beta;'#10+
'        float v=0;'#10+
'        for(int r=l;r<d;r+=LANES){'#10+
'            mem[r/LANES]+=k[r]*delta;'#10+
'            v+=mem[r/LANES]*q[r];'#10+
'        }'#10+
'        v=warpSum(v);'#10+
'        if(!l)out[(t*nv+h)*d+col]=v;'#10+
'    }'#10+
'    for(int r=l;r<d;r+=LANES)state[r]=mem[r/LANES];'#10+
'}'#10+
'extern "C" __global__ void outputGate(const float *x,const float *mixed,const float *norm,'#10+
'    unsigned short *y,int d,int nk,int nv,float eps){'#10+
'    int h=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32,t=blockIdx.y;'#10+
'    if(h>=nv || l>=LANES)return;'#10+
'    int base=(t*nv+h)*d;'#10+
'    const float *z=mixed+(t*(2*nk+2*nv)+2*nk+nv+h)*d;'#10+
'    float sum=0;'#10+
'    for(int i=l;i<d;i+=LANES)sum+=x[base+i]*x[base+i];'#10+
'    float inv=1.f/sqrtf(eps+warpSum(sum)/d);'#10+
'    for(int i=l;i<d;i+=LANES)y[base+i]=halfbits(x[base+i]*inv*norm[i]*logistic(z[i]));'#10+
'}'#10+
'// Layout matches TSparseConfig. Projections and pooled keys use FP32.'#10+
'// The cache stores normalized rotated K and raw V in FP16.'#10+
'struct SparseConfig {'#10+
'    int d,h,kv,r,ih,id,pool,take,pos,n,stride,parts;'#10+
'    float eps;'#10+
'};'#10+
'static_assert(sizeof(SparseConfig)==52,"sparse config ABI");'#10+
'DEV void rotated(float *x,const float *norm,const float *rope,int d,int r,float eps){'#10+
'    int l=threadIdx.x%32;'#10+
'    float ss=0;'#10+
'    for(int j=l;j<d;j+=LANES)ss+=x[j]*x[j];'#10+
'    float inv=1.f/sqrtf(warpSum(ss)/d+eps);'#10+
'    for(int j=l;j<r/2;j+=LANES){'#10+
'        int k=j+r/2;'#10+
'        float a=x[j]*inv*norm[j],b=x[k]*inv*norm[k];'#10+
'        x[j]=a*rope[j]-b*rope[k];'#10+
'        x[k]=b*rope[j]+a*rope[k];'#10+
'    }'#10+
'    for(int j=r+l;j<d;j+=LANES)x[j]*=inv*norm[j];'#10+
'}'#10+
'extern "C" __global__ void sparseStore(SparseConfig c,float *q,float *k,float *v,'#10+
'    const float *norm,const float *rope,unsigned short *cache){'#10+
'    int t=blockIdx.y,h=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;'#10+
'    if(l>=LANES || h>=c.h+c.kv)return;'#10+
'    rope+=(c.pos+t)*c.r;'#10+
'    if(h<c.h){'#10+
'        rotated(q+(t*c.h+h)*2*c.d,norm,rope,c.d,c.r,c.eps);'#10+
'        return;'#10+
'    }'#10+
'    h-=c.h;'#10+
'    int off=(t*c.kv+h)*c.d;'#10+
'    rotated(k+off,norm+c.d,rope,c.d,c.r,c.eps);'#10+
'#ifndef CPU_CHECK'#10+
'    __syncwarp();'#10+
'#endif'#10+
'    cache+=((c.pos+t)*2*c.kv+h)*c.d;'#10+
'    for(int j=l;j<c.d;j+=LANES){'#10+
'        cache[j]=halfbits(k[off+j]);'#10+
'        cache[c.kv*c.d+j]=halfbits(v[off+j]);'#10+
'    }'#10+
'}'#10+
'// One warp owns each complete group. The previous partial group''s raw'#10+
'// keys occupy the prefix of raw. Preserve the new tail in a separate copy.'#10+
'extern "C" __global__ void sparseIndex(SparseConfig c,float *iq,const float *raw,'#10+
'    const float *norm,const float *rope,float *keys){'#10+
'    int w=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;'#10+
'    if(l>=LANES)return;'#10+
'    norm+=2*c.d;'#10+
'    if(w<c.n*c.ih){'#10+
'        rotated(iq+w*c.id,norm,rope+(c.pos+w/c.ih)*c.r,c.id,c.r,c.eps);'#10+
'        return;'#10+
'    }'#10+
'    w-=c.n*c.ih;'#10+
'    int g=c.pos/c.pool+w;'#10+
'    if(g>=(c.pos+c.n)/c.pool)return;'#10+
'    keys+=g*c.id;'#10+
'    for(int j=l;j<c.id;j+=LANES){'#10+
'        float sum=0;'#10+
'        for(int i=0;i<c.pool;i++)sum+=raw[(w*c.pool+i)*c.id+j];'#10+
'        keys[j]=sum/c.pool;'#10+
'    }'#10+
'#ifndef CPU_CHECK'#10+
'    __syncwarp();'#10+
'#endif'#10+
'    rotated(keys,norm+c.id,rope+g*c.pool*c.r,c.id,c.r,c.eps);'#10+
'}'#10+
'extern "C" __global__ void sparseScores(SparseConfig c,const float *iq,const float *keys,float *scores){'#10+
'    int t=blockIdx.y,g=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;'#10+
'    int count=(c.pos+t+1)/c.pool;'#10+
'    if(l>=LANES || count<=c.take || g>=count)return;'#10+
'    float score=0;'#10+
'    for(int h=0;h<c.ih;h++){'#10+
'        float a=0;'#10+
'        for(int j=l;j<c.id;j+=LANES)a+=iq[(t*c.ih+h)*c.id+j]*keys[g*c.id+j];'#10+
'        score+=fmaxf(0.f,warpSum(a));'#10+
'    }'#10+
'    if(!l)scores[t*c.stride+g]=score;'#10+
'}'#10+
'#ifdef CPU_CHECK'#10+
'#define BLOCK 1'#10+
'#define WARPS 1'#10+
'#define BARRIER()'#10+
'#define LOCAL'#10+
'#else'#10+
'#define BLOCK 128'#10+
'#define WARPS 4'#10+
'#define BARRIER() __syncthreads()'#10+
'#define LOCAL __shared__'#10+
'#endif'#10+
'// Positive FP32 scores have the same order as their unsigned bit patterns.'#10+
'// Find the exact threshold, then emit in position order, earlier ties first.'#10+
'extern "C" __global__ void sparseChoose(SparseConfig c,const float *scores,int *chosen){'#10+
'    int t=blockIdx.x,l=threadIdx.x,count=(c.pos+t+1)/c.pool;'#10+
'    if(l>=BLOCK || count<=c.take)return;'#10+
'    scores+=t*c.stride;'#10+
'    chosen+=t*c.take;'#10+
'    int need=c.take;'#10+
'    unsigned threshold=0;'#10+
'    for(int bit=30;bit>=0;--bit){'#10+
'        unsigned test=threshold|(1u<<bit);'#10+
'        int hits=0;'#10+
'        for(int i=l;i<count;i+=BLOCK)hits+=(__float_as_uint(scores[i])>=test);'#10+
'#ifndef CPU_CHECK'#10+
'        LOCAL int sums[4];'#10+
'        for(int j=16;j;j>>=1)hits+=__shfl_down_sync(0xffffffff,hits,j);'#10+
'        if(!(l%32))sums[l/32]=hits;'#10+
'        BARRIER();'#10+
'        hits=sums[0]+sums[1]+sums[2]+sums[3];'#10+
'        BARRIER();'#10+
'#endif'#10+
'        if(hits>=need)threshold=test;'#10+
'    }'#10+
'    if(!l){'#10+
'        int ties=need,out=0;'#10+
'        for(int i=0;i<count;i++)ties-=(__float_as_uint(scores[i])>threshold);'#10+
'        for(int i=0;i<count && out<need;i++){'#10+
'            unsigned s=__float_as_uint(scores[i]);'#10+
'            if(s>threshold || (s==threshold && ties-->0))chosen[out++]=i;'#10+
'        }'#10+
'    }'#10+
'}'#10+
'DEV int attended(SparseConfig c,int t){'#10+
'    int len=c.pos+t+1;'#10+
'    return len/c.pool<=c.take?len:c.take*c.pool+len%c.pool;'#10+
'}'#10+
'// One block per query head and 128 selected keys. Store local max, weight'#10+
'// sum and unnormalized values so the final reduction is stable across splits.'#10+
'extern "C" __global__ void sparsePart(SparseConfig c,const float *q,const unsigned short *kv,'#10+
'    const int *chosen,float *part){'#10+
'    int b=blockIdx.x,t=blockIdx.y/c.h,h=blockIdx.y%c.h,l=threadIdx.x;'#10+
'    int count=attended(c,t)-b*128;'#10+
'    if(count<=0 || l>=BLOCK)return;'#10+
'    if(count>128)count=128;'#10+
'    LOCAL float logits[128];'#10+
'    LOCAL int offsets[128];'#10+
'    LOCAL float peak;'#10+
'    q+=blockIdx.y*2*c.d;'#10+
'    part+=(blockIdx.y*c.parts+b)*(c.d+2);'#10+
'    int groups=(c.pos+t+1)/c.pool;'#10+
'    for(int j=l/32;j<count;j+=WARPS){'#10+
'        int i=b*128+j;'#10+
'        int g=i/c.pool;'#10+
'        if(groups>c.take)g=g<c.take?chosen[t*c.take+g]:groups;'#10+
'        int off=((g*c.pool+i%c.pool)*2*c.kv+h/(c.h/c.kv))*c.d;'#10+
'        float sum=0;'#10+
'        for(int r=l%32;r<c.d;r+=LANES)sum+=q[r]*fp16(kv[off+r]);'#10+
'        sum=warpSum(sum);'#10+
'        if(!(l%32)){'#10+
'            logits[j]=sum/sqrtf(float(c.d));'#10+
'            offsets[j]=off+c.kv*c.d;'#10+
'        }'#10+
'    }'#10+
'    BARRIER();'#10+
'    if(l<LANES){'#10+
'        float mx=-3.4e38f;'#10+
'        for(int i=l;i<count;i+=LANES)mx=fmaxf(mx,logits[i]);'#10+
'#ifndef CPU_CHECK'#10+
'        for(int j=16;j;j>>=1)mx=fmaxf(mx,__shfl_down_sync(0xffffffff,mx,j));'#10+
'#endif'#10+
'        if(!l)peak=mx;'#10+
'    }'#10+
'    BARRIER();'#10+
'    for(int j=l;j<count;j+=BLOCK)logits[j]=expf(logits[j]-peak);'#10+
'    BARRIER();'#10+
'    if(l<LANES){'#10+
'        float sum=0;'#10+
'        for(int i=l;i<count;i+=LANES)sum+=logits[i];'#10+
'        sum=warpSum(sum);'#10+
'        if(!l){part[c.d]=peak;part[c.d+1]=sum;}'#10+
'    }'#10+
'    for(int j=l;j<c.d;j+=BLOCK){'#10+
'        float sum=0;'#10+
'        for(int i=0;i<count;i++)sum+=logits[i]*fp16(kv[offsets[i]+j]);'#10+
'        part[j]=sum;'#10+
'    }'#10+
'}'#10+
'extern "C" __global__ void sparseMerge(SparseConfig c,const float *q,const float *part,unsigned short *ctx){'#10+
'    int t=blockIdx.x/c.h,l=threadIdx.x;'#10+
'    if(l>=BLOCK)return;'#10+
'    int count=(attended(c,t)+127)/128;'#10+
'    part+=blockIdx.x*c.parts*(c.d+2);'#10+
'    float mx=-3.4e38f;'#10+
'    for(int i=0;i<count;i++)mx=fmaxf(mx,part[i*(c.d+2)+c.d]);'#10+
'    for(int j=l;j<c.d;j+=BLOCK){'#10+
'        float den=0,v=0;'#10+
'        for(int i=0;i<count;i++){'#10+
'            const float *p=part+i*(c.d+2);'#10+
'            float scale=expf(p[c.d]-mx);'#10+
'            den+=p[c.d+1]*scale;'#10+
'            v+=p[j]*scale;'#10+
'        }'#10+
'        ctx[blockIdx.x*c.d+j]=halfbits((v/den)*logistic(q[(blockIdx.x*2+1)*c.d+j]));'#10+
'    }'#10+
'}'#10;
