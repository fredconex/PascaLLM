type
  PCudaLayer = ^TCudaLayer;
  TCudaLayer = record
    w1,w2,w3,norm,conv,bias,ssm,state,hist:Pointer;
    dim,heads,groups,width,taps,rank:Integer;
    eps:Single;
    ready:Boolean;
  end;

function CudaLayerBuildID:string;
procedure CudaLayerStart(maxWidth:Integer);
function CudaLayerWeight(data:PByte; q,cols,rows,stride:Integer):Pointer;
function CudaLayerBuffer(src:Pointer; count:Integer):Pointer;
procedure CudaLayerReset(const layer:TCudaLayer);
procedure CudaMix(const layer:TCudaLayer; x,y,inject:PSingle; n:Integer);
procedure CudaLinear(const layer:TCudaLayer; x,y:PSingle; n:Integer; mixer:PCudaLayer=nil; inject:PSingle=nil);

type
  TSparseConfig=packed record
    d,h,kv,r,ih,id,pool,take,pos,n,stride,parts:LongInt;
    eps:Single;
  end;
  TCudaSparse=record
    cfg:TSparseConfig;
    dim,capacity,batch:Integer;
    wq,wk,wv,wo,iq,ik,norm,rope,cache,keys,tail:Pointer;
    ready:Boolean;
  end;
procedure CudaSparseInit(var s:TCudaSparse; norms:PSingle);
procedure CudaSparseRun(const s:TCudaSparse; x,y:PSingle; n,pos:Integer;
  mixer:PCudaLayer=nil; inject:PSingle=nil);
procedure CudaSparseExport(const s:TCudaSparse; pos:Integer; k,v,pool,tail:PSingle);
