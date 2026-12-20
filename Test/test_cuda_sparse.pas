program test_cuda_sparse;
{$mode objfpc}{$H+}{$pointermath on}
uses {$IFDEF UNIX}cthreads,{$ENDIF} SysUtils,Math,Quant_Unit,Tensor_Unit,
  Threads_Unit,Transformer_Unit,Qwen_Cuda_Backend;
const
  d=512; hd=64; heads=4; kv=2; idx=32; ih=2; poolSize=4; total=337;
var
  model:TTransformer;
  layer:TLayer;
  weights:array of Word;
  offset:Integer;
  x,y,yRef,streams,mixed,gates,gatesRef:TSingleArray;
  msg:string;

procedure Projection(var w:TLinear; cols,rows:Integer; kind:Integer=GT_F16);
var i:Integer; f:Single;
begin
  for i:=0 to cols*rows-1 do
  begin
    f:=(Random-0.5)*2/Sqrt(cols);
    if kind=GT_BF16 then weights[offset+i]:=PLongWord(@f)^ shr 16
    else weights[offset+i]:=FloatToHalf(f);
  end;
  AddPart(w,Matrix(@weights[offset],kind,cols,rows));
  Inc(offset,cols*rows);
end;

procedure Vector(var a:TSingleArray; count:Integer; center:Single);
var i:Integer;
begin
  SetLength(a,count);
  for i:=0 to count-1 do a[i]:=center+0.5*(Random-0.5);
end;

procedure Compare(const name:string; const actual,expected:TSingleArray; start,count:Integer);
var i:Integer; err,power:Double;
begin
  err:=0; power:=0;
  for i:=start to start+count-1 do
  begin
    if IsNan(actual[i]) or IsInfinite(actual[i]) then Halt(2);
    err:=err+Sqr(actual[i]-expected[i]);
    power:=power+Sqr(expected[i]);
  end;
  WriteLn(name,' relative RMS ',Sqrt(err/Max(power,1e-30)):0:6);
  if (power<=0) or (err>0.0004*power) then Halt(3);
end;

{ Match the startup warm-up. The large BF16 projection enters the dense
  cache even though single-token execution stays on the CPU. The smaller
  indexer projection has no device allocation in that cache. }
procedure Warm(const w:TLinear);
var src,dst:PSingle;
begin
  src:=@x[0]; dst:=@y[0];
  with w.parts[0] do
    GpuTryMul(data,qtype,cols,rows,rowBytes,5501,@src,1,@dst);
end;

procedure Run(start,count:Integer; setup:Boolean);
begin
  model.CheckSparse(layer,@x[start*d],@y[start*d],count,start,setup);
  Compare('attention',y,yRef,start*d,count*d);
end;

begin
  InitThreads(3);
  RandSeed:=781;
  model:=TTransformer(TTransformer.NewInstance);
  try
    with model.p do
    begin
      arch:=archQwen4; dim:=d; hc:=4; eps:=1e-6;
      head_dim:=hd; n_heads:=heads; n_kv_heads:=kv;
      idx_dim:=idx; idx_pool:=poolSize; idx_budget:=160; idx_heads:=ih;
      n_layers:=1; seq_len:=total; rope_dim:=32; rope_base:=10000; ple_layer:=-1;
    end;
    model.GpuKvTokens:=320;
    SetLength(weights,1000000);
    Projection(layer.wq,d,2*heads*hd,GT_BF16);
    Projection(layer.wk,d,kv*hd);
    Projection(layer.wv,d,kv*hd);
    Projection(layer.wo,heads*hd,d);
    Projection(layer.iq,d,idx*ih);
    Projection(layer.ik,d,idx,GT_BF16);
    Vector(layer.qnorm,hd,1); Vector(layer.knorm,hd,1);
    Vector(layer.iqNorm,idx,1); Vector(layer.ikNorm,idx,1);
    SetLength(layer.kvK,total*kv*hd); SetLength(layer.kvV,total*kv*hd);
    SetLength(layer.pool,(total div poolSize+1)*idx); SetLength(layer.tail,poolSize*idx);
    Vector(x,total*d,0);
    SetLength(y,total*d); SetLength(yRef,total*d);
    model.CheckSparse(layer,@x[0],@yRef[0],total,0,False);
    FillChar(layer.kvK[0],Length(layer.kvK)*4,0);
    FillChar(layer.kvV[0],Length(layer.kvV)*4,0);
    FillChar(layer.pool[0],Length(layer.pool)*4,0);
    FillChar(layer.tail[0],Length(layer.tail)*4,0);
    layer.hcAttn.hasInject:=True;
    Vector(layer.hcAttn.norm,4*d,1);
    Projection(layer.hcAttn.down,d*4,36);
    Projection(layer.hcAttn.up,32,d*4);
    Vector(streams,total*d*4,0);
    SetLength(mixed,total*d); SetLength(gates,total*4); SetLength(gatesRef,total*4);
    if not GpuStart(512,msg) then raise Exception.Create(msg);
    Warm(layer.wq);
    Warm(layer.ik);
    if Pos('1 dense matrices',GpuSummary)=0 then raise Exception.Create('BF16 warm-up missing');
    Run(0,261,True);
    Run(261,1,False);
    Run(262,3,False);
    Run(265,54,False);
    if not layer.sparse.ready then Halt(4);
    Run(319,total-319,False);
    if layer.sparse.ready then Halt(5);
    if not GpuActive then raise Exception.Create('Dense BF16 fallback disabled CUDA');
    model.Reset;

    Run(0,1,False);
    Run(1,319,False);
    if not layer.hcAttn.cuda.ready then Halt(6);
    CudaMix(layer.hcAttn.cuda,@streams[0],@mixed[0],@gatesRef[0],320);
    CudaSparseRun(layer.sparse,@mixed[0],@yRef[0],320,0);
    CudaSparseRun(layer.sparse,@streams[0],@y[0],319,0,@layer.hcAttn.cuda,@gates[0]);
    CudaSparseRun(layer.sparse,@streams[319*4*d],@y[319*d],1,319,@layer.hcAttn.cuda,@gates[319*4]);
    Compare('linked attention',y,yRef,0,320*d);
    Compare('linked gates',gates,gatesRef,0,320*4);
    WriteLn('CUDA sparse checks passed');
  finally
    model.Free;
    DoneThreads;
  end;
end.
