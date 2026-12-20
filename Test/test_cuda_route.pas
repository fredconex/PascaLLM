program test_cuda_route;
{$mode objfpc}{$H+}
uses {$IFDEF UNIX}cthreads,{$ENDIF} SysUtils, Math, Quant_Unit, Tensor_Unit, Threads_Unit, Transformer_Unit,Qwen_Cuda_Backend;
const dim=256; experts=64; stride=dim*dim div 32*34;
var
  model:TTransformer;
  layer:TLayer;
  router:array[0..experts*dim-1] of Single;
  x,reference,actual:array[0..dim*97-1] of Single;
  weights:array of Byte;
  i,j:Integer;
  ref1:array[0..dim-1] of Single;
  msg:string;
  err,maxDiff:Double;
begin
  InitThreads(3);
  RandSeed:=765;
  model:=TTransformer(TTransformer.NewInstance);
  try
    model.p.n_layers:=1; model.p.dim:=dim; model.p.expert_dim:=dim;
    model.p.n_experts:=experts; model.p.n_experts_used:=8;
    SetLength(weights,3*stride*experts);
    for i:=0 to High(weights) do weights[i]:=Random(256);
    for i:=0 to Length(weights) div 34-1 do PWord(@weights[i*34])^:=$1000;
    for i:=0 to High(router) do router[i]:=(Random-0.5)*0.25;
    AddPart(layer.router,Matrix(@router[0],GT_F32,dim,experts));
    AddPart(layer.shRouter,Matrix(@router[0],GT_F32,dim,1));
    layer.xGate:=Matrix(@weights[0],GT_Q8_0,dim,dim*experts);
    layer.xUp:=Matrix(@weights[experts*stride],GT_Q8_0,dim,dim*experts);
    layer.xDown:=Matrix(@weights[2*experts*stride],GT_Q8_0,dim,dim*experts);
    AddPart(layer.shGate,SubRows(layer.xGate,0,dim));
    AddPart(layer.shUp,SubRows(layer.xUp,0,dim));
    AddPart(layer.shDown,SubRows(layer.xDown,0,dim));

    for j:=0 to High(x) do x[j]:=Random-0.5;
    model.CheckRoute(layer,@x[0],@reference[0],False,False,97);
    model.CheckRoute(layer,@x[0],@ref1[0],True,False);
    if not GpuStart(512,msg) then raise Exception.Create(msg);
    if not model.CudaExpertsInit(48,True,msg) then raise Exception.Create(msg);
    WriteLn(msg);
    model.CheckRoute(layer,@x[0],@actual[0],False,False,97);
    if not CudaCached(experts) then Halt(7);
    for j:=0 to High(x) do
    begin
      if IsNan(actual[j]) then Halt(6);
      err:=err+Sqr(actual[j]-reference[j]);
      maxDiff:=maxDiff+Sqr(reference[j]);
    end;
    WriteLn('Prompt relative RMS difference ',Sqrt(err/maxDiff));
    if err>0.0025*maxDiff then Halt(8);
    CudaResetStats;
    err:=0;maxDiff:=0;
    model.CheckRoute(layer,@x[0],@actual[0],True,False);
    for j:=0 to dim-1 do
    begin
      if IsNan(actual[j]) then Halt(9);
      err:=err+Sqr(actual[j]-ref1[j]);
      maxDiff:=maxDiff+Sqr(ref1[j]);
    end;
    WriteLn('Decode relative RMS difference ',Sqrt(err/maxDiff));
    if err>0.0025*maxDiff then Halt(10);
    if not CudaMoEActive then Halt(11);
    CudaPrintStats(1);
    if ParamStr(1)='guard' then
    begin
      for i:=1 to 66 do model.CheckRoute(layer,@x[0],@actual[0],True,False);
      if CudaDecodeAllowed then Halt(12);
      if not CudaMoEActive then Halt(13);
      for j:=0 to dim-1 do
        if IsNan(actual[j]) or (Abs(actual[j]-ref1[j])>1e-5) then Halt(14);
      WriteLn('Decode guard passed');
    end;
    WriteLn(GpuSummary);
  finally
    model.Free;
    DoneThreads;
  end;
end.
