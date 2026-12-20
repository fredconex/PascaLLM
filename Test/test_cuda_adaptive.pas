program test_cuda_adaptive;
{$mode objfpc}{$H+}
uses {$IFDEF UNIX}cthreads,{$ENDIF} SysUtils,Math,Threads_Unit,Quant_Unit,Qwen_Cuda_Backend;
const
  d=256; stride=d*d div 32*34;
  layer=4; base=layer*5;
var
  mats:array[0..3,0..stride-1] of Byte;
  jobs:array[0..3] of TCudaExpert;
  x,y,ref:array[0..2*d-1] of Single;
  t,i,j:Integer;
  tok:LongInt;
  coeff:Single;
  msg:string;
begin
  InitThreads(3);
  try
    if not GpuStart(512,msg) then raise Exception.Create(msg);
    { Each of 800 layers gets room for three Q8_0 experts. }
    if not CudaMoEInit(d,d,800,5,2,3,msg) then raise Exception.Create(msg);
    RandSeed:=555; coeff:=1; tok:=0;
    for j:=0 to High(x) do x[j]:=Random-0.5;
    for i:=0 to 3 do
    begin
      for j:=0 to stride-1 do mats[i,j]:=Random(256);
      for j:=0 to stride div 34-1 do PWord(@mats[i,j*34])^:=$1000;
      with jobs[i] do
      begin
        gate:=@mats[i,0]; up:=gate; down:=gate;
        gt:=GT_Q8_0; ut:=gt; dt:=gt;
        tokens:=@tok; weights:=@coeff; count:=1;
        key:=base+i;
        if i=2 then key:=base+4;
      end;
    end;
    for i:=0 to 3 do
      if not CudaMoEBegin([jobs[i]],@x[0],2) or not CudaMoEFinish(@ref[0],2) then Halt(2);
    if CudaCached(base+3) then Halt(3);
    CudaResetStats;
    for t:=1 to 4 do
    begin
      CudaAdaptStart(layer);
      CudaAdaptNote(base+3,jobs[3]);
      if t=4 then CudaAdaptNote(base,jobs[0]);
      CudaAdaptFinish(layer);
      if (t<4) and CudaCached(base+3) then Halt(4);
    end;
    if not CudaCached(base+4) or not CudaCached(base) then Halt(5);
    if GetEnvironmentVariable('QWEN_CUDA_ADAPT')='0' then
    begin
      if CudaCached(base+3) or not CudaCached(base+1) then Halt(6);
      WriteLn('Static cache check passed');
    end
    else
    begin
      if not CudaCached(base+3) or CudaCached(base+1) then Halt(7);
      if not CudaMoEBegin([jobs[3]],@x[0],1) or not CudaMoEFinish(@y[0],1) then Halt(8);
      for i:=0 to d-1 do
        if IsNan(y[i]) or (Abs(y[i]-ref[i])>0.0005) then Halt(9);
      CudaPrintStats(4);
      WriteLn('Expert eviction and promoted decode passed');
    end;
  finally
    DoneThreads;
  end;
end.
