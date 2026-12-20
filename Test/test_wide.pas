program test_dense;
{$mode objfpc}{$H+}{$pointermath on}
uses {$IFDEF UNIX}cthreads,{$ENDIF} SysUtils,Math,Threads_Unit,Vulkan_Unit,GGUFLoader,Transformer_Unit;
var gg:TGGUFModel; cpu,gpu:TTransformer;
    msg:string; tokens:array[0..2200] of LongInt;
    i:Integer; worst,tolerance:Double;
procedure Compare(start,n:Integer);
var a,b:PSingle; j:Integer; diff:Double;
begin
  a:=cpu.Eval(@tokens[start],n);
  b:=gpu.Eval(@tokens[start],n);
  for j:=0 to 255 do
  begin
    diff:=Abs(a[j]-b[j]);
    if IsNan(diff) then Halt(3);
    worst:=Max(worst,diff);
  end;
  WriteLn('tokens ',start+n,', max logit error ',worst);
  if worst>tolerance then Halt(4);
end;
begin
  InitThreads(3);
  MAX_BATCH:=4096;
  gg:=TGGUFModel.Create;
  gg.LoadFromFile(ParamStr(1));
  cpu:=TTransformer.Create(gg,4096);
  gpu:=TTransformer.Create(gg,4096);
  tolerance:=0.005;
  if gg.GetMatrix('token_embd.weight').qtype=8 then tolerance:=0.06;
  for i:=0 to High(tokens) do tokens[i]:=(i*13+3) mod 256;
  VkDetailed:=True;
  if not VkStart(512,msg) then raise Exception.Create(msg);
  gpu.Eval(@tokens[0],1);
  gpu.Reset;
  gpu.GpuKvTokens:=2100;
  if not gpu.GpuFrameInit(msg) then raise Exception.Create(msg);
  WriteLn(msg);
  gpu.Reset;
  VkResetProfile;
  Compare(0,1050); Compare(1050,1049); Compare(2099,1); Compare(2100,1);
  if gpu.GpuAttention then Halt(5);
  gpu.Reset; cpu.Reset;
  if not gpu.GpuAttention then Halt(6);
  Compare(0,1);
  VkPrintProfile(2102);
  gpu.Free; cpu.Free; gg.Free; DoneThreads;
end.
