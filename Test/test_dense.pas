program test_dense;
{$mode objfpc}{$H+}{$pointermath on}
uses {$IFDEF UNIX}cthreads,{$ENDIF} SysUtils,Math,Threads_Unit,Vulkan_Unit,GGUFLoader,Transformer_Unit;
var gg:TGGUFModel; cpu,gpu:TTransformer;
    msg:string; tokens:array[0..270] of LongInt;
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
  gg:=TGGUFModel.Create;
  gg.LoadFromFile(ParamStr(1));
  cpu:=TTransformer.Create(gg,1024);
  gpu:=TTransformer.Create(gg,1024);
  tolerance:=0.005;
  if gg.GetMatrix('token_embd.weight').qtype=8 then tolerance:=0.06;
  for i:=0 to High(tokens) do tokens[i]:=(i*13+3) mod 256;
  VkDetailed:=True;
  if not VkStart(512,msg) then raise Exception.Create(msg);
  gpu.Eval(@tokens[0],1);
  gpu.Reset;
  gpu.GpuKvTokens:=264;
  if not gpu.GpuFrameInit(msg) then raise Exception.Create(msg);
  WriteLn(msg);
  gpu.Reset;
  VkResetProfile;
  Compare(0,17);
  Compare(17,1);
  Compare(18,239);
  Compare(257,1);
  Compare(258,6);
  Compare(264,1);
  if gpu.GpuAttention then Halt(5);
  gpu.Reset; cpu.Reset;
  if not gpu.GpuAttention then Halt(6);
  Compare(0,1);
  VkPrintProfile(266);
  gpu.Free; cpu.Free; gg.Free; DoneThreads;
end.
