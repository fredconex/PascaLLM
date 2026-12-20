program test_route;
{$mode objfpc}{$H+}
uses {$IFDEF UNIX}cthreads,{$ENDIF} SysUtils, Math, Quant_Unit, Tensor_Unit, Threads_Unit, Transformer_Unit,Vulkan_Unit;
const dim=256; experts=64; stride=dim*dim div 32*34;
var
  model:TTransformer;
  layer:TLayer;
  cpuGate:array[0..dim*dim-1] of Single;
  router:array[0..experts*dim-1] of Single;
  x,reference,actual:array[0..dim*97-1] of Single;
  weights:array of Byte;
  i,j,pass,rp:Integer;
  layout:array[0..experts] of TExpertLayout;
  msg:string;
  err,maxDiff:Double;
begin
  InitThreads(3);
  RandSeed:=765;
  model:=TTransformer(TTransformer.NewInstance);
  try
    model.p.dim:=dim; model.p.expert_dim:=dim;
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
    for pass:=0 to 2 do
    begin
      if pass=1 then
      begin
        VkDetailed:=True;
        if not VkStart(512,msg) then raise Exception.Create(msg);
        VkPrepareBatchPipes;
        if not VkFrameStart(4*Length(x),Length(x)) then Halt(10);
        rp:=VkFrameParams(@router[0],Length(router));
        VkFrameParams(@router[0],dim);
        if not VkFrameFinish then Halt(11);
        for j:=0 to experts do with layout[j] do
        begin
          g:=8; u:=8; down:=8; shared:=j=experts;
        end;
        if not VkExpertInit(dim,dim,experts+1,128,140*1048576,msg,layout) then raise Exception.Create(msg);
        WriteLn(msg);
        VkResetProfile;
      end;
      if pass=2 then
      begin
        { An unsupported shared gate keeps one job on CPU, forcing partition. }
        for j:=0 to High(cpuGate) do cpuGate[j]:=(Random-0.5)*0.1;
        layer.shGate.parts[0]:=Matrix(@cpuGate[0],GT_F32,dim,dim);
      end;
      for i:=1 to 16 do
      begin
        for j:=0 to dim-1 do x[j]:=Random-0.5;
        FastCpu:=False;
        model.CheckRoute(layer,@x[0],@reference[0],False,pass>0);
        FastCpu:=True;
        model.CheckRoute(layer,@x[0],@actual[0],True,pass>0);
        for j:=0 to dim-1 do
        begin
          { The cold reference sums individual vectors on CPU. A resident
            plan uses FP32 FMA on device, then adds the CPU subtotal. }
          maxDiff:=Max(maxDiff,Abs(actual[j]-reference[j]));
          if IsNan(actual[j]) or IsNan(reference[j]) or (Abs(actual[j]-reference[j])>1e-7) or ((pass=0) and (actual[j]<>reference[j])) then begin WriteLn(i,' ',j,' ',actual[j],' ',reference[j]); Halt(3); end;
          err:=Max(err,Abs(actual[j]));
        end;
      end;
      if (pass>0) and VkPromptOn then
      begin
        for j:=0 to High(x) do x[j]:=Random-0.5;
        VkPromptOn:=False;
        model.CheckRoute(layer,@x[0],@reference[0],False,True,97);
        VkPromptOn:=True;
        model.CheckRoute(layer,@x[0],@actual[0],False,True,97);
        for j:=0 to High(x) do
        begin
          if IsNan(actual[j]) or IsNan(reference[j]) or (Abs(actual[j]-reference[j])>1e-6) then
          begin WriteLn('Prompt mismatch ',j,' ',actual[j],' ',reference[j]); Halt(8); end;
        end;
        WriteLn('Prompt routing passed, pass ',pass);
        if (pass=1) and VkBatchRouter then
        begin
          VkFullMin:=48;
          model.CheckFrameRoute(layer,@x[0],@reference[0],97,rp,False);
          model.CheckFrameRoute(layer,@x[0],@actual[0],97,rp,True);
          for j:=0 to High(x) do
            if IsNan(actual[j]) or (Abs(actual[j]-reference[j])>1e-6) then
            begin WriteLn('Frame route mismatch ',j,' ',actual[j],' ',reference[j]); Halt(12); end;
          WriteLn('GPU frame route comparison passed');
        end;
      end;
      if (pass=2) and VkLinkExperts and (VkHybridMax>0) and VkPromptOn then
      begin
        model.CheckRoute(layer,@x[0],@reference[0],True,True);
        model.CheckFrameRoute(layer,@x[0],@actual[0],1,rp,False);
        for j:=0 to dim-1 do
          if IsNan(actual[j]) or (Abs(actual[j]-reference[j])>1e-6) then Halt(15);
        WriteLn('Hybrid decode route passed');
      end;
      WriteLn('Route comparison passed, peak ',err,' maximum difference ',maxDiff);
    end;
    if err=0 then Halt(4);
    if not VkExpertCached(experts) then Halt(7);
    VkPrintProfile(64);
  finally
    model.Free;
    DoneThreads;
  end;
end.
