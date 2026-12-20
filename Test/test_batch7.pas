program test_batch7;
{$mode objfpc}{$H+}{$pointermath on}
uses {$IFDEF UNIX}cthreads,{$ENDIF} SysUtils,Math,Vulkan_Unit;
const kd=128; vd=128; nk=2; nv=4; size=nv*vd; stateSize=kd*size;
  n=67; cv=2*kd*nk+size; ab=cv*n; z=ab+2*nv*n; outputOff=z+size*n;
  d=2048; e=256; k=8; score=n*d; picked=score+n*(e+1);
var
  params:array[0..2*nv+vd-1] of Single;
  x:array[0..outputOff-1] of Single;
  reference:array[0..size*n-1] of Single;
  state,other:array[0..stateSize-1] of Single;
  hist:array[0..1] of Integer;
  inputs:array[0..n*d-1] of Single;
  router:array[0..(e+1)*d-1] of Single;
  logits:array[0..e] of Double;
  t,i,j,r,pass,par,rp,idx:Integer;
  msg:string;
  got:PSingle;
  worst,mx:Double;
procedure Check(a,b:Single);
begin
  if IsNan(a) or IsNan(b) or (Abs(a-b)>0.00006*(1+Abs(a))) then
    raise Exception.CreateFmt('Mismatch %g vs %g',[a,b]);
  worst:=Max(worst,Abs(a-b));
end;
begin
  VkDetailed:=True;
  if not VkStart(512,msg) then raise Exception.Create(msg);
  VkPrepareBatchPipes;
  if not (VkBatchRec and VkBatchRouter) then Halt(2);
  if not VkFrameStart(picked+n*(2*k+1),n*d) then Halt(3);
  RandSeed:=91;
  for i:=0 to High(params) do params[i]:=0.5+Random;
  for i:=0 to nv-1 do params[i]:=-params[i];
  par:=VkFrameParams(@params[0],Length(params));
  for i:=0 to High(router) do router[i]:=(Random-0.5)*0.1;
  rp:=VkFrameParams(@router[0],Length(router));
  for i:=0 to 1 do hist[i]:=VkFrameStateAlloc(stateSize);
  if not VkFrameFinish then Halt(4);
  VkResetProfile;
  for pass:=0 to 1 do
  begin
    for i:=0 to High(x) do x[i]:=Random-0.5;
    for t:=0 to n-1 do for i:=0 to 2*kd*nk-1 do x[cv*t+i]:=x[cv*t+i]*0.25;
    for j:=0 to 1 do
    begin
      VkFrameBegin;
      VkFramePut(@x[0],0,Length(x));
      if j=0 then VkFrameOpB(6,[0,ab,z,outputOff,nv,kd,vd,nk,hist[j],par,0],[cv,2*nv,size,size],1e-6,0,nv,1,n)
      else
      begin
        VkFrameOpB(23,[0,ab,z,outputOff,nv,kd,vd,nk,hist[j],par,0],[cv,2*nv,size,size],1e-6,0,vd div 16,nv,n);
        VkFrameOpB(24,[0,ab,z,outputOff,nv,kd,vd,nk,hist[j],par,0],[cv,2*nv,size,size],1e-6,0,nv,n,n);
      end;
      got:=VkFrameGet(outputOff,size*n);
      VkFrameSubmit;
      if j=0 then Move(got^,reference[0],SizeOf(reference))
      else for i:=0 to High(reference) do Check(reference[i],got[i]);
    end;
  end;
  VkFrameStateGet(hist[0],@state[0],stateSize);
  VkFrameStateGet(hist[1],@other[0],stateSize);
  for i:=0 to stateSize-1 do Check(state[i],other[i]);
  WriteLn('Recurrent outputs and state, maximum difference ',worst);
  worst:=0;
  for i:=d to High(inputs) do inputs[i]:=Random-0.5;
  VkFrameBegin;
  VkFramePut(@inputs[0],0,Length(inputs));
  VkFrameOpB(25,[0,score,rp,d,e,k,picked],[],0,0,(e+32) div 32,(n+31) div 32,n);
  VkFrameOpB(26,[0,score,rp,d,e,k,picked],[],0,0,(n+63) div 64,1,n);
  got:=VkFrameGet(picked,n*(2*k+1));
  VkFrameSubmit;
  for t:=0 to n-1 do
  begin
    for i:=0 to e do
    begin
      logits[i]:=0;
      for j:=0 to d-1 do logits[i]:=logits[i]+router[i*d+j]*inputs[t*d+j];
    end;
    Check(logits[e],got[2*k]);
    for r:=0 to k-1 do
    begin
      idx:=0;
      for i:=1 to e-1 do if logits[i]>logits[idx] then idx:=i;
      if r=0 then mx:=logits[idx];
      Check(idx,got[r]);
      Check(exp(logits[idx]-mx),got[k+r]);
      logits[idx]:=-1e30;
    end;
    Inc(got,2*k+1);
  end;
  WriteLn('Router and ties passed, maximum difference ',worst);
  VkPrintProfile(n);
end.
