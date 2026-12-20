program test_recurrent;
{$mode objfpc}{$H+}
uses {$IFDEF UNIX}cthreads,{$ENDIF} SysUtils,Math,Vulkan_Unit;
const kd=128; vd=128; nk=2; nv=4; size=nv*vd; stateSize=kd*size;
  ab=2*kd*nk+size; z=ab+2*nv; outputOff=z+size;
var
  params:array[0..2*nv+vd-1] of Single;
  x:array[0..outputOff-1] of Single;
  reference:array[0..size-1] of Single;
  state,other:array[0..stateSize-1] of Single;
  hist:array[0..1] of Integer;
  t,i,k,par:Integer;
  msg:string;
  got:PSingle;
  worst:Double;
procedure Check(a,b:Single);
begin
  if IsNan(a) or IsNan(b) or (Abs(a-b)>0.00005*(1+Abs(a))) then
    raise Exception.CreateFmt('Mismatch %g vs %g',[a,b]);
  worst:=Max(worst,Abs(a-b));
end;
begin
  VkDetailed:=True;
  if not VkStart(512,msg) then raise Exception.Create(msg);
  if not VkRecFast then Halt(2);
  if not VkFrameStart(outputOff+size,outputOff) then Halt(3);
  RandSeed:=91;
  for i:=0 to High(params) do params[i]:=0.5+Random;
  for i:=0 to nv-1 do params[i]:=-params[i];
  par:=VkFrameParams(@params[0],Length(params));
  for k:=0 to 1 do hist[k]:=VkFrameStateAlloc(stateSize);
  if not VkFrameFinish then Halt(4);
  VkResetProfile;
  for t:=1 to 16 do
  begin
    for i:=0 to High(x) do x[i]:=Random-0.5;
    for i:=0 to 2*kd*nk-1 do x[i]:=x[i]*0.25;
    for k:=0 to 1 do
    begin
      VkFrameBegin(k);
      VkFramePut(@x[0],0,Length(x));
      if k=0 then VkFrameOp(6,[0,ab,z,outputOff,nv,kd,vd,nk,hist[k],par,0],1e-6,0,nv)
      else
      begin
        VkFrameOpB(17,[0,ab,z,outputOff,nv,kd,vd,nk,hist[k],par,0],[],1e-6,0,vd div 32,nv,1);
        VkFrameOp(18,[0,ab,z,outputOff,nv,kd,vd,nk,hist[k],par,0],1e-6,0,nv);
      end;
      got:=VkFrameGet(outputOff,size);
      VkFrameSubmit;
      if k=0 then Move(got^,reference[0],SizeOf(reference))
      else for i:=0 to size-1 do Check(reference[i],got[i]);
    end;
  end;
  VkFrameStateGet(hist[0],@state[0],stateSize);
  VkFrameStateGet(hist[1],@other[0],stateSize);
  for i:=0 to stateSize-1 do Check(state[i],other[i]);
  WriteLn('Recurrent outputs and state, maximum difference ',worst);
  VkPrintProfile(16);
end.
