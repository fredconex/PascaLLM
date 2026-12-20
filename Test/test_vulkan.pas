program test_vulkan;
{$mode objfpc}{$H+}
uses {$IFDEF UNIX}cthreads,{$ENDIF} SysUtils, Math, Quant_Unit, Vulkan_Unit;
const d=2048; hc=4; w=d*hc; blk=2*w; inj=blk+d;
var data: array[0..inj+hc-1] of Single;
    weights: array[0..w-1] of Single;
    reference: array[0..2*w-1] of Single;
    msg: string;
    i,k,off: Integer;
    got: PSingle;
    err: Double;
    mat: array[0..256*8*34-1] of Byte;
    h,j: Integer;
    job: TVkExpJob;
    token: LongInt;
    outputRow: array[0..255] of Single;
begin
  VkDetailed := ParamStr(1) <> 'fast';
  if not VkStart(512,msg) then raise Exception.Create(msg);
  WriteLn(msg);
  if not VkFuse then raise Exception.Create('Enable QWEN_FUSE=1 for this test');
  if not VkFrameStart(Length(data),Length(data)) then Halt(2);
  for i:=0 to High(weights) do weights[i]:=1+0.25*Cos(i);
  off:=VkFrameParams(@weights[0],w);
  FillChar(mat,SizeOf(mat),1);
  for i:=0 to 256*8-1 do PWord(@mat[i*34])^:=$2000;
  h:=VkFrameMat(@mat[0],GT_Q8_0,256,256,8*34);
  if h<0 then Halt(7);
  if not VkFrameFinish then Halt(3);
  VkResetProfile;
  for k:=0 to 9 do
  begin
    for i:=0 to High(data) do data[i]:=Sin(i*0.003+k);
    VkFrameBegin;
    VkFramePut(@data[0],0,Length(data));
    VkFrameOp(3,[0,blk,inj,d,hc],0,0,w div 256);
    VkFrameOp(0,[0,w,off,d],1e-6,0,hc);
    got:=VkFrameGet(0,2*w);
    VkFrameSubmit;
    Move(got^,reference[0],SizeOf(reference));
    VkFrameBegin;
    VkFramePut(@data[0],0,Length(data));
    VkFrameOp(14,[0,w,off,d,blk,inj],1e-6,0,hc);
    got:=VkFrameGet(0,2*w);
    VkFrameSubmit;
    for i:=0 to High(reference) do
    begin
      if IsNan(got[i]) or IsNan(reference[i]) then Halt(4);
      err:=Max(err,Abs(got[i]-reference[i]));
    end;
    if Abs(got[w+17])<1e-8 then Halt(5);
  end;
  { Five independent projections. Compare grouped and separate barriers. }
  for k:=0 to 1 do
  begin
    VkFrameBegin;
    VkFramePut(@data[0],0,256);
    for i:=1 to 5 do VkFrameMul(h,0,i*256,1,(k=0) or (i=5));
    got:=VkFrameGet(256,1280);
    VkFrameSubmit;
    if k=0 then Move(got^,reference[0],1280*4)
    else if not CompareMem(got,@reference[0],1280*4) then Halt(8);
  end;
  if not VkExpertInit(256,256,64,16,100*1024*1024,msg,[]) then raise Exception.Create(msg);
  WriteLn(msg);
  token:=0;
  job.gate:=@mat[0]; job.up:=job.gate; job.down:=job.gate;
  job.gT:=GT_Q8_0; job.uT:=GT_Q8_0; job.dT:=GT_Q8_0;
  job.tokens:=@token; job.k:=1; job.res:=@outputRow[0];
  for k:=0 to 47 do
  begin
    VkExpertTick(1);
    for i:=0 to 15 do
    begin
      j:=(k*7+i*5) mod 64;
      VkExpertNote(j,1);
      VkExpertNoteDecode(j);
      if not VkExpertAdmit(j) and VkExpertCached(j) then Halt(9);
    end;
    job.key:=(k*13) mod 32;
    job.pin:=job.key=0;
    VkExpertsRun(@job,1,@data[0],Odd(k));
    VkExpertsFinish;
    if not VkExpertCached(job.key) or IsNan(outputRow[0]) or (outputRow[0]=0) then Halt(10);
  end;
  VkPrintProfile(10);
  WriteLn('Maximum absolute difference = ',err);
  if err>1e-5 then Halt(6);
end.
