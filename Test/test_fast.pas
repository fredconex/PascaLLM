program test_fast;
{$mode objfpc}{$H+}
uses {$IFDEF UNIX}cthreads,{$ENDIF} SysUtils,Math,Quant_Unit,Vulkan_Unit;
const
  D=2048; R=64; HD=256; NH=4; NK=2; L=2311; KV=L*HD*NK;
  sel=2*NH*HD; ctx=sel+256; scratch=ctx+NH*HD;
  typ:array[0..2] of Integer=(GT_Q8_0,GT_BF16,GT_F16);
var
  raw: array[0..2,0..D*R*2-1] of Byte;
  input:array[0..2*KV-1] of Single;
  h,rb:array[0..2] of Integer;
  ref:array[0..NH*HD-1] of Single;
  row:array[0..D-1] of Single;
  got:PSingle;
  i,j,k,t,off,pos,hist:Integer;
  err,diff,y:Double;
  msg:string;
procedure Check(a,b:Double);
begin
  diff:=Abs(a-b);
  if IsNan(diff) or (diff>0.00005*(1+Abs(b))) then
    raise Exception.CreateFmt('Mismatch %g vs %g',[a,b]);
  err:=Max(err,diff);
end;
begin
  VkDetailed:=ParamStr(1)<>'fast';
  if not VkStart(512,msg) then raise Exception.Create(msg);
  if not VkFrameStart(Length(input),Length(input)) or not VkFrameKvInit(4*KV) then Halt(1);
  RandSeed:=123;
  for k:=0 to 2 do
  begin
    rb[k]:=2*D;
    if k=0 then rb[k]:=D div 32*34;
    for i:=0 to R*rb[k]-1 do raw[k,i]:=Random(256);
    if k=0 then
      for i:=0 to R*D div 32-1 do PWord(@raw[k,i*34])^:=$1000
    else
      for i:=0 to R*D-1 do
        if k=1 then PWord(@raw[k,2*i])^:=$3A00+Random(512)
        else PWord(@raw[k,2*i])^:=$1000+Random(1024);
    h[k]:=VkFrameMat(@raw[k,0],typ[k],D,R,rb[k]);
    if h[k]<0 then Halt(2);
  end;
  for i:=0 to HD-1 do row[i]:=1;
  off:=VkFrameParams(@row[0],HD);
  for i:=0 to D-1 do row[i]:=1;
  VkFrameParams(@row[0],D);
  hist:=VkFrameStateAlloc(HD div 2);
  if VkRow9 and (GetEnvironmentVariable('QWEN_PAIR9')<>'0') and not VkPairRegister(h[0],@raw[0,0],D,R,rb[0]) then Halt(11);
  if not VkFrameFinish then Halt(3);
  VkResetProfile;
  for t:=0 to 4 do
    for k:=0 to 2 do
    begin
      for i:=0 to D-1 do input[i]:=Random-0.5;
      VkFrameBegin(k);
      VkFramePut(@input[0],0,D);
      VkFrameMul(h[k],0,D);
      got:=VkFrameGet(D,R);
      VkFrameSubmit;
      for i:=0 to R-1 do
      begin
        DequantizeRow(typ[k],@raw[k,i*rb[k]],@row[0],D);
        y:=0;
        for j:=0 to D-1 do y:=y+row[j]*input[j];
        Check(got[i],y);
      end;
    end;
  if VkRow9 and (GetEnvironmentVariable('QWEN_PAIR9')<>'0') then
  begin
    for t:=0 to 2 do
    begin
      for i:=0 to D-1 do input[i]:=Random-0.5;
      VkFrameBegin(4);
      VkFramePut(@input[0],0,D);
      VkPairMul(h[0],0,D,D+R+8);
      got:=VkFrameGet(D,2*R+8);
      VkFrameSubmit;
      for i:=0 to R-1 do
      begin
        DequantizeRow(typ[0],@raw[0,i*rb[0]],@row[0],D);
        y:=0;
        for j:=0 to D-1 do y:=y+row[j]*input[j];
        Check(got[i],y); Check(got[R+8+i],y);
      end;
    end;
    WriteLn('Paired projection and replay passed');
  end;
  if VkFuse then
  begin
    y:=0;
    for i:=0 to D-1 do
    begin
      input[i]:=Random-0.5; input[D+i]:=Random-0.5;
      row[i]:=input[i]+0.5*input[D+i]; y:=y+Sqr(row[i]);
    end;
    input[2*D]:=0.5;
    VkFrameBegin;
    VkFramePut(@input[0],0,2*D+1);
    VkFrameOp(14,[0,3*D,off+HD,D,D,2*D],1e-6,0,1);
    got:=VkFrameGet(3*D,D);
    VkFrameSubmit;
    for i:=0 to D-1 do Check(got[i],row[i]/Sqrt(y/D+1e-6));
    WriteLn('Residual RMSNorm passed');
  end;
  WriteLn('Matvec with changing inputs, max absolute error ',err);
  err:=0;
  FillChar(ref,SizeOf(ref),0);
  for t:=0 to 7 do
  begin
    if t=4 then
    begin
      FillChar(ref,SizeOf(ref),0);
      VkFrameStateSet(hist,@ref[0],HD div 2);
    end;
    for i:=0 to HD div 2-1 do input[i]:=Random-0.5;
    VkFrameBegin(7);
    VkFramePut(@input[0],0,HD div 2);
    VkFrameOp(4,[0,HD,off,HD div 2,2,hist],0,0,1);
    got:=VkFrameGet(HD,HD div 2);
    VkFrameSubmit;
    for i:=0 to HD div 2-1 do
    begin
      y:=input[i]+ref[i];
      Check(got[i],y/(1+Exp(-y)));
      ref[i]:=input[i];
    end;
  end;
  WriteLn('Convolution history and reset, max absolute error ',err);
  err:=0;
  if VkSplit then
  begin
    for i:=0 to High(input) do input[i]:=Random*2-1;
    VkFrameBegin;
    VkFramePut(@input[0],0,2*KV);
    { Run only the KV-writing workgroups. }
    VkFrameOpB(8,[0,0,KV,off,off,0,HD,0,0,NK,0,KV div 2,0],[0,NK*HD,NK*HD],1e-6,0,NK,L,L);
    VkFrameSubmit;
    for i:=0 to 255 do input[sel+i]:=i+i div 8;
    for t:=0 to 2 do
    begin
      case t of
        0: pos:=511;
        1: pos:=2047;
        else pos:=L-1;
      end;
      VkFrameBegin;
      VkFramePut(@input[0],0,ctx);
      VkFrameOp(13,[0,ctx,sel,0,KV div 2,HD,NH,NK,256,8,pos],0,1/Sqrt(HD),NH);
      got:=VkFrameGet(ctx,NH*HD);
      VkFrameSubmit;
      Move(got^,ref[0],SizeOf(ref));
      VkFrameBegin;
      VkFramePut(@input[0],0,ctx);
      VkFrameOp(15,[0,ctx,sel,0,KV div 2,HD,NH,NK,256,8,pos,scratch],0,1/Sqrt(HD),NH*8);
      VkFrameOp(16,[0,ctx,0,0,0,HD,0,0,0,0,0,scratch],0,0,NH);
      got:=VkFrameGet(ctx,NH*HD);
      VkFrameSubmit;
      for i:=0 to High(ref) do Check(got[i],ref[i]);
    end;
    WriteLn('Split attention vs original, max absolute error ',err);
  end;
  VkPrintProfile(1);
end.
