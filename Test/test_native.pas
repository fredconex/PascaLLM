program test_native;
{$mode objfpc}{$H+}
uses {$IFDEF UNIX}cthreads,{$ENDIF} SysUtils,Math,Vulkan_Unit,Quant_Unit;
const
  {$IFDEF MODEL_SHAPE}
  D=2048; F=512; MaxKey=8; LastIter=1;
  {$ELSE}
  D=512; F=256; MaxKey=499; LastIter=6;
  {$ENDIF}
  N=17;
  typ: array[0..4] of Integer=(8,12,13,14,23);
  bytes: array[0..4] of Integer=(272,144,176,210,136);
  scale: array[0..4] of Word=($1000,$0900,$0900,$0100,$0100);
type
  TMat=array[0..D*F div 256*272-1] of Byte;
var
  mats:array[0..4] of TMat;
  ups:array[0..4] of TMat;
  layouts:array[0..MaxKey] of TExpertLayout;
  jobs:array[0..99] of TVkExpJob;
  sums,refsum:array[0..D*N-1] of Single;
  coeff:array[0..99,0..N-1] of Single;
  inp:array[0..D*N-1] of Single;
  outputs:array[0..99,0..D*N-1] of Single;
  indices:array[0..N-1] of LongInt;
  g,u,h:array[0..F-1] of Single;
  mix:array[0..8] of Single;
  baseline:array[0..D-1] of Single;
  tmpJob:TVkExpJob;
  q,norm:Integer;
  linked:PSingle;
  rms:Double;
  msg:string;
  i,j,k,t,b,iter,count,a1,a2,a3:Integer;
  diff,worst,expected,peak:Double;
function Project(codec,row,width:Integer; x:PSingle; useUp:Boolean=False):Double;
var tmp:array[0..D-1] of Single; z:Integer;
begin
  if useUp then DequantizeRow(typ[codec],@ups[codec][row*(width div 256)*bytes[codec]],@tmp[0],width)
  else DequantizeRow(typ[codec],@mats[codec][row*(width div 256)*bytes[codec]],@tmp[0],width);
  Result:=0;
  for z:=0 to width-1 do Result:=Result+tmp[z]*x[z];
end;
begin
  VkDetailed:=ParamStr(1)<>'fast';
  if not VkStart(512,msg) then raise Exception.Create(msg);
  RandSeed:=222;
  for i:=0 to 4 do
  begin
    for j:=0 to High(TMat) do mats[i][j]:=Random(256);
    for j:=0 to D*F div 256-1 do
    begin
      b:=j*bytes[i];
      case i of
        0: for k:=0 to 7 do PWord(@mats[i][b+34*k])^:=scale[i];
        1,2: begin PWord(@mats[i][b])^:=scale[i]; PWord(@mats[i][b+2])^:=$1300; end;
        3: PWord(@mats[i][b+208])^:=scale[i];
        4: PWord(@mats[i][b])^:=scale[i];
      end;
    end;
  end;
  ups:=mats;
  for i:=0 to 4 do
    for j:=0 to D*F div 256-1 do
      ups[i][j*bytes[i]+23]:=ups[i][j*bytes[i]+23] xor $AD;
  for i:=0 to High(layouts) do with layouts[i] do
  begin
    g:=typ[i mod 5]; if i<8 then u:=g else u:=typ[(i+1) mod 5]; down:=typ[(i+3) mod 5];
    shared:=i=0;
  end;
  if not VkFrameStart(2*N*D,N*D) then Halt(10);
  for i:=0 to D-1 do baseline[i]:=1;
  norm:=VkFrameParams(@baseline[0],D);
  if not VkFrameFinish then Halt(11);
  if not VkExpertInit(D,F,Length(layouts),128,205*1048576,msg,layouts) then raise Exception.Create(msg);
  WriteLn(msg);
  if Pos('native GGUF',msg)=0 then Halt(2);
  if (GetEnvironmentVariable('QWEN_GROUPED')<>'0') and (Pos('grouped decode',msg)=0) then Halt(6);
  for i:=0 to High(inp) do inp[i]:=Random-0.5;
  for i:=0 to N-1 do indices[i]:=i;
  VkResetProfile;
  for iter:=0 to LastIter do
  begin
    if iter=0 then count:=9 else if iter=1 then count:=5 else count:=100;
    VkExpertTick(1);
    for i:=0 to count-1 do with jobs[i] do
    begin
      key:=i+Max(0,iter-2)*100;
      pin:=key=0;
      VkExpertNote(key,1);
      VkExpertNoteDecode(key);
      if VkExpertCached(key) and not VkExpertAdmit(key) then Halt(3);
      gT:=layouts[key].g; uT:=layouts[key].u; dT:=layouts[key].down;
      gate:=@mats[i mod 5][0]; if key<8 then up:=@ups[i mod 5][0] else up:=@ups[(i+1) mod 5][0]; down:=@mats[(i+3) mod 5][0];
      tokens:=@indices[0]; k:=1;
      if iter=1 then k:=N;
      if iter=0 then tokens:=@indices[i];
      res:=@outputs[i,0];
    end;
    VkExpertsRun(@jobs[0],count,@inp[0],iter=0);
    VkExpertsFinish;
    for i:=0 to count-1 do
    begin
      a1:=i mod 5; if jobs[i].key<8 then a2:=i mod 5 else a2:=(i+1) mod 5; a3:=(i+3) mod 5;
      for t:=0 to jobs[i].k-1 do
      begin
        for j:=0 to F-1 do
        begin
          g[j]:=Project(a1,j,D,@inp[jobs[i].tokens[t]*D]);
          u[j]:=Project(a2,j,D,@inp[jobs[i].tokens[t]*D],True);
          h[j]:=g[j]/(1+Exp(-g[j]))*u[j];
        end;
        for j:=0 to D-1 do
        begin
          expected:=Project(a3,j,F,@h[0]);
          diff:=Abs(outputs[i,t*D+j]-expected);
          peak:=Max(peak,Abs(expected));
          worst:=Max(worst,diff);
          if IsNan(diff) or (diff>0.00002*(1+Abs(expected))) then
          begin
            WriteLn('Mismatch ',iter,' ',i,' ',t,' ',j,' expected ',expected,' got ',outputs[i,t*D+j]);
            Halt(4);
          end;
        end;
      end;
    end;
    if (iter=1) and VkPromptOn then
    begin
      for q:=0 to 1 do
      begin
        count:=8+q;
        FillChar(refsum,SizeOf(refsum),0);
        for i:=0 to count-1 do with jobs[i] do
        begin
          res:=@outputs[i,0]; k:=N;
          if i=1 then k:=9;
          if i=2 then k:=16;
          tokens:=@indices[0];
          weights:=@coeff[i,0];
          for j:=0 to k-1 do coeff[i,j]:=(j+i+1)/100;
        end;
        VkExpertsRun(@jobs[0],count,@inp[0]);
        VkExpertsFinish;
        for i:=0 to count-1 do for j:=0 to jobs[i].k-1 do
          for t:=0 to D-1 do refsum[j*D+t]:=refsum[j*D+t]+outputs[i,j*D+t]*coeff[i,j];
        if q=0 then
        begin
          VkFrameBegin;
          VkFramePut(@inp[0],0,N*D);
          VkFrameSubmit;
          VkExpertsRun(@jobs[0],count,@inp[0],False,N,@sums[0],0,N*D);
          VkExpertsFinish;
          VkFrameBegin;
          linked:=VkFrameGet(N*D,N*D);
          VkFrameSubmit;
          VkReadFrame(linked,@sums[0],N*D*4);
        end
        else
        begin
          VkExpertsRun(@jobs[0],count,@inp[0],False,N,@sums[0]);
          VkExpertsFinish;
        end;
        diff:=0;
        for i:=0 to High(sums) do
        begin
          if IsNan(sums[i]) or (Abs(sums[i]-refsum[i])>0.00003*(1+Abs(refsum[i]))) then
          begin WriteLn('Mismatch at ',i,' got ',sums[i],' expected ',refsum[i]); Halt(21); end;
          diff:=Max(diff,Abs(sums[i]-refsum[i]));
        end;
        WriteLn('Prompt comparison passed, jobs ',count,' max error ',diff);
      end;
    end;
    if (iter=0) and (Pos('expert plans',msg)>0) then
    begin
      for i:=0 to 8 do jobs[i].tokens:=@indices[0];
      for q:=0 to 2 do
      begin
        for i:=0 to 8 do mix[i]:=Random*0.2;
        tmpJob:=jobs[0]; jobs[0]:=jobs[5]; jobs[5]:=tmpJob;
        VkExpertsRun(@jobs[0],9,@inp[q*D],True);
        VkExpertsFinish;
        for j:=0 to D-1 do
        begin
          baseline[j]:=0;
          for i:=0 to 8 do baseline[j]:=baseline[j]+mix[i]*jobs[i].res[j];
        end;
        if not VkTryExpertPlan(@jobs[0],9,@inp[q*D],@mix[0]) then Halt(7);
        VkExpertsFinish;
        for j:=0 to D-1 do
          if IsNan(jobs[0].res[j]) or (Abs(jobs[0].res[j]-baseline[j])>1e-5*(1+Abs(baseline[j]))) then Halt(8);
        if VkLinkExperts then
        begin
          if not VkTryExpertPlan(@jobs[0],9,@inp[q*D],@mix[0],D) then Halt(12);
          VkFrameBegin(1);
          VkFramePut(@inp[0],D,D);
          VkFrameOp(0,[D,0,norm,D],1e-6,0,1);
          linked:=VkFrameGet(0,D);
          VkFrameSubmit;
          rms:=0;
          for j:=0 to D-1 do rms:=rms+Sqr(baseline[j]);
          rms:=Sqrt(rms/D+1e-6);
          for j:=0 to D-1 do
            if IsNan(linked[j]) or (Abs(linked[j]-baseline[j]/rms)>1e-5*(1+Abs(linked[j]))) then Halt(13);
          { Same layer id with an ordinary host upload, not a linked frame. }
          VkFrameBegin(1);
          VkFramePut(@baseline[0],D,D);
          VkFrameOp(0,[D,0,norm,D],1e-6,0,1);
          linked:=VkFrameGet(0,D);
          VkFrameSubmit;
          for j:=0 to D-1 do
            if IsNan(linked[j]) or (Abs(linked[j]-baseline[j]/rms)>1e-5*(1+Abs(linked[j]))) then Halt(14);
        end;
      end;
      if VkLinkExperts then
      begin
        for q:=0 to 2 do
        begin
          for i:=0 to 7 do mix[i]:=0.03*(i+1);
          VkExpertsRun(@jobs[0],8,@inp[q*D],True);
          VkExpertsFinish;
          for j:=0 to D-1 do
          begin
            baseline[j]:=inp[j];
            for i:=0 to 7 do baseline[j]:=baseline[j]+mix[i]*jobs[i].res[j];
          end;
          if not VkTryExpertPlan(@jobs[0],8,@inp[q*D],@mix[0],D,True) then Halt(24);
          VkStageSubtotal(@inp[0]);
          VkFrameBegin;
          VkFramePut(@inp[0],D,D);
          linked:=VkFrameGet(D,D);
          VkFrameSubmit;
          for j:=0 to D-1 do
            if IsNan(linked[j]) or (Abs(linked[j]-baseline[j])>1e-5*(1+Abs(baseline[j]))) then Halt(25);
        end;
        WriteLn('Mixed CPU/GPU link passed');
      end;
      WriteLn('Weighted mixed-format plan passed');
    end;
    if not VkExpertCached(0) then Halt(5);
    WriteLn('Pass ',iter,' max diff ',worst,' peak ',peak);
  end;
  VkPrintProfile(1);
end.
