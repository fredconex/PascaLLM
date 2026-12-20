procedure CudaExpertTest;
const D=512; F=256; N=11;
  typ: array[0..4] of Integer=(8,12,13,14,23);
  bytes: array[0..4] of Integer=(272,144,176,210,136);
  scale: array[0..4] of Word=($1000,$0900,$0900,$0100,$0100);
type
  TMat=array[0..D*F div 256*272-1] of Byte;
var
  mats:array of TMat;
  ups:array of TMat;
  jobs:array[0..4] of TCudaExpert;
  inp,sums,refsum:array[0..D*N-1] of Single;
  indices:array[0..4,0..N-1] of LongInt;
  coeff:array[0..4,0..N-1] of Single;
  h:array[0..F-1] of Single;
  i,j,k,t,b,pass,m,ix:Integer;
  a,v,err,mx,peak:Double;
  msg:string;
function Project(codec,row,width:Integer; x:PSingle; useUp:Boolean=False):Double;
var tmp:array[0..D-1] of Single; z:Integer;
begin
  if useUp then DequantizeRow(typ[codec],@ups[codec][row*(width div 256)*bytes[codec]],@tmp[0],width)
  else DequantizeRow(typ[codec],@mats[codec][row*(width div 256)*bytes[codec]],@tmp[0],width);
  Result:=0;
  for z:=0 to width-1 do Result:=Result+tmp[z]*x[z];
end;
begin
  InitThreads(3);
  SetLength(mats,5);
  if not GpuStart(512,msg) then begin WriteLn(msg);Halt(1);end;
  if not CudaMoEInit(D,F,1,5,N,5,msg) then begin WriteLn(msg);Halt(2);end;
  WriteLn(msg);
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
  ups:=Copy(mats,0,5);
  for i:=0 to 4 do
    for j:=0 to D*F div 256-1 do
      ups[i][j*bytes[i]+23]:=ups[i][j*bytes[i]+23] xor $AD;
  for pass:=0 to 2 do
  begin
    if pass=2 then m:=1 else m:=N;
    for t:=0 to High(inp) do inp[t]:=Random-0.5;
    FillChar(refsum,SizeOf(refsum),0);
    for i:=0 to 4 do with jobs[i] do
    begin
      gate:=@mats[i,0]; up:=@ups[(i+1) mod 5,0]; down:=@mats[(i+3) mod 5,0];
      gt:=typ[i]; ut:=typ[(i+1) mod 5]; dt:=typ[(i+3) mod 5];
      key:=i; tokens:=@indices[i,0];weights:=@coeff[i,0];count:=0;
      for t:=0 to m-1 do
      begin
        if (m>1) and ((t+i) mod 4=0) then Continue;
        tokens[count]:=t;weights[count]:=0.1+Random*0.2;
        for j:=0 to F-1 do
        begin
          a:=Project(i,j,D,@inp[t*D]);v:=Project((i+1) mod 5,j,D,@inp[t*D],True);
          h[j]:=a/(1+Exp(-a))*v;
        end;
        for j:=0 to D-1 do
        begin
          ix:=t*D+j;
          refsum[ix]:=refsum[ix]+weights[count]*Project((i+3) mod 5,j,F,@h[0]);
        end;
        Inc(count);
      end;
    end;
    if not CudaMoEBegin(jobs,@inp[0],m) then Halt(3);
    if not CudaMoEFinish(@sums[0],m) then Halt(4);
    mx:=0;peak:=0;
    for t:=0 to m*D-1 do
    begin
      err:=Abs(sums[t]-refsum[t]);
      if IsNan(err) or IsInfinite(err) then Halt(5);
      mx:=Max(mx,err);peak:=Max(peak,Abs(refsum[t]));
    end;
    WriteLn('Pass ',pass,' max absolute error ',mx,' reference peak ',peak);
    if (peak<=0) or (mx>0.008*peak) or ((pass=2) and (mx>0.0001*peak)) then Halt(6);
  end;
  WriteLn(GpuSummary);
  DoneThreads;
  WriteLn('CUDA expert checks passed');
end;
