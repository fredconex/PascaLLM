program test_cpu;
{$mode objfpc}{$H+}
uses {$IFDEF UNIX}cthreads,{$ENDIF} SysUtils, Math, Tensor_Unit, Quant_Unit, Threads_Unit;
const rows=512; repeats=48;
var
  data:array of Byte;
  x:array[0..2047] of Single;
  a,b:array[0..rows-1] of Single;
  batch:TBatch;
  mat:TMatrix;
  typ,n,i,j,t,bs:Integer;
  start,elapsed:Int64;
  diff,worst:Double;
begin
  RandSeed:=144;
  for typ in [GT_Q5_K,GT_IQ4_XS] do
  for t:=0 to 2 do
  begin
    n:=256 shl t;
    if t=2 then n:=2048;
    bs:=BlockBytes(typ);
    SetLength(data,rows*(n div 256)*bs);
    for i:=0 to High(data) do data[i]:=Random(256);
    for i:=0 to Length(data) div bs-1 do
    begin
      PWord(@data[i*bs])^:=$0800+Random(4096);
      if typ=GT_Q5_K then PWord(@data[i*bs+2])^:=$1000+Random(4096);
    end;
    for j:=0 to n-1 do x[j]:=Random-0.5;
    PrepareBatch(batch,@x[0],1,n);
    mat:=Matrix(@data[0],typ,n,rows);
    FastCpu:=False;
    start:=NowUs;
    for i:=1 to repeats do MulRows(mat,batch,[@a[0]],0,rows);
    elapsed:=NowUs-start;
    FastCpu:=True;
    start:=NowUs;
    for i:=1 to repeats do MulRows(mat,batch,[@b[0]],0,rows);
    WriteLn(TypeName(typ),' ',n,' reference us ',elapsed,' direct us ',NowUs-start);
    worst:=0;
    for i:=0 to rows-1 do
    begin
      diff:=Abs(a[i]-b[i]);
      worst:=Max(worst,diff);
      if IsNan(diff) or (diff>0.00005*(1+Abs(a[i]))) then
      begin
        WriteLn('Mismatch ',i,' ',a[i],' ',b[i]); Halt(1);
      end;
    end;
    WriteLn('max abs diff ',worst);
  end;
end.
