{ Checks the GPU expert path against the CPU decoders for every supported quantization type.
  fpc -Mobjfpc -Sh -FuVulkan -FuCUDA -Fi. -FiVulkan Test/vkncgpu.pas }
program vkncgpu;
{$mode objfpc}{$H+}
uses
  {$IFDEF UNIX} cthreads, {$ENDIF}
  SysUtils, Math, Quant_Unit, Threads_Unit, Qwen_Cuda_Backend, Vulkan_Unit;

const
  Lat = 256; Ff = 512; NK = 4; NE = 8; M = 40;

function RandBlocks(t, nBlocks: Integer): PByte;
var
  bb, i, b, o: Integer;
  h: Word;
begin
  bb := BlockBytes(t);
  GetMem(Result, nBlocks * bb);
  for i := 0 to nBlocks * bb - 1 do Result[i] := Random(256);
  for b := 0 to nBlocks - 1 do
  begin
    h := $2c00 + Random($300);
    case t of
      GT_Q8_0, GT_IQ3_XXS, GT_IQ3_S, GT_IQ2_S, GT_IQ4_XS: PWord(Result + b * bb)^ := h;
      GT_Q4_K, GT_Q5_K: begin PWord(Result + b * bb)^ := h; PWord(Result + b * bb + 2)^ := h; end;
      GT_Q6_K: PWord(Result + b * bb + 208)^ := h;
      GT_Q2_K: begin PWord(Result + b * bb + 80)^ := h; PWord(Result + b * bb + 82)^ := h; end;
      GT_Q3_K: PWord(Result + b * bb + 108)^ := h;
      GT_MXFP4: Result[b * bb] := 118 + Random(6);
    end;
  end;
end;

procedure RefMatVec(t: Integer; w: PByte; rows, cols: Integer; x: PSingle; y: PDouble);
var
  r, k: Integer;
  row: array of Single;
  rb: Integer;
  s: Double;
begin
  SetLength(row, cols);
  rb := cols div BlockElems(t) * BlockBytes(t);
  for r := 0 to rows - 1 do
  begin
    DequantizeRow(t, w + r * rb, @row[0], cols);
    s := 0;
    for k := 0 to cols - 1 do s := s + row[k] * x[k];
    y[r] := s;
  end;
end;

function Act(x: Double): Double;
var tt: Double;
begin
  tt := 16 * Tanh(x / 16);
  if tt < 0 then tt := 0;
  Result := tt * tt;
end;

function RunPair(upT, downT: Integer): Double;
var
  up, dn: array[0..NE - 1] of PByte;
  jobs: array of TVkNcJob;
  nTok: array[0..NE - 1] of Integer;
  tokL: array[0..NE - 1] of array of Integer;
  wtL: array[0..NE - 1] of array of Single;
  sel: array of array of Integer;
  x, acc: array of Single;
  ref: array of Double;
  e, t, j, c, r: Integer;
  used: array[0..NE - 1] of Boolean;
  w: Single;
  mid: array of Double;
  y: array of Double;
  xs: array of Single;
  num, den, d: Double;
  midf: array of Single;
begin
  for e := 0 to NE - 1 do
  begin
    up[e] := RandBlocks(upT, Ff * Lat div BlockElems(upT));
    dn[e] := RandBlocks(downT, Lat * Ff div BlockElems(downT));
    nTok[e] := 0;
    SetLength(tokL[e], M); SetLength(wtL[e], M);
  end;
  SetLength(x, M * Lat);
  for t := 0 to M * Lat - 1 do x[t] := Random * 2 - 1;
  SetLength(ref, M * Lat);
  FillChar(ref[0], M * Lat * 8, 0);
  SetLength(mid, Ff); SetLength(y, Lat); SetLength(midf, Ff);
  for t := 0 to M - 1 do
  begin
    FillChar(used, SizeOf(used), 0);
    for j := 0 to NK - 1 do
    begin
      repeat e := Random(NE) until not used[e];
      used[e] := True;
      w := (Random(100) + 1) / 100;
      tokL[e][nTok[e]] := t; wtL[e][nTok[e]] := w; Inc(nTok[e]);
      RefMatVec(upT, up[e], Ff, Lat, @x[t * Lat], @mid[0]);
      for r := 0 to Ff - 1 do midf[r] := Act(mid[r]);
      RefMatVec(downT, dn[e], Lat, Ff, @midf[0], @y[0]);
      for r := 0 to Lat - 1 do ref[t * Lat + r] := ref[t * Lat + r] + w * y[r];
    end;
  end;
  SetLength(jobs, 0);
  for e := 0 to NE - 1 do
    if nTok[e] > 0 then
    begin
      SetLength(jobs, Length(jobs) + 1);
      with jobs[High(jobs)] do
      begin
        upData := up[e]; downData := dn[e]; cnt := nTok[e];
        toks := @tokL[e][0]; wts := @wtL[e][0];
      end;
    end;
  SetLength(acc, M * Lat);
  if not VkNcRun(upT, downT, @jobs[0], Length(jobs), M, @x[0], Lat, @acc[0]) then
  begin
    WriteLn('  VkNcRun failed');
    Exit(1e9);
  end;
  num := 0; den := 0;
  for t := 0 to M * Lat - 1 do
  begin
    d := acc[t] - ref[t];
    num := num + d * d;
    den := den + ref[t] * ref[t];
  end;
  Result := Sqrt(num / Max(den, 1e-30));
  for e := 0 to NE - 1 do begin FreeMem(up[e]); FreeMem(dn[e]); end;
end;

const
  Types: array[0..10] of Integer = (GT_Q8_0, GT_Q4_K, GT_Q5_K, GT_Q6_K, GT_IQ4_XS, GT_Q2_K, GT_Q3_K,
    GT_IQ3_XXS, GT_IQ3_S, GT_IQ2_S, GT_MXFP4);
var
  msg: string;
  i: Integer;
  err: Double;
  bad: Boolean;
begin
  RandSeed := 7;
  if not VkStart(0, msg) then begin WriteLn('Vulkan: ', msg); Halt(2); end;
  WriteLn(msg);
  if not VkNcInit(256, Lat, Ff, NK, msg) then begin WriteLn(msg); Halt(2); end;
  WriteLn(msg);
  bad := False;
  for i := 0 to High(Types) do
  begin
    err := RunPair(Types[i], Types[(i + 3) mod 11]);
    WriteLn(Format('up %-8s down %-8s  relative RMS error %.3e', [TypeName(Types[i]), TypeName(Types[(i + 3) mod 11]), err]));
    if err > 2e-3 then bad := True;
  end;
  if bad then begin WriteLn('FAILED'); Halt(1); end;
  WriteLn('all types match');
end.
