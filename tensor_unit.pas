{ Weight matrices (kept quantized, usually memory mapped) and the
  matrix-times-batch-of-vectors operation used by every layer. }
unit Tensor_Unit;

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}
{$POINTERMATH ON}

interface

uses
  SysUtils, Quant_Unit, Threads_Unit, Qwen_Cuda_Backend, Vulkan_Unit;

type
  TSingleArray = array of Single;

  { rows x cols, row major: the layout of a GGUF tensor [cols, rows] }
  TMatrix = record
    data: PByte;
    qtype: Integer;
    cols, rows: NativeInt;
    rowBytes: NativeInt;
  end;

  { One or two matrices reading the same input, outputs concatenated by row. }
  TLinear = record
    parts: array of TMatrix;
    cols, rows: NativeInt;
  end;

  { A batch of input vectors, quantized once and shared by many matrices. }
  TBatch = record
    n, cols: NativeInt;
    id: Int64;                 // names the contents (see PrepareBatch)
    x: array of PSingle;       // float view of each vector
    q: array of PActChunk;     // quantized view of each vector
    store: array of TActChunk;
  end;

var FastCpu: Boolean;

function Matrix(data: PByte; qtype: Integer; cols, rows: NativeInt): TMatrix;
function SubRows(const m: TMatrix; first, count: NativeInt): TMatrix;
procedure AddPart(var l: TLinear; const m: TMatrix);

{ Make room for n vectors of length cols without filling them (call from the main thread
  before a parallel step that will PrepareBatch into b). }
procedure ReserveBatch(var b: TBatch; n, cols: NativeInt);
{ Quantize n vectors of length cols stored back to back at x. }
procedure PrepareBatch(var b: TBatch; x: PSingle; n, cols: NativeInt);
{ A batch made of some vectors of another one (no copy). }
procedure PickBatch(var b: TBatch; const src: TBatch; const idx: array of Integer; count: Integer);

{ Serial: y[i][r] := row r of m dotted with vector i, for r in [first, limit). }
procedure MulRows(const m: TMatrix; const b: TBatch; const y: array of PSingle;
  first, limit: NativeInt);
{ Threaded: out[i * stride + r] for every vector i and row r. }
procedure MatMul(const l: TLinear; const b: TBatch; outp: PSingle; stride: NativeInt);
{ Same result as MatMul but never spawns work, for use inside a parallel job. }
procedure MatMulSerial(const l: TLinear; const b: TBatch; outp: PSingle; stride: NativeInt);

procedure RowToFloat(const m: TMatrix; row: NativeInt; dst: PSingle);

implementation

const
  MAXVEC = 64;

var
  BatchSerial: Int64 = 0;   // vectors sharing one decode of the weights

function Matrix(data: PByte; qtype: Integer; cols, rows: NativeInt): TMatrix;
begin
  if not IsSupportedType(qtype) then
    raise Exception.Create('Unsupported tensor type ' + TypeName(qtype));
  if cols mod BlockElems(qtype) <> 0 then
    raise Exception.CreateFmt('Row length %d does not fit %s blocks', [cols, TypeName(qtype)]);
  Result.data := data;
  Result.qtype := qtype;
  Result.cols := cols;
  Result.rows := rows;
  Result.rowBytes := cols div BlockElems(qtype) * BlockBytes(qtype);
end;

function SubRows(const m: TMatrix; first, count: NativeInt): TMatrix;
begin
  Result := m;
  Result.data := m.data + first * m.rowBytes;
  Result.rows := count;
end;

procedure AddPart(var l: TLinear; const m: TMatrix);
begin
  if (Length(l.parts) > 0) and (l.cols <> m.cols) then
    raise Exception.Create('Merged matrices differ in row length');
  SetLength(l.parts, Length(l.parts) + 1);
  l.parts[High(l.parts)] := m;
  l.cols := m.cols;
  Inc(l.rows, m.rows);
end;

procedure ReserveBatch(var b: TBatch; n, cols: NativeInt);
var
  chunks: NativeInt;
begin
  chunks := (cols + CHUNK - 1) div CHUNK;
  if Length(b.x) < n then
  begin
    SetLength(b.x, n);
    SetLength(b.q, n);
  end;
  if Length(b.store) < n * chunks then SetLength(b.store, n * chunks);
end;

procedure PrepareBatch(var b: TBatch; x: PSingle; n, cols: NativeInt);
var
  i, chunks: NativeInt;

  procedure Quantize(first, limit: NativeInt);
  var
    j: NativeInt;
  begin
    for j := first to limit - 1 do
      QuantizeActivation(b.x[j], cols, b.q[j]);
  end;

begin
  chunks := (cols + CHUNK - 1) div CHUNK;
  Inc(BatchSerial);
  b.id := BatchSerial;
  b.n := n;
  b.cols := cols;
  ReserveBatch(b, n, cols);
  for i := 0 to n - 1 do
  begin
    b.x[i] := x + i * cols;
    b.q[i] := @b.store[i * chunks];
  end;
  if n * cols >= 65536 then ParallelFor(n, 1, @Quantize)
  else Quantize(0, n);
end;

procedure PickBatch(var b: TBatch; const src: TBatch; const idx: array of Integer; count: Integer);
var
  i: Integer;
begin
  Inc(BatchSerial);
  b.id := BatchSerial;
  b.n := count;
  b.cols := src.cols;
  if Length(b.x) < count then
  begin
    SetLength(b.x, count);
    SetLength(b.q, count);
  end;
  for i := 0 to count - 1 do
  begin
    b.x[i] := src.x[idx[i]];
    b.q[i] := src.q[idx[i]];
  end;
end;

procedure RowToFloat(const m: TMatrix; row: NativeInt; dst: PSingle);
begin
  DequantizeRow(m.qtype, m.data + row * m.rowBytes, dst, m.cols);
end;

function HSum(const a: TAcc): Single; inline;
begin
  Result := (a[0] + a[4]) + (a[1] + a[5]) + (a[2] + a[6]) + (a[3] + a[7]);
end;

procedure MulRows(const m: TMatrix; const b: TBatch; const y: array of PSingle;
  first, limit: NativeInt);
var
  r, c, chunks, done, left, chunkBytes: NativeInt;
  v, v0, nv: Integer;
  acc: array[0..MAXVEC - 1] of TAcc;
  dq: TDec;
  src: PByte;
  tmp: array of Single;
begin
  if m.qtype = GT_F32 then
  begin
    for r := first to limit - 1 do
      for v := 0 to b.n - 1 do
        y[v][r] := DotF32(PSingle(m.data + r * m.rowBytes), b.x[v], m.cols);
    Exit;
  end;
  if (m.qtype = GT_BF16) or (m.qtype = GT_F16) then
  begin
    if b.n >= 4 then
    begin
      { many tokens: widen each row once and share it }
      SetLength(tmp, m.cols);
      for r := first to limit - 1 do
      begin
        RowToFloat(m, r, @tmp[0]);
        for v := 0 to b.n - 1 do y[v][r] := DotF32(@tmp[0], b.x[v], m.cols);
      end;
    end
    else if m.qtype = GT_BF16 then
    begin
      for r := first to limit - 1 do
        for v := 0 to b.n - 1 do
          y[v][r] := DotBF16(PWord(m.data + r * m.rowBytes), b.x[v], m.cols);
    end
    else
      for r := first to limit - 1 do
        for v := 0 to b.n - 1 do
          y[v][r] := DotF16(PWord(m.data + r * m.rowBytes), b.x[v], m.cols);
    Exit;
  end;
  if IsFloatType(m.qtype) then
  begin
    SetLength(tmp, m.cols);
    for r := first to limit - 1 do
    begin
      RowToFloat(m, r, @tmp[0]);
      for v := 0 to b.n - 1 do y[v][r] := DotF32(@tmp[0], b.x[v], m.cols);
    end;
    Exit;
  end;

  if FastCpu and (b.n=1) and (m.cols>=CHUNK) and (m.cols mod CHUNK=0)
    and (m.qtype in [GT_Q5_K,GT_IQ4_XS]) then
  begin
    for r:=first to limit-1 do
    begin
      src:=m.data+r*m.rowBytes;
      if m.qtype=GT_Q5_K then RowQ5_K(src,b.q[0],m.cols div CHUNK,@y[0][r])
      else RowIQ4_XS(src,b.q[0],m.cols div CHUNK,@y[0][r]);
    end;
    Exit;
  end;

  { Whole-row kernels that skip the intermediate decode }
  if (m.qtype = GT_Q4_K) or (m.qtype = GT_Q6_K) or (m.qtype = GT_Q8_0) or (m.qtype = GT_Q4_0) then
  begin
    for r := first to limit - 1 do
    begin
      src := m.data + r * m.rowBytes;
      for v := 0 to b.n - 1 do
        case m.qtype of
          GT_Q4_K: RowQ4_K(src, b.q[v], m.cols div CHUNK, @y[v][r]);
          GT_Q6_K: RowQ6_K(src, b.q[v], m.cols div CHUNK, @y[v][r]);
          GT_Q8_0: RowQ8_0(src, b.q[v], m.cols div 32, @y[v][r]);
        else RowQ4_0(src, b.q[v], m.cols div 32, @y[v][r]);
        end;
    end;
    Exit;
  end;

  chunks := (m.cols + CHUNK - 1) div CHUNK;
  chunkBytes := CHUNK div BlockElems(m.qtype) * BlockBytes(m.qtype);
  v0 := 0;
  while v0 < b.n do
  begin
    nv := b.n - v0;
    if nv > MAXVEC then nv := MAXVEC;
    for r := first to limit - 1 do
    begin
      FillChar(acc, nv * SizeOf(TAcc), 0);
      src := m.data + r * m.rowBytes;
      left := m.cols;
      for c := 0 to chunks - 1 do
      begin
        done := left;
        if done > CHUNK then done := CHUNK;
        Prefetch(src + 4 * chunkBytes, chunkBytes);
        if m.qtype = GT_Q8_0 then
          for v := 0 to nv - 1 do
            KernelQ8_0(src, @b.q[v0 + v][c], @acc[v], done div 32)
        else if (nv <= 2) and (m.qtype = GT_Q4_0) then
          for v := 0 to nv - 1 do
            DotChunkQ4_0(src, b.q[v0 + v] + c, acc[v], done div 32)
        else
        begin
          DecodeChunk(m.qtype, src, done, dq);
          for v := 0 to nv - 1 do
            KernelDot(@dq, @b.q[v0 + v][c], @acc[v]);
        end;
        Inc(src, chunkBytes);
        Dec(left, done);
      end;
      for v := 0 to nv - 1 do y[v0 + v][r] := HSum(acc[v]);
    end;
    Inc(v0, nv);
  end;
end;

function OffloadProduct(const m: TMatrix; const b: TBatch; var y: array of PSingle): Boolean;
begin
  if VkActive then
    Result := VkTryMul(m.data, m.qtype, m.cols, m.rows, m.rowBytes, b.id, @b.x[0], b.n, @y[0])
  else
    Result := GpuTryMul(m.data, m.qtype, m.cols, m.rows, m.rowBytes, b.id, @b.x[0], b.n, @y[0]);
end;

{ Debug aid: recompute a GPU product on the CPU, once the way the CPU path
  does it (activations rounded to int8) and once in plain float math, and note
  how far each is from the plain float result. }
procedure CheckAgainstCpu(const m: TMatrix; const b: TBatch; const y: array of PSingle);
var
  ref, ex: array of Single;
  yy: array of PSingle;
  row: array of Single;
  v, r: NativeInt;
  dg, dc, rr, d, e: Double;
begin
  SetLength(ref, b.n * m.rows);
  SetLength(ex, b.n * m.rows);
  SetLength(row, m.cols);
  SetLength(yy, b.n);
  for v := 0 to b.n - 1 do yy[v] := @ref[v * m.rows];
  MulRows(m, b, yy, 0, m.rows);
  for r := 0 to m.rows - 1 do
  begin
    RowToFloat(m, r, @row[0]);
    for v := 0 to b.n - 1 do ex[v * m.rows + r] := DotF32(@row[0], b.x[v], m.cols);
  end;
  dg := 0; dc := 0; rr := 0;
  for v := 0 to b.n - 1 do
    for r := 0 to m.rows - 1 do
    begin
      e := ex[v * m.rows + r];
      d := y[v][r] - e;
      dg := dg + d * d;
      d := ref[v * m.rows + r] - e;
      dc := dc + d * d;
      rr := rr + e * e;
    end;
  if rr <= 0 then rr := 1;
  GpuNoteVerify(Sqrt(dg / rr), Sqrt(dc / rr));
end;

procedure RunLinear(const l: TLinear; const b: TBatch; outp: PSingle; stride: NativeInt;
  threaded: Boolean);
var
  p, v: Integer;
  offset, grain: NativeInt;
  y: array of PSingle;

  procedure Work(first, limit: NativeInt);
  begin
    MulRows(l.parts[p], b, y, first, limit);
  end;

begin
  if b.n = 0 then Exit;
  if b.cols <> l.cols then
    raise Exception.CreateFmt('Shape mismatch: input %d, matrix %d', [b.cols, l.cols]);
  SetLength(y, b.n);
  offset := 0;
  for p := 0 to High(l.parts) do
  begin
    for v := 0 to b.n - 1 do y[v] := outp + v * stride + offset;
    if threaded and (VkActive or GpuActive) and OffloadProduct(l.parts[p], b, y) then
    begin
      if GpuVerify then CheckAgainstCpu(l.parts[p], b, y);
    end
    else if threaded and (l.parts[p].rows * l.cols * b.n >= 32768) then
    begin
      grain := l.parts[p].rows div (ThreadCount * 8);
      ParallelFor(l.parts[p].rows, grain, @Work);
    end
    else
      Work(0, l.parts[p].rows);
    Inc(offset, l.parts[p].rows);
  end;
end;

procedure MatMul(const l: TLinear; const b: TBatch; outp: PSingle; stride: NativeInt);
begin
  RunLinear(l, b, outp, stride, True);
end;

procedure MatMulSerial(const l: TLinear; const b: TBatch; outp: PSingle; stride: NativeInt);
begin
  RunLinear(l, b, outp, stride, False);
end;

initialization
  FastCpu:=GetEnvironmentVariable('QWEN_CPU_FAST')<>'0';
end.
