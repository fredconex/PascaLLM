{ Optional NVIDIA GPU support.  Nothing here is linked at build time: the CUDA
  driver, runtime and cuBLAS libraries are looked up when the program runs, so
  the engine builds and starts on machines without CUDA.

  Windows: nvcuda.dll (installed with the driver) and cudart64_13.dll,
           cublas64_13.dll, cublasLt64_13.dll next to the .exe (or on PATH).
  Linux:   libcuda.so.1, libcudart.so.13/12, libcublas.so.13/12 }
unit Qwen_Cuda_Backend;

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}
{$R-}{$Q-}{$pointermath on}

interface

uses
  SysUtils;

type
  ECuda = class(Exception);

{$I layers_api.inc}
function FloatToHalf(f: Single): Word;

{ Loads the libraries and creates a cuBLAS handle.  On failure returns False
  and explains why in msg. }
function CudaInit(out msg: string): Boolean;

{ Prints GPU information and a few timings (command line: pascallm gpuinfo). }
procedure CudaProbe;
procedure CudaExpertTest;

type
  PPSingle = ^PSingle;

var
  { compare every GPU product with the CPU result (set QWEN_GPU_VERIFY=1) }
  GpuVerify: Boolean = False;
  { products with fewer weights than this stay on the CPU when one token is processed }
  GpuGenMinElems: Int64 = 3000000;

{ Switch weight matrix offload on.  budgetMB: 0 or 1 = all free memory except a
  reserve, otherwise that many MB.  Returns False (and says why) if unusable. }
function GpuStart(budgetMB: Integer; out msg: string): Boolean;
function GpuActive: Boolean;
{ y[v][r] = row r of the matrix dotted with xs[v], for v < n and every row, on
  the GPU.  Returns False when the matrix is not on the GPU (use the CPU).
  Matrices are uploaded the first time they are seen. batchId names the input
  so that several matrices reading the same input convert it only once. }
function GpuTryMul(data: PByte; qtype, cols, rows, rowBytes: NativeInt; batchId: Int64;
  xs: PPSingle; n: Integer; ys: PPSingle): Boolean;
procedure GpuNoteVerify(errGpu, errCpu: Double);
function GpuSummary: string;
function GpuVerifyText: string;

type
  TCudaExpert=record
    key,gt,ut,dt,count:Integer;
    gate,up,down:PByte;
    tokens:PLongInt;
    weights:PSingle;
  end;
function CudaMoEInit(d,f,layers,keys,rows,top:Integer;out msg:string):Boolean;
function CudaPinHost(p:Pointer;bytes:PtrUInt):Boolean;
procedure CudaUnpinHost(p:Pointer);
function CudaMoEActive:Boolean;
function CudaDecodeAllowed:Boolean;
procedure CudaResetStats;
procedure CudaPrintStats(tokens:Integer);
function CudaCached(key:Integer):Boolean;
function CudaSupported(q:Integer):Boolean;
procedure CudaAdaptStart(layer:Integer);
procedure CudaAdaptNote(key:Integer; const job:TCudaExpert);
procedure CudaAdaptFinish(layer:Integer);
function CudaMoEBegin(const jobs:array of TCudaExpert; inp:PSingle; n:Integer):Boolean;
function CudaMoEFinish(dst:PSingle;n:Integer):Boolean;

implementation

uses
  StrUtils, Math, dynlibs, Threads_Unit, Quant_Unit;

const
  cudaMemcpyHostToDevice = 1;
  cudaMemcpyDeviceToHost = 2;
  cudaMemcpyDeviceToDevice = 3;

  CUDA_R_32F = 0;
  CUDA_R_16F = 2;
  CUDA_R_16BF = 14;
  CUBLAS_OP_N = 0;
  CUBLAS_OP_T = 1;
  CUBLAS_COMPUTE_32F = 68;
  CUBLAS_GEMM_DEFAULT = -1;

  cudaDevAttrMultiProcessorCount = 16;
  cudaDevAttrComputeCapabilityMajor = 75;
  cudaDevAttrComputeCapabilityMinor = 76;

type
  TcuInit = function(flags: LongWord): LongInt; cdecl;
  TcuDeviceGet = function(var dev: LongInt; ordinal: LongInt): LongInt; cdecl;
  TcuDeviceGetName = function(name: PAnsiChar; len: LongInt; dev: LongInt): LongInt; cdecl;
  TcuDriverGetVersion = function(var v: LongInt): LongInt; cdecl;

  TcudaGetDeviceCount = function(var n: LongInt): LongInt; cdecl;
  TcudaSetDevice = function(dev: LongInt): LongInt; cdecl;
  TcudaMalloc = function(var p: Pointer; size: PtrUInt): LongInt; cdecl;
  TcudaFree = function(p: Pointer): LongInt; cdecl;
  TcudaMallocHost = function(var p: Pointer; size: PtrUInt): LongInt; cdecl;
  TcudaFreeHost = function(p: Pointer): LongInt; cdecl;
  TcudaMemcpy = function(dst, src: Pointer; count: PtrUInt; kind: LongInt): LongInt; cdecl;
  TcudaMemset = function(p: Pointer; value: LongInt; count: PtrUInt): LongInt; cdecl;
  TcudaDeviceSynchronize = function: LongInt; cdecl;
  TcudaGetErrorString = function(err: LongInt): PAnsiChar; cdecl;
  TcudaMemGetInfo = function(var free, total: PtrUInt): LongInt; cdecl;
  TcudaDeviceGetAttribute = function(var value: LongInt; attr, dev: LongInt): LongInt; cdecl;
  TcudaRuntimeGetVersion = function(var v: LongInt): LongInt; cdecl;

  TcublasCreate = function(var h: Pointer): LongInt; cdecl;
  TcublasDestroy = function(h: Pointer): LongInt; cdecl;
  TcublasGemmEx = function(h: Pointer; transa, transb: LongInt; m, n, k: LongInt;
    alpha: Pointer; A: Pointer; Atype: LongInt; lda: LongInt;
    B: Pointer; Btype: LongInt; ldb: LongInt; beta: Pointer;
    C: Pointer; Ctype: LongInt; ldc: LongInt;
    computeType: LongInt; algo: LongInt): LongInt; cdecl;

var
  hDriver, hRt, hBlas: TLibHandle;
  loaded: Boolean = False;
  loadMsg: string = '';
  blas: Pointer = nil;

  cuInit: TcuInit;
  cuDeviceGet: TcuDeviceGet;
  cuDeviceGetName: TcuDeviceGetName;
  cuDriverGetVersion: TcuDriverGetVersion;

  cudaGetDeviceCount: TcudaGetDeviceCount;
  cudaSetDevice: TcudaSetDevice;
  cudaMalloc: TcudaMalloc;
  cudaFree: TcudaFree;
  cudaMallocHost: TcudaMallocHost;
  cudaFreeHost: TcudaFreeHost;
  cudaMemcpy: TcudaMemcpy;
  cudaMemset: TcudaMemset;
  cudaDeviceSynchronize: TcudaDeviceSynchronize;
  cudaGetErrorString: TcudaGetErrorString;
  cudaMemGetInfo: TcudaMemGetInfo;
  cudaDeviceGetAttribute: TcudaDeviceGetAttribute;
  cudaRuntimeGetVersion: TcudaRuntimeGetVersion;

  cublasCreate: TcublasCreate;
  cublasDestroy: TcublasDestroy;
  cublasGemmEx: TcublasGemmEx;

function TryLoad(const names: array of string; out used: string): TLibHandle;
var
  i: Integer;
begin
  Result := NilHandle;
  for i := 0 to High(names) do
  begin
    Result := LoadLibrary(names[i]);
    if Result <> NilHandle then
    begin
      used := names[i];
      Exit;
    end;
  end;
  used := '';
end;

function Sym(h: TLibHandle; const name: string): Pointer;
begin
  Result := GetProcedureAddress(h, name);
  if Result = nil then
    raise ECuda.Create('missing function ' + name);
end;

procedure Check(code: LongInt; const what: string);
var
  s: string;
begin
  if code = 0 then Exit;
  s := '';
  if Assigned(cudaGetErrorString) then s := string(cudaGetErrorString(code));
  raise ECuda.Create(Format('%s failed: error %d %s', [what, code, s]));
end;

procedure CheckBlas(code: LongInt; const what: string);
begin
  if code <> 0 then
    raise ECuda.Create(Format('%s failed: cuBLAS status %d', [what, code]));
end;

var
  nameDriver, nameRt, nameBlas: string;

function CudaInit(out msg: string): Boolean;
var
  n: LongInt;
  procedure LoadPair(const runtimeName,blasName:string);
  begin
    if hBlas<>NilHandle then Exit;
    hRt:=TryLoad([runtimeName],nameRt);
    if hRt=NilHandle then Exit;
    hBlas:=TryLoad([blasName],nameBlas);
    if hBlas=NilHandle then
    begin
      UnloadLibrary(hRt); hRt:=NilHandle;
    end;
  end;
begin
  if loaded then
  begin
    msg := loadMsg;
    Exit(blas <> nil);
  end;
  loaded := True;
  SetExceptionMask([exInvalidOp,exDenormalized,exZeroDivide,exOverflow,exUnderflow,exPrecision]);
  Result := False;
  try
    {$IFDEF WINDOWS}
    hDriver := TryLoad(['nvcuda.dll'], nameDriver);
    LoadPair('cudart64_13.dll','cublas64_13.dll');
    LoadPair('cudart64_12.dll','cublas64_12.dll');
    LoadPair('cudart64_110.dll','cublas64_11.dll');
    {$ELSE}
    hDriver := TryLoad(['libcuda.so.1', 'libcuda.so'], nameDriver);
    LoadPair('libcudart.so.13','libcublas.so.13');
    LoadPair('libcudart.so.12','libcublas.so.12');
    LoadPair('libcudart.so.11.0','libcublas.so.11');
    LoadPair('libcudart.so','libcublas.so');
    {$ENDIF}
    if hDriver = NilHandle then
      raise ECuda.Create('the NVIDIA driver library was not found (no NVIDIA driver installed?)');
    if (hRt=NilHandle) or (hBlas=NilHandle) then
      raise ECuda.Create('No matching CUDA runtime and cuBLAS pair. Check cudart, cublas and cublasLt on the library path.');

    cuInit := TcuInit(Sym(hDriver, 'cuInit'));
    cuDeviceGet := TcuDeviceGet(Sym(hDriver, 'cuDeviceGet'));
    cuDeviceGetName := TcuDeviceGetName(Sym(hDriver, 'cuDeviceGetName'));
    cuDriverGetVersion := TcuDriverGetVersion(Sym(hDriver, 'cuDriverGetVersion'));

    cudaGetDeviceCount := TcudaGetDeviceCount(Sym(hRt, 'cudaGetDeviceCount'));
    cudaSetDevice := TcudaSetDevice(Sym(hRt, 'cudaSetDevice'));
    cudaMalloc := TcudaMalloc(Sym(hRt, 'cudaMalloc'));
    cudaFree := TcudaFree(Sym(hRt, 'cudaFree'));
    cudaMallocHost := TcudaMallocHost(Sym(hRt, 'cudaMallocHost'));
    cudaFreeHost := TcudaFreeHost(Sym(hRt, 'cudaFreeHost'));
    cudaMemcpy := TcudaMemcpy(Sym(hRt, 'cudaMemcpy'));
    cudaMemset := TcudaMemset(Sym(hRt, 'cudaMemset'));
    cudaDeviceSynchronize := TcudaDeviceSynchronize(Sym(hRt, 'cudaDeviceSynchronize'));
    cudaGetErrorString := TcudaGetErrorString(Sym(hRt, 'cudaGetErrorString'));
    cudaMemGetInfo := TcudaMemGetInfo(Sym(hRt, 'cudaMemGetInfo'));
    cudaDeviceGetAttribute := TcudaDeviceGetAttribute(Sym(hRt, 'cudaDeviceGetAttribute'));
    cudaRuntimeGetVersion := TcudaRuntimeGetVersion(Sym(hRt, 'cudaRuntimeGetVersion'));

    cublasCreate := TcublasCreate(Sym(hBlas, 'cublasCreate_v2'));
    cublasDestroy := TcublasDestroy(Sym(hBlas, 'cublasDestroy_v2'));
    cublasGemmEx := TcublasGemmEx(Sym(hBlas, 'cublasGemmEx'));

    Check(cuInit(0), 'cuInit');
    n := 0;
    Check(cudaGetDeviceCount(n), 'cudaGetDeviceCount');
    if n < 1 then raise ECuda.Create('no CUDA device found');
    Check(cudaSetDevice(0), 'cudaSetDevice');
    CheckBlas(cublasCreate(blas), 'cublasCreate');
    msg := Format('%s, %s, %s', [nameDriver, nameRt, nameBlas]);
    Result := True;
  except
    on e: Exception do
    begin
      msg := e.Message;
      blas := nil;
    end;
  end;
  loadMsg := msg;
end;

{ ---- host-side helpers for the self test ---- }

function ToHalf(f: Single): Word;
var
  u: LongWord;
  e: Integer;
  s: Word;
begin
  u := PLongWord(@f)^;
  s := (u shr 16) and $8000;
  if (u and $7FFFFFFF) = 0 then Exit(s);
  e := Integer((u shr 23) and $FF) - 127 + 15;
  if e <= 0 then Exit(s);
  Result := s or Word(e shl 10) or Word((u shr 13) and $3FF);
end;

function ToBF16(f: Single): Word;
begin
  Result := Word(PLongWord(@f)^ shr 16);
end;

{ y = W x with W row-major [rows x cols].  cuBLAS is column-major, so W is
  seen as a [cols x rows] matrix that is transposed.  This is the layout the
  engine will use for every weight matrix. }
function Gemm(wt: Pointer; wtype: Integer; x: Pointer; xtype: Integer;
  y: Pointer; rows, cols, ntok: Integer): LongInt;
var
  alpha, beta: Single;
begin
  alpha := 1;
  beta := 0;
  Result := cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, ntok, cols,
    @alpha, wt, wtype, cols, x, xtype, cols, @beta, y, CUDA_R_32F, rows,
    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
end;

function SelfTest(bf16: Boolean): Boolean;
const
  R = 70;
  C = 200;
  NT = 3;
var
  w, x: array of Word;
  y, ref: array of Single;
  dw, dx, dy: Pointer;
  i, j, t: Integer;
  fw, fx: Single;
  acc, maxerr: Double;
  ty: Integer;
begin
  SetLength(w, R * C);
  SetLength(x, C * NT);
  SetLength(y, R * NT);
  SetLength(ref, R * NT);
  for i := 0 to R - 1 do
    for j := 0 to C - 1 do
    begin
      fw := ((i * 7 + j * 3) mod 9 - 4) * 0.25;
      if bf16 then w[i * C + j] := ToBF16(fw) else w[i * C + j] := ToHalf(fw);
    end;
  for t := 0 to NT - 1 do
    for j := 0 to C - 1 do
    begin
      fx := ((j * 5 + t * 11) mod 7 - 3) * 0.5;
      if bf16 then x[t * C + j] := ToBF16(fx) else x[t * C + j] := ToHalf(fx);
    end;
  for t := 0 to NT - 1 do
    for i := 0 to R - 1 do
    begin
      acc := 0;
      for j := 0 to C - 1 do
        acc := acc + (((i * 7 + j * 3) mod 9 - 4) * 0.25) * (((j * 5 + t * 11) mod 7 - 3) * 0.5);
      ref[t * R + i] := acc;
    end;
  if bf16 then ty := CUDA_R_16BF else ty := CUDA_R_16F;
  dw := nil; dx := nil; dy := nil;
  Check(cudaMalloc(dw, Length(w) * 2), 'cudaMalloc');
  Check(cudaMalloc(dx, Length(x) * 2), 'cudaMalloc');
  Check(cudaMalloc(dy, Length(y) * 4), 'cudaMalloc');
  try
    Check(cudaMemcpy(dw, @w[0], Length(w) * 2, cudaMemcpyHostToDevice), 'copy weights');
    Check(cudaMemcpy(dx, @x[0], Length(x) * 2, cudaMemcpyHostToDevice), 'copy input');
    CheckBlas(Gemm(dw, ty, dx, ty, dy, R, C, NT), 'cublasGemmEx');
    Check(cudaMemcpy(@y[0], dy, Length(y) * 4, cudaMemcpyDeviceToHost), 'copy result');
  finally
    cudaFree(dw); cudaFree(dx); cudaFree(dy);
  end;
  maxerr := 0;
  for i := 0 to High(y) do
    if Abs(y[i] - ref[i]) > maxerr then maxerr := Abs(y[i] - ref[i]);
  Result := maxerr < 1e-3;
  WriteLn(Format('  correctness %s matrix times %d vectors: max error %.2e  %s',
    [IfThen(bf16, 'BF16', 'FP16'), NT, maxerr, IfThen(Result, 'OK', 'WRONG')]));
end;

procedure TimeGemm(const title: string; wt, x, y: Pointer; wtype, rows, cols, ntok, iters: Integer);
var
  i: Integer;
  t0, t1: Int64;
  secs: Double;
begin
  for i := 1 to 3 do CheckBlas(Gemm(wt, wtype, x, wtype, y, rows, cols, ntok), 'warmup');
  Check(cudaDeviceSynchronize(), 'sync');
  t0 := NowUs;
  for i := 1 to iters do CheckBlas(Gemm(wt, wtype, x, wtype, y, rows, cols, ntok), 'gemm');
  Check(cudaDeviceSynchronize(), 'sync');
  t1 := NowUs;
  secs := (t1 - t0) / 1e6 / iters;
  if secs < 1e-9 then secs := 1e-9;
  WriteLn(Format('  %-26s %8.3f ms   weights read %6.0f GB/s   %6.2f TFLOP/s',
    [title, secs * 1000, rows * cols * 2.0 / secs / 1e9, 2.0 * rows * cols * ntok / secs / 1e12]));
end;

procedure CudaProbe;
const
  BigRows = 32768;
  Cols = 2048;
var
  msg: string;
  name: array[0..255] of AnsiChar;
  dev, v, v2, sms, ccMaj, ccMin: LongInt;
  freeB, totalB: PtrUInt;
  w, x, y, w2: Pointer;
  pin, pin2: Pointer;
  small: Pointer;
  i: Integer;
  t0, t1: Int64;
  secs: Double;
  big: PtrUInt;
begin
  WriteLn('CUDA probe');
  if not CudaInit(msg) then
  begin
    WriteLn('  CUDA is not usable: ', msg);
    Exit;
  end;
  try
    WriteLn('  libraries: ', msg);
    dev := 0;
    Check(cuDeviceGet(dev, 0), 'cuDeviceGet');
    FillChar(name, SizeOf(name), 0);
    Check(cuDeviceGetName(@name[0], 255, dev), 'cuDeviceGetName');
    v := 0; v2 := 0;
    cuDriverGetVersion(v);
    cudaRuntimeGetVersion(v2);
    sms := 0; ccMaj := 0; ccMin := 0;
    cudaDeviceGetAttribute(sms, cudaDevAttrMultiProcessorCount, 0);
    cudaDeviceGetAttribute(ccMaj, cudaDevAttrComputeCapabilityMajor, 0);
    cudaDeviceGetAttribute(ccMin, cudaDevAttrComputeCapabilityMinor, 0);
    freeB := 0; totalB := 0;
    Check(cudaMemGetInfo(freeB, totalB), 'cudaMemGetInfo');
    WriteLn(Format('  device: %s, compute %d.%d, %d SMs', [string(PAnsiChar(@name[0])), ccMaj, ccMin, sms]));
    WriteLn(Format('  memory: %.2f GB free of %.2f GB', [freeB / 1073741824.0, totalB / 1073741824.0]));
    WriteLn(Format('  driver supports CUDA %d.%d, runtime %d.%d',
      [v div 1000, (v mod 1000) div 10, v2 div 1000, (v2 mod 1000) div 10]));

    if not SelfTest(False) then Exit;
    if not SelfTest(True) then Exit;

    big := PtrUInt(BigRows) * Cols * 2;
    if freeB < big * 2 + 128 * 1048576 then
    begin
      WriteLn('  not enough free GPU memory for the timing test');
      Exit;
    end;
    w := nil; w2 := nil; x := nil; y := nil; small := nil;
    Check(cudaMalloc(w, big), 'cudaMalloc');
    Check(cudaMalloc(w2, big), 'cudaMalloc');
    Check(cudaMalloc(x, PtrUInt(Cols) * 512 * 2), 'cudaMalloc');
    Check(cudaMalloc(y, PtrUInt(BigRows) * 512 * 4), 'cudaMalloc');
    Check(cudaMalloc(small, 65536), 'cudaMalloc');
    try
      Check(cudaMemset(w, $3C, big), 'memset');
      Check(cudaMemset(x, $3C, PtrUInt(Cols) * 512 * 2), 'memset');

      WriteLn('  matrix times vectors, weights ', BigRows, ' x ', Cols, ' FP16 (', big div 1048576, ' MB):');
      TimeGemm('1 token (generation)', w, x, y, CUDA_R_16F, BigRows, Cols, 1, 50);
      TimeGemm('8 tokens', w, x, y, CUDA_R_16F, BigRows, Cols, 8, 50);
      TimeGemm('128 tokens (prompt)', w, x, y, CUDA_R_16F, BigRows, Cols, 128, 20);
      TimeGemm('512 tokens (prompt)', w, x, y, CUDA_R_16F, BigRows, Cols, 512, 10);
      TimeGemm('1 token, BF16 weights', w, x, y, CUDA_R_16BF, BigRows, Cols, 1, 50);
      TimeGemm('128 tokens, BF16 weights', w, x, y, CUDA_R_16BF, BigRows, Cols, 128, 20);

      { memory bandwidth: device to device copy reads and writes big bytes }
      Check(cudaMemcpy(w2, w, big, cudaMemcpyDeviceToDevice), 'copy');
      Check(cudaDeviceSynchronize(), 'sync');
      t0 := NowUs;
      for i := 1 to 10 do Check(cudaMemcpy(w2, w, big, cudaMemcpyDeviceToDevice), 'copy');
      Check(cudaDeviceSynchronize(), 'sync');
      t1 := NowUs;
      secs := (t1 - t0) / 1e6 / 10;
      if secs < 1e-9 then secs := 1e-9;
      WriteLn(Format('  GPU memory copy %.0f GB/s (read + write)', [2.0 * big / secs / 1e9]));

      { round trip of a small result: what each CPU <-> GPU hand-off costs }
      pin := nil;
      Check(cudaMallocHost(pin, 65536), 'cudaMallocHost');
      FillChar(pin^, 65536, 0);
      t0 := NowUs;
      for i := 1 to 1000 do
      begin
        Check(cudaMemcpy(small, pin, 8192, cudaMemcpyHostToDevice), 'copy');
        CheckBlas(Gemm(w, CUDA_R_16F, small, CUDA_R_16F, y, 512, Cols, 1), 'gemm');
        Check(cudaMemcpy(pin, y, 2048, cudaMemcpyDeviceToHost), 'copy');
      end;
      t1 := NowUs;
      WriteLn(Format('  small round trip (upload 8 KB, multiply, download 2 KB): %.0f us',
        [(t1 - t0) / 1000.0]));
      cudaFreeHost(pin);

      { weight upload speed }
      pin2 := nil;
      Check(cudaMallocHost(pin2, 128 * 1048576), 'cudaMallocHost');
      FillChar(pin2^, 128 * 1048576, 1);
      t0 := NowUs;
      Check(cudaMemcpy(w2, pin2, 128 * 1048576, cudaMemcpyHostToDevice), 'copy');
      Check(cudaDeviceSynchronize(), 'sync');
      t1 := NowUs;
      WriteLn(Format('  upload to GPU: %.1f GB/s', [128 * 1048576.0 / (Max(t1 - t0, 1) / 1e6) / 1e9]));
      cudaFreeHost(pin2);
    finally
      cudaFree(w); cudaFree(w2); cudaFree(x); cudaFree(y); cudaFree(small);
    end;
    WriteLn('probe finished');
  except
    on e: Exception do WriteLn('  probe stopped: ', e.Message);
  end;
end;

{ ---------------------------------------------------------------------- }
{ Weight matrix offload }

type
  TGpuMat = record
    dev: Pointer;
    wtype: LongInt;
    rows, cols: NativeInt;
  end;
  TGpuEntry = record
    key: PtrUInt;
    mat: TGpuMat;
  end;

const
  MinUploadElems = 262144;

var
  gpuOn: Boolean = False;
  gpuBudget, gpuUsed: Int64;
  gpuMats: array of TGpuEntry;      // sorted by key
  gpuMatsReady: Boolean = False;
  gpuMatCount: Integer = 0;
  gpuName: string = '';
  dX, dY, hX, hY, stage: Pointer;
  dXBytes, dYBytes, hXBytes, hYBytes, stageBytes: PtrUInt;
  cachedId: Int64 = -1;
  cachedN, cachedCols: NativeInt;
  cachedType: LongInt;
  gpuCalls, gpuUs: Int64;
  verCount: Int64;
  verWorst, verSum, verCpuWorst, verCpuSum: Double;

function FindMat(key: PtrUInt; out pos: Integer): Boolean;
var
  lo, hi, mid: Integer;
begin
  lo := 0;
  hi := Length(gpuMats) - 1;
  while lo <= hi do
  begin
    mid := (lo + hi) div 2;
    if gpuMats[mid].key = key then
    begin
      pos := mid;
      Exit(True);
    end;
    if gpuMats[mid].key < key then lo := mid + 1 else hi := mid - 1;
  end;
  pos := lo;
  Result := False;
end;

procedure AddMat(key: PtrUInt; pos: Integer; const m: TGpuMat);
var
  i: Integer;
begin
  SetLength(gpuMats, Length(gpuMats) + 1);
  for i := High(gpuMats) downto pos + 1 do gpuMats[i] := gpuMats[i - 1];
  gpuMats[pos].key := key;
  gpuMats[pos].mat := m;
end;

function FloatToHalf(f: Single): Word;
var
  u, a, m: LongWord;
  sh: Integer;
  s: Word;
begin
  u := PLongWord(@f)^;
  s := (u shr 16) and $8000;
  a := u and $7FFFFFFF;
  if a > $7F800000 then Exit(s or $7E00);          // NaN
  if a >= $477FF000 then Exit(s or $7BFF);         // too large: clamp
  if a < $38800000 then                            // below the smallest normal
  begin
    if a <= $33000000 then Exit(s);
    sh := 126 - Integer(a shr 23);
    m := (a and $7FFFFF) or $800000;
    Result := s or Word((m + (LongWord(1) shl (sh - 1)) - 1 + ((m shr sh) and 1)) shr sh);
    Exit;
  end;
  Result := s or Word((a - $38000000 + $FFF + ((a shr 13) and 1)) shr 13);
end;

function FloatToBF16(f: Single): Word;
var
  u: LongWord;
begin
  u := PLongWord(@f)^;
  if (u and $7FFFFFFF) > $7F800000 then Exit(Word(u shr 16) or $40);
  u := u + $7FFF + ((u shr 16) and 1);
  Result := Word(u shr 16);
end;

procedure GrowHost(var p: Pointer; var cur: PtrUInt; need: PtrUInt);
begin
  if cur >= need then Exit;
  if p <> nil then cudaFreeHost(p);
  p := nil;
  cur := 0;
  need := need + need div 4;
  Check(cudaMallocHost(p, need), 'cudaMallocHost');
  cur := need;
end;

procedure GrowDev(var p: Pointer; var cur: PtrUInt; need: PtrUInt);
begin
  if cur >= need then Exit;
  if p <> nil then cudaFree(p);
  p := nil;
  cur := 0;
  cachedId := -1;
  Check(cudaMalloc(p, need), 'cudaMalloc');
  cur := need;
end;

{ Copies one matrix to the GPU as FP16 (BF16 stays BF16).  False: no room. }
function UploadMatrix(data: PByte; qtype, cols, rows, rowBytes: NativeInt;
  out dev: Pointer; out wtype: LongInt; forceHalf: Boolean = False): Boolean;
var
  bytes, blockRows, r0, cnt: NativeInt;
  raw: Boolean;

  procedure Fill(first, limit: NativeInt);
  var
    r, i: NativeInt;
    tmp: PSingle;
    dst: PWord;
  begin
    tmp := nil;
    if not raw then GetMem(tmp, cols * SizeOf(Single));
    try
      for r := first to limit - 1 do
      begin
        dst := PWord(stage) + r * cols;
        if raw then Move((data + (r0 + r) * rowBytes)^, dst^, cols * 2)
        else
        begin
          DequantizeRow(qtype, data + (r0 + r) * rowBytes, tmp, cols);
          for i := 0 to cols - 1 do dst[i] := FloatToHalf(tmp[i]);
        end;
      end;
    finally
      if tmp <> nil then FreeMem(tmp);
    end;
  end;

begin
  Result := False;
  dev := nil;
  bytes := rows * cols * 2;
  if gpuUsed + bytes > gpuBudget then Exit;
  if cudaMalloc(dev, bytes) <> 0 then
  begin
    dev := nil;
    Exit;
  end;
  { Linked layers receive FP16 input from the CUDA kernels. Convert BF16
    through DequantizeRow + FloatToHalf once, preserving dense BF16 weights. }
  raw := (qtype = GT_F16) or ((qtype = GT_BF16) and not forceHalf);
  if (qtype = GT_BF16) and raw then wtype := CUDA_R_16BF else wtype := CUDA_R_16F;
  blockRows := (32 shl 20) div (cols * 2);
  if blockRows < 1 then blockRows := 1;
  if blockRows > rows then blockRows := rows;
  if stageBytes < PtrUInt(blockRows * cols * 2) then
  begin
    if stage <> nil then cudaFreeHost(stage);
    stage := nil;
    stageBytes := 0;
    Check(cudaMallocHost(stage, blockRows * cols * 2), 'cudaMallocHost');
    stageBytes := blockRows * cols * 2;
  end;
  r0 := 0;
  while r0 < rows do
  begin
    cnt := rows - r0;
    if cnt > blockRows then cnt := blockRows;
    ParallelFor(cnt, Max(1, cnt div (ThreadCount * 4)), @Fill);
    Check(cudaMemcpy(PByte(dev) + r0 * cols * 2, stage, cnt * cols * 2, cudaMemcpyHostToDevice), 'upload');
    Inc(r0, cnt);
  end;
  Result := True;
end;

function GpuStart(budgetMB: Integer; out msg: string): Boolean;
var
  freeB, totalB: PtrUInt;
  dev: LongInt;
  name: array[0..255] of AnsiChar;
begin
  Result := False;
  if not CudaInit(msg) then Exit;
  try
    dev := 0;
    Check(cuDeviceGet(dev, 0), 'cuDeviceGet');
    FillChar(name, SizeOf(name), 0);
    Check(cuDeviceGetName(@name[0], 255, dev), 'cuDeviceGetName');
    gpuName := string(PAnsiChar(@name[0]));
    freeB := 0; totalB := 0;
    Check(cudaMemGetInfo(freeB, totalB), 'cudaMemGetInfo');
    { the option is a margin: the weights may use the device memory minus budgetMB }
    gpuBudget := Int64(totalB) - Int64(Max(budgetMB, 0)) * 1048576;
    if gpuBudget > Int64(freeB) - Int64(512) * 1048576 then
      gpuBudget := Int64(freeB) - Int64(512) * 1048576;
    if gpuBudget < Int64(256) * 1048576 then
    begin
      msg := Format('only %.2f GB of GPU memory is free', [freeB / 1073741824.0]);
      Exit;
    end;
    SetLength(gpuMats, 0);
    gpuMatsReady := True;
    gpuUsed := 0;
    gpuOn := True;
    GpuVerify := GetEnvironmentVariable('QWEN_GPU_VERIFY') = '1';
    msg := Format('%s, %.0f MB of %.0f MB free used for weights', [gpuName,
      gpuBudget / 1048576.0, freeB / 1048576.0]);
    Result := True;
  except
    on e: Exception do msg := e.Message;
  end;
end;

function GpuActive: Boolean;
begin
  Result := gpuOn;
end;

function GpuTryMul(data: PByte; qtype, cols, rows, rowBytes: NativeInt; batchId: Int64;
  xs: PPSingle; n: Integer; ys: PPSingle): Boolean;
var
  m: TGpuMat;
  elems: Int64;
  t0: Int64;
  bf: Boolean;
  v, at: Integer;

  procedure Convert(first, limit: NativeInt);
  var
    j, i: NativeInt;
    src: PSingle;
    dst: PWord;
  begin
    for j := first to limit - 1 do
    begin
      src := xs[j];
      dst := PWord(hX) + j * cols;
      if bf then
        for i := 0 to cols - 1 do dst[i] := FloatToBF16(src[i])
      else
        for i := 0 to cols - 1 do dst[i] := FloatToHalf(src[i]);
    end;
  end;

begin
  Result := False;
  if not gpuOn then Exit;
  try
    if FindMat(PtrUInt(data), at) then m := gpuMats[at].mat
    else
    begin
      m.dev := nil;
      m.wtype := 0;
      m.rows := rows;
      m.cols := cols;
      if (qtype <> GT_F32) and (rows * cols >= MinUploadElems) then
        if UploadMatrix(data, qtype, cols, rows, rowBytes, m.dev, m.wtype) then
        begin
          Inc(gpuUsed, rows * cols * 2);
          Inc(gpuMatCount);
        end;
      AddMat(PtrUInt(data), at, m);
    end;
    if (m.dev = nil) or (m.rows <> rows) or (m.cols <> cols) then Exit;
    elems := rows * cols;
    if (n = 1) and (elems < GpuGenMinElems) then Exit;
    if (n > 1) and (n < 8) and (elems < GpuGenMinElems div 4) then Exit;

    t0 := NowUs;
    bf := m.wtype = CUDA_R_16BF;
    GrowHost(hX, hXBytes, PtrUInt(n) * cols * 2);
    GrowDev(dX, dXBytes, PtrUInt(n) * cols * 2);
    if not ((batchId = cachedId) and (cachedN = n) and (cachedCols = cols) and
      (cachedType = m.wtype)) then
    begin
      if n * cols >= 32768 then ParallelFor(n, Max(1, n div (ThreadCount * 2)), @Convert)
      else Convert(0, n);
      Check(cudaMemcpy(dX, hX, PtrUInt(n) * cols * 2, cudaMemcpyHostToDevice), 'upload input');
      cachedId := batchId;
      cachedN := n;
      cachedCols := cols;
      cachedType := m.wtype;
    end;
    GrowDev(dY, dYBytes, PtrUInt(n) * rows * 4);
    GrowHost(hY, hYBytes, PtrUInt(n) * rows * 4);
    CheckBlas(Gemm(m.dev, m.wtype, dX, m.wtype, dY, rows, cols, n), 'cublasGemmEx');
    Check(cudaMemcpy(hY, dY, PtrUInt(n) * rows * 4, cudaMemcpyDeviceToHost), 'download result');
    for v := 0 to n - 1 do
      Move((PSingle(hY) + v * rows)^, ys[v]^, rows * 4);
    Inc(gpuCalls);
    Inc(gpuUs, NowUs - t0);
    Result := True;
  except
    on e: Exception do
    begin
      gpuOn := False;
      WriteLn(StdErr, 'GPU switched off: ', e.Message);
    end;
  end;
end;

procedure GpuNoteVerify(errGpu, errCpu: Double);
begin
  Inc(verCount);
  verSum := verSum + errGpu;
  if errGpu > verWorst then verWorst := errGpu;
  verCpuSum := verCpuSum + errCpu;
  if errCpu > verCpuWorst then verCpuWorst := errCpu;
end;

function GpuVerifyText: string;
begin
  Result := '';
  if verCount > 0 then
    Result := LineEnding + Format(
      'distance from exact float math over %d products: GPU mean %.2e worst %.2e | CPU path mean %.2e worst %.2e',
      [verCount, verSum / verCount, verWorst, verCpuSum / verCount, verCpuWorst]);
end;

{$I moe.inc}
{$I layers.inc}
{$I sparse.inc}
{$I ../Test/cuda_check.inc}

function GpuSummary: string;
begin
  if not gpuMatsReady then Exit('GPU not in use');
  Result := Format('CUDA %s: %d dense matrices, %.0f MiB allocated for weights and MoE, %d dense products, %.1f s in dense calls',
    [gpuName, gpuMatCount, gpuUsed / 1048576.0, gpuCalls, gpuUs / 1e6]) + GpuVerifyText + CudaExpertStats;
end;

end.
