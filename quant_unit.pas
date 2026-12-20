{ Quantization formats: decoders for every GGUF weight type plus the AVX2 dot kernels.

  All integer formats (Q4_0 ... IQ4_XS) are decoded on the fly into one common
  shape - 256 int8 codes, a multiplier and a bias per 16 codes - so a single
  dot kernel serves all of them and the model stays quantized in memory:

     weight[i] = mul[i div 16] * codes[i] + bias[i div 16]

  Requires x86-64 with AVX2, FMA and F16C. }
unit Quant_Unit;

{$mode objfpc}{$H+}
{$ASMMODE intel}
{$POINTERMATH ON}

interface

const
  GT_F32 = 0; GT_F16 = 1; GT_Q4_0 = 2; GT_Q4_1 = 3; GT_Q5_0 = 6; GT_Q5_1 = 7;
  GT_Q8_0 = 8; GT_Q2_K = 10; GT_Q3_K = 11; GT_Q4_K = 12; GT_Q5_K = 13;
  GT_Q6_K = 14; GT_Q8_K = 15; GT_IQ2_XXS = 16; GT_IQ2_XS = 17; GT_IQ3_XXS = 18;
  GT_IQ1_S = 19; GT_IQ4_NL = 20; GT_IQ3_S = 21; GT_IQ2_S = 22; GT_IQ4_XS = 23;
  GT_I8 = 24; GT_I16 = 25; GT_I32 = 26; GT_I64 = 27; GT_F64 = 28; GT_IQ1_M = 29;
  GT_BF16 = 30; GT_MXFP4 = 39; GT_FP8 = 43;

  CHUNK = 256;   // weights handled per kernel call

type
  { One decoded run of CHUNK weights. Layout is relied upon by the asm kernel. }
  TDec = packed record
    codes: array[0..255] of ShortInt;   // offset 0
    mul:   array[0..63] of Single;      // offset 256: 8 lanes per 32 weights
    bias:  array[0..15] of Single;      // offset 512: one per 16 weights
  end;

  { One quantized run of CHUNK activations. }
  TActChunk = packed record
    q:    array[0..255] of ShortInt;    // offset 0
    s:    array[0..7] of Single;        // offset 256: scale per 32
    bsum: array[0..15] of Single;       // offset 288: scale * sum(q) per 16
  end;
  PActChunk = ^TActChunk;

  TAcc = array[0..7] of Single;

function BlockElems(t: Integer): Integer;      // weights per block
function BlockBytes(t: Integer): Integer;      // bytes per block
function TypeName(t: Integer): string;
function IsSupportedType(t: Integer): Boolean;
function IsFloatType(t: Integer): Boolean;

function F16ToF32(h: Word): Single; inline;

{ Decode n weights (n <= CHUNK, a multiple of min(block, CHUNK)) of type t. }
procedure DecodeChunk(t: Integer; src: PByte; n: Integer; var d: TDec);
{ Expand n weights of any type to floats. n must be a multiple of the block size. }
procedure DequantizeRow(t: Integer; src: PByte; dst: PSingle; n: NativeInt);
{ Quantize n floats into ceil(n/CHUNK) activation chunks (zero padded). }
procedure QuantizeActivation(x: PSingle; n: NativeInt; dst: PActChunk);

procedure KernelDot(dec, act, acc: Pointer);               // one decoded chunk
procedure KernelQ8_0(src, act, acc: Pointer; groups: NativeInt); // Q8_0 in place

{ Direct kernels for the two most common 4-bit formats: one 256-weight chunk,
  no intermediate decode. Used when a single vector reads the weights. }
{ whole row at once; act points at the first activation chunk of one vector }
procedure RowQ5_K(src, act: Pointer; blocks: NativeInt; res: PSingle);
procedure RowIQ4_XS(src, act: Pointer; blocks: NativeInt; res: PSingle);
procedure RowQ4_K(src, act: Pointer; blocks: NativeInt; res: PSingle);
procedure RowQ6_K(src, act: Pointer; blocks: NativeInt; res: PSingle);
procedure RowQ8_0(src, act: Pointer; groups: NativeInt; res: PSingle);
procedure RowQ4_0(src, act: Pointer; groups: NativeInt; res: PSingle);
procedure DotChunkQ4_0(src: PByte; act: PActChunk; var acc: TAcc; groups: NativeInt);
procedure DotChunkQ4_K(src: PByte; act: PActChunk; var acc: TAcc);
{ dst[i] := SiLU(g[i]) * u[i] }
procedure SiluMul(dst, g, u: PSingle; n: NativeInt);
{ dst[i] := exp(x[i] - sub) }
procedure VecExp(dst, x: PSingle; sub: Single; n: NativeInt);
{ dst[i] := a[i] * b[i] * s }
procedure MulScaled(dst, a, b: PSingle; s: Single; n: NativeInt);
{ dst[i] := dst[i] + sigmoid(g[i]) * x[i] * s }
procedure SigmoidMulAdd(dst, g, x: PSingle; s: Single; n: NativeInt);
{ ask the CPU to start loading [p, p + bytes) into cache }
procedure Prefetch(p: Pointer; bytes: NativeInt);
function DotF32(a, b: PSingle; n: NativeInt): Single;
function DotF16(a: PWord; b: PSingle; n: NativeInt): Single;
function DotBF16(a: PWord; b: PSingle; n: NativeInt): Single;
procedure Axpy(dst, src: PSingle; a: Single; n: NativeInt);

implementation

{$I iq_tables.inc}

var
  SignMask: array[0..255] of QWord;
  F16Table: array of Single;

{ ------------------------------------------------------------------ types }

function BlockElems(t: Integer): Integer;
begin
  case t of
    GT_Q4_0, GT_Q4_1, GT_Q5_0, GT_Q5_1, GT_Q8_0, GT_IQ4_NL, GT_MXFP4: Result := 32;
    GT_Q2_K..GT_IQ3_XXS, GT_IQ1_S, GT_IQ3_S, GT_IQ2_S, GT_IQ4_XS, GT_IQ1_M: Result := 256;
  else
    Result := 1;
  end;
end;

function BlockBytes(t: Integer): Integer;
begin
  case t of
    GT_F32, GT_I32: Result := 4;
    GT_F16, GT_BF16, GT_I16: Result := 2;
    GT_I8, GT_FP8: Result := 1;
    GT_I64, GT_F64: Result := 8;
    GT_Q4_0: Result := 18;
    GT_Q4_1: Result := 20;
    GT_Q5_0: Result := 22;
    GT_Q5_1: Result := 24;
    GT_Q8_0: Result := 34;
    GT_Q2_K: Result := 84;
    GT_Q3_K: Result := 110;
    GT_Q4_K: Result := 144;
    GT_Q5_K: Result := 176;
    GT_Q6_K: Result := 210;
    GT_Q8_K: Result := 292;
    GT_IQ2_XXS: Result := 66;
    GT_IQ2_XS: Result := 74;
    GT_IQ3_XXS: Result := 98;
    GT_IQ1_S: Result := 50;
    GT_IQ4_NL: Result := 18;
    GT_MXFP4: Result := 17;
    GT_IQ3_S: Result := 110;
    GT_IQ2_S: Result := 82;
    GT_IQ4_XS: Result := 136;
    GT_IQ1_M: Result := 56;
  else
    Result := 0;
  end;
end;

function TypeName(t: Integer): string;
const
  N: array[0..30] of string = ('F32', 'F16', 'Q4_0', 'Q4_1', '?', '?', 'Q5_0', 'Q5_1',
    'Q8_0', 'Q8_1', 'Q2_K', 'Q3_K', 'Q4_K', 'Q5_K', 'Q6_K', 'Q8_K', 'IQ2_XXS',
    'IQ2_XS', 'IQ3_XXS', 'IQ1_S', 'IQ4_NL', 'IQ3_S', 'IQ2_S', 'IQ4_XS', 'I8', 'I16',
    'I32', 'I64', 'F64', 'IQ1_M', 'BF16');
begin
  if (t >= 0) and (t <= 30) then Result := N[t]
  else if t = GT_FP8 then Result := 'FP8'
  else if t = GT_MXFP4 then Result := 'MXFP4'
  else Str(t, Result);
end;

function IsFloatType(t: Integer): Boolean;
begin
  Result := (t = GT_F32) or (t = GT_F16) or (t = GT_BF16) or (t = GT_FP8);
end;

function IsSupportedType(t: Integer): Boolean;
begin
  Result := IsFloatType(t) or (t in [GT_Q4_0, GT_Q4_1, GT_Q5_0, GT_Q5_1, GT_Q8_0,
    GT_Q2_K..GT_IQ4_XS, GT_IQ1_M, GT_MXFP4]);
end;

{ ---------------------------------------------------------------- floats }

function F16Slow(h: Word): Single;
var
  sign, exp, man, bits: LongWord;
  e: LongInt;
begin
  sign := LongWord(h shr 15) shl 31;
  exp := (h shr 10) and 31;
  man := h and 1023;
  if exp = 31 then
    bits := sign or $7F800000 or (man shl 13)
  else if exp <> 0 then
    bits := sign or ((exp + 112) shl 23) or (man shl 13)
  else if man = 0 then
    bits := sign
  else
  begin
    e := 113;
    while (man and $400) = 0 do
    begin
      man := man shl 1;
      Dec(e);
    end;
    bits := sign or (LongWord(e) shl 23) or ((man and $3FF) shl 13);
  end;
  Result := PSingle(@bits)^;
end;

function F16ToF32(h: Word): Single; inline;
begin
  Result := F16Table[h];
end;

function FP8ToF32(b: Byte): Single;
var
  e, m: Integer;
begin
  e := (b shr 3) and 15;
  m := b and 7;
  if e = 0 then Result := m * (1.0 / 512)
  else if (e = 15) and (m = 7) then Result := 0
  else Result := (8 + m) * (1.0 / 8) * (LongWord(1) shl e) * (1.0 / 128);
  if b >= 128 then Result := -Result;
end;

{ --------------------------------------------------------------- kernels }

{ Arguments are moved into r10, r11, rax, rdx so one body serves both the
  Windows and the System V calling convention. Only ymm0..ymm5 are used,
  which are volatile under both. }

procedure KernelDot(dec, act, acc: Pointer); assembler; nostackframe;
asm
  {$IFDEF WIN64}
  mov r10, rcx
  mov r11, rdx
  mov rax, r8
  {$ELSE}
  mov r10, rdi
  mov r11, rsi
  mov rax, rdx
  {$ENDIF}
  vpcmpeqw ymm3, ymm3, ymm3
  vpsrlw ymm3, ymm3, 15              // sixteen int16 ones
  vmovups ymm0, [rax]
  xor rcx, rcx                       // byte offset of the 32-weight group
@next:
  vmovdqu ymm1, [r10 + rcx]
  vmovdqu ymm2, [r11 + rcx]
  vpsignb ymm2, ymm2, ymm1
  vpabsb ymm1, ymm1
  vpmaddubsw ymm1, ymm1, ymm2
  vpmaddwd ymm1, ymm1, ymm3
  vcvtdq2ps ymm1, ymm1
  vmulps ymm1, ymm1, [r10 + rcx + 256]
  mov rdx, rcx
  shr rdx, 3
  vbroadcastss ymm2, dword ptr [r11 + rdx + 256]
  vfmadd231ps ymm0, ymm1, ymm2
  add rcx, 32
  cmp rcx, 256
  jl @next
  vmovups ymm1, [r10 + 512]
  vfmadd231ps ymm0, ymm1, [r11 + 288]
  vmovups ymm1, [r10 + 544]
  vfmadd231ps ymm0, ymm1, [r11 + 320]
  vmovups [rax], ymm0
  vzeroupper
end;

procedure KernelQ8_0(src, act, acc: Pointer; groups: NativeInt); assembler; nostackframe;
asm
  {$IFDEF WIN64}
  mov r10, rcx
  mov r11, rdx
  mov rax, r8
  mov rdx, r9
  {$ELSE}
  mov r10, rdi
  mov r11, rsi
  mov rax, rdx
  mov rdx, rcx
  {$ENDIF}
  vpcmpeqw ymm3, ymm3, ymm3
  vpsrlw ymm3, ymm3, 15
  vmovups ymm0, [rax]
  xor rcx, rcx
  shl rdx, 5
@next:
  vmovdqu ymm1, [r10 + 2]
  vmovdqu ymm2, [r11 + rcx]
  vpsignb ymm2, ymm2, ymm1
  vpabsb ymm1, ymm1
  vpmaddubsw ymm1, ymm1, ymm2
  vpmaddwd ymm1, ymm1, ymm3
  vcvtdq2ps ymm1, ymm1
  vpbroadcastw xmm4, word ptr [r10]
  db $C4, $E2, $79, $13, $E4         // vcvtph2ps xmm4, xmm4 (not known to FPC 3.2)
  vbroadcastss ymm4, xmm4
  vmulps ymm1, ymm1, ymm4
  mov r9, rcx
  shr r9, 3
  vbroadcastss ymm2, dword ptr [r11 + r9 + 256]
  vfmadd231ps ymm0, ymm1, ymm2
  add r10, 34
  add rcx, 32
  cmp rcx, rdx
  jl @next
  vmovups [rax], ymm0
  vzeroupper
end;

{ Quantize 32 floats to int8. Writes the scale, returns sums of both halves. }
procedure QuantGroup(x, q, scale, sums: Pointer); assembler; nostackframe;
const
  c127: Single = 127.0;
  cTiny: Single = 1.0e-30;
  cOne: Single = 1.0;
asm
  {$IFDEF WIN64}
  mov r10, rcx
  mov r11, rdx
  mov rax, r8
  mov rdx, r9
  {$ELSE}
  mov r10, rdi
  mov r11, rsi
  mov rax, rdx
  mov rdx, rcx
  {$ENDIF}
  vmovups ymm0, [r10]
  vmovups ymm1, [r10 + 32]
  vmovups ymm2, [r10 + 64]
  vmovups ymm3, [r10 + 96]
  vpcmpeqd ymm4, ymm4, ymm4
  vpsrld ymm4, ymm4, 1               // abs mask
  vandps ymm5, ymm0, ymm4
  vmaxps ymm5, ymm5, ymm5
  vpand ymm4, ymm1, ymm4
  vmaxps ymm5, ymm5, ymm4
  vpcmpeqd ymm4, ymm4, ymm4
  vpsrld ymm4, ymm4, 1
  vpand ymm4, ymm2, ymm4
  vmaxps ymm5, ymm5, ymm4
  vpcmpeqd ymm4, ymm4, ymm4
  vpsrld ymm4, ymm4, 1
  vpand ymm4, ymm3, ymm4
  vmaxps ymm5, ymm5, ymm4
  vextractf128 xmm4, ymm5, 1
  vmaxps xmm5, xmm5, xmm4
  vpshufd xmm4, xmm5, $4E
  vmaxps xmm5, xmm5, xmm4
  vpshufd xmm4, xmm5, $B1
  vmaxss xmm5, xmm5, xmm4            // xmm5 = max |x|
  vdivss xmm4, xmm5, [rip + c127]    // scale = max / 127
  vmovss [rax], xmm4
  vmovss xmm4, [rip + cTiny]         // a group this small counts as zero
  vucomiss xmm5, xmm4
  jbe @zero
  vmovss xmm4, [rip + c127]
  vdivss xmm4, xmm4, xmm5            // inverse scale
  jmp @go
@zero:
  vxorps xmm4, xmm4, xmm4
@go:
  vbroadcastss ymm4, xmm4
  vmulps ymm0, ymm0, ymm4
  vmulps ymm1, ymm1, ymm4
  vmulps ymm2, ymm2, ymm4
  vmulps ymm3, ymm3, ymm4
  vcvtps2dq ymm0, ymm0
  vcvtps2dq ymm1, ymm1
  vcvtps2dq ymm2, ymm2
  vcvtps2dq ymm3, ymm3
  vpackssdw ymm0, ymm0, ymm1         // lanes: 0a 1a | 0b 1b
  vpermq ymm0, ymm0, $D8             // -> elements 0..15
  vpackssdw ymm2, ymm2, ymm3
  vpermq ymm2, ymm2, $D8             // -> elements 16..31
  vpacksswb ymm0, ymm0, ymm2
  vpermq ymm0, ymm0, $D8
  vmovdqu [r11], ymm0
  vpcmpeqw ymm1, ymm1, ymm1
  vpabsb ymm1, ymm1                  // thirty two uint8 ones
  vpmaddubsw ymm1, ymm1, ymm0
  vpcmpeqw ymm2, ymm2, ymm2
  vpsrlw ymm2, ymm2, 15
  vpmaddwd ymm1, ymm1, ymm2          // 8 int32 partial sums
  vextracti128 xmm2, ymm1, 1
  vphaddd xmm1, xmm1, xmm2
  vphaddd xmm1, xmm1, xmm1
  vmovq qword ptr [rdx], xmm1        // sum lo, sum hi
  vzeroupper
end;

procedure QuantizeActivation(x: PSingle; n: NativeInt; dst: PActChunk);
var
  c, g: Integer;
  left: NativeInt;
  tmp: array[0..31] of Single;
  sums: array[0..1] of LongInt;
  p: PSingle;
begin
  left := n;
  while left > 0 do
  begin
    for g := 0 to 7 do
    begin
      if left >= 32 then p := x
      else
      begin
        FillChar(tmp, SizeOf(tmp), 0);
        if left > 0 then Move(x^, tmp, left * 4);
        p := @tmp[0];
      end;
      QuantGroup(p, @dst^.q[g * 32], @dst^.s[g], @sums[0]);
      dst^.bsum[2 * g] := dst^.s[g] * sums[0];
      dst^.bsum[2 * g + 1] := dst^.s[g] * sums[1];
      Inc(x, 32);
      Dec(left, 32);
    end;
    Inc(dst);
  end;
end;

{ ------------------------------------------------------- nibble unpacking }

{ 16 bytes -> 32 codes through a 16-entry table: low nibbles first, then high. }
procedure Unpack16(src, dst, lut: Pointer); assembler; nostackframe;
asm
  {$IFDEF WIN64}
  mov r10, rcx
  mov r11, rdx
  mov rax, r8
  {$ELSE}
  mov r10, rdi
  mov r11, rsi
  mov rax, rdx
  {$ENDIF}
  vmovdqu xmm0, [r10]
  vmovdqu xmm2, [rax]
  vpsrlw xmm1, xmm0, 4
  vpcmpeqw xmm3, xmm3, xmm3
  vpsrlw xmm3, xmm3, 12
  vpackuswb xmm3, xmm3, xmm3         // 0x0F bytes
  vpand xmm0, xmm0, xmm3
  vpand xmm1, xmm1, xmm3
  vpshufb xmm0, xmm2, xmm0
  vpshufb xmm1, xmm2, xmm1
  vmovdqu [r11], xmm0
  vmovdqu [r11 + 16], xmm1
end;

{ 32 bytes -> 64 codes: 32 low nibbles, then 32 high nibbles (Q4_K layout). }
procedure Unpack32(src, dst, lut: Pointer); assembler; nostackframe;
asm
  {$IFDEF WIN64}
  mov r10, rcx
  mov r11, rdx
  mov rax, r8
  {$ELSE}
  mov r10, rdi
  mov r11, rsi
  mov rax, rdx
  {$ENDIF}
  vmovdqu ymm0, [r10]
  vbroadcasti128 ymm2, [rax]
  vpsrlw ymm1, ymm0, 4
  vpcmpeqw ymm3, ymm3, ymm3
  vpsrlw ymm3, ymm3, 12
  vpackuswb ymm3, ymm3, ymm3
  vpand ymm0, ymm0, ymm3
  vpand ymm1, ymm1, ymm3
  vpshufb ymm0, ymm2, ymm0
  vpshufb ymm1, ymm2, ymm1
  vmovdqu [r11], ymm0
  vmovdqu [r11 + 32], ymm1
  vzeroupper
end;

type
  TQ6Consts = array[0..5] of array[0..31] of Byte;   // 0F 03 0C 30 C0 20

var
  Q6C: TQ6Consts;
  LutId, LutM8, LutIQ4, LutMX: array[0..15] of ShortInt;

{ One half super-block of Q6_K: ql (64 bytes) + qh (32 bytes) -> 128 codes. }
procedure UnpackQ6(ql, dst, consts, qh: Pointer); assembler; nostackframe;
asm
  {$IFDEF WIN64}
  mov r10, rcx
  mov r11, rdx
  mov rax, r8
  mov rdx, r9
  {$ELSE}
  mov r10, rdi
  mov r11, rsi
  mov rax, rdx
  mov rdx, rcx
  {$ENDIF}
  vmovdqu ymm0, [r10]                // ql[0..31]
  vmovdqu ymm1, [r10 + 32]           // ql[32..63]
  vmovdqu ymm2, [rdx]                // qh
  vmovdqu ymm5, [rax + 160]          // 32
  // element l
  vpand ymm3, ymm0, [rax]
  vpand ymm4, ymm2, [rax + 32]
  vpsllw ymm4, ymm4, 4
  vpor ymm3, ymm3, ymm4
  vpsubb ymm3, ymm3, ymm5
  vmovdqu [r11], ymm3
  // element l + 32
  vpand ymm3, ymm1, [rax]
  vpand ymm4, ymm2, [rax + 64]
  vpsllw ymm4, ymm4, 2
  vpor ymm3, ymm3, ymm4
  vpsubb ymm3, ymm3, ymm5
  vmovdqu [r11 + 32], ymm3
  // element l + 64
  vpsrlw ymm3, ymm0, 4
  vpand ymm3, ymm3, [rax]
  vpand ymm4, ymm2, [rax + 96]
  vpor ymm3, ymm3, ymm4
  vpsubb ymm3, ymm3, ymm5
  vmovdqu [r11 + 64], ymm3
  // element l + 96
  vpsrlw ymm3, ymm1, 4
  vpand ymm3, ymm3, [rax]
  vpand ymm4, ymm2, [rax + 128]
  vpsrlw ymm4, ymm4, 2
  vpor ymm3, ymm3, ymm4
  vpsubb ymm3, ymm3, ymm5
  vmovdqu [r11 + 96], ymm3
  vzeroupper
end;

{ ---------------------------------------------------------------- decoders }

procedure SetSub(var d: TDec; k: Integer; m, b: Single); inline;
var
  p: PSingle;
begin
  p := @d.mul[(k shr 1) * 8 + (k and 1) * 4];
  p[0] := m; p[1] := m; p[2] := m; p[3] := m;
  d.bias[k] := b;
end;

procedure Set32(var d: TDec; g: Integer; m, b: Single); inline;
begin
  SetSub(d, 2 * g, m, b);
  SetSub(d, 2 * g + 1, m, b);
end;

{ per-byte v - c, valid for v < 128 and c <= 128 }
function SubBytes(v: QWord; c: Byte): QWord; inline;
begin
  Result := ((v or QWord($8080808080808080)) - c * QWord($0101010101010101))
            xor QWord($8080808080808080);
end;

function ApplySigns(g: QWord; signs: Byte): QWord; inline;
var
  m: QWord;
begin
  m := SignMask[signs];
  Result := (g xor m) + (m and QWord($0101010101010101));
end;

procedure DecodeClassic(t: Integer; src: PByte; groups: Integer; var d: TDec);
var
  g, j: Integer;
  dd, mm: Single;
  qh, mxbits: LongWord;
  c: PShortInt;
  q: PByte;
begin
  for g := 0 to groups - 1 do
  begin
    c := @d.codes[g * 32];
    dd := F16ToF32(PWord(src)^);
    case t of
      GT_Q4_0:
        begin
          Unpack16(src + 2, c, @LutM8);
          Set32(d, g, dd, 0);
        end;
      GT_IQ4_NL:
        begin
          Unpack16(src + 2, c, @LutIQ4);
          Set32(d, g, dd, 0);
        end;
      GT_MXFP4:
        begin
          { 1 byte E8M0 scale (half-weighted: table holds doubled values) + 16 nibble bytes }
          case src[0] of
            0: mxbits := $00200000;
            1: mxbits := $00400000;
          else
            mxbits := LongWord(src[0] - 1) shl 23;
          end;
          dd := PSingle(@mxbits)^;
          Unpack16(src + 1, c, @LutMX);
          Set32(d, g, dd, 0);
        end;
      GT_Q4_1:
        begin
          Unpack16(src + 4, c, @LutId);
          Set32(d, g, dd, F16ToF32(PWord(src + 2)^));
        end;
      GT_Q5_0, GT_Q5_1:
        begin
          mm := 0;
          q := src + 2;
          if t = GT_Q5_1 then
          begin
            mm := F16ToF32(PWord(q)^);
            Inc(q, 2);
          end;
          qh := PLongWord(q)^;
          Unpack16(q + 4, c, @LutId);
          for j := 0 to 15 do
          begin
            c[j] := c[j] or (((qh shr j) and 1) shl 4);
            c[j + 16] := c[j + 16] or (((qh shr (j + 16)) and 1) shl 4);
          end;
          if t = GT_Q5_0 then
            for j := 0 to 31 do c[j] := c[j] - 16;
          Set32(d, g, dd, mm);
        end;
      GT_Q8_0:
        begin
          Move((src + 2)^, c^, 32);
          Set32(d, g, dd, 0);
        end;
    end;
    Inc(src, BlockBytes(t));
  end;
end;

procedure DecodeQ4_K(src: PByte; var d: TDec);
var
  j, g, sc, mn: Integer;
  dd, dmin: Single;
  s: PByte;
begin
  dd := F16ToF32(PWord(src)^);
  dmin := F16ToF32(PWord(src + 2)^);
  s := src + 4;
  for g := 0 to 7 do
  begin
    if g < 4 then
    begin
      sc := s[g] and 63;
      mn := s[g + 4] and 63;
    end
    else
    begin
      sc := (s[g + 4] and 15) or ((s[g - 4] shr 6) shl 4);
      mn := (s[g + 4] shr 4) or ((s[g] shr 6) shl 4);
    end;
    Set32(d, g, dd * sc, -dmin * mn);
  end;
  for j := 0 to 3 do
    Unpack32(src + 16 + j * 32, @d.codes[j * 64], @LutId);
end;

procedure DecodeQ5_K(src: PByte; var d: TDec);
var
  j, g, i, sc, mn: Integer;
  dd, dmin: Single;
  s, qh: PByte;
  c: PQWord;
  h: QWord;
begin
  dd := F16ToF32(PWord(src)^);
  dmin := F16ToF32(PWord(src + 2)^);
  s := src + 4;
  qh := src + 16;
  for g := 0 to 7 do
  begin
    if g < 4 then
    begin
      sc := s[g] and 63;
      mn := s[g + 4] and 63;
    end
    else
    begin
      sc := (s[g + 4] and 15) or ((s[g - 4] shr 6) shl 4);
      mn := (s[g + 4] shr 4) or ((s[g] shr 6) shl 4);
    end;
    Set32(d, g, dd * sc, -dmin * mn);
  end;
  for j := 0 to 3 do
  begin
    Unpack32(src + 48 + j * 32, @d.codes[j * 64], @LutId);
    c := @d.codes[j * 64];
    for i := 0 to 7 do
    begin
      h := PQWord(qh)[i and 3] shr (2 * j + (i shr 2));
      c[i] := c[i] or ((h and QWord($0101010101010101)) shl 4);
    end;
  end;
end;

procedure DecodeQ6_K(src: PByte; var d: TDec);
var
  n, k: Integer;
  dd: Single;
  sc: PShortInt;
begin
  dd := F16ToF32(PWord(src + 208)^);
  sc := PShortInt(src + 192);
  for n := 0 to 1 do
    UnpackQ6(src + n * 64, @d.codes[n * 128], @Q6C, src + 128 + n * 32);
  for k := 0 to 15 do
    SetSub(d, k, dd * sc[k], 0);
end;

procedure DecodeQ2_K(src: PByte; var d: TDec);
var
  n, j, h, k, sc: Integer;
  dd, dmin: Single;
  q: PByte;
  c: PQWord;
begin
  dd := F16ToF32(PWord(src + 80)^);
  dmin := F16ToF32(PWord(src + 82)^);
  c := @d.codes[0];
  k := 0;
  q := src + 16;
  for n := 0 to 1 do
  begin
    for j := 0 to 3 do
      for h := 0 to 1 do
      begin
        sc := src[k];
        SetSub(d, k, dd * (sc and 15), -dmin * (sc shr 4));
        c[0] := (PQWord(q + h * 16)[0] shr (2 * j)) and QWord($0303030303030303);
        c[1] := (PQWord(q + h * 16)[1] shr (2 * j)) and QWord($0303030303030303);
        Inc(c, 2);
        Inc(k);
      end;
    Inc(q, 32);
  end;
end;

procedure DecodeQ3_K(src: PByte; var d: TDec);
var
  n, j, h, k, i, bit: Integer;
  dd: Single;
  q, hm: PByte;
  c: PQWord;
  v, hb: QWord;
  aux: array[0..3] of LongWord;
  tmp: LongWord;
  sc: PShortInt;
begin
  dd := F16ToF32(PWord(src + 108)^);
  hm := src;
  q := src + 32;
  Move((src + 96)^, aux, 12);
  tmp := aux[2];
  aux[2] := ((aux[0] shr 4) and $0F0F0F0F) or (((tmp shr 4) and $03030303) shl 4);
  aux[3] := ((aux[1] shr 4) and $0F0F0F0F) or (((tmp shr 6) and $03030303) shl 4);
  aux[0] := (aux[0] and $0F0F0F0F) or (((tmp shr 0) and $03030303) shl 4);
  aux[1] := (aux[1] and $0F0F0F0F) or (((tmp shr 2) and $03030303) shl 4);
  sc := @aux[0];
  c := @d.codes[0];
  k := 0;
  bit := 0;
  for n := 0 to 1 do
  begin
    for j := 0 to 3 do
    begin
      for h := 0 to 1 do
      begin
        SetSub(d, k, dd * (sc[k] - 32), 0);
        for i := 0 to 1 do
        begin
          v := (PQWord(q + h * 16)[i] shr (2 * j)) and QWord($0303030303030303);
          hb := (PQWord(hm + h * 16)[i] shr bit) and QWord($0101010101010101);
          c[i] := SubBytes(v or (hb shl 2), 4);
        end;
        Inc(c, 2);
        Inc(k);
      end;
      Inc(bit);
    end;
    Inc(q, 32);
  end;
end;

procedure DecodeIQ(t: Integer; src: PByte; var d: TDec);
var
  ib, l, j, k, idx, sg: Integer;
  dd, dl, dl2, db1, db2, delta: Single;
  c: PQWord;
  pc: PShortInt;
  aux: LongWord;
  w: Word;
  g: QWord;
  qs, qh: PByte;
  sc: PWord;
  ds: array[0..3] of Single;
begin
  c := @d.codes[0];
  if t <> GT_IQ1_M then dd := F16ToF32(PWord(src)^) else dd := 0;
  case t of
    GT_IQ2_XXS:
      for ib := 0 to 7 do
      begin
        qs := src + 2 + 8 * ib;
        aux := PLongWord(qs + 4)^;
        Set32(d, ib, dd * (0.5 + (aux shr 28)) * 0.25, 0);
        for l := 0 to 3 do
          c[ib * 4 + l] := ApplySigns(iq2xxs_grid[qs[l]], ksigns_iq2xs[(aux shr (7 * l)) and 127]);
      end;
    GT_IQ2_XS:
      for ib := 0 to 7 do
      begin
        sg := src[66 + ib];
        SetSub(d, 2 * ib, dd * (0.5 + (sg and 15)) * 0.25, 0);
        SetSub(d, 2 * ib + 1, dd * (0.5 + (sg shr 4)) * 0.25, 0);
        for l := 0 to 3 do
        begin
          w := PWord(src + 2)[4 * ib + l];
          c[ib * 4 + l] := ApplySigns(iq2xs_grid[w and 511], ksigns_iq2xs[w shr 9]);
        end;
      end;
    GT_IQ2_S:
      for ib := 0 to 7 do
      begin
        sg := src[74 + ib];
        SetSub(d, 2 * ib, dd * (0.5 + (sg and 15)) * 0.25, 0);
        SetSub(d, 2 * ib + 1, dd * (0.5 + (sg shr 4)) * 0.25, 0);
        qs := src + 2 + 4 * ib;
        k := src[66 + ib];                      // qh
        for l := 0 to 3 do
        begin
          idx := qs[l] or ((k shl (8 - 2 * l)) and $300);
          c[ib * 4 + l] := ApplySigns(iq2s_grid[idx], qs[32 + l]);
        end;
      end;
    GT_IQ3_XXS:
      for ib := 0 to 7 do
      begin
        aux := PLongWord(src + 66 + 4 * ib)^;
        Set32(d, ib, dd * (0.5 + (aux shr 28)) * 0.5, 0);
        qs := src + 2 + 8 * ib;
        for l := 0 to 3 do
        begin
          g := QWord(iq3xxs_grid[qs[2 * l]]) or (QWord(iq3xxs_grid[qs[2 * l + 1]]) shl 32);
          c[ib * 4 + l] := ApplySigns(g, ksigns_iq2xs[(aux shr (7 * l)) and 127]);
        end;
      end;
    GT_IQ3_S:
      for ib := 0 to 7 do
      begin
        sg := src[106 + ib div 2];
        if Odd(ib) then sg := sg shr 4 else sg := sg and 15;
        Set32(d, ib, dd * (1 + 2 * sg), 0);
        qs := src + 2 + 8 * ib;
        k := src[66 + ib];                      // qh
        qh := src + 74 + 4 * ib;                // signs
        for l := 0 to 3 do
        begin
          g := QWord(iq3s_grid[qs[2 * l] or ((k shl (8 - 2 * l)) and 256)]) or
               (QWord(iq3s_grid[qs[2 * l + 1] or ((k shl (7 - 2 * l)) and 256)]) shl 32);
          c[ib * 4 + l] := ApplySigns(g, qh[l]);
        end;
      end;
    { The IQ1 formats add +-1/8 to the grid: store codes as 8*grid+-1. }
    GT_IQ1_S:
      for ib := 0 to 7 do
      begin
        w := PWord(src + 34)[ib];
        dl := dd * (2 * ((w shr 12) and 7) + 1) * 0.125;
        if (w and $8000) <> 0 then delta := -1 else delta := 1;
        Set32(d, ib, dl, 0);
        qs := src + 2 + 4 * ib;
        for l := 0 to 3 do
        begin
          g := iq1s_grid[qs[l] or (((w shr (3 * l)) and 7) shl 8)];
          pc := @d.codes[ib * 32 + l * 8];
          for j := 0 to 7 do
            pc[j] := 8 * ShortInt(Byte(g shr (8 * j))) + Round(delta);
        end;
      end;
    GT_IQ1_M:
      begin
        sc := PWord(src + 48);
        dd := F16ToF32(Word((sc[0] shr 12) or ((sc[1] shr 8) and $00F0) or
                            ((sc[2] shr 4) and $0F00) or (sc[3] and $F000)));
        for ib := 0 to 7 do
        begin
          ds[0] := dd * (2 * ((sc[ib div 2] >> (6 * (ib mod 2))) and 7) + 1) * 0.125;
          dl2 := dd * (2 * ((sc[ib div 2] >> (6 * (ib mod 2) + 3)) and 7) + 1) * 0.125;
          SetSub(d, 2 * ib, ds[0], 0);
          SetSub(d, 2 * ib + 1, dl2, 0);
          qs := src + 4 * ib;
          qh := src + 32 + 2 * ib;
          for l := 0 to 3 do
          begin
            if Odd(l) then idx := qs[l] or ((qh[l div 2] shl 4) and $700)
            else idx := qs[l] or ((qh[l div 2] shl 8) and $700);
            if Odd(l) then sg := qh[l div 2] and $80 else sg := qh[l div 2] and $08;
            if sg <> 0 then k := -1 else k := 1;
            g := iq1s_grid[idx];
            pc := @d.codes[ib * 32 + l * 8];
            for j := 0 to 7 do
              pc[j] := 8 * ShortInt(Byte(g shr (8 * j))) + k;
          end;
        end;
      end;
    GT_IQ4_XS:
      for ib := 0 to 7 do
      begin
        k := ((src[4 + ib div 2] shr (4 * (ib mod 2))) and 15) or
             (((PWord(src + 2)^ shr (2 * ib)) and 3) shl 4);
        Set32(d, ib, dd * (k - 32), 0);
        Unpack16(src + 8 + 16 * ib, @d.codes[32 * ib], @LutIQ4);
      end;
  end;
end;

procedure DecodeChunk(t: Integer; src: PByte; n: Integer; var d: TDec);
var
  i: Integer;
begin
  case t of
    GT_Q4_0, GT_Q4_1, GT_Q5_0, GT_Q5_1, GT_Q8_0, GT_IQ4_NL, GT_MXFP4:
      begin
        DecodeClassic(t, src, n div 32, d);
        if n < CHUNK then
        begin
          FillChar(d.codes[n], CHUNK - n, 0);
          for i := n div 32 to 7 do Set32(d, i, 0, 0);
        end;
      end;
    GT_Q4_K: DecodeQ4_K(src, d);
    GT_Q5_K: DecodeQ5_K(src, d);
    GT_Q6_K: DecodeQ6_K(src, d);
    GT_Q2_K: DecodeQ2_K(src, d);
    GT_Q3_K: DecodeQ3_K(src, d);
    GT_Q8_K:
      begin
        Move((src + 4)^, d.codes, 256);
        for i := 0 to 7 do Set32(d, i, PSingle(src)^, 0);
      end;
  else
    DecodeIQ(t, src, d);
  end;
end;

procedure DequantizeRow(t: Integer; src: PByte; dst: PSingle; n: NativeInt);
var
  i: NativeInt;
  m, k: Integer;
  d: TDec;
  b: Single;
begin
  case t of
    GT_F32: Move(src^, dst^, n * 4);
    GT_F16: for i := 0 to n - 1 do dst[i] := F16Table[PWord(src)[i]];
    GT_BF16: for i := 0 to n - 1 do PLongWord(dst)[i] := LongWord(PWord(src)[i]) shl 16;
    GT_FP8: for i := 0 to n - 1 do dst[i] := FP8ToF32(src[i]);
  else
    while n > 0 do
    begin
      if n > CHUNK then m := CHUNK else m := n;
      DecodeChunk(t, src, m, d);
      for k := 0 to m - 1 do
      begin
        b := d.bias[k shr 4];
        dst[k] := d.mul[(k shr 5) * 8 + ((k shr 4) and 1) * 4] * d.codes[k] + b;
      end;
      Inc(src, (m div BlockElems(t)) * BlockBytes(t));
      Inc(dst, m);
      Dec(n, m);
    end;
  end;
end;

{ acc += sum over weight groups of m[g] * (nibbles . activations) }
procedure KernelNib(src, act, acc, m: Pointer; groups, stride: NativeInt); assembler;
asm
  {$IFDEF WIN64}
  mov r10, rcx
  mov r11, rdx
  mov rax, r8
  mov rdx, r9
  {$ELSE}
  mov r10, rdi
  mov r11, rsi
  mov rax, rdx
  mov rdx, rcx
  {$ENDIF}
  mov r8, groups
  mov r9, stride
  vpcmpeqw ymm3, ymm3, ymm3
  vpsrlw ymm3, ymm3, 15
  mov ecx, $0F0F0F0F
  vmovd xmm5, ecx
  vpbroadcastd ymm5, xmm5
  vmovups ymm0, [rax]
  xor rcx, rcx                       // group number
  test r9, r9
  jz @q4k
@q40:                                // 16 bytes: low nibbles, then high
  vmovdqu xmm1, [r10]
  vpsrlw xmm4, xmm1, 4
  vinserti128 ymm1, ymm1, xmm4, 1
  vpand ymm1, ymm1, ymm5
  vpmaddubsw ymm1, ymm1, [r11]
  vpmaddwd ymm1, ymm1, ymm3
  vcvtdq2ps ymm1, ymm1
  vbroadcastss ymm2, dword ptr [rdx + rcx*4]
  vfmadd231ps ymm0, ymm1, ymm2
  add r10, r9
  add r11, 32
  add rcx, 1
  cmp rcx, r8
  jl @q40
  jmp @done
@q4k:                                // 32 bytes: 32 low nibbles, then 32 high
  vmovdqu ymm1, [r10]
  vpand ymm2, ymm1, ymm5
  vpsrlw ymm1, ymm1, 4
  vpand ymm1, ymm1, ymm5
  vpmaddubsw ymm2, ymm2, [r11]
  vpmaddubsw ymm1, ymm1, [r11 + 32]
  vpmaddwd ymm2, ymm2, ymm3
  vpmaddwd ymm1, ymm1, ymm3
  vcvtdq2ps ymm2, ymm2
  vcvtdq2ps ymm1, ymm1
  vbroadcastss ymm4, dword ptr [rdx + rcx*4]
  vmulps ymm2, ymm2, ymm4
  vbroadcastss ymm4, dword ptr [rdx + rcx*4 + 4]
  vfmadd231ps ymm0, ymm1, ymm4
  vaddps ymm0, ymm0, ymm2
  add r10, 32
  add r11, 64
  add rcx, 2
  cmp rcx, r8
  jl @q4k
@done:
  vmovups [rax], ymm0
  vzeroupper
end;

procedure DotChunkQ4_0(src: PByte; act: PActChunk; var acc: TAcc; groups: NativeInt);
var
  m: array[0..7] of Single;
  g: Integer;
  d, extra: Single;
begin
  extra := 0;
  for g := 0 to groups - 1 do
  begin
    d := F16ToF32(PWord(src + g * 18)^);
    { the activation scale is folded in here, the kernel gets the product }
    m[g] := d * act^.s[g];
    extra := extra - 8 * d * (act^.bsum[2 * g] + act^.bsum[2 * g + 1]);
  end;
  KernelNib(src + 2, @act^.q[0], @acc, @m[0], groups, 18);
  acc[0] := acc[0] + extra;
end;

procedure DotChunkQ4_K(src: PByte; act: PActChunk; var acc: TAcc);
var
  m: array[0..7] of Single;
  sc: PByte;
  g, ds, mn: Integer;
  d, dmin, extra: Single;
begin
  d := F16ToF32(PWord(src)^);
  dmin := F16ToF32(PWord(src + 2)^);
  sc := src + 4;
  extra := 0;
  for g := 0 to 7 do
  begin
    if g < 4 then
    begin
      ds := sc[g] and 63;
      mn := sc[g + 4] and 63;
    end
    else
    begin
      ds := (sc[g + 4] and $0F) or ((sc[g - 4] shr 6) shl 4);
      mn := (sc[g + 4] shr 4) or ((sc[g] shr 6) shl 4);
    end;
    m[g] := d * ds * act^.s[g];
    extra := extra - dmin * mn * (act^.bsum[2 * g] + act^.bsum[2 * g + 1]);
  end;
  KernelNib(src + 16, @act^.q[0], @acc, @m[0], 8, 0);
  acc[0] := acc[0] + extra;
end;

{ ------------------------------------------------------------ float math }

procedure DotF32x32(a, b, res: Pointer; blocks: NativeInt); assembler; nostackframe;
asm
  {$IFDEF WIN64}
  mov r10, rcx
  mov r11, rdx
  mov rax, r8
  mov rdx, r9
  {$ELSE}
  mov r10, rdi
  mov r11, rsi
  mov rax, rdx
  mov rdx, rcx
  {$ENDIF}
  vxorps ymm0, ymm0, ymm0
  vxorps ymm1, ymm1, ymm1
  vxorps ymm2, ymm2, ymm2
  vxorps ymm3, ymm3, ymm3
@next:
  vmovups ymm4, [r10]
  vmovups ymm5, [r10 + 32]
  vfmadd231ps ymm0, ymm4, [r11]
  vfmadd231ps ymm1, ymm5, [r11 + 32]
  vmovups ymm4, [r10 + 64]
  vmovups ymm5, [r10 + 96]
  vfmadd231ps ymm2, ymm4, [r11 + 64]
  vfmadd231ps ymm3, ymm5, [r11 + 96]
  add r10, 128
  add r11, 128
  dec rdx
  jnz @next
  vaddps ymm0, ymm0, ymm1
  vaddps ymm2, ymm2, ymm3
  vaddps ymm0, ymm0, ymm2
  vextractf128 xmm1, ymm0, 1
  vaddps xmm0, xmm0, xmm1
  vhaddps xmm0, xmm0, xmm0
  vhaddps xmm0, xmm0, xmm0
  vmovss [rax], xmm0
  vzeroupper
end;

function DotF32(a, b: PSingle; n: NativeInt): Single;
var
  i: NativeInt;
begin
  Result := 0;
  if n >= 32 then DotF32x32(a, b, @Result, n div 32);
  for i := n and not NativeInt(31) to n - 1 do
    Result := Result + a[i] * b[i];
end;

procedure DotBF16x32(a, b, res: Pointer; blocks: NativeInt); assembler; nostackframe;
asm
  {$IFDEF WIN64}
  mov rax, rcx
  mov r11, rdx
  mov r10, r8
  mov rdx, r9
  {$ELSE}
  mov rax, rdi
  mov r11, rsi
  mov r10, rdx
  mov rdx, rcx
  {$ENDIF}
  vxorps ymm0, ymm0, ymm0
  vxorps ymm1, ymm1, ymm1
@next:
  vmovdqu xmm2, [rax]
  vmovdqu xmm3, [rax + 16]
  vmovdqu xmm4, [rax + 32]
  vmovdqu xmm5, [rax + 48]
  vpmovzxwd ymm2, xmm2
  vpmovzxwd ymm3, xmm3
  vpmovzxwd ymm4, xmm4
  vpmovzxwd ymm5, xmm5
  vpslld ymm2, ymm2, 16
  vpslld ymm3, ymm3, 16
  vpslld ymm4, ymm4, 16
  vpslld ymm5, ymm5, 16
  vfmadd231ps ymm0, ymm2, [r11]
  vfmadd231ps ymm1, ymm3, [r11 + 32]
  vfmadd231ps ymm0, ymm4, [r11 + 64]
  vfmadd231ps ymm1, ymm5, [r11 + 96]
  add rax, 64
  add r11, 128
  dec rdx
  jnz @next
  vaddps ymm0, ymm0, ymm1
  vextractf128 xmm1, ymm0, 1
  vaddps xmm0, xmm0, xmm1
  vhaddps xmm0, xmm0, xmm0
  vhaddps xmm0, xmm0, xmm0
  vmovss [r10], xmm0
  vzeroupper
end;

{ vcvtph2ps is emitted as bytes: FPC 3.2 does not know it }
procedure DotF16x32(a, b, res: Pointer; blocks: NativeInt); assembler; nostackframe;
asm
  {$IFDEF WIN64}
  mov rax, rcx
  mov r11, rdx
  mov r10, r8
  mov rdx, r9
  {$ELSE}
  mov rax, rdi
  mov r11, rsi
  mov r10, rdx
  mov rdx, rcx
  {$ENDIF}
  vxorps ymm0, ymm0, ymm0
  vxorps ymm1, ymm1, ymm1
@next:
  db $C4,$E2,$7D,$13,$10             // vcvtph2ps ymm2, [rax]
  db $C4,$E2,$7D,$13,$58,$10         // vcvtph2ps ymm3, [rax+16]
  db $C4,$E2,$7D,$13,$60,$20         // vcvtph2ps ymm4, [rax+32]
  db $C4,$E2,$7D,$13,$68,$30         // vcvtph2ps ymm5, [rax+48]
  vfmadd231ps ymm0, ymm2, [r11]
  vfmadd231ps ymm1, ymm3, [r11 + 32]
  vfmadd231ps ymm0, ymm4, [r11 + 64]
  vfmadd231ps ymm1, ymm5, [r11 + 96]
  add rax, 64
  add r11, 128
  dec rdx
  jnz @next
  vaddps ymm0, ymm0, ymm1
  vextractf128 xmm1, ymm0, 1
  vaddps xmm0, xmm0, xmm1
  vhaddps xmm0, xmm0, xmm0
  vhaddps xmm0, xmm0, xmm0
  vmovss [r10], xmm0
  vzeroupper
end;

function DotBF16(a: PWord; b: PSingle; n: NativeInt): Single;
var
  i: NativeInt;
  w: LongWord;
begin
  Result := 0;
  if n >= 32 then DotBF16x32(a, b, @Result, n div 32);
  for i := n and not NativeInt(31) to n - 1 do
  begin
    w := LongWord(a[i]) shl 16;
    Result := Result + PSingle(@w)^ * b[i];
  end;
end;

function DotF16(a: PWord; b: PSingle; n: NativeInt): Single;
var
  i: NativeInt;
begin
  Result := 0;
  if n >= 32 then DotF16x32(a, b, @Result, n div 32);
  for i := n and not NativeInt(31) to n - 1 do
    Result := Result + F16Table[a[i]] * b[i];
end;

procedure AxpyBlocks(dst, src, a: Pointer; blocks: NativeInt); assembler; nostackframe;
asm
  {$IFDEF WIN64}
  mov r10, rcx
  mov r11, rdx
  mov rax, r8
  mov rdx, r9
  {$ELSE}
  mov r10, rdi
  mov r11, rsi
  mov rax, rdx
  mov rdx, rcx
  {$ENDIF}
  vbroadcastss ymm0, dword ptr [rax]
@next:
  vmovups ymm1, [r10]
  vmovups ymm2, [r10 + 32]
  vfmadd231ps ymm1, ymm0, [r11]
  vfmadd231ps ymm2, ymm0, [r11 + 32]
  vmovups [r10], ymm1
  vmovups [r10 + 32], ymm2
  add r10, 64
  add r11, 64
  dec rdx
  jnz @next
  vzeroupper
end;

procedure Axpy(dst, src: PSingle; a: Single; n: NativeInt);
var
  i: NativeInt;
begin
  if n >= 16 then AxpyBlocks(dst, src, @a, n div 16);
  for i := n and not NativeInt(15) to n - 1 do
    dst[i] := dst[i] + a * src[i];
end;

procedure SiluMul8(dst, g, u: Pointer; blocks: NativeInt); assembler; nostackframe;
asm
  {$IFDEF WIN64}
  mov r10, rcx
  mov r11, rdx
  mov rax, r8
  mov rdx, r9
  {$ELSE}
  mov r10, rdi
  mov r11, rsi
  mov rax, rdx
  mov rdx, rcx
  {$ENDIF}
@next:
  vmovups ymm4, [r11]
  vxorps ymm0, ymm0, ymm0
  vsubps ymm0, ymm0, ymm4
  mov ecx, $42B00000
  vmovd xmm1, ecx
  vpbroadcastd ymm1, xmm1
  vminps ymm0, ymm0, ymm1
  mov ecx, $C2AE0000
  vmovd xmm1, ecx
  vpbroadcastd ymm1, xmm1
  vmaxps ymm0, ymm0, ymm1
  mov ecx, $3FB8AA3B
  vmovd xmm1, ecx
  vpbroadcastd ymm1, xmm1
  vmulps ymm1, ymm0, ymm1
  vroundps ymm1, ymm1, 0
  mov ecx, $3F318000
  vmovd xmm2, ecx
  vpbroadcastd ymm2, xmm2
  vfnmadd231ps ymm0, ymm1, ymm2
  mov ecx, $B95E8083
  vmovd xmm2, ecx
  vpbroadcastd ymm2, xmm2
  vfnmadd231ps ymm0, ymm1, ymm2
  mov ecx, $3AB60B61
  vmovd xmm2, ecx
  vpbroadcastd ymm2, xmm2
  mov ecx, $3C088889
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vfmadd213ps ymm2, ymm0, ymm3
  mov ecx, $3D2AAAAB
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vfmadd213ps ymm2, ymm0, ymm3
  mov ecx, $3E2AAAAB
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vfmadd213ps ymm2, ymm0, ymm3
  mov ecx, $3F000000
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vfmadd213ps ymm2, ymm0, ymm3
  mov ecx, $3F800000
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vfmadd213ps ymm2, ymm0, ymm3
  mov ecx, $3F800000
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vfmadd213ps ymm2, ymm0, ymm3
  vcvtps2dq ymm1, ymm1
  mov ecx, $0000007F
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vpaddd ymm1, ymm1, ymm3
  vpslld ymm1, ymm1, 23
  vmulps ymm0, ymm2, ymm1
  mov ecx, $3F800000
  vmovd xmm1, ecx
  vpbroadcastd ymm1, xmm1
  vaddps ymm0, ymm0, ymm1
  vmulps ymm4, ymm4, [rax]
  vdivps ymm4, ymm4, ymm0
  vmovups [r10], ymm4
  add r10, 32
  add r11, 32
  add rax, 32
  dec rdx
  jnz @next
  vzeroupper
end;

procedure Exp8(dst, x, sub: Pointer; blocks: NativeInt); assembler; nostackframe;
asm
  {$IFDEF WIN64}
  mov r10, rcx
  mov r11, rdx
  mov rax, r8
  mov rdx, r9
  {$ELSE}
  mov r10, rdi
  mov r11, rsi
  mov rax, rdx
  mov rdx, rcx
  {$ENDIF}
  vbroadcastss ymm4, dword ptr [rax]
@next:
  vmovups ymm0, [r11]
  vsubps ymm0, ymm0, ymm4
  mov ecx, $42B00000
  vmovd xmm1, ecx
  vpbroadcastd ymm1, xmm1
  vminps ymm0, ymm0, ymm1
  mov ecx, $C2AE0000
  vmovd xmm1, ecx
  vpbroadcastd ymm1, xmm1
  vmaxps ymm0, ymm0, ymm1
  mov ecx, $3FB8AA3B
  vmovd xmm1, ecx
  vpbroadcastd ymm1, xmm1
  vmulps ymm1, ymm0, ymm1
  vroundps ymm1, ymm1, 0
  mov ecx, $3F318000
  vmovd xmm2, ecx
  vpbroadcastd ymm2, xmm2
  vfnmadd231ps ymm0, ymm1, ymm2
  mov ecx, $B95E8083
  vmovd xmm2, ecx
  vpbroadcastd ymm2, xmm2
  vfnmadd231ps ymm0, ymm1, ymm2
  mov ecx, $3AB60B61
  vmovd xmm2, ecx
  vpbroadcastd ymm2, xmm2
  mov ecx, $3C088889
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vfmadd213ps ymm2, ymm0, ymm3
  mov ecx, $3D2AAAAB
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vfmadd213ps ymm2, ymm0, ymm3
  mov ecx, $3E2AAAAB
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vfmadd213ps ymm2, ymm0, ymm3
  mov ecx, $3F000000
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vfmadd213ps ymm2, ymm0, ymm3
  mov ecx, $3F800000
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vfmadd213ps ymm2, ymm0, ymm3
  mov ecx, $3F800000
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vfmadd213ps ymm2, ymm0, ymm3
  vcvtps2dq ymm1, ymm1
  mov ecx, $0000007F
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vpaddd ymm1, ymm1, ymm3
  vpslld ymm1, ymm1, 23
  vmulps ymm0, ymm2, ymm1
  vmovups [r10], ymm0
  add r10, 32
  add r11, 32
  dec rdx
  jnz @next
  vzeroupper
end;

{ dst[i] := a[i] * b[i] * s ; blocks of 8 }
procedure MulScaled8(dst, a, b: Pointer; s: Single; blocks: NativeInt); assembler; nostackframe;
asm
  {$IFDEF WIN64}
  mov r10, rcx
  mov r11, rdx
  mov rax, r8
  mov rdx, [rsp + 40]
  vbroadcastss ymm4, xmm3
  {$ELSE}
  mov r10, rdi
  mov r11, rsi
  mov rax, rdx
  mov rdx, rcx
  vbroadcastss ymm4, xmm0
  {$ENDIF}
@next:
  vmovups ymm0, [r11]
  vmulps ymm0, ymm0, [rax]
  vmulps ymm0, ymm0, ymm4
  vmovups [r10], ymm0
  add r10, 32
  add r11, 32
  add rax, 32
  dec rdx
  jnz @next
  vzeroupper
end;

{ dst[i] := dst[i] + sigmoid(g[i]) * x[i] * s ; blocks of 8 }
procedure SigmoidMulAdd8(dst, g, x: Pointer; s: Single; blocks: NativeInt); assembler; nostackframe;
asm
  {$IFDEF WIN64}
  mov r10, rcx
  mov r11, rdx
  mov rax, r8
  mov rdx, [rsp + 40]
  vbroadcastss ymm4, xmm3
  {$ELSE}
  mov r10, rdi
  mov r11, rsi
  mov rax, rdx
  mov rdx, rcx
  vbroadcastss ymm4, xmm0
  {$ENDIF}
@next:
  vmovups ymm0, [r11]
  vxorps ymm5, ymm5, ymm5
  vsubps ymm0, ymm0, ymm5
  vsubps ymm0, ymm5, ymm0
  mov ecx, $42B00000
  vmovd xmm1, ecx
  vpbroadcastd ymm1, xmm1
  vminps ymm0, ymm0, ymm1
  mov ecx, $C2AE0000
  vmovd xmm1, ecx
  vpbroadcastd ymm1, xmm1
  vmaxps ymm0, ymm0, ymm1
  mov ecx, $3FB8AA3B
  vmovd xmm1, ecx
  vpbroadcastd ymm1, xmm1
  vmulps ymm1, ymm0, ymm1
  vroundps ymm1, ymm1, 0
  mov ecx, $3F318000
  vmovd xmm2, ecx
  vpbroadcastd ymm2, xmm2
  vfnmadd231ps ymm0, ymm1, ymm2
  mov ecx, $B95E8083
  vmovd xmm2, ecx
  vpbroadcastd ymm2, xmm2
  vfnmadd231ps ymm0, ymm1, ymm2
  mov ecx, $3AB60B61
  vmovd xmm2, ecx
  vpbroadcastd ymm2, xmm2
  mov ecx, $3C088889
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vfmadd213ps ymm2, ymm0, ymm3
  mov ecx, $3D2AAAAB
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vfmadd213ps ymm2, ymm0, ymm3
  mov ecx, $3E2AAAAB
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vfmadd213ps ymm2, ymm0, ymm3
  mov ecx, $3F000000
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vfmadd213ps ymm2, ymm0, ymm3
  mov ecx, $3F800000
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vfmadd213ps ymm2, ymm0, ymm3
  mov ecx, $3F800000
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vfmadd213ps ymm2, ymm0, ymm3
  vcvtps2dq ymm1, ymm1
  mov ecx, $0000007F
  vmovd xmm3, ecx
  vpbroadcastd ymm3, xmm3
  vpaddd ymm1, ymm1, ymm3
  vpslld ymm1, ymm1, 23
  vmulps ymm0, ymm2, ymm1
  mov ecx, $3F800000
  vmovd xmm1, ecx
  vpbroadcastd ymm1, xmm1
  vaddps ymm0, ymm0, ymm1
  vmovups ymm1, [rax]
  vmulps ymm1, ymm1, ymm4
  vdivps ymm1, ymm1, ymm0
  vaddps ymm1, ymm1, [r10]
  vmovups [r10], ymm1
  add r10, 32
  add r11, 32
  add rax, 32
  dec rdx
  jnz @next
  vzeroupper
end;

procedure MulScaled(dst, a, b: PSingle; s: Single; n: NativeInt);
var
  i, k: NativeInt;
begin
  if n >= 8 then MulScaled8(dst, a, b, s, n div 8);
  for i := n - (n and 7) to n - 1 do dst[i] := a[i] * b[i] * s;
end;

procedure SigmoidMulAdd(dst, g, x: PSingle; s: Single; n: NativeInt);
var
  i: NativeInt;
  t: Single;
begin
  if n >= 8 then SigmoidMulAdd8(dst, g, x, s, n div 8);
  for i := n - (n and 7) to n - 1 do
  begin
    t := 1 / (1 + Exp(-g[i]));
    dst[i] := dst[i] + t * x[i] * s;
  end;
end;

procedure Prefetch(p: Pointer; bytes: NativeInt); assembler; nostackframe;
asm
  {$IFDEF WIN64}
  mov rax, rcx
  mov rcx, rdx
  {$ELSE}
  mov rax, rdi
  mov rcx, rsi
  {$ENDIF}
  test rcx, rcx
  jle @done
@next:
  prefetcht0 [rax]
  add rax, 64
  sub rcx, 64
  jg @next
@done:
end;

procedure SiluMul(dst, g, u: PSingle; n: NativeInt);
var
  i, k: NativeInt;
  a, b, r: array[0..7] of Single;
begin
  if n >= 8 then SiluMul8(dst, g, u, n div 8);
  k := n and 7;
  if k = 0 then Exit;
  FillChar(a, SizeOf(a), 0);
  FillChar(b, SizeOf(b), 0);
  for i := 0 to k - 1 do
  begin
    a[i] := g[n - k + i];
    b[i] := u[n - k + i];
  end;
  SiluMul8(@r[0], @a[0], @b[0], 1);
  for i := 0 to k - 1 do dst[n - k + i] := r[i];
end;

procedure VecExp(dst, x: PSingle; sub: Single; n: NativeInt);
var
  i, k: NativeInt;
  a, r: array[0..7] of Single;
begin
  if n >= 8 then Exp8(dst, x, @sub, n div 8);
  k := n and 7;
  if k = 0 then Exit;
  FillChar(a, SizeOf(a), 0);
  for i := 0 to k - 1 do a[i] := x[n - k + i];
  Exp8(@r[0], @a[0], @sub, 1);
  for i := 0 to k - 1 do dst[n - k + i] := r[i];
end;

{$I rowkernels.inc}

procedure InitTables;
var
  i, j: Integer;
  m: QWord;
const
  MV: array[0..5] of Byte = ($0F, $03, $0C, $30, $C0, $20);
begin
  for i := 0 to 255 do
  begin
    m := 0;
    for j := 0 to 7 do
      if (i and (1 shl j)) <> 0 then m := m or (QWord($FF) shl (8 * j));
    SignMask[i] := m;
  end;
  SetLength(F16Table, 65536);
  for i := 0 to 65535 do F16Table[i] := F16Slow(i);
  for i := 0 to 15 do
  begin
    LutId[i] := i;
    LutM8[i] := i - 8;
    LutIQ4[i] := kvalues_iq4nl[i];
    LutMX[i] := kvalues_mxfp4[i];
  end;
  for i := 0 to 5 do FillChar(Q6C[i], 32, MV[i]);
end;

initialization
  InitTables;
end.
