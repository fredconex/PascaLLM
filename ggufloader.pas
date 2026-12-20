{ GGUF reader. Files are memory mapped, so loading is nearly instant and tensors
  (including Qwen4's very large n-gram table) are paged in only when used.
  Split models (name-00001-of-00002.gguf) are supported. }
unit GGUFLoader;

{$mode objfpc}{$H+}
{$POINTERMATH ON}
{$modeswitch nestedprocvars}

interface

uses
  Classes, SysUtils, contnrs, Quant_Unit, Tensor_Unit, Threads_Unit;

type
  TGGUFTensor = class
    name: string;
    qtype: Integer;
    ndims: Integer;
    dims: array[0..3] of NativeInt;
    data: PByte;
    function Elements: NativeInt;
  end;

  TMetaValue = class
    vtype: LongWord;
    data: PByte;        // payload inside the mapping
  end;

  TMapping = record
    base: PByte;
    size: Int64;
    {$IFDEF WINDOWS} hFile, hMap: THandle; {$ENDIF}
  end;

  TGGUFModel = class
  private
    FMaps: array of TMapping;
    FMeta: TFPHashObjectList;
    FTensors: TFPHashObjectList;
    procedure ParseFile(const fileName: string);
    function Find(const key: string): TMetaValue;
  public
    constructor Create;
    destructor Destroy; override;
    procedure LoadFromFile(const fileName: string);
    function LayerSummary(layer: Integer): string;   // tensor names and types of one layer
    procedure Warm(progress: Boolean);               // read the whole file into memory

    function Has(const key: string): Boolean;
    function GetInt(const key: string): Int64;
    function GetInt(const key: string; def: Int64): Int64;
    function GetFloat(const key: string; def: Double): Double;
    function GetStr(const key: string; const def: string): string;
    function ArrayLength(const key: string): Integer;
    { element of a numeric or bool array; a scalar is returned for any index }
    function GetIntAt(const key: string; index: Integer): Int64;
    procedure GetStrings(const key: string; out list: TStringArray);
    procedure GetInts(const key: string; out list: array of Int64);

    function Architecture: string;
    function HasTensor(const name: string): Boolean;
    function Tensor(const name: string): TGGUFTensor;
    { 2-D view: cols = dims[0], rows = all the remaining elements }
    function GetMatrix(const name: string): TMatrix;
    function GetLinear(const name: string): TLinear;
    function GetVector(const name: string; expected: NativeInt): TSingleArray;
    function TypeSummary: string;
  end;

implementation

{$IFDEF WINDOWS}
uses Windows;
{$ELSE}
uses BaseUnix;
{$ENDIF}

const
  SCALAR_SIZE: array[0..12] of Integer = (1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8);

function TGGUFTensor.Elements: NativeInt;
begin
  Result := dims[0] * dims[1] * dims[2] * dims[3];
end;

constructor TGGUFModel.Create;
begin
  FMeta := TFPHashObjectList.Create(True);
  FTensors := TFPHashObjectList.Create(True);
end;

destructor TGGUFModel.Destroy;
var
  i: Integer;
begin
  for i := 0 to High(FMaps) do
  begin
    {$IFDEF WINDOWS}
    UnmapViewOfFile(FMaps[i].base);
    CloseHandle(FMaps[i].hMap);
    CloseHandle(FMaps[i].hFile);
    {$ELSE}
    fpMUnMap(FMaps[i].base, FMaps[i].size);
    {$ENDIF}
  end;
  FMeta.Free;
  FTensors.Free;
  inherited Destroy;
end;

procedure MapFile(const fileName: string; out m: TMapping);
{$IFDEF WINDOWS}
var
  size: LARGE_INTEGER;
begin
  m.hFile := CreateFileW(PWideChar(UTF8Decode(fileName)), GENERIC_READ, FILE_SHARE_READ,
    nil, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, 0);
  if m.hFile = INVALID_HANDLE_VALUE then
    raise Exception.Create('Cannot open ' + fileName);
  size.LowPart := GetFileSize(m.hFile, @size.HighPart);
  m.size := size.QuadPart;
  m.hMap := CreateFileMappingW(m.hFile, nil, PAGE_READONLY, 0, 0, nil);
  if m.hMap = 0 then raise Exception.Create('Cannot map ' + fileName);
  m.base := MapViewOfFile(m.hMap, FILE_MAP_READ, 0, 0, 0);
  if m.base = nil then raise Exception.Create('Cannot map ' + fileName);
end;
{$ELSE}
var
  fd: cint;
  st: Stat;
begin
  fd := fpOpen(fileName, O_RDONLY);
  if fd < 0 then raise Exception.Create('Cannot open ' + fileName);
  if fpFStat(fd, st) <> 0 then raise Exception.Create('Cannot stat ' + fileName);
  m.size := st.st_size;
  m.base := fpMMap(nil, m.size, PROT_READ, MAP_PRIVATE, fd, 0);
  fpClose(fd);
  if PtrInt(m.base) = -1 then raise Exception.Create('Cannot map ' + fileName);
end;
{$ENDIF}

type
  TCursor = object
    p, limit: PByte;
    procedure Need(n: Int64);
    function U32: LongWord;
    function U64: QWord;
    function Str: string;
    procedure SkipValue(vtype: LongWord);
  end;

procedure TCursor.Need(n: Int64);
begin
  if (n < 0) or (n > limit - p) then
    raise Exception.Create('Truncated or corrupt GGUF file');
end;

function TCursor.U32: LongWord;
begin
  Need(4);
  Result := PLongWord(p)^;
  Inc(p, 4);
end;

function TCursor.U64: QWord;
begin
  Need(8);
  Result := PQWord(p)^;
  Inc(p, 8);
end;

function TCursor.Str: string;
var
  n: QWord;
begin
  n := U64;
  Need(n);
  SetString(Result, PAnsiChar(p), n);
  Inc(p, n);
end;

procedure TCursor.SkipValue(vtype: LongWord);
var
  elem: LongWord;
  n, i, len: QWord;
begin
  if vtype = 8 then
  begin
    len := U64;
    Need(len);
    Inc(p, len);
  end
  else if vtype = 9 then
  begin
    elem := U32;
    n := U64;
    if (elem = 8) or (elem = 9) then
    begin
      for i := 1 to n do SkipValue(elem);
    end
    else
    begin
      if (elem > 12) or (n > QWord(limit - p)) then
        raise Exception.Create('Corrupt GGUF array');
      Need(n * SCALAR_SIZE[elem]);
      Inc(p, n * SCALAR_SIZE[elem]);
    end;
  end
  else
  begin
    if vtype > 12 then raise Exception.Create('Unknown GGUF value type');
    Need(SCALAR_SIZE[vtype]);
    Inc(p, SCALAR_SIZE[vtype]);
  end;
end;

procedure TGGUFModel.ParseFile(const fileName: string);
var
  c: TCursor;
  map: TMapping;
  version: LongWord;
  nTensors, nKV, i, offset, alignment: QWord;
  j: Integer;
  key: string;
  v: TMetaValue;
  t: TGGUFTensor;
  list: array of TGGUFTensor;
  offsets: array of QWord;
  dataStart: PByte;
  bytes: Int64;
begin
  MapFile(fileName, map);
  SetLength(FMaps, Length(FMaps) + 1);
  FMaps[High(FMaps)] := map;
  c.p := map.base;
  c.limit := map.base + map.size;

  if c.U32 <> $46554747 then raise Exception.Create(fileName + ' is not a GGUF file');
  version := c.U32;
  if (version < 2) or (version > 3) then
    raise Exception.CreateFmt('GGUF version %d is not supported', [version]);
  nTensors := c.U64;
  nKV := c.U64;

  alignment := 32;
  i := 0;
  while i < nKV do
  begin
    key := c.Str;
    v := TMetaValue.Create;
    v.vtype := c.U32;
    v.data := c.p;
    c.SkipValue(v.vtype);
    if key = 'general.alignment' then alignment := PLongWord(v.data)^;
    if (Length(key) < 256) and (FMeta.Find(key) = nil) then FMeta.Add(key, v)
    else v.Free;
    Inc(i);
  end;

  if nTensors > QWord(map.size) then raise Exception.Create('Corrupt tensor count');
  SetLength(list, nTensors);
  SetLength(offsets, nTensors);
  i := 0;
  while i < nTensors do
  begin
    t := TGGUFTensor.Create;
    t.name := c.Str;
    t.ndims := c.U32;
    if t.ndims > 4 then raise Exception.Create('Corrupt tensor rank');
    for j := 0 to 3 do
      if j < t.ndims then t.dims[j] := c.U64 else t.dims[j] := 1;
    t.qtype := c.U32;
    offsets[i] := c.U64;
    FTensors.Add(t.name, t);
    list[i] := t;
    Inc(i);
  end;

  if alignment = 0 then alignment := 32;
  dataStart := map.base + (QWord(c.p - map.base) + alignment - 1) div alignment * alignment;
  i := 0;
  while i < nTensors do
  begin
    t := list[i];
    t.data := dataStart + offsets[i];
    if BlockBytes(t.qtype) > 0 then
    begin
      bytes := t.Elements div BlockElems(t.qtype) * BlockBytes(t.qtype);
      if t.data + bytes > c.limit then
        raise Exception.Create('Tensor data out of bounds: ' + t.name + ' (incomplete download?)');
    end;
    Inc(i);
  end;
end;

procedure TGGUFModel.LoadFromFile(const fileName: string);
var
  i, count, p: Integer;
  stem, suffix: string;
begin
  ParseFile(fileName);
  count := GetInt('split.count', 1);
  if count > 1 then
  begin
    suffix := Format('-00001-of-%.5d.gguf', [count]);
    p := Length(fileName) - Length(suffix) + 1;
    if (p < 1) or (Copy(fileName, p, Length(suffix)) <> suffix) then
      raise Exception.Create('For a split model pass the file ending in ' + suffix);
    stem := Copy(fileName, 1, p - 1);
    for i := 2 to count do
      ParseFile(Format('%s-%.5d-of-%.5d.gguf', [stem, i, count]));
  end;
end;

function TGGUFModel.Find(const key: string): TMetaValue;
begin
  Result := TMetaValue(FMeta.Find(key));
end;

function TGGUFModel.Has(const key: string): Boolean;
begin
  Result := Find(key) <> nil;
end;

function ReadScalar(vtype: LongWord; p: PByte): Int64;
begin
  case vtype of
    0, 7: Result := p^;
    1: Result := PShortInt(p)^;
    2: Result := PWord(p)^;
    3: Result := PSmallInt(p)^;
    4: Result := PLongWord(p)^;
    5: Result := PLongInt(p)^;
    6: Result := Round(PSingle(p)^);
    10, 11: Result := PInt64(p)^;
    12: Result := Round(PDouble(p)^);
  else
    raise Exception.Create('GGUF value is not a number');
  end;
end;

function TGGUFModel.GetIntAt(const key: string; index: Integer): Int64;
var
  v: TMetaValue;
  elem: LongWord;
  n: QWord;
begin
  v := Find(key);
  if v = nil then raise Exception.Create('Missing metadata key: ' + key);
  if v.vtype <> 9 then Exit(ReadScalar(v.vtype, v.data));
  elem := PLongWord(v.data)^;
  n := PQWord(v.data + 4)^;
  if (index < 0) or (QWord(index) >= n) or (elem > 12) or (elem = 8) or (elem = 9) then
    raise Exception.Create('Bad array access: ' + key);
  Result := ReadScalar(elem, v.data + 12 + index * SCALAR_SIZE[elem]);
end;

function TGGUFModel.GetInt(const key: string): Int64;
var
  i: Integer;
  x: Int64;
begin
  Result := GetIntAt(key, 0);
  { per-layer arrays: take the largest entry }
  for i := 1 to ArrayLength(key) - 1 do
  begin
    x := GetIntAt(key, i);
    if x > Result then Result := x;
  end;
end;

function TGGUFModel.GetInt(const key: string; def: Int64): Int64;
begin
  if Has(key) then Result := GetInt(key) else Result := def;
end;

function TGGUFModel.GetFloat(const key: string; def: Double): Double;
var
  v: TMetaValue;
begin
  v := Find(key);
  if v = nil then Exit(def);
  case v.vtype of
    6: Result := PSingle(v.data)^;
    12: Result := PDouble(v.data)^;
  else
    Result := ReadScalar(v.vtype, v.data);
  end;
end;

function TGGUFModel.GetStr(const key: string; const def: string): string;
var
  v: TMetaValue;
begin
  v := Find(key);
  if (v = nil) or (v.vtype <> 8) then Exit(def);
  SetString(Result, PAnsiChar(v.data + 8), PQWord(v.data)^);
end;

function TGGUFModel.ArrayLength(const key: string): Integer;
var
  v: TMetaValue;
begin
  v := Find(key);
  if (v = nil) or (v.vtype <> 9) then Exit(0);
  Result := PQWord(v.data + 4)^;
end;

procedure TGGUFModel.GetStrings(const key: string; out list: TStringArray);
var
  v: TMetaValue;
  p: PByte;
  i: Integer;
  len: QWord;
begin
  list := nil;
  v := Find(key);
  if (v = nil) or (v.vtype <> 9) or (PLongWord(v.data)^ <> 8) then Exit;
  SetLength(list, PQWord(v.data + 4)^);
  p := v.data + 12;
  for i := 0 to High(list) do
  begin
    len := PQWord(p)^;
    Inc(p, 8);
    SetString(list[i], PAnsiChar(p), len);
    Inc(p, len);
  end;
end;

procedure TGGUFModel.GetInts(const key: string; out list: array of Int64);
var
  i: Integer;
begin
  for i := 0 to High(list) do
    if i < ArrayLength(key) then list[i] := GetIntAt(key, i) else list[i] := 0;
end;

function TGGUFModel.Architecture: string;
begin
  Result := GetStr('general.architecture', 'unknown');
end;

function TGGUFModel.HasTensor(const name: string): Boolean;
begin
  Result := FTensors.Find(name) <> nil;
end;

function TGGUFModel.Tensor(const name: string): TGGUFTensor;
begin
  Result := TGGUFTensor(FTensors.Find(name));
  if Result = nil then raise Exception.Create('Tensor not found: ' + name);
end;

function TGGUFModel.GetMatrix(const name: string): TMatrix;
var
  t: TGGUFTensor;
begin
  t := Tensor(name);
  Result := Matrix(t.data, t.qtype, t.dims[0], t.Elements div t.dims[0]);
end;

function TGGUFModel.GetLinear(const name: string): TLinear;
begin
  Result := Default(TLinear);
  AddPart(Result, GetMatrix(name));
end;

function TGGUFModel.GetVector(const name: string; expected: NativeInt): TSingleArray;
var
  t: TGGUFTensor;
  i, rows: NativeInt;
  m: TMatrix;
begin
  t := Tensor(name);
  if t.Elements <> expected then
    raise Exception.CreateFmt('Tensor %s has %d values, expected %d', [name, t.Elements, expected]);
  SetLength(Result, expected);
  if IsFloatType(t.qtype) then
    DequantizeRow(t.qtype, t.data, @Result[0], expected)
  else
  begin
    m := GetMatrix(name);
    rows := m.rows;
    for i := 0 to rows - 1 do RowToFloat(m, i, @Result[i * m.cols]);
  end;
end;

function TGGUFModel.TypeSummary: string;
var
  counts: array[0..63] of Integer;
  i, q: Integer;
begin
  FillChar(counts, SizeOf(counts), 0);
  for i := 0 to FTensors.Count - 1 do
  begin
    q := TGGUFTensor(FTensors[i]).qtype;
    if (q >= 0) and (q <= 63) then Inc(counts[q]);
  end;
  Result := '';
  for i := 0 to 63 do
    if counts[i] > 0 then
    begin
      if Result <> '' then Result := Result + ', ';
      Result := Result + Format('%d x %s', [counts[i], TypeName(i)]);
    end;
end;


function TGGUFModel.LayerSummary(layer: Integer): string;
var
  i: Integer;
  t: TGGUFTensor;
  pre: string;
begin
  Result := '';
  pre := 'blk.' + IntToStr(layer) + '.';
  for i := 0 to FTensors.Count - 1 do
  begin
    t := TGGUFTensor(FTensors.Items[i]);
    if Copy(t.name, 1, Length(pre)) = pre then
      Result := Result + '  ' + Copy(t.name, Length(pre) + 1, 100) + ' ' + TypeName(t.qtype) + LineEnding;
  end;
end;

procedure TGGUFModel.Warm(progress: Boolean);
const
  Chunk = 64 * 1024 * 1024;
var
  m, nChunks, done: NativeInt;
  sink: QWord;
  t0: Int64;
  mp: TMapping;

  procedure Touch(first, limit: NativeInt);
  var
    c: NativeInt;
    q, e: PByte;
    s: QWord;
  begin
    s := 0;
    for c := first to limit - 1 do
    begin
      q := PByte(mp.base) + c * Chunk;
      e := PByte(mp.base) + mp.size;
      if q + Chunk < e then e := q + Chunk;
      while q < e do
      begin
        s := s + q^;
        Inc(q, 4096);
      end;
    end;
    sink := sink + s;
  end;

begin
  sink := 0;
  t0 := NowUs;
  for m := 0 to High(FMaps) do
  begin
    mp := FMaps[m];
    nChunks := (mp.size + Chunk - 1) div Chunk;
    ParallelFor(nChunks, 1, @Touch);
  end;
  if progress then
    WriteLn(StdErr, Format('model read into memory in %.1f s', [(NowUs - t0) / 1e6]));
  if sink = 1234567 then Write('');
end;

end.

