{ Byte-level BPE tokenizer for the Qwen family, following the same pre-split
  rules and merge order as the reference implementation. }
unit Tokenizer_Unit;

{$mode objfpc}{$H+}
{$modeswitch advancedrecords}

interface

uses
  SysUtils, StrUtils, unicodedata, GGUFLoader;

type
  TTokenArray = array of LongInt;

  TStrMap = record
    keys: array of string;
    values: array of LongInt;
    used: array of Boolean;
    mask: LongWord;
    count: Integer;
    procedure Init(expected: Integer);
    function Slot(const k: string): LongWord;
    procedure Put(const k: string; v: LongInt);
    function Get(const k: string): LongInt;    // -1 if absent
  end;

  TTokenizer = class
  private
    FTokens: TStringArray;
    FTypes: array of Byte;
    FVocab, FRanks, FSpecial: TStrMap;
    FByteStr: array[0..255] of string;
    FCodeByte: array[0..511] of SmallInt;
    FIgnoreMerges, FMarksAreLetters, FAddBos: Boolean;
    FTekken, FNum3, FTekDebug: Boolean;          // Mistral "tekken" pre-split (digits alone or in groups of 3)
    FSpecialFirst: array[Byte] of Boolean;
    FSpecialMax: Integer;
    procedure Push(var list: TTokenArray; var n: Integer; id: LongInt);
    procedure Bpe(const word: string; var list: TTokenArray; var n: Integer);
    procedure Segment(const text: string; var list: TTokenArray; var n: Integer);
    procedure SegmentTekken(const text: string; var list: TTokenArray; var n: Integer);
  public
    vocab_size: Integer;
    bos_token_id, eos_token_id: LongInt;
    constructor Create(gguf: TGGUFModel);
    function Encode(const text: string; add_bos: Boolean = True): TTokenArray;
    { raw bytes of a token; may be a fragment of a UTF-8 character }
    function Decode(token: LongInt): string;
    function LookupToken(const s: string): LongInt;
    function IsStop(token: LongInt): Boolean;
  end;

implementation

{ TStrMap }

procedure TStrMap.Init(expected: Integer);
var
  cap: LongWord;
begin
  cap := 16;
  while cap < LongWord(expected) * 2 do cap := cap * 2;
  SetLength(keys, cap);
  SetLength(values, cap);
  SetLength(used, cap);
  mask := cap - 1;
  count := 0;
end;

function TStrMap.Slot(const k: string): LongWord;
var
  i: Integer;
  h: LongWord;
begin
  h := 2166136261;
  {$PUSH}{$Q-}{$R-}
  for i := 1 to Length(k) do h := (h xor Ord(k[i])) * 16777619;
  {$POP}
  Result := h and mask;
  while used[Result] and (keys[Result] <> k) do Result := (Result + 1) and mask;
end;

procedure TStrMap.Put(const k: string; v: LongInt);
var
  s: LongWord;
begin
  s := Slot(k);
  if not used[s] then
  begin
    used[s] := True;
    keys[s] := k;
    Inc(count);
  end;
  values[s] := v;
end;

function TStrMap.Get(const k: string): LongInt;
var
  s: LongWord;
begin
  s := Slot(k);
  if used[s] then Result := values[s] else Result := -1;
end;

{ ------------------------------------------------------------------ setup }

function Utf8Of(cp: Integer): string;
begin
  if cp < 128 then Result := Chr(cp)
  else Result := Chr($C0 or (cp shr 6)) + Chr($80 or (cp and $3F));
end;

constructor TTokenizer.Create(gguf: TGGUFModel);
var
  merges, pre: TStringArray;
  i, n, cp, b: Integer;
  preName: string;
begin
  gguf.GetStrings('tokenizer.ggml.tokens', FTokens);
  if FTokens = nil then raise Exception.Create('No tokenizer.ggml.tokens in the GGUF file');
  vocab_size := Length(FTokens);
  gguf.GetStrings('tokenizer.ggml.merges', merges);

  SetLength(FTypes, vocab_size);
  for i := 0 to vocab_size - 1 do
    if i < gguf.ArrayLength('tokenizer.ggml.token_type') then
      FTypes[i] := gguf.GetIntAt('tokenizer.ggml.token_type', i)
    else
      FTypes[i] := 1;

  { GPT-2 byte <-> printable character table }
  FillChar(FCodeByte, SizeOf(FCodeByte), $FF);
  n := 0;
  for b := 0 to 255 do
  begin
    if ((b >= 33) and (b <= 126)) or ((b >= 161) and (b <= 172)) or ((b >= 174) and (b <= 255)) then
      cp := b
    else
    begin
      cp := 256 + n;
      Inc(n);
    end;
    FByteStr[b] := Utf8Of(cp);
    FCodeByte[cp] := b;
  end;

  FVocab.Init(vocab_size);
  FSpecial.Init(8192);
  FillChar(FSpecialFirst, SizeOf(FSpecialFirst), 0);
  FSpecialMax := 0;
  for i := 0 to vocab_size - 1 do
    if (FTypes[i] = 3) or (FTypes[i] = 4) then
    begin
      if FTokens[i] = '' then Continue;
      if FSpecial.count * 2 > Length(FSpecial.keys) - 2 then
        raise Exception.Create('Too many special tokens');
      FSpecial.Put(FTokens[i], i);
      FSpecialFirst[Ord(FTokens[i][1])] := True;
      if Length(FTokens[i]) > FSpecialMax then FSpecialMax := Length(FTokens[i]);
    end
    else
      FVocab.Put(FTokens[i], i);

  FRanks.Init(Length(merges) + 1);
  for i := 0 to High(merges) do FRanks.Put(merges[i], i);

  preName := gguf.GetStr('tokenizer.ggml.pre', 'qwen2');
  FMarksAreLetters := (preName = 'qwen35') or (preName = 'qwen4') or
    (gguf.Architecture = 'qwen4exp');
  FIgnoreMerges := (preName = 'qwen4') or ((gguf.Architecture = 'qwen4exp') and (preName <> 'qwen35'));

  FTekken := (Copy(preName, 1, 6) = 'tekken') or (gguf.Architecture = 'nemochonk');
  FNum3 := FTekken and ((Pos('num3', preName) > 0) or
    ((gguf.Architecture = 'nemochonk') and (Copy(preName, 1, 6) <> 'tekken')));
  if GetEnvironmentVariable('QWEN_TEKKEN_NUM3') = '1' then FNum3 := True
  else if GetEnvironmentVariable('QWEN_TEKKEN_NUM3') = '0' then FNum3 := False;
  FTekDebug := GetEnvironmentVariable('QWEN_TEKKEN_DEBUG') = '1';
  if FTekken then
    WriteLn(StdErr, 'tokenizer: pre-split "', preName, '" -> tekken', ' (digits ',
      IfThen(FNum3, 'in right-aligned groups of 3', 'one by one'), ')');
  bos_token_id := gguf.GetInt('tokenizer.ggml.bos_token_id', -1);
  eos_token_id := gguf.GetInt('tokenizer.ggml.eos_token_id', -1);
  FAddBos := (gguf.GetInt('tokenizer.ggml.add_bos_token', 0) <> 0) and (bos_token_id >= 0);
end;

{ --------------------------------------------------------------- encoding }

procedure TTokenizer.Push(var list: TTokenArray; var n: Integer; id: LongInt);
begin
  if n >= Length(list) then SetLength(list, n * 2 + 64);
  list[n] := id;
  Inc(n);
end;

procedure TTokenizer.Bpe(const word: string; var list: TTokenArray; var n: Integer);
var
  sym: array of string;
  mapped: string;
  i, count, best, bestRank, rank, id: Integer;
begin
  mapped := '';
  for i := 1 to Length(word) do mapped := mapped + FByteStr[Ord(word[i])];
  if FIgnoreMerges then
  begin
    id := FVocab.Get(mapped);
    if id >= 0 then
    begin
      Push(list, n, id);
      Exit;
    end;
  end;

  SetLength(sym, Length(word));
  for i := 1 to Length(word) do sym[i - 1] := FByteStr[Ord(word[i])];
  count := Length(word);
  while count > 1 do
  begin
    best := -1;
    bestRank := MaxInt;
    for i := 0 to count - 2 do
    begin
      rank := FRanks.Get(sym[i] + ' ' + sym[i + 1]);
      if (rank >= 0) and (rank < bestRank) then
      begin
        bestRank := rank;
        best := i;
      end;
    end;
    if best < 0 then Break;
    sym[best] := sym[best] + sym[best + 1];
    for i := best + 1 to count - 2 do sym[i] := sym[i + 1];
    Dec(count);
  end;
  for i := 0 to count - 1 do
  begin
    id := FVocab.Get(sym[i]);
    if id >= 0 then Push(list, n, id);
  end;
end;

type
  TClass = (ccLetter, ccMark, ccNumber, ccSpace, ccNewline, ccOther);

function ClassOf(cp: Cardinal): TClass;
begin
  case cp of
    10, 13: Exit(ccNewline);
    9, 11, 12, 32, $85, $A0, $1680, $2000..$200A, $2028, $2029, $202F, $205F, $3000: Exit(ccSpace);
    65..90, 97..122: Exit(ccLetter);
    48..57: Exit(ccNumber);
  end;
  if cp < 128 then Exit(ccOther);
  if ((cp >= $3400) and (cp <= $4DBF)) or ((cp >= $4E00) and (cp <= $9FFF)) or
     ((cp >= $AC00) and (cp <= $D7A3)) or ((cp >= $20000) and (cp <= $3FFFF)) then
    Exit(ccLetter);
  case GetProps(cp)^.Category of
    UGC_UppercaseLetter, UGC_LowercaseLetter, UGC_TitlecaseLetter,
    UGC_ModifierLetter, UGC_OtherLetter: Result := ccLetter;
    UGC_NonSpacingMark, UGC_CombiningMark, UGC_EnclosingMark: Result := ccMark;
    UGC_DecimalNumber, UGC_LetterNumber, UGC_OtherNumber: Result := ccNumber;
  else
    Result := ccOther;
  end;
end;

{ Split ordinary text the way the model's regular expression does, then BPE
  each piece. }
procedure TTokenizer.Segment(const text: string; var list: TTokenArray; var n: Integer);
var
  cls: array of TClass;
  at: array of Integer;          // byte offset of each character
  count, i, j, k, len, extra, m, lastNl: Integer;
  cp: Cardinal;
  b: Byte;

  function IsSpaceC(x: Integer): Boolean;
  begin
    Result := cls[x] in [ccSpace, ccNewline];
  end;
  function IsWord(x: Integer): Boolean;
  begin
    Result := (cls[x] = ccLetter) or (FMarksAreLetters and (cls[x] = ccMark));
  end;
  function IsPunct(x: Integer): Boolean;
  begin
    Result := (cls[x] = ccOther) or ((cls[x] = ccMark) and not FMarksAreLetters);
  end;
  function Ascii(x: Integer): Char;
  begin
    if x < count then Result := LowerCase(text[at[x] + 1]) else Result := #0;
  end;

begin
  if FTekken then
  begin
    SegmentTekken(text, list, n);
    Exit;
  end;
  len := Length(text);
  if len = 0 then Exit;
  SetLength(cls, len);
  SetLength(at, len + 1);
  count := 0;
  i := 1;
  while i <= len do
  begin
    b := Ord(text[i]);
    if b < $80 then begin cp := b; extra := 0 end
    else if b and $E0 = $C0 then begin cp := b and $1F; extra := 1 end
    else if b and $F0 = $E0 then begin cp := b and $0F; extra := 2 end
    else if b and $F8 = $F0 then begin cp := b and $07; extra := 3 end
    else begin cp := $FFFD; extra := 0 end;
    at[count] := i - 1;
    Inc(i);
    while (extra > 0) and (i <= len) and (Ord(text[i]) and $C0 = $80) do
    begin
      cp := (cp shl 6) or (Ord(text[i]) and $3F);
      Inc(i);
      Dec(extra);
    end;
    if cp > $10FFFF then cp := $FFFD;
    cls[count] := ClassOf(cp);
    Inc(count);
  end;
  at[count] := len;

  i := 0;
  while i < count do
  begin
    j := i;
    { contractions }
    if Ascii(i) = '''' then
    begin
      if Ascii(i + 1) in ['s', 't', 'm', 'd'] then j := i + 2
      else if ((Ascii(i + 1) in ['r', 'v']) and (Ascii(i + 2) = 'e')) or
              ((Ascii(i + 1) = 'l') and (Ascii(i + 2) = 'l')) then j := i + 3;
    end;
    { word, optionally led by one other character }
    if j = i then
    begin
      if not (cls[i] in [ccLetter, ccNumber, ccNewline]) and (i + 1 < count) and IsWord(i + 1) then
        k := i + 1
      else if IsWord(i) then
        k := i
      else
        k := -1;
      if k >= 0 then
      begin
        j := k;
        while (j < count) and IsWord(j) do Inc(j);
      end;
    end;
    if (j = i) and (cls[i] = ccNumber) then j := i + 1;
    { punctuation run }
    if j = i then
    begin
      k := i;
      if (text[at[i] + 1] = ' ') and (i + 1 < count) and IsPunct(i + 1) then k := i + 1;
      if IsPunct(k) then
      begin
        j := k;
        while (j < count) and IsPunct(j) do Inc(j);
        while (j < count) and (cls[j] = ccNewline) do Inc(j);
      end;
    end;
    { whitespace }
    if j = i then
    begin
      m := i;
      lastNl := -1;
      while (m < count) and IsSpaceC(m) do
      begin
        if cls[m] = ccNewline then lastNl := m;
        Inc(m);
      end;
      if lastNl >= 0 then j := lastNl + 1
      else if (m < count) and (m - i > 1) then j := m - 1
      else j := m;
    end;
    if j = i then j := i + 1;
    Bpe(Copy(text, at[i] + 1, at[j] - at[i]), list, n);
    i := j;
  end;
end;

{ ------------------------------------------------------- tekken pre-split }

const
  TK_UP = 1;      // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
  TK_LOW = 2;     // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
  TK_LET = 4;     // \p{L}
  TK_NUM = 8;     // \p{N}
  TK_SP = 16;     // \s
  TK_NL = 32;     // [\r\n]

function TekkenBits(cp: Cardinal): Byte;
begin
  case cp of
    13, 10: Exit(TK_SP or TK_NL);
    9, 11, 12, 32, $85, $A0, $1680, $2000..$200A, $2028, $2029, $202F, $205F, $3000: Exit(TK_SP);
    65..90: Exit(TK_UP or TK_LET);
    97..122: Exit(TK_LOW or TK_LET);
    48..57: Exit(TK_NUM);
  end;
  if cp < 128 then Exit(0);
  if ((cp >= $3400) and (cp <= $4DBF)) or ((cp >= $4E00) and (cp <= $9FFF)) or
     ((cp >= $AC00) and (cp <= $D7A3)) or ((cp >= $20000) and (cp <= $3FFFF)) then
    Exit(TK_UP or TK_LOW or TK_LET);
  case GetProps(cp)^.Category of
    UGC_UppercaseLetter, UGC_TitlecaseLetter: Result := TK_UP or TK_LET;
    UGC_LowercaseLetter: Result := TK_LOW or TK_LET;
    UGC_ModifierLetter, UGC_OtherLetter: Result := TK_UP or TK_LOW or TK_LET;
    UGC_NonSpacingMark, UGC_CombiningMark, UGC_EnclosingMark: Result := TK_UP or TK_LOW;
    UGC_DecimalNumber, UGC_LetterNumber, UGC_OtherNumber: Result := TK_NUM;
  else
    Result := 0;
  end;
end;

// The Mistral tekken regular expression, alternatives in order (Up = upper-ish letters, Low = lower-ish):
//   1  optional non-letter prefix, Up*, Low+
//   2  optional non-letter prefix, Up+, Low*
//   3  one digit (or a right-aligned group of up to 3 digits for tekken-num3)
//   4  optional space, run of other characters, then CR, LF and slashes
//   5  whitespace ending in a newline;  6  whitespace not followed by a non-space;  7  whitespace
procedure TTokenizer.SegmentTekken(const text: string; var list: TTokenArray; var n: Integer);
var
  bits: array of Byte;
  at: array of Integer;
  count, i, j, len, extra, a, u, p, runEnd, lastNl, g: Integer;
  cp: Cardinal;
  b: Byte;

  function Has(x: Integer; mask: Byte): Boolean;
  begin
    Result := (x < count) and (bits[x] and mask <> 0);
  end;
  function PrefixOk(x: Integer): Boolean;       // [^\r\n\p{L}\p{N}]
    begin
    Result := (x < count) and (bits[x] and (TK_NL or TK_LET or TK_NUM) = 0);
  end;
  { word of alternative 1 starting at x: returns end or -1 }
  function Word1(x: Integer): Integer;
  var
    uEnd, q: Integer;
  begin
    uEnd := x;
    while Has(uEnd, TK_UP) do Inc(uEnd);
    q := uEnd;
    while q >= x do
    begin
      if Has(q, TK_LOW) then
      begin
        while Has(q, TK_LOW) do Inc(q);
        Exit(q);
      end;
      Dec(q);
    end;
    Result := -1;
  end;
  function Word2(x: Integer): Integer;
  var
    q: Integer;
  begin
    q := x;
    while Has(q, TK_UP) do Inc(q);
    if q = x then Exit(-1);
    while Has(q, TK_LOW) do Inc(q);
    Result := q;
  end;

begin
  len := Length(text);
  if len = 0 then Exit;
  SetLength(bits, len);
  SetLength(at, len + 1);
  count := 0;
  i := 1;
  while i <= len do
  begin
    b := Ord(text[i]);
    if b < $80 then begin cp := b; extra := 0 end
    else if b and $E0 = $C0 then begin cp := b and $1F; extra := 1 end
    else if b and $F0 = $E0 then begin cp := b and $0F; extra := 2 end
    else if b and $F8 = $F0 then begin cp := b and $07; extra := 3 end
    else begin cp := $FFFD; extra := 0 end;
    at[count] := i - 1;
    Inc(i);
    while (extra > 0) and (i <= len) and (Ord(text[i]) and $C0 = $80) do
    begin
      cp := (cp shl 6) or (Ord(text[i]) and $3F);
      Inc(i);
      Dec(extra);
    end;
    if cp > $10FFFF then cp := $FFFD;
    bits[count] := TekkenBits(cp);
    Inc(count);
  end;
  at[count] := len;

  i := 0;
  while i < count do
  begin
    j := -1;
    { 1: optional single prefix, upper* lower+ }
    if PrefixOk(i) then j := Word1(i + 1);
    if j < 0 then j := Word1(i);
    { 2: optional prefix, upper+ lower* }
    if j < 0 then
    begin
      if PrefixOk(i) then j := Word2(i + 1);
      if j < 0 then j := Word2(i);
    end;
    { 3: digits }
    if (j < 0) and Has(i, TK_NUM) then
    begin
      if not FNum3 then j := i + 1
      else
      begin
        runEnd := i;
        while Has(runEnd, TK_NUM) do Inc(runEnd);
        g := (runEnd - i) mod 3;
        if g = 0 then g := 3;
        j := i + g;
      end;
    end;
    { 4: optional space, punctuation run, then CR LF and slashes }
    if j < 0 then
    begin
      p := i;
      if (p < count) and (text[at[p] + 1] = ' ') then Inc(p);
      a := p;
      while (a < count) and (bits[a] and (TK_SP or TK_LET or TK_NUM) = 0) do Inc(a);
      if a > p then
      begin
        while (a < count) and ((bits[a] and TK_NL <> 0) or (text[at[a] + 1] = '/')) do Inc(a);
        j := a;
      end
      else if (p > i) then
      begin
        { the space alone is not a match here; fall through to whitespace rules }
      end;
    end;
    { 5-7: whitespace }
    if (j < 0) and Has(i, TK_SP) then
    begin
      runEnd := i;
      lastNl := -1;
      while Has(runEnd, TK_SP) do
      begin
        if bits[runEnd] and TK_NL <> 0 then lastNl := runEnd;
        Inc(runEnd);
      end;
      if lastNl >= 0 then j := lastNl + 1
      else if (runEnd < count) and (runEnd - i > 1) then j := runEnd - 1
      else j := runEnd;
    end;
    if j <= i then j := i + 1;
    if FTekDebug then WriteLn(StdErr, '[piece]', StringReplace(StringReplace(Copy(text, at[i] + 1, at[j] - at[i]), #10, '\n', [rfReplaceAll]), #13, '\r', [rfReplaceAll]));
    Bpe(Copy(text, at[i] + 1, at[j] - at[i]), list, n);
    i := j;
  end;
end;

function TTokenizer.Encode(const text: string; add_bos: Boolean): TTokenArray;
var
  i, start, l, id, n, len: Integer;
begin
  Result := nil;
  n := 0;
  if add_bos and FAddBos then Push(Result, n, bos_token_id);
  len := Length(text);
  start := 1;
  i := 1;
  while i <= len do
  begin
    id := -1;
    l := 0;
    if FSpecialFirst[Ord(text[i])] then
    begin
      l := FSpecialMax;
      if l > len - i + 1 then l := len - i + 1;
      while l > 0 do
      begin
        id := FSpecial.Get(Copy(text, i, l));
        if id >= 0 then Break;
        Dec(l);
      end;
    end;
    if id >= 0 then
    begin
      Segment(Copy(text, start, i - start), Result, n);
      Push(Result, n, id);
      Inc(i, l);
      start := i;
    end
    else
      Inc(i);
  end;
  Segment(Copy(text, start, len - start + 1), Result, n);
  SetLength(Result, n);
end;

function TTokenizer.Decode(token: LongInt): string;
var
  s: string;
  i, cp: Integer;
  b: Byte;
begin
  if (token < 0) or (token >= vocab_size) then Exit('');
  s := FTokens[token];
  if (FTypes[token] = 3) or (FTypes[token] = 4) then Exit(s);
  Result := '';
  i := 1;
  while i <= Length(s) do
  begin
    b := Ord(s[i]);
    cp := -1;
    if b < $80 then
    begin
      cp := b;
      Inc(i);
    end
    else if (b and $E0 = $C0) and (i < Length(s)) then
    begin
      cp := ((b and $1F) shl 6) or (Ord(s[i + 1]) and $3F);
      Inc(i, 2);
    end
    else
      Inc(i);
    if (cp >= 0) and (cp < 512) and (FCodeByte[cp] >= 0) then
      Result := Result + Chr(FCodeByte[cp]);
  end;
end;

function TTokenizer.LookupToken(const s: string): LongInt;
begin
  Result := FSpecial.Get(s);
  if Result < 0 then Result := FVocab.Get(s);
end;

function TTokenizer.IsStop(token: LongInt): Boolean;
begin
  Result := (token = eos_token_id) or ((token >= 0) and (token < vocab_size) and
    ((FTokens[token] = '<|im_end|>') or (FTokens[token] = '<|endoftext|>') or (FTokens[token] = '</s>')));
end;

end.
