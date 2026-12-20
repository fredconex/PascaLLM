{ A small OpenAI compatible HTTP server (chat completions, completions, models).
  One request at a time; the conversation prefix is kept in the KV cache, so a
  chat client that resends its history only pays for the new messages. }
unit Server_Unit;

{$mode objfpc}{$H+}

interface

uses
  SysUtils, Classes, Sockets, DateUtils, StrUtils,
  {$IFDEF UNIX} BaseUnix, {$ENDIF}
  {$IFDEF WINDOWS} Windows, {$ENDIF}
  Sampler_Unit, Tokenizer_Unit, Transformer_Unit, Vulkan_Unit, Qwen_Cuda_Backend;

type
  TServerOptions = record
    host: string;
    port: Integer;
    apiKey: string;
    modelName: string;
    temperature, topp: Single;
    thinking: Boolean;
    qwen4: Boolean;               // Qwen4 chat template (tools, reasoning effort)
    mistral: Boolean;             // Mistral [INST] chat layout (NemoChonk)
    maxContextReply: Integer;     // 0 = until the context is full
    verbose: Boolean;
    showPrompt: Boolean;
    profile: Boolean;             // print where the time of every request goes
  end;

procedure RunServer(model: TTransformer; tokenizer: TTokenizer; sampler: TSampler;
  const opt: TServerOptions);
{$IFDEF SERVERTEST}
procedure SelfTest(const pieces: array of string; const toolsJson: string; thinking: Boolean;
  out reasoning, content, calls: string);
{$ENDIF}

implementation

{$IFDEF WINDOWS}
const
  FIONBIO_CMD = LongInt($8004667E);
  WSAEWOULDBLOCK_CODE = 10035;
function ws_ioctlsocket(s: TSocket; cmd: LongInt; argp: PLongWord): LongInt; stdcall;
  external 'ws2_32.dll' name 'ioctlsocket';
function ws_recv(s: TSocket; buf: Pointer; len, flags: LongInt): LongInt; stdcall;
  external 'ws2_32.dll' name 'recv';
function ws_lasterror: LongInt; stdcall; external 'ws2_32.dll' name 'WSAGetLastError';
{$ENDIF}
procedure PrintProfile(const title: string; count: Integer);
var
  ph: TPhase;
begin
  if count < 1 then Exit;
  WriteLn(StdErr, title);
  VkPrintProfile(count);
  for ph := Low(TPhase) to High(TPhase) do
    if PhaseUs[ph] > 0 then
      WriteLn(StdErr, Format('  %-24s %8.2f ms   (%.2f outside parallel loops)',
        [PhaseName[ph], PhaseUs[ph] / 1000 / count, PhaseSerialUs[ph] / 1000 / count]));
  if ExpertStepUs[0] > 0 then
    WriteLn(StdErr, Format('    experts: setup+routing %.2f, gate/up %.2f, activation %.2f, down %.2f, GPU wait+scatter %.2f ms; entry %.2f, exit %.2f ms',
      [ExpertStepUs[0] / 1000 / count, ExpertStepUs[1] / 1000 / count, ExpertStepUs[2] / 1000 / count,
       ExpertStepUs[3] / 1000 / count, ExpertStepUs[4] / 1000 / count,
       ExpertStepUs[5] / 1000 / count, ExpertStepUs[6] / 1000 / count]));
  if GpuActive then WriteLn(StdErr,'  ',GpuSummary)
  else if VkActive then WriteLn(StdErr,'  ',VkSummary);
  FillChar(PhaseUs, SizeOf(PhaseUs), 0);
  FillChar(PhaseSerialUs, SizeOf(PhaseSerialUs), 0);
  VkResetProfile;
  FillChar(ExpertStepUs, SizeOf(ExpertStepUs), 0);
  Flush(StdErr);
end;



{ ------------------------------------------------------------------ JSON }

type
  TJKind = (jkNull, jkBool, jkNum, jkStr, jkArr, jkObj);

  TJ = class
    kind: TJKind;
    b: Boolean;
    n: Double;
    s: string;
    items: array of TJ;
    keys: array of string;
    destructor Destroy; override;
    function Get(const key: string): TJ;
    function Str(const key, def: string): string;
    function Num(const key: string; def: Double): Double;
    function Bool(const key: string; def: Boolean): Boolean;
  end;

  EJson = class(Exception);

destructor TJ.Destroy;
var
  i: Integer;
begin
  for i := 0 to High(items) do items[i].Free;
  inherited Destroy;
end;

function TJ.Get(const key: string): TJ;
var
  i: Integer;
begin
  Result := nil;
  if kind <> jkObj then Exit;
  for i := 0 to High(keys) do
    if keys[i] = key then Exit(items[i]);
end;

function TJ.Str(const key, def: string): string;
var
  v: TJ;
begin
  v := Get(key);
  if (v <> nil) and (v.kind = jkStr) then Result := v.s else Result := def;
end;

function TJ.Num(const key: string; def: Double): Double;
var
  v: TJ;
begin
  v := Get(key);
  if (v <> nil) and (v.kind = jkNum) then Result := v.n else Result := def;
end;

function TJ.Bool(const key: string; def: Boolean): Boolean;
var
  v: TJ;
begin
  v := Get(key);
  if (v <> nil) and (v.kind = jkBool) then Result := v.b else Result := def;
end;

function Utf8Encode(cp: Cardinal): string;
begin
  if cp < $80 then Result := Chr(cp)
  else if cp < $800 then Result := Chr($C0 or (cp shr 6)) + Chr($80 or (cp and $3F))
  else if cp < $10000 then
    Result := Chr($E0 or (cp shr 12)) + Chr($80 or ((cp shr 6) and $3F)) + Chr($80 or (cp and $3F))
  else
    Result := Chr($F0 or (cp shr 18)) + Chr($80 or ((cp shr 12) and $3F)) +
      Chr($80 or ((cp shr 6) and $3F)) + Chr($80 or (cp and $3F));
end;

type
  TJsonReader = object
    t: string;
    p: Integer;
    procedure Fail(const msg: string);
    procedure Skip;
    function ParseValue(depth: Integer): TJ;
    function ParseString: string;
    function Hex4: Cardinal;
  end;

procedure TJsonReader.Fail(const msg: string);
begin
  raise EJson.Create(msg + ' at byte ' + IntToStr(p));
end;

procedure TJsonReader.Skip;
begin
  while (p <= Length(t)) and (t[p] in [#9, #10, #13, ' ']) do Inc(p);
end;

function TJsonReader.Hex4: Cardinal;
var
  i: Integer;
  c: Char;
begin
  Result := 0;
  if p + 3 > Length(t) then Fail('bad \u escape');
  for i := 0 to 3 do
  begin
    c := t[p + i];
    Result := Result shl 4;
    case c of
      '0'..'9': Result := Result or Cardinal(Ord(c) - 48);
      'a'..'f': Result := Result or Cardinal(Ord(c) - 87);
      'A'..'F': Result := Result or Cardinal(Ord(c) - 55);
    else Fail('bad \u escape');
    end;
  end;
  Inc(p, 4);
end;

function TJsonReader.ParseString: string;
var
  c: Char;
  cp, lo: Cardinal;
begin
  Result := '';
  Inc(p);                                  // opening quote
  while True do
  begin
    if p > Length(t) then Fail('unterminated string');
    c := t[p];
    Inc(p);
    if c = '"' then Break;
    if c <> '\' then
    begin
      Result := Result + c;
      Continue;
    end;
    if p > Length(t) then Fail('unterminated string');
    c := t[p];
    Inc(p);
    case c of
      'n': Result := Result + #10;
      'r': Result := Result + #13;
      't': Result := Result + #9;
      'b': Result := Result + #8;
      'f': Result := Result + #12;
      '/', '\', '"': Result := Result + c;
      'u':
        begin
          cp := Hex4;
          if (cp >= $D800) and (cp < $DC00) and (p + 1 <= Length(t)) and
             (t[p] = '\') and (t[p + 1] = 'u') then
          begin
            Inc(p, 2);
            lo := Hex4;
            if (lo >= $DC00) and (lo < $E000) then
              cp := $10000 + ((cp - $D800) shl 10) + (lo - $DC00)
            else
              Fail('bad surrogate pair');
          end;
          Result := Result + Utf8Encode(cp);
        end;
    else
      Fail('bad escape');
    end;
  end;
end;

function TJsonReader.ParseValue(depth: Integer): TJ;
var
  start: Integer;
  e: TJ;
  d: Double;
  code: Integer;
begin
  if depth > 64 then Fail('nested too deeply');
  Skip;
  if p > Length(t) then Fail('unexpected end');
  Result := TJ.Create;
  try
    case t[p] of
      '{':
        begin
          Result.kind := jkObj;
          Inc(p);
          Skip;
          if (p <= Length(t)) and (t[p] = '}') then begin Inc(p); Exit; end;
          while True do
          begin
            Skip;
            if (p > Length(t)) or (t[p] <> '"') then Fail('object key expected');
            SetLength(Result.keys, Length(Result.keys) + 1);
            Result.keys[High(Result.keys)] := ParseString;
            Skip;
            if (p > Length(t)) or (t[p] <> ':') then Fail(': expected');
            Inc(p);
            e := ParseValue(depth + 1);
            SetLength(Result.items, Length(Result.items) + 1);
            Result.items[High(Result.items)] := e;
            Skip;
            if p > Length(t) then Fail('unexpected end');
            if t[p] = ',' then begin Inc(p); Continue; end;
            if t[p] = '}' then begin Inc(p); Break; end;
            Fail(', or } expected');
          end;
        end;
      '[':
        begin
          Result.kind := jkArr;
          Inc(p);
          Skip;
          if (p <= Length(t)) and (t[p] = ']') then begin Inc(p); Exit; end;
          while True do
          begin
            e := ParseValue(depth + 1);
            SetLength(Result.items, Length(Result.items) + 1);
            Result.items[High(Result.items)] := e;
            Skip;
            if p > Length(t) then Fail('unexpected end');
            if t[p] = ',' then begin Inc(p); Continue; end;
            if t[p] = ']' then begin Inc(p); Break; end;
            Fail(', or ] expected');
          end;
        end;
      '"':
        begin
          Result.kind := jkStr;
          Result.s := ParseString;
        end;
      't':
        begin
          if Copy(t, p, 4) <> 'true' then Fail('bad literal');
          Inc(p, 4);
          Result.kind := jkBool;
          Result.b := True;
        end;
      'f':
        begin
          if Copy(t, p, 5) <> 'false' then Fail('bad literal');
          Inc(p, 5);
          Result.kind := jkBool;
        end;
      'n':
        begin
          if Copy(t, p, 4) <> 'null' then Fail('bad literal');
          Inc(p, 4);
        end;
    else
      start := p;
      while (p <= Length(t)) and (t[p] in ['0'..'9', '-', '+', '.', 'e', 'E']) do Inc(p);
      if p = start then Fail('unexpected character');
      Val(Copy(t, start, p - start), d, code);
      if code <> 0 then Fail('bad number');
      Result.kind := jkNum;
      Result.n := d;
    end;
  except
    Result.Free;
    raise;
  end;
end;

function ParseJson(const text: string): TJ;
var
  r: TJsonReader;
begin
  r.t := text;
  r.p := 1;
  Result := r.ParseValue(0);
  r.Skip;
  if r.p <= Length(text) then
  begin
    Result.Free;
    r.Fail('trailing characters');
  end;
end;

function JsonStr(const s: string): string;
var
  i: Integer;
  c: Char;
begin
  Result := '"';
  for i := 1 to Length(s) do
  begin
    c := s[i];
    case c of
      '"': Result := Result + '\"';
      '\': Result := Result + '\\';
      #8: Result := Result + '\b';
      #9: Result := Result + '\t';
      #10: Result := Result + '\n';
      #12: Result := Result + '\f';
      #13: Result := Result + '\r';
    else
      if c < ' ' then Result := Result + '\u00' + LowerCase(IntToHex(Ord(c), 2))
      else Result := Result + c;
    end;
  end;
  Result := Result + '"';
end;

var
  JFS: TFormatSettings;

{ JSON the way Python's json.dumps writes it (what the chat template's tojson gives);
  compact = no spaces after separators }
function PyJson(v: TJ; compact: Boolean): string;
var
  i: Integer;
  sep1, sep2: string;
begin
  if compact then begin sep1 := ','; sep2 := ':' end else begin sep1 := ', '; sep2 := ': ' end;
  Result := '';
  case v.kind of
    jkNull: Result := 'null';
    jkBool: if v.b then Result := 'true' else Result := 'false';
    jkNum:
      if (Frac(v.n) = 0) and (Abs(v.n) < 1e15) then Result := IntToStr(Round(v.n))
      else Result := FloatToStrF(v.n, ffGeneral, 15, 0, JFS);
    jkStr: Result := JsonStr(v.s);
    jkArr:
      begin
        Result := '[';
        for i := 0 to High(v.items) do
        begin
          if i > 0 then Result := Result + sep1;
          Result := Result + PyJson(v.items[i], compact);
        end;
        Result := Result + ']';
      end;
    jkObj:
      begin
        Result := '{';
        for i := 0 to High(v.items) do
        begin
          if i > 0 then Result := Result + sep1;
          Result := Result + JsonStr(v.keys[i]) + sep2 + PyJson(v.items[i], compact);
        end;
        Result := Result + '}';
      end;
  end;
end;

{ ------------------------------------------------------------------ helpers }

{ Number of leading bytes of s that form complete UTF-8 characters. }
function CompleteUtf8(const s: string): Integer;
var
  i, need: Integer;
  b: Byte;
begin
  Result := Length(s);
  for i := Length(s) downto 1 do
  begin
    b := Ord(s[i]);
    if b and $C0 = $80 then Continue;
    need := 1;
    if b and $E0 = $C0 then need := 2
    else if b and $F0 = $E0 then need := 3
    else if b and $F8 = $F0 then need := 4;
    if Length(s) - i + 1 < need then Result := i - 1;
    Exit;
  end;
end;

{ ------------------------------------------------------------------ server }

type
  TGenParams = record
    temperature, topp: Single;
    maxTokens: Integer;
    stops: array of string;
    seed: Int64;
  end;

  TTextEvent = function(const s: string): Boolean of object;   // False = client is gone

  TApiServer = class
  private
    FModel: TTransformer;
    FTok: TTokenizer;
    FSampler: TSampler;
    FOpt: TServerOptions;
    FCached: TTokenArray;         // tokens whose state is in the model
    FCounter: Integer;
    FSock: TSocket;
    FClient: TSocket;
    FStreaming: Boolean;
    FStreamStarted: Boolean;
    FStreamId, FStreamObject: string;
    FStreamChat: Boolean;
    FCreated: Int64;
    FPromptMs, FGenMs: QWord;     // timing of the last request
    function SendAll(const s: string): Boolean;
    function ClientGone: Boolean;
    procedure SendReply(code: Integer; const status, ctype, body: string);
    procedure SendError(code: Integer; const status, msg, kind: string);
    function ReadRequest(out meth, path, auth, body: string): Boolean;
    function ClassicChat(req: TJ; out thinking: Boolean): string;
    function MistralChat(req: TJ; out thinking: Boolean): string;
    function ChatText(req: TJ; out thinking: Boolean): string;
    function StreamReason(const s: string): Boolean;
    procedure ReadParams(req: TJ; out gp: TGenParams);
    function Generate(const ids: TTokenArray; const gp: TGenParams; onText: TTextEvent;
      out finish: string; out nReused, nGen: Integer): Boolean;
    function StreamHeader: Boolean;
    function StreamDelta(const delta: string): Boolean;
    function StreamChunk(const s: string): Boolean;
    procedure Complete(req: TJ; chat: Boolean);
    procedure Handle;
  public
    constructor Create(model: TTransformer; tok: TTokenizer; sampler: TSampler;
      const opt: TServerOptions);
    procedure Run;
  end;

constructor TApiServer.Create(model: TTransformer; tok: TTokenizer; sampler: TSampler;
  const opt: TServerOptions);
begin
  FModel := model;
  FTok := tok;
  FSampler := sampler;
  FOpt := opt;
end;

{ True when the client closed or reset the connection. Looks at the socket
  without consuming data, so it is cheap enough to call once per token. A
  failed send is not enough: nothing is sent while the model is processing the
  prompt, thinking, or collecting a tool call. }
function TApiServer.ClientGone: Boolean;
var
  b: Byte;
  n: PtrInt;
  {$IFDEF WINDOWS} nb: LongWord; {$ENDIF}
begin
  Result := False;
  {$IFDEF WINDOWS}
  nb := 1;
  ws_ioctlsocket(FClient, FIONBIO_CMD, @nb);
  n := ws_recv(FClient, @b, 1, 2);         // MSG_PEEK
  if n = 0 then Result := True
  else if n < 0 then Result := ws_lasterror <> WSAEWOULDBLOCK_CODE;
  nb := 0;
  ws_ioctlsocket(FClient, FIONBIO_CMD, @nb);
  {$ELSE}
  n := fpRecv(FClient, @b, 1, MSG_PEEK or MSG_DONTWAIT);
  if n = 0 then Result := True
  else if n < 0 then Result := (fpGetErrno <> ESysEAGAIN) and (fpGetErrno <> ESysEINTR);
  {$ENDIF}
end;

function TApiServer.SendAll(const s: string): Boolean;
var
  done, n: PtrInt;
begin
  done := 0;
  while done < Length(s) do
  begin
    n := fpSend(FClient, @s[done + 1], Length(s) - done, 0);
    if n <= 0 then Exit(False);
    Inc(done, n);
  end;
  Result := True;
end;

procedure TApiServer.SendReply(code: Integer; const status, ctype, body: string);
begin
  SendAll(Format('HTTP/1.1 %d %s'#13#10 +
    'Content-Type: %s'#13#10 +
    'Content-Length: %d'#13#10 +
    'Access-Control-Allow-Origin: *'#13#10 +
    'Access-Control-Allow-Headers: *'#13#10 +
    'Access-Control-Allow-Methods: GET, POST, OPTIONS'#13#10 +
    'Connection: close'#13#10#13#10, [code, status, ctype, Length(body)]) + body);
end;

procedure TApiServer.SendError(code: Integer; const status, msg, kind: string);
begin
  if FStreamStarted then Exit;
  SendReply(code, status, 'application/json',
    '{"error":{"message":' + JsonStr(msg) + ',"type":' + JsonStr(kind) + ',"param":null,"code":null}}');
end;

{ Reads one request. Returns False when the connection delivered nothing usable. }
function TApiServer.ReadRequest(out meth, path, auth, body: string): Boolean;
var
  buf: string;
  chunk: array[0..8191] of Char;
  n: PtrInt;
  hdrEnd, i, contentLength, sp1, sp2: Integer;
  head, line, lower: string;
  expect: Boolean;
  lines: TStringList;
begin
  Result := False;
  meth := ''; path := ''; auth := ''; body := '';
  buf := '';
  repeat
    hdrEnd := Pos(#13#10#13#10, buf);
    if hdrEnd > 0 then Break;
    if Length(buf) > 65536 then Exit;
    n := fpRecv(FClient, @chunk[0], SizeOf(chunk), 0);
    if n <= 0 then Exit;
    SetLength(buf, Length(buf) + n);
    Move(chunk[0], buf[Length(buf) - n + 1], n);
  until False;
  head := Copy(buf, 1, hdrEnd - 1);
  Delete(buf, 1, hdrEnd + 3);
  contentLength := 0;
  expect := False;
  lines := TStringList.Create;
  try
    lines.Text := head;
    if lines.Count = 0 then Exit;
    line := lines[0];
    sp1 := Pos(' ', line);
    if sp1 = 0 then Exit;
    meth := UpperCase(Copy(line, 1, sp1 - 1));
    sp2 := Pos(' ', Copy(line, sp1 + 1, MaxInt));
    if sp2 = 0 then path := Copy(line, sp1 + 1, MaxInt)
    else path := Copy(line, sp1 + 1, sp2 - 1);
    i := Pos('?', path);
    if i > 0 then path := Copy(path, 1, i - 1);
    for i := 1 to lines.Count - 1 do
    begin
      line := lines[i];
      lower := LowerCase(line);
      if Copy(lower, 1, 15) = 'content-length:' then
        contentLength := StrToIntDef(Trim(Copy(line, 16, MaxInt)), 0)
      else if Copy(lower, 1, 14) = 'authorization:' then
        auth := Trim(Copy(line, 15, MaxInt))
      else if (Copy(lower, 1, 7) = 'expect:') and (Pos('100-continue', lower) > 0) then
        expect := True;
    end;
  finally
    lines.Free;
  end;
  if contentLength > 32 * 1024 * 1024 then Exit;
  if (Length(buf) < contentLength) and expect then
    SendAll('HTTP/1.1 100 Continue'#13#10#13#10);
  while Length(buf) < contentLength do
  begin
    n := fpRecv(FClient, @chunk[0], SizeOf(chunk), 0);
    if n <= 0 then Exit;
    SetLength(buf, Length(buf) + n);
    Move(chunk[0], buf[Length(buf) - n + 1], n);
  end;
  body := Copy(buf, 1, contentLength);
  Result := True;
end;

{ message content: a string, or a list of parts of which the text ones are used }
function ContentText(c: TJ): string;
var
  i: Integer;
begin
  Result := '';
  if c = nil then Exit;
  if c.kind = jkStr then Exit(c.s);
  if c.kind = jkArr then
    for i := 0 to High(c.items) do
      if (c.items[i].kind = jkObj) and (c.items[i].Str('type', 'text') = 'text') then
        Result := Result + c.items[i].Str('text', '');
end;

{ Renders the messages in the ChatML layout, ending with the assistant prompt. }
function TApiServer.ClassicChat(req: TJ; out thinking: Boolean): string;
var
  msgs, kw, v: TJ;
  i: Integer;
  role, text, noThink: string;
begin
  thinking := FOpt.thinking;
  kw := req.Get('chat_template_kwargs');
  if kw <> nil then
  begin
    v := kw.Get('enable_thinking');
    if (v <> nil) and (v.kind = jkBool) then thinking := v.b;
  end;
  msgs := req.Get('messages');
  if (msgs = nil) or (msgs.kind <> jkArr) or (Length(msgs.items) = 0) then
    raise EJson.Create('"messages" must be a non-empty list');
  if thinking then noThink := '' else noThink := '<think>'#10#10'</think>'#10#10;
  Result := '';
  for i := 0 to High(msgs.items) do
  begin
    role := msgs.items[i].Str('role', 'user');
    text := ContentText(msgs.items[i].Get('content'));
    if role = 'developer' then role := 'system';
    if role = 'tool' then
    begin
      role := 'user';
      text := '<tool_response>'#10 + text + #10'</tool_response>';
    end;
    if role = 'assistant' then
      Result := Result + '<|im_start|>assistant'#10 + noThink + text + '<|im_end|>'#10
    else
      Result := Result + '<|im_start|>' + role + #10 + text + '<|im_end|>'#10;
  end;
  Result := Result + '<|im_start|>assistant'#10 + noThink;
end;

{ Qwen4 layout: a system turn that states the reasoning effort (and lists the
  tools), assistant turns as <think>reasoning</think>answer, tool results as
  their own role. }
function RenderToolCalls(calls: TJ): string;
var
  i, j: Integer;
  c, fn, a, parsed: TJ;
  name: string;
begin
  Result := '';
  if (calls = nil) or (calls.kind <> jkArr) then Exit;
  for i := 0 to High(calls.items) do
  begin
    c := calls.items[i];
    fn := c.Get('function');
    if (fn <> nil) and (fn.kind = jkObj) then
    begin
      name := fn.Str('name', '');
      a := fn.Get('arguments');
    end
    else
    begin
      name := c.Str('name', '');
      a := c.Get('arguments');
    end;
    parsed := nil;
    try
      if (a <> nil) and (a.kind = jkStr) then
      begin
        if Trim(a.s) <> '' then
          try parsed := ParseJson(a.s); except on EJson do parsed := nil; end;
        a := parsed;
      end;
      Result := Result + '<tool_call>'#10'<function=' + name + '>'#10;
      if (a <> nil) and (a.kind = jkObj) then
        for j := 0 to High(a.items) do
        begin
          Result := Result + '<parameter=' + a.keys[j] + '>'#10;
          if a.items[j].kind = jkStr then Result := Result + a.items[j].s
          else Result := Result + PyJson(a.items[j], False);
          Result := Result + #10'</parameter>'#10;
        end;
      Result := Result + '</function>'#10'</tool_call>';
    finally
      parsed.Free;
    end;
  end;
end;

{ Mistral layout: [SYSTEM_PROMPT]..[/SYSTEM_PROMPT][INST]user[/INST]assistant</s>[INST]...
  The beginning-of-sequence token is added by the tokenizer. }
function TApiServer.MistralChat(req: TJ; out thinking: Boolean): string;
var
  msgs, kw: TJ;
  i: Integer;
  role, text, sys, effort, reasoning: string;
  settingsDone: Boolean;
begin
  { the model opens [THINK] itself, so the splitter starts outside the reasoning }
  thinking := False;
  msgs := req.Get('messages');
  if (msgs = nil) or (msgs.kind <> jkArr) or (Length(msgs.items) = 0) then
    raise EJson.Create('"messages" must be a non-empty list');
  effort := '';
  kw := req.Get('chat_template_kwargs');
  if kw <> nil then effort := kw.Str('reasoning_effort', '');
  if effort = '' then effort := req.Str('reasoning_effort', '');
  effort := LowerCase(effort);
  if (effort = 'none') or (effort = 'minimal') or (effort = 'off') then effort := 'low';
  if effort = 'medium' then effort := 'high';
  if effort = 'xhigh' then effort := 'max';
  if (effort <> 'low') and (effort <> 'high') and (effort <> 'max') then effort := 'high';
  Result := '';
  settingsDone := False;
  for i := 0 to High(msgs.items) do
  begin
    role := msgs.items[i].Str('role', 'user');
    text := ContentText(msgs.items[i].Get('content'));
    if (role = 'system') or (role = 'developer') then
      Result := Result + '[SYSTEM_PROMPT]' + text + '[/SYSTEM_PROMPT]'
    else if role = 'assistant' then
    begin
      reasoning := msgs.items[i].Str('reasoning_content', '');
      if reasoning = '' then reasoning := msgs.items[i].Str('reasoning', '');
      if reasoning <> '' then Result := Result + '[THINK]' + reasoning + '[/THINK]';
      Result := Result + TrimRight(text) + '</s>';
    end
    else if role = 'tool' then
      Result := Result + '[TOOL_RESULTS]' + text + '[/TOOL_RESULTS]'
    else
    begin
      if not settingsDone then
      begin
        Result := Result + '[MODEL_SETTINGS]{"reasoning_effort": "' + effort + '"}[/MODEL_SETTINGS]';
        settingsDone := True;
      end;
      Result := Result + '[INST]' + text + '[/INST]';
    end;
  end;
end;

function TApiServer.ChatText(req: TJ; out thinking: Boolean): string;
var
  msgs, kw, v, tools, t, fn: TJ;
  i, et: Integer;
  role, effort, re, reasoning, content: string;
begin
  if FOpt.mistral then Exit(MistralChat(req, thinking));
  if not FOpt.qwen4 then Exit(ClassicChat(req, thinking));
  msgs := req.Get('messages');
  if (msgs = nil) or (msgs.kind <> jkArr) or (Length(msgs.items) = 0) then
    raise EJson.Create('"messages" must be a non-empty list');
  et := -1;
  re := '';
  kw := req.Get('chat_template_kwargs');
  if kw <> nil then
  begin
    v := kw.Get('enable_thinking');
    if (v <> nil) and (v.kind = jkBool) then et := Ord(v.b);
    re := kw.Str('reasoning_effort', '');
  end;
  if re = '' then re := req.Str('reasoning_effort', '');
  re := LowerCase(re);
  if (re = 'none') or (re = 'minimal') then re := 'off';
  if re = 'medium' then re := 'high';
  if (re <> 'xhigh') and (re <> 'high') and (re <> 'low') and (re <> 'off') then re := '';
  if et = 0 then effort := 'off'
  else if et = 1 then
  begin
    effort := re;
    if (effort = '') or (effort = 'off') then effort := 'high';
  end
  else if re <> '' then effort := re
  else if FOpt.thinking then effort := 'high'
  else effort := 'off';
  thinking := effort <> 'off';

  tools := req.Get('tools');
  if (tools <> nil) and ((tools.kind <> jkArr) or (Length(tools.items) = 0)) then tools := nil;
  v := req.Get('tool_choice');
  if (v <> nil) and (v.kind = jkStr) and (v.s = 'none') then tools := nil;

  Result := '<|im_start|>system'#10'Reasoning effort is set to ' + effort + '.';
  if tools <> nil then
  begin
    Result := Result + #10#10'# Tools'#10#10 +
      'You may call one or more functions to assist with the user query.'#10#10 +
      'You are provided with function signatures within <tools></tools> XML tags:'#10'<tools>'#10;
    for i := 0 to High(tools.items) do
    begin
      t := tools.items[i];
      fn := t.Get('function');
      if (t.Str('type', '') = 'function') and (fn <> nil) then Result := Result + PyJson(t, False)
      else if fn <> nil then
        Result := Result + '{"type": "function", "function": ' + PyJson(fn, False) + '}'
      else
        Result := Result + '{"type": "function", "function": ' + PyJson(t, False) + '}';
      Result := Result + #10;
    end;
    Result := Result + '</tools>'#10#10'If you choose to call a function, use exactly this format:'#10 +
      '<tool_call>'#10'<function={function-name}>'#10'<parameter={parameter-name}>'#10 +
      '{parameter-value}'#10'</parameter>'#10'</function>'#10'</tool_call>';
  end;
  Result := Result + '<|im_end|>'#10;

  for i := 0 to High(msgs.items) do
  begin
    role := msgs.items[i].Str('role', 'user');
    content := ContentText(msgs.items[i].Get('content'));
    if role = 'developer' then role := 'system';
    if (role = 'system') or (role = 'user') then
      Result := Result + '<|im_start|>' + role + #10 + content + '<|im_end|>'#10
    else if role = 'assistant' then
    begin
      reasoning := '';
      v := msgs.items[i].Get('reasoning_content');
      if (v = nil) or (v.kind <> jkStr) then v := msgs.items[i].Get('reasoning');
      if (v <> nil) and (v.kind = jkStr) then reasoning := Trim(v.s);
      Result := Result + '<|im_start|>assistant'#10'<think>' + reasoning + '</think>' + Trim(content) +
        RenderToolCalls(msgs.items[i].Get('tool_calls')) + '<|im_end|>'#10;
    end
    else if role = 'tool' then
      Result := Result + '<|im_start|>tool'#10 + content + #10'<|im_end|>'#10
    else
      raise EJson.Create('Unexpected message role ' + role);
  end;
  Result := Result + '<|im_start|>assistant'#10'<think>';
  if not thinking then Result := Result + '</think>';
end;

procedure TApiServer.ReadParams(req: TJ; out gp: TGenParams);
var
  v, s: TJ;
  i: Integer;
begin
  gp.temperature := FOpt.temperature;
  gp.topp := FOpt.topp;
  gp.maxTokens := 0;
  gp.seed := -1;
  SetLength(gp.stops, 0);
  v := req.Get('temperature');
  if (v <> nil) and (v.kind = jkNum) then gp.temperature := v.n;
  v := req.Get('top_p');
  if (v <> nil) and (v.kind = jkNum) then gp.topp := v.n;
  v := req.Get('max_completion_tokens');
  if (v = nil) or (v.kind <> jkNum) then v := req.Get('max_tokens');
  if (v <> nil) and (v.kind = jkNum) and (v.n > 0) then gp.maxTokens := Round(v.n);
  v := req.Get('seed');
  if (v <> nil) and (v.kind = jkNum) then gp.seed := Round(v.n);
  s := req.Get('stop');
  if s <> nil then
  begin
    if (s.kind = jkStr) and (s.s <> '') then
    begin
      SetLength(gp.stops, 1);
      gp.stops[0] := s.s;
    end
    else if s.kind = jkArr then
      for i := 0 to High(s.items) do
        if (s.items[i].kind = jkStr) and (s.items[i].s <> '') then
        begin
          SetLength(gp.stops, Length(gp.stops) + 1);
          gp.stops[High(gp.stops)] := s.items[i].s;
        end;
  end;
  if gp.temperature < 0 then gp.temperature := 0;
  if gp.maxTokens = 0 then gp.maxTokens := FOpt.maxContextReply;
end;

{ Runs the model on a prompt and produces text through onText. The state of the
  model is kept, so the next request that starts with the same tokens continues
  from it. }
function TApiServer.Generate(const ids: TTokenArray; const gp: TGenParams; onText: TTextEvent;
  out finish: string; out nReused, nGen: Integer): Boolean;
var
  decodeSteps, cp, i, n, chunkLen, maxNew, hold, safe, startAt, k: Integer;
  logits: PSingle;
  next, last: LongInt;
  acc: string;
  emitted: Integer;
  fed: TTokenArray;
  nFed: Integer;
  alive: Boolean;
  tStart, tGen: QWord;

  procedure PushFed(t: LongInt);
  begin
    if nFed >= Length(fed) then SetLength(fed, Length(fed) * 2 + 64);
    fed[nFed] := t;
    Inc(nFed);
  end;

begin
  Result := True;
  finish := 'stop';
  nGen := 0;
  decodeSteps := 0;

  { how much of the cached state can be kept }
  cp := 0;
  while (cp < Length(FCached)) and (cp < Length(ids)) and (FCached[cp] = ids[cp]) do Inc(cp);
  if (cp < Length(FCached)) or (cp >= Length(ids)) then
  begin
    FModel.Reset;
    SetLength(FCached, 0);
    cp := 0;
  end;
  nReused := cp;

  maxNew := FModel.p.seq_len - Length(ids) - 1;
  if maxNew < 1 then
  begin
    finish := 'length';
    Exit(False);
  end;
  if (gp.maxTokens > 0) and (gp.maxTokens < maxNew) then maxNew := gp.maxTokens;

  FSampler.temperature := gp.temperature;
  FSampler.topp := gp.topp;
  if gp.seed >= 0 then RandSeed := gp.seed;

  nFed := 0;
  SetLength(fed, Length(ids) + 256);
  for i := 0 to cp - 1 do PushFed(ids[i]);
  { the prompt, in pieces so that very long ones do not need huge buffers }
  startAt := cp;
  logits := nil;
  tStart := GetTickCount64;
  FillChar(PhaseUs, SizeOf(PhaseUs), 0);
  FillChar(PhaseSerialUs, SizeOf(PhaseSerialUs), 0);
  VkResetProfile;
  FillChar(ExpertStepUs, SizeOf(ExpertStepUs), 0);
  while startAt < Length(ids) do
  begin
    if ClientGone then
    begin
      { everything evaluated so far is still valid and can be reused }
      SetLength(fed, nFed);
      FCached := fed;
      Exit(False);
    end;
    chunkLen := Length(ids) - startAt;
    if chunkLen > MAX_BATCH then chunkLen := MAX_BATCH;
    logits := FModel.Eval(@ids[startAt], chunkLen);
    for i := startAt to startAt + chunkLen - 1 do PushFed(ids[i]);
    Inc(startAt, chunkLen);
    if FOpt.verbose and (Length(ids) - cp > MAX_BATCH) then
    begin
      WriteLn(StdErr, Format('  processing prompt: %d/%d tokens (%d%%), %.1f tok/s',
        [startAt - cp, Length(ids) - cp, (startAt - cp) * 100 div (Length(ids) - cp),
         (startAt - cp) * 1000 / (GetTickCount64 - tStart + 1)]));
      Flush(StdErr);
    end;
  end;

  FPromptMs := GetTickCount64 - tStart;
  if FOpt.profile then PrintProfile('time per prompt token:', Length(ids) - cp);
  tGen := GetTickCount64;
  hold := 0;
  for i := 0 to High(gp.stops) do
    if Length(gp.stops[i]) - 1 > hold then hold := Length(gp.stops[i]) - 1;

  acc := '';
  emitted := 0;
  alive := True;
  repeat
    next := FSampler.Sample(logits);
    if FTok.IsStop(next) then
    begin
      finish := 'stop';
      Break;
    end;
    Inc(nGen);
    if FOpt.verbose and (nGen mod 16 = 0) then
    begin
      WriteLn(StdErr, Format('  generating: %d tokens, %.2f tok/s',
        [nGen, nGen * 1000 / (GetTickCount64 - tGen + 1)]));
      Flush(StdErr);
    end;
    acc := acc + FTok.Decode(next);

    { stop sequences }
    k := 0;
    for i := 0 to High(gp.stops) do
    begin
      n := Pos(gp.stops[i], acc);
      if (n > 0) and ((k = 0) or (n < k)) then k := n;
    end;
    if k > 0 then
    begin
      SetLength(acc, k - 1);
      finish := 'stop';
      alive := alive and ((Length(acc) <= emitted) or onText(Copy(acc, emitted + 1, MaxInt)));
      emitted := Length(acc);
      nFed := -nFed - 1;                      // marks the cache as unusable
      Break;
    end;

    safe := CompleteUtf8(acc);
    if safe > Length(acc) - hold then safe := Length(acc) - hold;
    if safe > emitted then
    begin
      if not onText(Copy(acc, emitted + 1, safe - emitted)) then
      begin
        alive := False;
        Result := False;
      end;
      emitted := safe;
    end;
    if alive and Result and ClientGone then
    begin
      alive := False;
      Result := False;
    end;
    if not alive or not Result then Break;

    if nGen >= maxNew then
    begin
      if (gp.maxTokens > 0) and (nGen >= gp.maxTokens) then finish := 'length'
      else finish := 'length';
      Break;
    end;
    last := next;
    logits := FModel.Eval(@last, 1);
    Inc(decodeSteps);
    PushFed(last);
  until False;

  FGenMs := GetTickCount64 - tGen;
  if FOpt.profile then PrintProfile('time per generated token:', decodeSteps);
  { whatever was held back or incomplete goes out now }
  if Result and (Length(acc) > emitted) then
    if not onText(Copy(acc, emitted + 1, MaxInt)) then Result := False;

  if (nFed < 0) or not Result then
    SetLength(FCached, 0)
  else
  begin
    SetLength(fed, nFed);
    FCached := fed;
  end;
  if (nFed < 0) or not Result then FModel.Reset;
end;

function TApiServer.StreamHeader: Boolean;
begin
  Result := True;
  if FStreamStarted then Exit;
  FStreamStarted := True;
  if not SendAll('HTTP/1.1 200 OK'#13#10 +
    'Content-Type: text/event-stream'#13#10 +
    'Cache-Control: no-cache'#13#10 +
    'Access-Control-Allow-Origin: *'#13#10 +
    'Connection: close'#13#10#13#10) then Exit(False);
  if FStreamChat then
    Result := SendAll('data: {"id":"' + FStreamId + '","object":"chat.completion.chunk","created":' +
      IntToStr(FCreated) + ',"model":' + JsonStr(FOpt.modelName) +
      ',"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}'#10#10);
end;

function TApiServer.StreamDelta(const delta: string): Boolean;
begin
  Result := StreamHeader;
  if not Result then Exit;
  Result := SendAll('data: {"id":"' + FStreamId + '","object":"' + FStreamObject + '","created":' +
    IntToStr(FCreated) + ',"model":' + JsonStr(FOpt.modelName) + ',"choices":[' + delta + ']}'#10#10);
end;

function TApiServer.StreamChunk(const s: string): Boolean;
begin
  if s = '' then Exit(StreamHeader);
  if FStreamChat then
    Result := StreamDelta('{"index":0,"delta":{"content":' + JsonStr(s) + '},"finish_reason":null}')
  else
    Result := StreamDelta('{"index":0,"text":' + JsonStr(s) + ',"finish_reason":null}');
end;

function TApiServer.StreamReason(const s: string): Boolean;
begin
  if s = '' then Exit(True);
  Result := StreamDelta('{"index":0,"delta":{"reasoning_content":' + JsonStr(s) + '},"finish_reason":null}');
end;

type
  { Separates the reply into reasoning, answer and tool calls (Qwen4 layout) and
    passes the pieces on as they arrive. }
  TSplitter = class
    enabled, inThink, toolMode, stripLead, mistral: Boolean;
    pend, reasoning, content, toolText, closeTag: string;
    onReason, onContent: TTextEvent;
    function Feed(const s: string): Boolean;
    function Finish: Boolean;
  private
    function EmitR(const s: string): Boolean;
    function EmitC(const s: string): Boolean;
  end;

  TCall = record
    id, name, args: string;
  end;
  TCallArray = array of TCall;

function TSplitter.EmitR(const s: string): Boolean;
begin
  Result := True;
  if s = '' then Exit;
  reasoning := reasoning + s;
  if Assigned(onReason) then Result := onReason(s);
end;

function TSplitter.EmitC(const s: string): Boolean;
begin
  Result := True;
  if s = '' then Exit;
  content := content + s;
  if Assigned(onContent) then Result := onContent(s);
end;

{ length of the longest end of s that is the beginning of tag }
function PartialTail(const s, tag: string): Integer;
var
  k: Integer;
begin
  for k := Length(tag) - 1 downto 1 do
    if (k <= Length(s)) and (Copy(s, Length(s) - k + 1, k) = Copy(tag, 1, k)) then Exit(k);
  Result := 0;
end;

function TSplitter.Feed(const s: string): Boolean;
var
  p, hold: Integer;
  ct: string;
begin
  Result := True;
  if not enabled then Exit(EmitC(s));
  pend := pend + s;
  while pend <> '' do
  begin
    if toolMode then
    begin
      toolText := toolText + pend;
      pend := '';
      Break;
    end;
    if inThink then
    begin
      ct := closeTag;
      if ct = '' then ct := '</think>';
      p := Pos(ct, pend);
      if p > 0 then
      begin
        if not EmitR(Copy(pend, 1, p - 1)) then Result := False;
        Delete(pend, 1, p + Length(ct) - 1);
        inThink := False;
        stripLead := True;
        Continue;
      end;
      hold := PartialTail(pend, ct);
      if not EmitR(Copy(pend, 1, Length(pend) - hold)) then Result := False;
      pend := Copy(pend, Length(pend) - hold + 1, hold);
      Break;
    end;
    if stripLead then
    begin
      while (pend <> '') and (pend[1] in [#10, #13, ' ']) do Delete(pend, 1, 1);
      if pend <> '' then stripLead := False else Break;
    end;
    if mistral then
    begin
      p := Pos('[THINK]', pend);
      if p > 0 then
      begin
        if not EmitC(Copy(pend, 1, p - 1)) then Result := False;
        Delete(pend, 1, p + 6);
        inThink := True;
        Continue;
      end;
      hold := PartialTail(pend, '[THINK]');
      if not EmitC(Copy(pend, 1, Length(pend) - hold)) then Result := False;
      pend := Copy(pend, Length(pend) - hold + 1, hold);
      Break;
    end;
    p := Pos('<tool_call>', pend);
    if p > 0 then
    begin
      if not EmitC(TrimRight(Copy(pend, 1, p - 1))) then Result := False;
      toolMode := True;
      toolText := Copy(pend, p, MaxInt);
      pend := '';
      Break;
    end;
    hold := PartialTail(pend, '<tool_call>');
    if not EmitC(Copy(pend, 1, Length(pend) - hold)) then Result := False;
    pend := Copy(pend, Length(pend) - hold + 1, hold);
    Break;
  end;
end;

function TSplitter.Finish: Boolean;
begin
  Result := True;
  if not enabled then Exit;
  if (pend <> '') and not toolMode then
  begin
    if inThink then Result := EmitR(pend) else Result := EmitC(pend);
  end;
  pend := '';
end;

{ <tool_call><function=name><parameter=key>value</parameter>...</function></tool_call>
  -> OpenAI tool calls. Parameter values are typed with the tool's own schema. }
function ParseToolCalls(const text: string; tools: TJ; var counter: Integer): TCallArray;
var
  pos0, e, fe, pe, q: Integer;
  block, fname, key, val, argText, ptype: string;
  tool, props, prop, parsed: TJ;
  i, n: Integer;
begin
  SetLength(Result, 0);
  pos0 := 1;
  while True do
  begin
    pos0 := PosEx('<tool_call>', text, pos0);
    if pos0 = 0 then Break;
    Inc(pos0, 11);
    e := PosEx('</tool_call>', text, pos0);
    if e = 0 then block := Copy(text, pos0, MaxInt) else block := Copy(text, pos0, e - pos0);
    if e > 0 then pos0 := e + 12 else pos0 := Length(text) + 1;
    q := Pos('<function=', block);
    if q = 0 then Continue;
    fe := PosEx('>', block, q);
    if fe = 0 then Continue;
    fname := Trim(Copy(block, q + 10, fe - q - 10));
    { schema of this tool }
    props := nil;
    if (tools <> nil) and (tools.kind = jkArr) then
      for i := 0 to High(tools.items) do
      begin
        tool := tools.items[i].Get('function');
        if tool = nil then tool := tools.items[i];
        if tool.Str('name', '') = fname then
        begin
          if tool.Get('parameters') <> nil then props := tool.Get('parameters').Get('properties');
          Break;
        end;
      end;
    argText := '{';
    q := fe + 1;
    n := 0;
    while True do
    begin
      q := PosEx('<parameter=', block, q);
      if q = 0 then Break;
      fe := PosEx('>', block, q);
      if fe = 0 then Break;
      key := Trim(Copy(block, q + 11, fe - q - 11));
      pe := PosEx('</parameter>', block, fe);
      if pe = 0 then val := Copy(block, fe + 1, MaxInt) else val := Copy(block, fe + 1, pe - fe - 1);
      if (val <> '') and (val[1] = #10) then Delete(val, 1, 1);
      if (val <> '') and (val[Length(val)] = #10) then SetLength(val, Length(val) - 1);
      if pe = 0 then q := Length(block) + 1 else q := pe + 12;
      ptype := '';
      if props <> nil then
      begin
        prop := props.Get(key);
        if prop <> nil then ptype := prop.Str('type', '');
      end;
      if n > 0 then argText := argText + ',';
      Inc(n);
      argText := argText + JsonStr(key) + ':';
      if ptype = 'string' then argText := argText + JsonStr(val)
      else
      begin
        parsed := nil;
        try
          try
            parsed := ParseJson(Trim(val));
            argText := argText + PyJson(parsed, True);
          except
            on EJson do argText := argText + JsonStr(val);
          end;
        finally
          parsed.Free;
        end;
      end;
    end;
    argText := argText + '}';
    Inc(counter);
    SetLength(Result, Length(Result) + 1);
    Result[High(Result)].id := 'call_' + IntToStr(counter);
    Result[High(Result)].name := fname;
    Result[High(Result)].args := argText;
  end;
end;

procedure TApiServer.Complete(req: TJ; chat: Boolean);
var
  text, finish, usage, id, p, msg, calls: string;
  thinking, ok: Boolean;
  ids: TTokenArray;
  gp: TGenParams;
  nReused, nGen, i: Integer;
  sp: TSplitter;
  stream: Boolean;
  v: TJ;
  t0: QWord;
  secs: Double;
  tc: TCallArray;
begin
  stream := req.Bool('stream', False);
  thinking := False;
  if chat then text := ChatText(req, thinking)
  else
  begin
    v := req.Get('prompt');
    if (v <> nil) and (v.kind = jkArr) and (Length(v.items) > 0) then v := v.items[0];
    if (v = nil) or (v.kind <> jkStr) then raise EJson.Create('"prompt" must be a string');
    text := v.s;
  end;
  ReadParams(req, gp);
  if FOpt.showPrompt then WriteLn(StdErr, '--- prompt ---', LineEnding, text, LineEnding, '--- end ---');
  ids := FTok.Encode(text, True);
  if Length(ids) = 0 then raise EJson.Create('empty prompt');
  if Length(ids) + 1 >= FModel.p.seq_len then
  begin
    SendError(400, 'Bad Request', Format('This model''s context is %d tokens, the prompt has %d.',
      [FModel.p.seq_len, Length(ids)]), 'context_length_exceeded');
    Exit;
  end;

  Inc(FCounter);
  FCreated := DateTimeToUnix(Now, False);
  if chat then
  begin
    id := 'chatcmpl-' + IntToStr(FCreated) + '-' + IntToStr(FCounter);
    FStreamObject := 'chat.completion.chunk';
  end
  else
  begin
    id := 'cmpl-' + IntToStr(FCreated) + '-' + IntToStr(FCounter);
    FStreamObject := 'text_completion';
  end;
  FStreamId := id;
  FStreamChat := chat;
  FStreamStarted := False;
  t0 := GetTickCount64;

  sp := TSplitter.Create;
  try
    sp.enabled := chat and (FOpt.qwen4 or FOpt.mistral);
    sp.mistral := chat and FOpt.mistral;
    if sp.mistral then sp.closeTag := '[/THINK]';
    sp.inThink := sp.enabled and thinking;
    if stream then
    begin
      sp.onReason := @StreamReason;
      sp.onContent := @StreamChunk;
    end;
    ok := Generate(ids, gp, @sp.Feed, finish, nReused, nGen);
    if ok then ok := sp.Finish;

    SetLength(tc, 0);
    if sp.enabled and (sp.toolText <> '') then
    begin
      tc := ParseToolCalls(sp.toolText, req.Get('tools'), FCounter);
      if (Length(tc) > 0) and (finish = 'stop') then finish := 'tool_calls';
    end;

    secs := (GetTickCount64 - t0) / 1000;
    if FOpt.verbose then
      WriteLn(StdErr, Format('  prompt %d tokens (%d from cache) %s | reply %d tokens %s | %.1f s total | finish=%s%s%s',
        [Length(ids), nReused,
         IfThen(Length(ids) > nReused, Format('in %.1f s = %.1f tok/s', [FPromptMs / 1000, (Length(ids) - nReused) * 1000 / (FPromptMs + 1)]), 'no processing needed'),
         nGen,
         IfThen(nGen > 1, Format('in %.1f s = %.2f tok/s', [FGenMs / 1000, nGen * 1000 / (FGenMs + 1)]), ''),
         secs, finish,
         IfThen(Length(tc) > 0, ', ' + IntToStr(Length(tc)) + ' tool call(s)', ''),
         IfThen(ok, '', ', client gone')]));
    if not ok then
    begin
      if not stream then SendError(400, 'Bad Request', 'The prompt does not fit the context window.', 'invalid_request_error');
      Exit;
    end;

    usage := Format('"usage":{"prompt_tokens":%d,"completion_tokens":%d,"total_tokens":%d}',
      [Length(ids), nGen, Length(ids) + nGen]);
    if stream then
    begin
      if not StreamChunk('') then Exit;
      for i := 0 to High(tc) do
        if not StreamDelta('{"index":0,"delta":{"tool_calls":[{"index":' + IntToStr(i) + ',"id":' +
          JsonStr(tc[i].id) + ',"type":"function","function":{"name":' + JsonStr(tc[i].name) +
          ',"arguments":' + JsonStr(tc[i].args) + '}}]},"finish_reason":null}') then Exit;
      if chat then
        p := '{"index":0,"delta":{},"finish_reason":"' + finish + '"}'
      else
        p := '{"index":0,"text":"","finish_reason":"' + finish + '"}';
      if SendAll('data: {"id":"' + id + '","object":"' + FStreamObject + '","created":' +
        IntToStr(FCreated) + ',"model":' + JsonStr(FOpt.modelName) + ',"choices":[' + p + '],' +
        usage + '}'#10#10) then
        SendAll('data: [DONE]'#10#10);
    end
    else
    begin
      if chat then
      begin
        msg := '{"role":"assistant","content":';
        if (sp.content = '') and (Length(tc) > 0) then msg := msg + 'null'
        else msg := msg + JsonStr(sp.content);
        if sp.reasoning <> '' then msg := msg + ',"reasoning_content":' + JsonStr(sp.reasoning);
        if Length(tc) > 0 then
        begin
          calls := '';
          for i := 0 to High(tc) do
          begin
            if i > 0 then calls := calls + ',';
            calls := calls + '{"id":' + JsonStr(tc[i].id) + ',"type":"function","function":{"name":' +
              JsonStr(tc[i].name) + ',"arguments":' + JsonStr(tc[i].args) + '}}';
          end;
          msg := msg + ',"tool_calls":[' + calls + ']';
        end;
        p := '{"index":0,"message":' + msg + '},"finish_reason":"' + finish + '"}';
      end
      else
        p := '{"index":0,"text":' + JsonStr(sp.content) + ',"finish_reason":"' + finish + '"}';
      SendReply(200, 'OK', 'application/json',
        '{"id":"' + id + '","object":"' + IfThen(chat, 'chat.completion', 'text_completion') +
        '","created":' + IntToStr(FCreated) + ',"model":' + JsonStr(FOpt.modelName) +
        ',"choices":[' + p + '],' + usage + '}');
    end;
  finally
    sp.Free;
  end;
end;

{$IFDEF SERVERTEST}
procedure SelfTest(const pieces: array of string; const toolsJson: string; thinking: Boolean;
  out reasoning, content, calls: string);
var
  sp: TSplitter;
  tools: TJ;
  tc: TCallArray;
  i, counter: Integer;
begin
  sp := TSplitter.Create;
  sp.enabled := True;
  sp.inThink := thinking;
  for i := 0 to High(pieces) do sp.Feed(pieces[i]);
  sp.Finish;
  tools := nil;
  if toolsJson <> '' then tools := ParseJson(toolsJson);
  counter := 0;
  tc := ParseToolCalls(sp.toolText, tools, counter);
  reasoning := sp.reasoning;
  content := sp.content;
  calls := '';
  for i := 0 to High(tc) do calls := calls + tc[i].id + ' ' + tc[i].name + ' ' + tc[i].args + '|';
  tools.Free;
  sp.Free;
end;
{$ENDIF}

procedure TApiServer.Handle;
var
  meth, path, auth, body: string;
  req: TJ;
begin
  FStreamStarted := False;
  if not ReadRequest(meth, path, auth, body) then Exit;
  if FOpt.verbose then WriteLn(StdErr, meth, ' ', path);
  if meth = 'OPTIONS' then
  begin
    SendReply(204, 'No Content', 'text/plain', '');
    Exit;
  end;
  if (path = '/') or (path = '/health') or (path = '/v1/health') then
  begin
    SendReply(200, 'OK', 'application/json', '{"status":"ok"}');
    Exit;
  end;
  if (FOpt.apiKey <> '') and (auth <> 'Bearer ' + FOpt.apiKey) then
  begin
    SendError(401, 'Unauthorized', 'Incorrect API key provided.', 'invalid_request_error');
    Exit;
  end;
  if (meth = 'GET') and ((path = '/v1/models') or (path = '/models')) then
  begin
    SendReply(200, 'OK', 'application/json',
      '{"object":"list","data":[{"id":' + JsonStr(FOpt.modelName) +
      ',"object":"model","created":0,"owned_by":"local"}]}');
    Exit;
  end;
  if (meth = 'GET') and (Copy(path, 1, 11) = '/v1/models/') then
  begin
    SendReply(200, 'OK', 'application/json',
      '{"id":' + JsonStr(FOpt.modelName) + ',"object":"model","created":0,"owned_by":"local"}');
    Exit;
  end;
  if (meth = 'POST') and ((path = '/v1/chat/completions') or (path = '/chat/completions') or
     (path = '/v1/completions') or (path = '/completions')) then
  begin
    req := nil;
    try
      try
        req := ParseJson(body);
        if req.kind <> jkObj then raise EJson.Create('the request body must be a JSON object');
        Complete(req, Pos('chat', path) > 0);
      except
        on e: EJson do SendError(400, 'Bad Request', e.Message, 'invalid_request_error');
      end;
    finally
      req.Free;
    end;
    Exit;
  end;
  SendError(404, 'Not Found', 'Unknown route ' + meth + ' ' + path, 'invalid_request_error');
end;

procedure TApiServer.Run;
var
  addr: TInetSockAddr;
  opt: LongInt;
  caddr: TInetSockAddr;
  clen: TSockLen;
  {$IFDEF UNIX} tv: TTimeVal; {$ENDIF}
  {$IFDEF WINDOWS} ms: LongInt; {$ENDIF}
begin
  {$IFDEF UNIX} fpSignal(SIGPIPE, SignalHandler(SIG_IGN)); {$ENDIF}
  FSock := fpSocket(AF_INET, SOCK_STREAM, 0);
  if FSock = TSocket(-1) then raise Exception.Create('Cannot create a socket');
  {$IFDEF UNIX}
  opt := 1;
  fpSetSockOpt(FSock, SOL_SOCKET, SO_REUSEADDR, @opt, SizeOf(opt));
  {$ENDIF}
  FillChar(addr, SizeOf(addr), 0);
  addr.sin_family := AF_INET;
  addr.sin_port := htons(FOpt.port);
  if (FOpt.host = 'localhost') or (FOpt.host = '') then addr.sin_addr := StrToNetAddr('127.0.0.1')
  else addr.sin_addr := StrToNetAddr(FOpt.host);
  if fpBind(FSock, @addr, SizeOf(addr)) <> 0 then
    raise Exception.CreateFmt('Cannot listen on %s:%d (is the port already in use?)',
      [FOpt.host, FOpt.port]);
  if fpListen(FSock, 16) <> 0 then raise Exception.Create('listen failed');
  WriteLn(StdErr, Format('Serving "%s" on http://%s:%d/v1  (Ctrl+C to stop)',
    [FOpt.modelName, FOpt.host, FOpt.port]));
  if FOpt.apiKey <> '' then WriteLn(StdErr, 'An API key is required.')
  else if (FOpt.host <> '127.0.0.1') and (FOpt.host <> 'localhost') then
    WriteLn(StdErr, 'Warning: this server is reachable from the network and has no API key (-k).');
  Flush(StdErr);

  while True do
  begin
    clen := SizeOf(caddr);
    FClient := fpAccept(FSock, @caddr, @clen);
    if FClient = TSocket(-1) then Continue;
    {$IFDEF UNIX}
    tv.tv_sec := 60;
    tv.tv_usec := 0;
    fpSetSockOpt(FClient, SOL_SOCKET, SO_RCVTIMEO, @tv, SizeOf(tv));
    {$ENDIF}
    {$IFDEF WINDOWS}
    ms := 60000;
    fpSetSockOpt(FClient, SOL_SOCKET, SO_RCVTIMEO, @ms, SizeOf(ms));
    {$ENDIF}
    try
      try
        Handle;
      except
        on e: Exception do
        begin
          WriteLn(StdErr, 'request failed: ', e.Message);
          SendError(500, 'Internal Server Error', e.Message, 'server_error');
          SetLength(FCached, 0);
          FModel.Reset;
        end;
      end;
    finally
      CloseSocket(FClient);
    end;
  end;
end;

procedure RunServer(model: TTransformer; tokenizer: TTokenizer; sampler: TSampler;
  const opt: TServerOptions);
var
  s: TApiServer;
begin
  s := TApiServer.Create(model, tokenizer, sampler, opt);
  try
    s.Run;
  finally
    s.Free;
  end;
end;

initialization
  JFS := DefaultFormatSettings;
  JFS.DecimalSeparator := '.';
end.
