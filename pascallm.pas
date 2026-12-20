{ PascaLLM - GGUF language model inference in Free Pascal, by Alfredo Fernandes.
  Models: Qwen2, Qwen3, Qwen3-MoE, Qwen4 and NemoChonk Nano. CPU (AVX2), Vulkan and CUDA. }
program PascaLLM;

{$mode objfpc}{$H+}
{$APPTYPE CONSOLE}

uses
  {$IFDEF UNIX} cthreads, {$ENDIF}
  {$IFDEF WINDOWS} Windows, {$ENDIF}
  SysUtils, Classes, DateUtils, cpu,
  Threads_Unit, Qwen_Cuda_Backend, Vulkan_Unit, Server_Unit, GGUFLoader, Sampler_Unit, Tokenizer_Unit, Transformer_Unit;

var
  Args: array of string;
  temperature: Single = 0.6;
  topp: Single = 0.95;
  prompt: string = '';
  have_prompt: Boolean = False;
  rng_seed: Int64 = -1;
  mode: string = 'chat';
  system_prompt: string = '';
  enable_thinking: Boolean = False;
  ctx_length: LongInt = 4096;
  threads: LongInt = 0;
  max_new: LongInt = 0;
  show_ids: Boolean = False;
  profile: Boolean = False;
  warm: Boolean = False;
  servePort: LongInt = 0;
  gpuMB: LongInt = 0;
  vkMB: LongInt = 0;
  frameMode: LongInt = 1;
  expertMin: LongInt = 48;
  expertDecode: LongInt = 1;
  kvTokens: LongInt = 32768;
  serveHost: string = '127.0.0.1';
  apiKey: string = '';
  sampleUs: Int64 = 0;

  gguf: TGGUFModel;
  model: TTransformer;
  tokenizer: TTokenizer;
  sampler: TSampler;

procedure ErrorUsage;
begin
  WriteLn(StdErr, 'Usage:   pascallm <model.gguf> [options]');
  WriteLn(StdErr, 'Example: pascallm Qwen3-4B-Q4_K_M.gguf -r 1');
  WriteLn(StdErr, 'Options:');
  WriteLn(StdErr, '  -t <float>  temperature, 0 = greedy, default 0.6');
  WriteLn(StdErr, '  -p <float>  top-p (nucleus) sampling in [0,1], default 0.95');
  WriteLn(StdErr, '  -s <int>    random seed, default: time');
  WriteLn(StdErr, '  -c <int>    context window, default 4096, 0 = model maximum');
  WriteLn(StdErr, '  -l <int>    maximum new tokens per reply, 0 (default) = no limit');
  WriteLn(StdErr, '  -n <int>    threads, 0 (default) = one per physical core, minus one on 6+ cores');
  WriteLn(StdErr, '  -m <string> mode: generate|chat, default chat');
  WriteLn(StdErr, '  -i <string> input prompt');
  WriteLn(StdErr, '  -y <string> system prompt (chat mode)');
  WriteLn(StdErr, '  -r <0|1>    reasoning, 0 (default) = no thinking, 1 = thinking');
  WriteLn(StdErr, '  -v <0|1>    print token ids (debugging)');
  WriteLn(StdErr, '  -x <0|1|2>  phase timings (1), plus Vulkan dispatch timestamps (2)');
  WriteLn(StdErr, '  -b <int>    prompt batch size in tokens, default 512 (-ub is the same)');
  WriteLn(StdErr, '  -V <int>    any GPU through Vulkan: 0 = off (default), N = leave N MB of the device memory free, e.g. -V 2048');
  WriteLn(StdErr, '  -E <int>    with -V or -g on quantized experts: prompt batches of at least this many tokens use experts cached on the GPU (default 48, 0 = off)');
  WriteLn(StdErr, '  --build-id  print the compiled CUDA layer revision and exit');
  WriteLn(StdErr, '  -K <int>    with -V or -g: tokens of attention keys/values kept on the GPU as FP16, so sparse attention runs there too (default 32768, 0 = off);');
  WriteLn(StdErr, '              a longer context moves them back to the CPU');
  WriteLn(StdErr, '  -D <int>    with -V or -g and -E: 1 = single tokens also run cached experts on the GPU next to the CPU ones (default), 0 = off');
  WriteLn(StdErr, '  -F <int>    with -V: 1 = whole-layer GPU execution on supported Qwen3/Qwen4 models (default), 0 = off');
  WriteLn(StdErr, '  -g <int>    NVIDIA GPU: 0 = off (default), N = leave N MB of the device memory free, e.g. -g 2048');
  WriteLn(StdErr, '  -S <port>   serve an OpenAI compatible API on this port instead of chatting');
  WriteLn(StdErr, '  -H <addr>   address to listen on with -S, default 127.0.0.1 (0.0.0.0 = whole network)');
  WriteLn(StdErr, '  -k <key>    require this API key with -S');
  WriteLn(StdErr, '  -w <0|1>    read the whole model into memory first (steadier speed, slower start)');
  Halt(1);
end;

{$IFDEF WINDOWS}
function CommandLineToArgvW(cmd: PWideChar; var count: LongInt): PPWideChar;
  stdcall; external 'shell32.dll' name 'CommandLineToArgvW';

procedure ReadArgs;
var
  list: PPWideChar;
  n, i: LongInt;
begin
  list := CommandLineToArgvW(GetCommandLineW, n);
  SetLength(Args, n);
  for i := 0 to n - 1 do Args[i] := UTF8Encode(UnicodeString(list[i]));
  LocalFree(HLOCAL(list));
end;

{ A console line as UTF-8; ReadLn cannot read non-ASCII text on Windows. }
function ReadUserLine(out line: string): Boolean;
var
  h: THandle;
  conMode, got: DWORD;
  buf: array[0..4095] of WideChar;
  w: UnicodeString;
  part: UnicodeString;
begin
  h := GetStdHandle(STD_INPUT_HANDLE);
  if not GetConsoleMode(h, conMode) then
  begin
    if Eof(Input) then Exit(False);
    ReadLn(line);
    Exit(True);
  end;
  w := '';
  repeat
    got := 0;
    if not ReadConsoleW(h, @buf, Length(buf), got, nil) or (got = 0) then Exit(False);
    SetString(part, PWideChar(@buf), got);
    w := w + part;
  until w[Length(w)] = #10;
  while (w <> '') and (w[Length(w)] in [#10, #13]) do SetLength(w, Length(w) - 1);
  if w = #26 then Exit(False);
  line := UTF8Encode(w);
  Result := True;
end;
{$ELSE}
procedure ReadArgs;
var
  i: Integer;
begin
  SetLength(Args, ParamCount + 1);
  for i := 0 to ParamCount do Args[i] := ParamStr(i);
end;

function ReadUserLine(out line: string): Boolean;
begin
  if Eof(Input) then Exit(False);
  ReadLn(line);
  Result := True;
end;
{$ENDIF}

procedure Emit(const s: string);
begin
  {$IFDEF WINDOWS}
  { write the bytes untouched; the console code page is UTF-8 }
  FileWrite(GetStdHandle(STD_OUTPUT_HANDLE), PAnsiChar(s)^, Length(s));
  {$ELSE}
  Write(s);
  Flush(Output);
  {$ENDIF}
end;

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

{ Feed the prompt, then sample until a stop token. Returns False when the
  context window filled up. The final stop token is not fed to the model. }
function Respond(const ids: TTokenArray): Boolean;
var
  logits: PSingle;
  next, last: LongInt;
  produced, i: Integer;
  t0, t1, t2: QWord;
  mark: Int64;
  ph: TPhase;
  pending: string;
  k, done, n: Integer;
begin
  Result := True;
  if Length(ids) = 0 then Exit;
  if model.Position + Length(ids) >= model.p.seq_len then
  begin
    WriteLn(StdErr, '[context window full]');
    Exit(False);
  end;
  if show_ids then
  begin
    Write(StdErr, 'prompt ids:');
    for i := 0 to High(ids) do Write(StdErr, ' ', ids[i]);
    WriteLn(StdErr);
  end;

  t0 := GetTickCount64;
  FillChar(PhaseUs, SizeOf(PhaseUs), 0);
  FillChar(PhaseSerialUs, SizeOf(PhaseSerialUs), 0);
  VkResetProfile;
  FillChar(ExpertStepUs, SizeOf(ExpertStepUs), 0);
  done := 0;
  while done < Length(ids) do
  begin
    n := Length(ids) - done;
    if n > MAX_BATCH then n := MAX_BATCH;
    logits := model.Eval(@ids[done], n);
    Inc(done, n);
    if Length(ids) > MAX_BATCH then
    begin
      WriteLn(StdErr, Format('processing prompt: %d/%d tokens (%d%%), %.1f tok/s',
        [done, Length(ids), done * 100 div Length(ids), done * 1000 / (GetTickCount64 - t0 + 1)]));
      Flush(StdErr);
    end;
  end;
  if profile and (Length(ids) > 1) then
  begin
    WriteLn(StdErr, 'time per prompt token:');
    VkPrintProfile(Length(ids));
    for ph := Low(TPhase) to High(TPhase) do
      if PhaseUs[ph] > 0 then
        WriteLn(StdErr, Format('  %-24s %8.2f ms   (%.2f outside parallel loops)',
          [PhaseName[ph], PhaseUs[ph] / 1000 / Length(ids), PhaseSerialUs[ph] / 1000 / Length(ids)]));
    if ExpertStepUs[0] > 0 then
      WriteLn(StdErr, Format('    experts: setup+routing %.2f, gate/up %.2f, activation %.2f, down %.2f, scatter %.2f ms; entry %.2f, exit %.2f ms',
        [ExpertStepUs[0] / 1000 / Length(ids), ExpertStepUs[1] / 1000 / Length(ids), ExpertStepUs[2] / 1000 / Length(ids),
         ExpertStepUs[3] / 1000 / Length(ids), ExpertStepUs[4] / 1000 / Length(ids),
         ExpertStepUs[5] / 1000 / Length(ids), ExpertStepUs[6] / 1000 / Length(ids)]));
  end;
  FillChar(PhaseUs, SizeOf(PhaseUs), 0);
  FillChar(PhaseSerialUs, SizeOf(PhaseSerialUs), 0);    // profile the reply, not the prompt
  VkResetProfile;
  FillChar(ExpertStepUs, SizeOf(ExpertStepUs), 0);
  sampleUs := 0;
  t1 := GetTickCount64;
  produced := 0;
  pending := '';
  repeat
    mark := NowUs;
    next := sampler.Sample(logits);
    Inc(sampleUs, NowUs - mark);
    Inc(produced);
    if show_ids then WriteLn(StdErr, 'token ', next);
    if tokenizer.IsStop(next) then Break;
    pending := pending + tokenizer.Decode(next);
    k := CompleteUtf8(pending);
    Emit(Copy(pending, 1, k));
    Delete(pending, 1, k);
    if (max_new > 0) and (produced >= max_new) then
    begin
      { keep the cache consistent with what was shown }
      if model.Position < model.p.seq_len then
      begin
        last := next;
        model.Eval(@last, 1);
      end;
      Break;
    end;
    if model.Position >= model.p.seq_len then
    begin
      WriteLn(StdErr, LineEnding, '[context window full]');
      Result := False;
      Break;
    end;
    last := next;
    logits := model.Eval(@last, 1);
  until False;
  Emit(pending);
  t2 := GetTickCount64;
  WriteLn;
  WriteLn(StdErr, Format('[prompt %d tokens, %.1f tok/s | reply %d tokens, %.2f tok/s]',
    [Length(ids), Length(ids) * 1000 / (t1 - t0 + 1), produced,
     (produced - 1) * 1000 / (t2 - t1 + 1)]));
  if profile and (produced > 1) then
  begin
    WriteLn(StdErr, 'time per generated token:');
    VkPrintProfile(produced - 1);
    for ph := Low(TPhase) to High(TPhase) do
      if PhaseUs[ph] > 0 then
        WriteLn(StdErr, Format('  %-24s %8.1f ms   (%.1f outside parallel loops)',
          [PhaseName[ph], PhaseUs[ph] / 1000 / (produced - 1), PhaseSerialUs[ph] / 1000 / (produced - 1)]));
    if ExpertStepUs[0] > 0 then
      WriteLn(StdErr, Format('    experts: setup+routing %.2f, gate/up %.2f, activation %.2f, down %.2f, scatter %.2f ms; entry %.2f, exit %.2f ms',
        [ExpertStepUs[0] / 1000 / (produced - 1), ExpertStepUs[1] / 1000 / (produced - 1), ExpertStepUs[2] / 1000 / (produced - 1),
         ExpertStepUs[3] / 1000 / (produced - 1), ExpertStepUs[4] / 1000 / (produced - 1),
         ExpertStepUs[5] / 1000 / (produced - 1), ExpertStepUs[6] / 1000 / (produced - 1)]));
    WriteLn(StdErr, Format('  %-24s %8.1f ms', ['sampling', sampleUs / 1000 / produced]));
  end;
  Flush(StdErr);
end;

function Turn(const user: string; first: Boolean): string;
var
  effort: string;
begin
  Result := '';
  if (not first) and (model.p.archName <> 'nemochonk') then Result := '<|im_end|>' + #10;
  if model.p.archName = 'qwen4exp' then
  begin
    { Qwen4 layout: effort line in the first system turn, <think> opened by the prompt }
    if enable_thinking then effort := 'high' else effort := 'off';
    if first then
    begin
      Result := Result + '<|im_start|>system' + #10 + 'Reasoning effort is set to ' + effort + '.<|im_end|>' + #10;
      if system_prompt <> '' then
        Result := Result + '<|im_start|>system' + #10 + system_prompt + '<|im_end|>' + #10;
    end;
    Result := Result + '<|im_start|>user' + #10 + user + '<|im_end|>' + #10 +
      '<|im_start|>assistant' + #10 + '<think>';
    if not enable_thinking then Result := Result + '</think>';
    Exit;
  end;
  if model.p.archName = 'nemochonk' then
  begin
    { Mistral layout; the BOS token comes from the tokenizer }
    if not first then Result := '</s>';
    if first and (system_prompt <> '') then
      Result := Result + '[SYSTEM_PROMPT]' + system_prompt + '[/SYSTEM_PROMPT]';
    if first then
    begin
      if enable_thinking then effort := 'high' else effort := 'low';
      Result := Result + '[MODEL_SETTINGS]{"reasoning_effort": "' + effort + '"}[/MODEL_SETTINGS]';
    end;
    Result := Result + '[INST]' + user + '[/INST]';
    Exit;
  end;
  if first and (system_prompt <> '') then
    Result := Result + '<|im_start|>system' + #10 + system_prompt + '<|im_end|>' + #10;
  Result := Result + '<|im_start|>user' + #10 + user + '<|im_end|>' + #10 +
    '<|im_start|>assistant' + #10;
  if not enable_thinking then Result := Result + '<think>' + #10 + #10 + '</think>' + #10 + #10;
end;

procedure Chat;
var
  line: string;
  first: Boolean;
begin
  first := True;
  WriteLn('Type a message. /reset starts a new conversation, /exit quits.');
  if have_prompt then
  begin
    Respond(tokenizer.Encode(Turn(prompt, True)));
    first := False;
  end;
  repeat
    Emit(LineEnding + '> ');
    if not ReadUserLine(line) then Break;
    if line = '/exit' then Break;
    if line = '/reset' then
    begin
      model.Reset;
      first := True;
      Continue;
    end;
    if line = '' then Continue;
    if not Respond(tokenizer.Encode(Turn(line, first), first)) then
    begin
      model.Reset;
      first := True;
      WriteLn('[conversation reset]');
    end
    else
      first := False;
  until False;
end;

procedure ParseArgs;
var
  i: Integer;
  a, v: string;
  fs: TFormatSettings;
begin
  fs := DefaultFormatSettings;
  fs.DecimalSeparator := '.';
  if Length(Args) < 2 then ErrorUsage;
  i := 2;
  while i < Length(Args) do
  begin
    a := Args[i];
    if (a = '-ub') or (a = '-ubatch') or (a = '--batch-size') then a := '-b';
    if (Length(a) <> 2) or (a[1] <> '-') or (i + 1 >= Length(Args)) then ErrorUsage;
    v := Args[i + 1];
    case a[2] of
      't': temperature := StrToFloat(v, fs);
      'p': topp := StrToFloat(v, fs);
      's': rng_seed := StrToInt64(v);
      'c': ctx_length := StrToInt(v);
      'l': max_new := StrToInt(v);
      'n': threads := StrToInt(v);
      'i': begin prompt := v; have_prompt := True end;
      'm': mode := v;
      'y': system_prompt := v;
      'r': enable_thinking := (v = '1') or SameText(v, 'true');
      'v': show_ids := v = '1';
      'x': begin VkDetailed := v = '2'; profile := (v = '1') or VkDetailed; end;
      'w': warm := v = '1';
      'S': servePort := StrToInt(v);
      'H': serveHost := v;
      'k': apiKey := v;
      'b': MAX_BATCH := StrToInt(v);
      'g': gpuMB := StrToInt(v);
      'V': vkMB := StrToInt(v);
      'F': frameMode := StrToInt(v);
      'E': expertMin := StrToInt(v);
      'D': expertDecode := StrToInt(v);
      'K': kvTokens := StrToInt(v);
    else
      ErrorUsage;
    end;
    Inc(i, 2);
  end;
  if MAX_BATCH < 1 then MAX_BATCH := 1;
  if MAX_BATCH > 8192 then MAX_BATCH := 8192;
  if temperature < 0 then temperature := 0;
  if (topp < 0) or (topp > 1) then topp := 0.9;
  if (mode <> 'chat') and (mode <> 'generate') then ErrorUsage;
end;

procedure Run;
var
  t0, t1: QWord;
  seed: Cardinal;
  opt: TServerOptions;
  gpuMsg: string;
  warmTok: LongInt;
begin
  t0 := GetTickCount64;
  WriteLn(StdErr, 'PascaLLM ', CudaLayerBuildID, ' - GGUF inference in Free Pascal, by Alfredo Fernandes');
  InitThreads(threads);
  gguf := TGGUFModel.Create;
  gguf.LoadFromFile(Args[1]);
  model := TTransformer.Create(gguf, ctx_length);
  tokenizer := TTokenizer.Create(gguf);
  if rng_seed < 0 then seed := Cardinal(DateTimeToUnix(Now)) else seed := Cardinal(rng_seed);
  sampler := TSampler.Create(model.p.vocab_size, temperature, topp, seed);

  with model.p do
    WriteLn(StdErr, Format('%s (%s): dim %d, layers %d, heads %d/%d, context %d, vocab %d',
      [name, archName, dim, n_layers, n_heads, n_kv_heads, seq_len, vocab_size]));
  WriteLn(StdErr, 'tensors: ', gguf.TypeSummary);
  if profile then Write(StdErr, 'layer 1:', LineEnding, gguf.LayerSummary(1));
  if warm then gguf.Warm(True);
  if vkMB > 0 then
  begin
    if not VkStart(vkMB, gpuMsg) then
      WriteLn(StdErr, 'Vulkan GPU not used: ', gpuMsg)
    else
    begin
      WriteLn(StdErr, 'GPU: ', gpuMsg);
      WriteLn(StdErr, 'GPU: copying the dense weights to the device ...');
      Flush(StdErr);
      t1 := GetTickCount64;
      warmTok := 0;
      model.Eval(@warmTok, 1);
      model.Reset;
      WriteLn(StdErr, Format('GPU: done in %.1f s. %s', [(GetTickCount64 - t1) / 1000, VkSummary]));
      if frameMode > 0 then
      begin
        t1 := GetTickCount64;
        model.GpuKvTokens := kvTokens;
        if model.GpuFrameInit(gpuMsg) then
        begin
          try
            model.Eval(@warmTok, 1);
            model.Reset;
            WriteLn(StdErr, Format('GPU: whole-layer Vulkan enabled (%s, %.1f s)',
              [gpuMsg, (GetTickCount64 - t1) / 1000]));
          except
            on e: Exception do
            begin
              WriteLn(StdErr, 'GPU layer path failed: ', e.Message);
              Halt(1);
            end;
          end;
        end
        else if gpuMsg <> '' then
          WriteLn(StdErr, 'GPU: layers stay on the CPU (', gpuMsg, ')');
      end;
      if model.p.archName = 'nemochonk' then
      begin
        t1 := GetTickCount64;
        try
          if model.GpuExpertsInit(0, False, gpuMsg) then
            WriteLn(StdErr, Format('GPU: %s (%.1f s)', [gpuMsg, (GetTickCount64 - t1) / 1000]))
          else if gpuMsg <> '' then
            WriteLn(StdErr, 'GPU: experts stay on the CPU (', gpuMsg, ')');
        except
          on e: Exception do
            WriteLn(StdErr, 'GPU: experts stay on the CPU (', e.Message, ')');
        end;
      end
      else if expertMin > 0 then
      begin
        t1 := GetTickCount64;
        try
          if model.GpuExpertsInit(expertMin, expertDecode > 0, gpuMsg) then
            WriteLn(StdErr, Format('GPU: experts of prompt batches (%d tokens or more) run on the device (%s, %.1f s)',
              [expertMin, gpuMsg, (GetTickCount64 - t1) / 1000]))
          else if gpuMsg <> '' then
            WriteLn(StdErr, 'GPU: experts stay on the CPU (', gpuMsg, ')');
        except
          on e: Exception do
            WriteLn(StdErr, 'GPU: experts stay on the CPU (', e.Message, ')');
        end;
      end;
    end;
  end
  else if gpuMB > 0 then
  begin
    WriteLn(StdErr,'CUDA build: ',CudaLayerBuildID,' | ',ExpandFileName(ParamStr(0)));
    if not GpuStart(gpuMB, gpuMsg) then
      WriteLn(StdErr, 'GPU not used: ', gpuMsg)
    else
    begin
      WriteLn(StdErr, 'GPU: ', gpuMsg);
      WriteLn(StdErr, 'GPU: copying the dense weights to the device ...');
      Flush(StdErr);
      t1 := GetTickCount64;
      warmTok := 0;
      model.Eval(@warmTok, 1);
      model.Reset;
      WriteLn(StdErr, Format('GPU: done in %.1f s. %s', [(GetTickCount64 - t1) / 1000, GpuSummary]));
      model.GpuKvTokens := kvTokens;
      model.CudaLayersInit;
      if expertMin>0 then
        if model.CudaExpertsInit(expertMin,expertDecode>0,gpuMsg) then
          WriteLn(StdErr,'CUDA MoE: ',gpuMsg)
        else if gpuMsg<>'' then WriteLn(StdErr,'CUDA experts on CPU: ',gpuMsg);
    end;
  end;
  WriteLn(StdErr, Format('loaded in %.2f s, %d threads', [(GetTickCount64 - t0) / 1000, ThreadCount]));
  Flush(StdErr);

  if servePort > 0 then
  begin
    opt.host := serveHost;
    opt.port := servePort;
    opt.apiKey := apiKey;
    opt.modelName := model.p.name;
    opt.temperature := temperature;
    opt.topp := topp;
    opt.thinking := enable_thinking;
    opt.qwen4 := model.p.archName = 'qwen4exp';
    opt.mistral := model.p.archName = 'nemochonk';
    opt.maxContextReply := max_new;
    opt.verbose := True;
    opt.profile := profile;
    opt.showPrompt := show_ids;
    RunServer(model, tokenizer, sampler, opt);
  end
  else if mode = 'generate' then
  begin
    if not have_prompt then prompt := 'Once upon a time';
    Emit(prompt);
    Respond(tokenizer.Encode(prompt));
  end
  else
    Chat;

  if vkMB > 0 then WriteLn(StdErr, VkSummary)
  else if gpuMB > 0 then WriteLn(StdErr, GpuSummary);
  sampler.Free;
  tokenizer.Free;
  model.Free;
  gguf.Free;
end;

begin
  {$IFDEF WINDOWS}
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
  {$ENDIF}
  ReadArgs;
  if (Length(Args)=2) and (Args[1]='--build-id') then
  begin
    WriteLn(CudaLayerBuildID);
    Halt(0);
  end;
  if (Length(Args)>=2) and (Args[1]='cudatest') then
  begin
    CudaExpertTest;
    Halt(0);
  end;
  if (Length(Args) >= 2) and (Args[1] = 'gpuinfo') then
  begin
    CudaProbe;
    Halt(0);
  end;
  if (Length(Args) >= 2) and (Args[1] = 'vkinfo') then
  begin
    VkProbe;
    Halt(0);
  end;
  ParseArgs;
  if not AVX2Support then
  begin
    WriteLn(StdErr, 'This program needs a CPU with AVX2.');
    Halt(1);
  end;
  try
    Run;
  except
    on e: Exception do
    begin
      WriteLn(StdErr, 'Error: ', e.Message);
      Halt(1);
    end;
  end;
end.
