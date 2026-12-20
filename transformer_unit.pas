{ Forward pass for qwen2, qwen3, qwen3moe and qwen4exp (Qwen4-35B-A3B) models.

  Every layer works on a batch of consecutive tokens, so prompts share one
  decode of the weights across many tokens. The same code path with a batch of
  one is used for generation.

  Qwen4 specifics (text only; the MTP drafting head and vision tower are not used):
    - 3 of every 4 layers are Gated DeltaNet linear attention, the 4th is sparse
      attention (QSA): an indexer picks which past tokens get attended to.
    - four parallel residual streams ("hyper-connections") replace layer norms.
    - layer 2 adds hashed bigram/trigram embeddings (the large n-gram table).
    - 256 expert MoE with 8 routed experts and one shared expert. }
unit Transformer_Unit;

{$mode objfpc}{$H+}
{$modeswitch advancedrecords}
{$modeswitch nestedprocvars}
{$POINTERMATH ON}

interface

uses
  SysUtils, Math, Quant_Unit, Tensor_Unit, Threads_Unit, GGUFLoader, Qwen_Cuda_Backend, NemoChonk_Unit;

type
  TArchitecture = (archQwen2, archQwen3, archQwen3MoE, archQwen4, archNemoChonk);

  TConfig = record
    name, archName: string;
    arch: TArchitecture;
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim: Integer;
    vocab_size, seq_len, train_seq_len: Integer;
    rope_dim: Integer;
    rope_base, eps: Single;
    n_experts, n_experts_used, expert_dim, shared_dim: Integer;
    { Qwen4 }
    hc, hc_rank: Integer;
    gdn_k_dim, gdn_v_dim, gdn_k_heads, gdn_v_heads, gdn_conv: Integer;
    idx_heads, idx_dim, idx_budget, idx_pool: Integer;
    ple_layer, ple_ngram, ple_heads, ple_conv, ple_eos: Integer;
  end;

  THyper = record            // one hyper-connection mixer
    norm: TSingleArray;      // [hc * dim]
    down, up, inject: TLinear;
    hasInject: Boolean;
    cuda:TCudaLayer;
  end;

  TLayer = record
    recurrent: Boolean;
    cudaRec:TCudaLayer;
    sparse:TCudaSparse;
    { attention }
    wq, wk, wv, wo: TLinear;
    bq, bk, bv, qnorm, knorm: TSingleArray;
    attnNorm, ffnNorm: TSingleArray;
    { dense FFN }
    gate, up, down: TLinear;
    { mixture of experts }
    router: TLinear;
    xGate, xUp, xDown, xGateUp: TMatrix;
    mergedGateUp: Boolean;
    shRouter, shGate, shUp, shDown: TLinear;
    hcAttn, hcFfn: THyper;
    { Gated DeltaNet }
    qkvz, ba, out_: TLinear;
    conv, dtBias, ssmA, ssmNorm: TSingleArray;
    { sparse attention indexer }
    iq, ik: TLinear;
    iqNorm, ikNorm: TSingleArray;
    { run state }
    kvK, kvV: TSingleArray;          // [positions * kv_dim]
    rec: TSingleArray;               // [v_heads * k_dim * v_dim]
    convHist: TSingleArray;          // [(conv-1) * conv_dim]
    pool: TSingleArray;              // [groups * idx_dim]
    tail: TSingleArray;              // [pool * idx_dim]
  end;

  TIntArray = array of Integer;

  { where one layer's data lives on the device (single-token forward pass) }
  TGpuLayer = record
    hAD, hAU, hFD, hFU: TIntArray;       // mixer matrices: attention down/up, ffn down/up
    gQkvz, gBa, gOut: TIntArray;         // linear attention matrices
    normA, normF, convP, ssmP: NativeInt;  // constant parameters
    recS, convS: NativeInt;              // recurrent state
    { attention layers whose keys/values live on the device }
    attnOn: Boolean;
    aGate,aUp,aDown: Integer;
    routerP:NativeInt;
    routerReady,pairReady:Boolean;
    aQ, aK, aV, aO, aIQ, aIK: Integer;   // matrices: q, k, v, output, indexer q and k
    pQn, pKn, pIqN, pIkN: NativeInt;     // norm weights (constant parameters)
    kvKW, kvVW: NativeInt;               // start of this layer's keys / values in the cache (words)
    poolS, tailS: NativeInt;             // indexer pool and tail (state)
  end;

  TGpuPlan = record
    layers: array of TGpuLayer;
    oX, oXN, oLO, oLP, oGATE, oMIX, oINJ1, oINJ2, oBLK, oQKVZ, oAB, oCONV, oOV: NativeInt;
    oQ, oK, oV, oIQ, oIK, oCTX, oSEL, oSCORE, oSplit: NativeInt;      // sparse attention on the device
    recLen, convLen: NativeInt;
  end;

  TExpertWork = record                     // one expert (or the shared expert) and its tokens
    expertId: Integer;
    gate, up, down: TMatrix;
    tokens: array of LongInt;
    weights: TSingleArray;
    sub, mid: TBatch;
    gu, gv, res: TSingleArray;
  end;
  TExpertWorkArray = array of TExpertWork;
  TTransformer = class
  private
    { Per-model scratch for the serial single-token forward pass. }
    FDecodeWork: TExpertWorkArray;
    FDecodeInput: TBatch;
    FRouteLogits,FRouteWeights,FSharedScore: TSingleArray;
    FRouteChosen: TIntArray;
    FReuseRoute: Boolean;
    FModel: TGGUFModel;
    FNemo: TNemoChonk;               // arch "nemochonk": a separate forward pass
    FLayers: array of TLayer;
    FTokEmbd: TMatrix;
    FOutput: TLinear;
    FNormOut: TSingleArray;
    FHead: THyper;
    FOnes: TSingleArray;
    FCapacity: NativeInt;            // positions the caches currently hold
    FPos: NativeInt;
    FLogits: TSingleArray;
    { PLE (n-gram embeddings) }
    FPleTable: TMatrix;
    FPleScale: Single;
    FPleKey, FPleValue: TLinear;
    FPleNormKey, FPleNormQuery, FPleNormConv, FPleWeight, FPleHist: TSingleArray;
    FPleMult, FPleOffset, FPleSize: array of Int64;
    FPleContext: array of LongInt;
    FRope: TSingleArray;             // [positions * rope_dim]
    FGp: TGpuPlan;
    FExpGpu: Boolean;                // big expert batches go through the device expert cache
    FPromptInFrame,FPlePair:Boolean;
    FPleKH,FPleVH:TIntArray;
    FBatchRoutes:TSingleArray;
    FUseRoutes:Boolean;
    FExpMin, FExpRows: Integer;
    FExpDecode: Boolean;             // single tokens also use experts that are already cached                // fewest tokens of a batch to use it
    FBp: TGpuPlan;                   // the same regions for FBCap tokens at once (prompt batches)
    FBCap, FLoStride, FLpStride: Integer;
    FBatchOn: Boolean;
    FFrameOn: Boolean;               // single tokens run through the whole-layer GPU path
    FGpuState: Boolean;              // the device holds the newest recurrent state
    FKvWant, FKvCap: NativeInt;      // tokens of keys/values kept on the device (0 = attention stays on the CPU)
    FAttnOn: Boolean;                // the device holds the keys/values of the attention layers
    FAttnReady: Boolean;
    FRopeOff, FMaxGroups, FScoreRows: NativeInt;

    function EvalNative(tokens: PLongInt; n: Integer): PSingle;
    function DenseInit(out msg:string):Boolean;
    procedure DenseForward(x:PSingle; count:Integer);
    procedure LoadConfig(ctx: Integer);
    procedure LoadLayer(l: Integer);
    function LoadHyper(const prefix: string; withInject: Boolean): THyper;
    procedure Grow(needed: NativeInt);
    procedure RopePosition(v: PSingle; pos: NativeInt);
    procedure FillRope(first, limit: NativeInt);
    procedure Ple(x: PSingle; tokens: PLongInt; n: Integer);
    procedure HyperPre(const h: THyper; x, mixed, inject: PSingle; n: Integer);
    procedure Combine(x, block, inject: PSingle; n: Integer);
    procedure Attention(var L: TLayer; inp, outp: PSingle; n: Integer);
    procedure LinearAttention(var L: TLayer; inp, outp: PSingle; n: Integer);
    procedure FeedForward(var L: TLayer; inp, outp: PSingle; n: Integer);
    function RecordRoutes(routerOff,tokens:NativeInt):PSingle;
    procedure Experts(var L: TLayer; inp, outp: PSingle; n: Integer; frameOff:NativeInt=-1);
    function SelectCells(var L: TLayer; const q: TSingleArray; t: NativeInt;
      var cells: array of LongInt): NativeInt;
    procedure GpuStateUp;
    procedure GpuStateDown;
    procedure GpuKvDown;
    procedure AllocCache(l: Integer; cap: NativeInt);
  public
    p: TConfig;
    {$IFDEF TEST_ROUTING}
    procedure CheckSparse(var layer:TLayer; x,y:PSingle; n,pos:Integer; setup:Boolean);
    procedure CheckCudaLayer(var layer:TLayer; x,mixed,inject,y:PSingle; n:Integer; setup:Boolean);
    procedure CheckFrameRoute(const layer:TLayer; x,y:PSingle; tokens,routerOff:Integer; useRouter:Boolean);
    procedure CheckRoute(const layer:TLayer; x,y:PSingle; reuse,gpu:Boolean; tokens:Integer=1);
    {$ENDIF}
    { Put the mixers and linear attention layers of single-token steps on the Vulkan device. }
    function GpuFrameInit(out msg: string): Boolean;
    { Keep quantized experts in device slots and run big batches (prompts) on them. minTokens = smallest batch. }
    procedure CudaLayersInit;
    function CudaExpertsInit(minTokens:Integer; decode:Boolean; out msg:string):Boolean;
    function GpuExpertsInit(minTokens: Integer; decode: Boolean; out msg: string): Boolean;
    constructor Create(model: TGGUFModel; ctx_length: Integer);
    destructor Destroy; override;
    procedure Reset;
    function Ones(count: NativeInt): PSingle;
    { Feed n tokens following the ones already seen; returns the logits that
      predict the token after the last one. }
    function Eval(tokens: PLongInt; n: Integer): PSingle;
    property Position: NativeInt read FPos;
    property GpuFrame: Boolean read FFrameOn;
    property GpuBatch: Boolean read FBatchOn;
    { tokens of keys/values to keep in device memory (set before GpuFrameInit; 0 = off) }
    property GpuKvTokens: NativeInt read FKvWant write FKvWant;
    property GpuAttention: Boolean read FAttnOn;
  end;

var
  { tokens evaluated together while a prompt is processed (-b) }
  MAX_BATCH: Integer = 512;

type
  TPhase = (phMixers, phExperts, phSparseAttn, phLinearAttn, phDenseFFN, phNgram, phOutput, phGpu, phGpuDense);

const
  PhaseName: array[TPhase] of string = ('hyper-connection mixers', 'mixture of experts',
    'sparse/full attention', 'linear attention', 'dense feed-forward', 'n-gram embeddings',
    'output layer', 'GPU: mixers + linear attn','GPU: dense Qwen3 layers');

var
  PhaseUs: array[TPhase] of Int64;   // time spent per part of the network
  PhaseSerialUs: array[TPhase] of Int64;  // ... of which outside parallel loops
  { inside the MoE step: setup + routing, gate/up, activation, down, scatter }
  ExpertStepUs: array[0..6] of Int64;
  ExpertsT0, ExpertsT1: Int64;       // first and last statement of Experts (for the entry/exit gaps)

implementation

uses
  Vulkan_Unit;

var
  DumpName: string;

{ ---------------------------------------------------------------- helpers }

procedure RMSNorm(dst, src, weight: PSingle; n: Integer; eps: Single);
begin
  MulScaled(dst, weight, src, 1.0 / Sqrt(DotF32(src, src, n) / n + eps), n);
end;

function Sigmoid(x: Single): Single; inline;
begin
  if x >= 0 then Result := 1 / (1 + Exp(-x))
  else
  begin
    if x < -80 then x := -80;
    Result := Exp(x);
    Result := Result / (1 + Result);
  end;
end;

function SiLU(x: Single): Single; inline;
begin
  Result := x * Sigmoid(x);
end;

procedure Softmax(x: PSingle; n: NativeInt);
var
  i: NativeInt;
  mx, sum: Single;
begin
  mx := x[0];
  for i := 1 to n - 1 do if x[i] > mx then mx := x[i];
  VecExp(x, x, mx, n);
  sum := 0;
  for i := 0 to n - 1 do sum := sum + x[i];
  sum := 1 / sum;
  for i := 0 to n - 1 do x[i] := x[i] * sum;
end;

{ indices of the k largest scores, best first }
procedure TopK(scores: PSingle; n, k: Integer; var idx: array of LongInt);
var
  i, j, used: Integer;
begin
  used := 0;
  for i := 0 to n - 1 do
  begin
    if (used = k) and not (scores[i] > scores[idx[k - 1]]) then Continue;
    if used < k then Inc(used);
    j := used - 1;
    while (j > 0) and (scores[i] > scores[idx[j - 1]]) do
    begin
      idx[j] := idx[j - 1];
      Dec(j);
    end;
    idx[j] := i;
  end;
end;

{ ---------------------------------------------------------------- loading }

destructor TTransformer.Destroy;
begin
  FNemo.Free;
  inherited Destroy;
end;

function TTransformer.Eval(tokens: PLongInt; n: Integer): PSingle;
begin
  if FNemo = nil then Exit(EvalNative(tokens, n));
  NemoBatch := MAX_BATCH;
  Result := FNemo.Eval(tokens, n);
  FPos := FNemo.Position;
end;

constructor TTransformer.Create(model: TGGUFModel; ctx_length: Integer);
var
  i: Integer;
  rows: NativeInt;
  t: TGGUFTensor;
  offs: array of Int64;
  layer: Integer;
  pre: string;
begin
  FReuseRoute := GetEnvironmentVariable('QWEN_ROUTE_REUSE') <> '0';
  FModel := model;
  if model.Architecture = 'nemochonk' then
  begin
    FNemo := TNemoChonk.Create(model, ctx_length);
    p := Default(TConfig);
    p.name := FNemo.name;
    p.archName := 'nemochonk';
    p.arch := archNemoChonk;
    p.dim := FNemo.Width;
    p.n_layers := FNemo.nLayers;
    p.n_heads := FNemo.nHeadMax;
    p.n_kv_heads := FNemo.nKvHeads;
    p.vocab_size := FNemo.Vocab;
    p.seq_len := FNemo.SeqLen;
    p.train_seq_len := FNemo.SeqLen;
    p.hc := 3;
    Exit;
  end;
  LoadConfig(ctx_length);
  FTokEmbd := model.GetMatrix('token_embd.weight');
  p.vocab_size := FTokEmbd.rows;

  SetLength(FLayers, p.n_layers);
  for i := 0 to p.n_layers - 1 do LoadLayer(i);

  if model.HasTensor('output.weight') then FOutput := model.GetLinear('output.weight')
  else FOutput := model.GetLinear('token_embd.weight');

  if p.arch = archQwen4 then
  begin
    FHead := LoadHyper('output_hc_', False);
    if p.ple_layer >= 0 then
    begin
      layer := p.ple_layer;
      pre := Format('blk.%d.ple_', [layer]);
      t := model.Tensor('per_layer_token_embd.weight');
      FPleTable := model.GetMatrix(t.name);
      FPleScale := 1;
      if model.HasTensor('per_layer_token_embd.scale') then
        FPleScale := model.GetVector('per_layer_token_embd.scale', 1)[0];
      FPleKey := model.GetLinear(pre + 'key.weight');
      FPleValue := model.GetLinear(pre + 'value.weight');
      FPleNormKey := model.GetVector(pre + 'norm_key.weight', p.hc * p.dim);
      FPleNormQuery := model.GetVector(pre + 'norm_query.weight', p.hc * p.dim);
      FPleNormConv := model.GetVector(pre + 'norm_conv.weight', p.hc * p.dim);
      FPleWeight := model.GetVector(pre + 'conv1d.weight', p.ple_conv * p.hc * p.dim);
      SetLength(FPleMult, p.ple_ngram);
      SetLength(FPleOffset, p.ple_heads);
      SetLength(FPleSize, p.ple_heads);
      model.GetInts(p.archName + '.ple.layer_multipliers', FPleMult);
      model.GetInts(p.archName + '.ple.head_offsets', FPleOffset);
      model.GetInts(p.archName + '.ple.head_vocab_sizes', FPleSize);
      rows := FPleTable.rows;
      for i := 0 to p.ple_heads - 1 do
        if (FPleSize[i] <= 0) or (FPleOffset[i] < 0) or (FPleOffset[i] + FPleSize[i] > rows) then
          raise Exception.Create('n-gram head ranges do not fit the table');
      if FPleTable.cols * p.ple_heads <> FPleKey.cols then
        raise Exception.Create('n-gram embedding width does not match the projection');
    end;
  end
  else
    FNormOut := model.GetVector('output_norm.weight', p.dim);

  SetLength(FLogits, FOutput.rows);
  Reset;
end;

procedure TTransformer.LoadConfig(ctx: Integer);
var
  a: string;
  m: TGGUFModel;
  i, n: Integer;
  function I32(const key: string): Integer;
  begin
    Result := m.GetInt(a + '.' + key);
  end;
  function Opt(const key: string; def: Int64): Integer;
  begin
    Result := m.GetInt(a + '.' + key, def);
  end;
begin
  m := FModel;
  a := m.Architecture;
  p := Default(TConfig);
  p.archName := a;
  case a of
    'qwen2': p.arch := archQwen2;
    'qwen3': p.arch := archQwen3;
    'qwen3moe': p.arch := archQwen3MoE;
    'qwen4exp': p.arch := archQwen4;
  else
    raise Exception.Create('Unsupported architecture: ' + a +
      ' (supported: qwen2, qwen3, qwen3moe, qwen4exp, nemochonk)');
  end;
  p.name := m.GetStr('general.name', 'unknown');
  p.dim := I32('embedding_length');
  p.hidden_dim := Opt('feed_forward_length', 0);
  { Qwen4 GGUFs count the MTP drafting block, which is not part of the trunk }
  p.n_layers := I32('block_count') - Opt('nextn_predict_layers', 0);
  p.n_heads := I32('attention.head_count');
  p.n_kv_heads := Opt('attention.head_count_kv', p.n_heads);
  p.head_dim := Opt('attention.key_length', p.dim div p.n_heads);
  p.train_seq_len := I32('context_length');
  p.rope_base := m.GetFloat(a + '.rope.freq_base', 10000);
  p.rope_dim := Opt('rope.dimension_count', p.head_dim);
  p.eps := m.GetFloat(a + '.attention.layer_norm_rms_epsilon', 1e-6);
  p.hc := 1;
  p.ple_layer := -1;
  p.n_experts := Opt('expert_count', 0);
  if p.n_experts > 0 then
  begin
    p.n_experts_used := I32('expert_used_count');
    p.expert_dim := Opt('expert_feed_forward_length', p.hidden_dim);
    p.shared_dim := Opt('expert_shared_feed_forward_length', p.hidden_dim);
  end;

  if p.arch = archQwen4 then
  begin
    p.hc := I32('hyper_connection.count');
    p.hc_rank := I32('hyper_connection.low_rank');
    p.gdn_conv := I32('ssm.conv_kernel');
    p.gdn_k_dim := I32('ssm.state_size');
    p.gdn_v_dim := p.gdn_k_dim;
    p.gdn_k_heads := I32('ssm.group_count');
    p.gdn_v_heads := I32('ssm.time_step_rank');
    p.idx_heads := I32('attention.indexer.head_count');
    p.idx_dim := I32('attention.indexer.key_length');
    p.idx_budget := I32('attention.indexer.top_k');
    n := m.ArrayLength(a + '.attention.compress_ratios');
    for i := 0 to n - 1 do
      if m.GetIntAt(a + '.attention.compress_ratios', i) > 0 then
        p.idx_pool := m.GetIntAt(a + '.attention.compress_ratios', i);
    if p.idx_pool < 2 then raise Exception.Create('Missing sparse attention compress ratio');
    if m.ArrayLength(a + '.ple.layers') > 0 then
    begin
      p.ple_layer := m.GetIntAt(a + '.ple.layers', 0);
      p.ple_ngram := I32('ple.ngram_size');
      p.ple_heads := (p.ple_ngram - 1) * I32('ple.heads_per_ngram');
      p.ple_conv := I32('ple.conv_kernel');
      p.ple_eos := I32('ple.eos_token_id');
    end;
  end;

  p.seq_len := p.train_seq_len;
  if (ctx > 0) and (ctx < p.seq_len) then p.seq_len := ctx;
end;

function TTransformer.LoadHyper(const prefix: string; withInject: Boolean): THyper;
var
  m: TGGUFModel;
begin
  m := FModel;
  Result := Default(THyper);
  Result.norm := m.GetVector(prefix + 'norm.weight', p.hc * p.dim);
  Result.up := m.GetLinear(prefix + 'up.weight');
  Result.hasInject := withInject;
  { the converter may store [down | inject] as one matrix }
  if withInject and m.HasTensor(prefix + 'down_inject.weight') then
    Result.down := m.GetLinear(prefix + 'down_inject.weight')
  else
  begin
    Result.down := m.GetLinear(prefix + 'down.weight');
    if withInject then AddPart(Result.down, m.GetMatrix(prefix + 'inject.weight'));
  end;
end;

procedure TTransformer.LoadLayer(l: Integer);
var
  m: TGGUFModel;
  pre: string;
  interval, i, nq: Integer;

  function Lin(const name: string): TLinear;
  begin
    Result := m.GetLinear(pre + name + '.weight');
  end;
  function Vec(const name: string; n: Integer): TSingleArray;
  begin
    Result := m.GetVector(pre + name, n);
  end;
  { per-expert slices of a [a, b, n_experts] tensor }
  function ExpertStack(const name: string): TMatrix;
  begin
    Result := m.GetMatrix(pre + name + '.weight');
    if Result.rows mod p.n_experts <> 0 then
      raise Exception.Create('Bad expert tensor shape: ' + pre + name);
  end;

begin
  m := FModel;
  pre := Format('blk.%d.', [l]);
  with FLayers[l] do
  begin
    recurrent := False;
    if p.arch = archQwen4 then
    begin
      if m.Has(p.archName + '.attention.recurrent_layers') then
        recurrent := m.GetIntAt(p.archName + '.attention.recurrent_layers', l) <> 0
      else
      begin
        interval := m.GetInt(p.archName + '.attention.full_attention_interval', 4);
        recurrent := (l + 1) mod interval <> 0;
      end;
      hcAttn := LoadHyper(pre + 'hc_attn_', True);
      hcFfn := LoadHyper(pre + 'hc_ffn_', True);
    end
    else
    begin
      attnNorm := Vec('attn_norm.weight', p.dim);
      ffnNorm := Vec('ffn_norm.weight', p.dim);
    end;

    if recurrent then
    begin
      if m.HasTensor(pre + 'attn_qkv_gate.weight') then qkvz := Lin('attn_qkv_gate')
      else
      begin
        qkvz := Lin('attn_qkv');
        AddPart(qkvz, m.GetMatrix(pre + 'attn_gate.weight'));
      end;
      if m.HasTensor(pre + 'ssm_beta_alpha.weight') then ba := Lin('ssm_beta_alpha')
      else
      begin
        ba := Lin('ssm_beta');
        AddPart(ba, m.GetMatrix(pre + 'ssm_alpha.weight'));
      end;
      out_ := Lin('ssm_out');
      conv := Vec('ssm_conv1d.weight', p.gdn_conv *
        (2 * p.gdn_k_heads * p.gdn_k_dim + p.gdn_v_heads * p.gdn_v_dim));
      dtBias := Vec('ssm_dt.bias', p.gdn_v_heads);
      ssmA := Vec('ssm_a', p.gdn_v_heads);
      ssmNorm := Vec('ssm_norm.weight', p.gdn_v_dim);
    end
    else
    begin
      wq := Lin('attn_q');
      wk := Lin('attn_k');
      wv := Lin('attn_v');
      wo := Lin('attn_output');
      nq := p.n_heads * p.head_dim;
      if m.HasTensor(pre + 'attn_q.bias') then
      begin
        bq := Vec('attn_q.bias', nq);
        bk := Vec('attn_k.bias', p.n_kv_heads * p.head_dim);
        bv := Vec('attn_v.bias', p.n_kv_heads * p.head_dim);
      end;
      if m.HasTensor(pre + 'attn_q_norm.weight') then
      begin
        qnorm := Vec('attn_q_norm.weight', p.head_dim);
        knorm := Vec('attn_k_norm.weight', p.head_dim);
      end;
      if p.arch = archQwen4 then
      begin
        iq := Lin('indexer.q_proj');
        ik := Lin('indexer.k_proj');
        iqNorm := Vec('indexer.q_norm.weight', p.idx_dim);
        ikNorm := Vec('indexer.k_norm.weight', p.idx_dim);
      end;
    end;

    if p.n_experts = 0 then
    begin
      gate := Lin('ffn_gate');
      up := Lin('ffn_up');
      down := Lin('ffn_down');
    end
    else
    begin
      router := Lin('ffn_gate_inp');
      mergedGateUp := m.HasTensor(pre + 'ffn_gate_up_exps.weight');
      if mergedGateUp then xGateUp := ExpertStack('ffn_gate_up_exps')
      else
      begin
        xGate := ExpertStack('ffn_gate_exps');
        xUp := ExpertStack('ffn_up_exps');
      end;
      xDown := ExpertStack('ffn_down_exps');
      if m.HasTensor(pre + 'ffn_gate_shexp.weight') then
      begin
        shRouter := Lin('ffn_gate_inp_shexp');
        shGate := Lin('ffn_gate_shexp');
        shUp := Lin('ffn_up_shexp');
        shDown := Lin('ffn_down_shexp');
      end;
    end;
  end;
end;

{ ------------------------------------------------------------------ state }

{ ------------------------------------------------- whole layers on the device }

function Al4(v: NativeInt): NativeInt;
begin
  Result := (v + 3) and not NativeInt(3);
end;

{$I Vulkan/dense.inc}

{$I Vulkan/frame_setup.inc}

procedure TTransformer.Reset;
var
  i: Integer;
begin
  FPos := 0;
  if FNemo <> nil then
  begin
    FNemo.Reset;
    Exit;
  end;
  if FExpGpu then VkExpertProfileSave;
  FGpuState := False;
  FAttnOn := FAttnReady;
  for i := 0 to High(FLayers) do
    with FLayers[i] do
    begin
      if FAttnReady and FGp.layers[i].attnOn then     // back on the device: free what a fallback copied to RAM
      begin
        kvK := nil;
        kvV := nil;
        pool := nil;
        tail := nil;
      end;
      CudaLayerReset(cudaRec);
      sparse.ready:=sparse.cache<>nil;
      if Length(rec) > 0 then FillChar(rec[0], Length(rec) * 4, 0);
      if Length(convHist) > 0 then FillChar(convHist[0], Length(convHist) * 4, 0);
    end;
  if Length(FPleHist) > 0 then FillChar(FPleHist[0], Length(FPleHist) * 4, 0);
  if p.ple_layer >= 0 then
  begin
    SetLength(FPleContext, p.ple_ngram - 1);
    for i := 0 to High(FPleContext) do FPleContext[i] := p.ple_eos;
  end;
end;

{ a buffer of at least count ones (kept between calls) }
function TTransformer.Ones(count: NativeInt): PSingle;
var
  i, old: NativeInt;
begin
  old := Length(FOnes);
  if old < count then
  begin
    SetLength(FOnes, count);
    for i := old to count - 1 do FOnes[i] := 1;
  end;
  Result := @FOnes[0];
end;

function TokenGrain(n: NativeInt): NativeInt;
begin
  Result := n div (ThreadCount * 4);
  if Result < 1 then Result := 1;
end;

{ the caches of one layer for cap positions (existing contents stay) }
procedure TTransformer.AllocCache(l: Integer; cap: NativeInt);
var
  kv: Integer;
begin
  kv := p.n_kv_heads * p.head_dim;
  with FLayers[l] do
    if recurrent then
    begin
      if Length(rec) = 0 then
      begin
        SetLength(rec, p.gdn_v_heads * p.gdn_k_dim * p.gdn_v_dim);
        SetLength(convHist, (p.gdn_conv - 1) *
          (2 * p.gdn_k_heads * p.gdn_k_dim + p.gdn_v_heads * p.gdn_v_dim));
      end;
    end
    else
    begin
      SetLength(kvK, cap * kv);
      SetLength(kvV, cap * kv);
      if p.arch = archQwen4 then
      begin
        SetLength(pool, (cap div p.idx_pool + 1) * p.idx_dim);
        if Length(tail) = 0 then SetLength(tail, p.idx_pool * p.idx_dim);
      end;
    end;
end;

{ Caches are allocated as the conversation grows, not for the whole window. }
procedure TTransformer.Grow(needed: NativeInt);
var
  i, kv: Integer;
  cap: NativeInt;
begin
  if needed <= FCapacity then Exit;
  cap := Max(Max(needed, FCapacity * 2), 512);
  if cap > p.seq_len then cap := p.seq_len;
  for i := 0 to High(FLayers) do
    if not (FAttnOn and FGp.layers[i].attnOn) then AllocCache(i, cap);
  FillRope(FCapacity, cap);
  FCapacity := cap;
end;

{ Rotate the first rope_dim values of one head. For text, Qwen4's interleaved
  M-RoPE reduces to this same rotation. }
procedure TTransformer.RopePosition(v: PSingle; pos: NativeInt);
var
  j, half: Integer;
  c, s, a, b: Single;
  table: PSingle;
begin
  half := p.rope_dim div 2;
  table := @FRope[pos * p.rope_dim];
  for j := 0 to half - 1 do
  begin
    c := table[j];
    s := table[j + half];
    a := v[j];
    b := v[j + half];
    v[j] := a * c - b * s;
    v[j + half] := b * c + a * s;
  end;
end;

{ cos/sin for every position the caches can hold }
procedure TTransformer.FillRope(first, limit: NativeInt);
var
  pos, j, half: NativeInt;
  angle: Double;
begin
  half := p.rope_dim div 2;
  SetLength(FRope, limit * p.rope_dim);
  for pos := first to limit - 1 do
    for j := 0 to half - 1 do
    begin
      angle := pos * Power(p.rope_base, -2.0 * j / p.rope_dim);
      FRope[pos * p.rope_dim + j] := Cos(angle);
      FRope[pos * p.rope_dim + half + j] := Sin(angle);
    end;
end;

{ -------------------------------------------------------------- attention }

{ Which cached positions does the token at position t attend to? Also feeds the
  indexer: every idx_pool keys are averaged into one searchable entry. }
function TTransformer.SelectCells(var L: TLayer; const q: TSingleArray; t: NativeInt;
  var cells: array of LongInt): NativeInt;
var
  complete, take, g, h, i, j, n: NativeInt;
  scores: TSingleArray;
  best: array of LongInt;
  s, d: Single;
begin
  complete := (t + 1) div p.idx_pool;
  take := p.idx_budget div p.idx_pool;
  n := 0;
  if complete <= take then
  begin
    for i := 0 to t do cells[i] := i;
    Exit(t + 1);
  end;
  SetLength(scores, complete);
  for g := 0 to complete - 1 do
  begin
    s := 0;
    for h := 0 to p.idx_heads - 1 do
    begin
      d := DotF32(@q[h * p.idx_dim], @L.pool[g * p.idx_dim], p.idx_dim);
      if d > 0 then s := s + d;
    end;
    scores[g] := s;
  end;
  SetLength(best, take);
  TopK(@scores[0], complete, take, best);
  { mark, then emit in position order }
  for g := 0 to complete - 1 do scores[g] := 0;
  for i := 0 to take - 1 do scores[best[i]] := 1;
  for g := 0 to complete - 1 do
    if scores[g] <> 0 then
      for j := 0 to p.idx_pool - 1 do
      begin
        cells[n] := g * p.idx_pool + j;
        Inc(n);
      end;
  for i := complete * p.idx_pool to t do
  begin
    cells[n] := i;
    Inc(n);
  end;
  Result := n;
end;

procedure TTransformer.Attention(var L: TLayer; inp, outp: PSingle; n: Integer);
var
  batch: TBatch;
  q, k, v, ctxv, qsel, iqv, ikv: TSingleArray;
  i, h, nq, nk, hd, qStride, kvMul, j, half: Integer;
  t: NativeInt;
  cells: array of array of LongInt;
  counts: array of NativeInt;
  qsa: Boolean;
  acc: Single;
  qsels: TSingleArray;

  procedure Select(first, limit: NativeInt);
  var
    it: NativeInt;
    qs: TSingleArray;
  begin
    SetLength(qs, p.idx_heads * p.idx_dim);
    for it := first to limit - 1 do
    begin
      Move(qsels[it * p.idx_heads * p.idx_dim], qs[0], p.idx_heads * p.idx_dim * 4);
      counts[it] := SelectCells(L, qs, FPos + it, cells[it]);
    end;
  end;

  procedure Heads(first, limit: NativeInt);
  var
    item, m, c: NativeInt;
    b, head, kvh, d: Integer;
    att: TSingleArray;
    qp, op: PSingle;
    scale, g: Single;
  begin
    scale := 1 / Sqrt(hd);
    for item := first to limit - 1 do
    begin
      b := item div p.n_heads;
      head := item mod p.n_heads;
      kvh := head div kvMul;
      if qsa then m := counts[b] else m := FPos + b + 1;
      SetLength(att, m);
      qp := @q[b * nq * 1 + head * qStride * hd];
      if qsa then
        for c := 0 to m - 1 do
          att[c] := DotF32(qp, @L.kvK[cells[b][c] * nk + kvh * hd], hd) * scale
      else
        for c := 0 to m - 1 do
          att[c] := DotF32(qp, @L.kvK[c * nk + kvh * hd], hd) * scale;
      Softmax(@att[0], m);
      op := @ctxv[(b * p.n_heads + head) * hd];
      FillChar(op^, hd * 4, 0);
      for c := 0 to m - 1 do
      begin
        if att[c] < 1e-12 then Continue;
        if qsa then Axpy(op, @L.kvV[cells[b][c] * nk + kvh * hd], att[c], hd)
        else Axpy(op, @L.kvV[c * nk + kvh * hd], att[c], hd);
      end;
      if qsa then      // Qwen4 gates every head's output
      begin
        for d := 0 to hd - 1 do
        begin
          g := qp[hd + d];
          op[d] := op[d] * Sigmoid(g);
        end;
      end;
    end;
  end;

begin
  if L.sparse.ready then
  begin
    if FPos+n<=L.sparse.capacity then
    begin
      CudaSparseRun(L.sparse,inp,outp,n,FPos);
      Exit;
    end;
    CudaSparseExport(L.sparse,FPos,@L.kvK[0],@L.kvV[0],@L.pool[0],@L.tail[0]);
    L.sparse.ready:=False;
  end;
  hd := p.head_dim;
  qsa := p.arch = archQwen4;
  qStride := 1;
  if qsa then qStride := 2;             // wq holds [query | gate] per head
  nq := p.n_heads * hd * qStride;
  nk := p.n_kv_heads * hd;
  kvMul := p.n_heads div p.n_kv_heads;
  SetLength(q, n * nq);
  SetLength(k, n * nk);
  SetLength(v, n * nk);
  SetLength(ctxv, n * p.n_heads * hd);

  batch := Default(TBatch);
  PrepareBatch(batch, inp, n, p.dim);
  MatMul(L.wq, batch, @q[0], nq);
  MatMul(L.wk, batch, @k[0], nk);
  MatMul(L.wv, batch, @v[0], nk);
  if Length(L.bq) > 0 then
    for i := 0 to n - 1 do
    begin
      for j := 0 to nq - 1 do q[i * nq + j] := q[i * nq + j] + L.bq[j];
      for j := 0 to nk - 1 do k[i * nk + j] := k[i * nk + j] + L.bk[j];
      for j := 0 to nk - 1 do v[i * nk + j] := v[i * nk + j] + L.bv[j];
    end;

  for i := 0 to n - 1 do
  begin
    for h := 0 to p.n_heads - 1 do
    begin
      j := i * nq + h * qStride * hd;
      if Length(L.qnorm) > 0 then RMSNorm(@q[j], @q[j], @L.qnorm[0], hd, p.eps);
      RopePosition(@q[j], FPos + i);
    end;
    for h := 0 to p.n_kv_heads - 1 do
    begin
      j := i * nk + h * hd;
      if Length(L.knorm) > 0 then RMSNorm(@k[j], @k[j], @L.knorm[0], hd, p.eps);
      RopePosition(@k[j], FPos + i);
    end;
  end;
  Move(k[0], L.kvK[FPos * nk], n * nk * 4);
  Move(v[0], L.kvV[FPos * nk], n * nk * 4);

  if qsa then
  begin
    SetLength(iqv, n * p.idx_heads * p.idx_dim);
    SetLength(ikv, n * p.idx_dim);
    MatMul(L.iq, batch, @iqv[0], p.idx_heads * p.idx_dim);
    MatMul(L.ik, batch, @ikv[0], p.idx_dim);
    SetLength(cells, n);
    SetLength(counts, n);
    SetLength(qsel, p.idx_heads * p.idx_dim);
    SetLength(qsels, n * p.idx_heads * p.idx_dim);
    for i := 0 to n - 1 do
    begin
      t := FPos + i;
      Move(ikv[i * p.idx_dim], L.tail[(t mod p.idx_pool) * p.idx_dim], p.idx_dim * 4);
      if (t + 1) mod p.idx_pool = 0 then
      begin
        { pooled entry: mean of the raw keys, normalized, rotated to the
          position of the group's first token }
        for j := 0 to p.idx_dim - 1 do
        begin
          acc := 0;
          for h := 0 to p.idx_pool - 1 do acc := acc + L.tail[h * p.idx_dim + j];
          qsel[j] := acc / p.idx_pool;
        end;
        RMSNorm(@qsel[0], @qsel[0], @L.ikNorm[0], p.idx_dim, p.eps);
        RopePosition(@qsel[0], t + 1 - p.idx_pool);
        Move(qsel[0], L.pool[(t div p.idx_pool) * p.idx_dim], p.idx_dim * 4);
      end;
      for h := 0 to p.idx_heads - 1 do
      begin
        RMSNorm(@qsel[h * p.idx_dim], @iqv[(i * p.idx_heads + h) * p.idx_dim],
          @L.iqNorm[0], p.idx_dim, p.eps);
        RopePosition(@qsel[h * p.idx_dim], t);
      end;
      SetLength(cells[i], Min(t + 1, p.idx_budget + p.idx_pool));
      Move(qsel[0], qsels[i * p.idx_heads * p.idx_dim], p.idx_heads * p.idx_dim * 4);
    end;
    { the selection of every token only reads pool entries up to its own position: in parallel }
    ParallelFor(n, 1, @Select);
  end;

  ParallelFor(n * p.n_heads, 1, @Heads);

  PrepareBatch(batch, @ctxv[0], n, p.n_heads * hd);
  MatMul(L.wo, batch, outp, p.dim);
end;

{ --------------------------------------------------------- Gated DeltaNet }

procedure TTransformer.LinearAttention(var L: TLayer; inp, outp: PSingle; n: Integer);
var
  batch: TBatch;
  mixed, ab, conved, ov: TSingleArray;
  i, c, h, kd, vd, nk, nv, keyDim, convDim, row, abRow, keep, j: Integer;
  s: Single;

  { depthwise causal convolution over time, one channel at a time }
  procedure Convolve(first, limit: NativeInt);
  var
    ch, t, tap, src: NativeInt;
    sum, x: Single;
  begin
    for ch := first to limit - 1 do
      for t := 0 to n - 1 do
      begin
        sum := 0;
        for tap := 0 to p.gdn_conv - 1 do
        begin
          src := t - (p.gdn_conv - 1) + tap;
          if src >= 0 then x := mixed[src * row + ch]
          else x := L.convHist[(src + p.gdn_conv - 1) * convDim + ch];
          sum := sum + L.conv[ch * p.gdn_conv + tap] * x;
        end;
        conved[t * convDim + ch] := sum;
      end;
  end;

  procedure Normalize(first, limit: NativeInt);
  var
    i, h, c, j: NativeInt;
    s: Single;
  begin
    for i := first to limit - 1 do
      for h := 0 to 2 * nk - 1 do
      begin
        c := i * convDim + h * kd;
        s := 1 / Sqrt(DotF32(@conved[c], @conved[c], kd) + 1e-6);
        if h < nk then s := s / Sqrt(kd);
        for j := 0 to kd - 1 do conved[c + j] := conved[c + j] * s;
      end;
  end;

  { one value head over all tokens: its state is independent of the others }
  procedure ValueHeads(first, limit: NativeInt);
  var
    head, t, r, d, kh: Integer;
    S_: PSingle;
    qv, kv, val, o, z: PSingle;
    decay, beta, alpha: Single;
    mem, delta: TSingleArray;
  begin
    SetLength(mem, vd);
    SetLength(delta, vd);
    for head := first to limit - 1 do
    begin
      S_ := @L.rec[head * kd * vd];
      kh := head mod p.gdn_k_heads;     // GGUF stores value heads grouped this way
      for t := 0 to n - 1 do
      begin
        qv := @conved[t * convDim + kh * kd];
        kv := @conved[t * convDim + keyDim + kh * kd];
        val := @conved[t * convDim + 2 * keyDim + head * vd];
        beta := Sigmoid(ab[t * abRow + head]);
        alpha := ab[t * abRow + nv + head] + L.dtBias[head];
        if alpha > 20 then decay := Exp(L.ssmA[head] * alpha)
        else decay := Exp(L.ssmA[head] * Ln(1 + Exp(alpha)));

        FillChar(mem[0], vd * 4, 0);
        for r := 0 to kd - 1 do
        begin
          Axpy(@S_[r * vd], @S_[r * vd], decay - 1, vd);      // S := S * decay
          Axpy(@mem[0], @S_[r * vd], kv[r], vd);
        end;
        for d := 0 to vd - 1 do delta[d] := (val[d] - mem[d]) * beta;
        o := @ov[(t * nv + head) * vd];
        FillChar(o^, vd * 4, 0);
        for r := 0 to kd - 1 do
        begin
          Axpy(@S_[r * vd], @delta[0], kv[r], vd);
          Axpy(o, @S_[r * vd], qv[r], vd);
        end;
        { output gate: RMS norm, then sigmoid(z) }
        RMSNorm(o, o, @L.ssmNorm[0], vd, p.eps);
        z := @mixed[t * row + convDim + head * vd];
        for d := 0 to vd - 1 do o[d] := o[d] * Sigmoid(z[d]);
      end;
    end;
  end;

begin
  if L.cudaRec.ready then
  begin
    CudaLinear(L.cudaRec,inp,outp,n);
    Exit;
  end;
  kd := p.gdn_k_dim;
  vd := p.gdn_v_dim;
  nk := p.gdn_k_heads;
  nv := p.gdn_v_heads;
  keyDim := kd * nk;
  convDim := 2 * keyDim + vd * nv;
  row := L.qkvz.rows;
  abRow := L.ba.rows;
  if (row <> convDim + vd * nv) or (abRow <> 2 * nv) or (kd <> vd) then
    raise Exception.Create('Unexpected linear attention shapes');

  SetLength(mixed, n * row);
  SetLength(ab, n * abRow);
  SetLength(conved, n * convDim);
  SetLength(ov, n * nv * vd);
  batch := Default(TBatch);
  PrepareBatch(batch, inp, n, p.dim);
  MatMul(L.qkvz, batch, @mixed[0], row);
  MatMul(L.ba, batch, @ab[0], abRow);

  ParallelFor(convDim, 256, @Convolve);
  SiluMul(@conved[0], @conved[0], Ones(n * convDim), n * convDim);

  { remember the last (kernel - 1) inputs for the next call }
  keep := p.gdn_conv - 1;
  for i := 0 to keep - 1 do
  begin
    j := n - keep + i;                  // token providing history slot i
    if j >= 0 then Move(mixed[j * row], L.convHist[i * convDim], convDim * 4)
    else Move(L.convHist[(i + n) * convDim], L.convHist[i * convDim], convDim * 4);
  end;

  { l2-normalize queries and keys; queries are also scaled by 1/sqrt(dim) }
  ParallelFor(n, TokenGrain(n), @Normalize);

  ParallelFor(nv, 1, @ValueHeads);

  PrepareBatch(batch, @ov[0], n, nv * vd);
  MatMul(L.out_, batch, outp, p.dim);
end;

{ ----------------------------------------------------------- feed forward }

procedure TTransformer.FeedForward(var L: TLayer; inp, outp: PSingle; n: Integer);
var
  batch: TBatch;
  g, u: TSingleArray;
  i, h: Integer;
begin
  h := L.gate.rows;
  SetLength(g, n * h);
  SetLength(u, n * h);
  batch := Default(TBatch);
  PrepareBatch(batch, inp, n, p.dim);
  MatMul(L.gate, batch, @g[0], h);
  MatMul(L.up, batch, @u[0], h);
  SiluMul(@g[0], @g[0], @u[0], n * h);
  PrepareBatch(batch, @g[0], n, h);
  MatMul(L.down, batch, outp, p.dim);
end;

{$I Vulkan/expert_setup.inc}
{$I CUDA/setup.inc}

{$IFDEF TEST_ROUTING}
{$I Test/route_checks.inc}

{$ENDIF}

{$I Vulkan/router.inc}

procedure TTransformer.Experts(var L: TLayer; inp, outp: PSingle; n: Integer; frameOff:NativeInt=-1);
var
  batch, routeBatch: TBatch;
  logits, weights, shs, allLogits: TSingleArray;
  chosen: TIntArray;
  jobs: TExpertWorkArray;
  reuse,paired,reduced,promptGpu,lazyBatch,hybrid: Boolean;
  filled:TIntArray;
  gpuWeights:array[0..8] of Single;
  slot: array of Integer;           // expert number -> index in jobs
  i, j, k, e, ff, d, m, nJobs, blockRows, blocksFF, blocksD: Integer;
  total: Single;
  shared: Boolean;
  tStep: Int64;
  nCpu, layerNo, gpuMode, nGpu: Integer;
  promptSrc,promptOut: NativeInt;
  gjobs: array of TVkExpJob;
  cjobs:array of TCudaExpert;
  cudaRun:Boolean;
  adaptJob:TCudaExpert;
  tmp: TExpertWork;

  function NewJob(const g, u, dn: TMatrix): Integer;
  begin
    Result := nJobs;
    Inc(nJobs);
    jobs[Result].gate := g;
    jobs[Result].up := u;
    jobs[Result].down := dn;
  end;

  procedure RouterScores(first, limit: NativeInt);
  var
    it, tok, ex: NativeInt;
  begin
    for it := first to limit - 1 do
    begin
      if reuse then
      begin
        logits[it]:=DotF32(PSingle(L.router.parts[0].data)+it*d,inp,d);
        Continue;
      end;
      tok := it div p.n_experts;
      ex := it mod p.n_experts;
      allLogits[it] := DotF32(PSingle(L.router.parts[0].data) + ex * d, inp + tok * d, d);
    end;
  end;

  { gate and up projections, a block of rows at a time }
  procedure Project(first, limit: NativeInt);
  var
    item, jb, cnt, t, half, blk: Integer;
    mat: TMatrix;
    y: array[0..8191] of PSingle;
  begin
    for item := first to limit - 1 do
    begin
      jb := item div (2 * blocksFF);
      half := (item div blocksFF) and 1;
      blk := item mod blocksFF;
      cnt := Length(jobs[jb].tokens);
      if half = 0 then mat := SubRows(jobs[jb].gate, blk * blockRows, blockRows)
      else mat := SubRows(jobs[jb].up, blk * blockRows, blockRows);
      for t := 0 to cnt - 1 do
        y[t] := @jobs[jb].gu[t * 2 * ff + half * ff + blk * blockRows];
      MulRows(mat, jobs[jb].sub, Slice(y, cnt), 0, blockRows);
    end;
  end;

  { Each worker finishes a contiguous output tile while its two projections
    are hot. Quantization remains per expert after the projection barrier. }
  procedure PairedProject(first,limit: NativeInt);
  var item,jb,base: Integer; g,u:PSingle;
  begin
    for item:=first to limit-1 do
    begin
      jb:=item div blocksFF;
      base:=(item mod blocksFF)*blockRows;
      g:=@jobs[jb].gu[base];
      u:=@jobs[jb].gu[ff+base];
      MulRows(SubRows(jobs[jb].gate,base,blockRows),jobs[jb].sub,[g],0,blockRows);
      MulRows(SubRows(jobs[jb].up,base,blockRows),jobs[jb].sub,[u],0,blockRows);
      SiluMul(@jobs[jb].gv[base],g,u,blockRows);
    end;
  end;

  procedure Activate(first, limit: NativeInt);
  var
    jb, t, cnt: Integer;
  begin
    for jb := first to limit - 1 do
    begin
      cnt := Length(jobs[jb].tokens);
      if not paired then for t := 0 to cnt - 1 do
        SiluMul(@jobs[jb].gv[t * ff], @jobs[jb].gu[t * 2 * ff], @jobs[jb].gu[t * 2 * ff + ff], ff);
      PrepareBatch(jobs[jb].mid, @jobs[jb].gv[0], cnt, ff);
    end;
  end;

  procedure Down(first, limit: NativeInt);
  var
    item, jb, cnt, t, blk: Integer;
    y: array[0..8191] of PSingle;
  begin
    for item := first to limit - 1 do
    begin
      jb := item div blocksD;
      blk := item mod blocksD;
      cnt := Length(jobs[jb].tokens);
      for t := 0 to cnt - 1 do y[t] := @jobs[jb].res[t * d + blk * blockRows];
      MulRows(SubRows(jobs[jb].down, blk * blockRows, blockRows), jobs[jb].mid, Slice(y, cnt), 0, blockRows);
    end;
  end;

begin
  ExpertsT0 := NowUs;
  tStep := ExpertsT0;
  d := p.dim;
  ff := p.expert_dim;
  k := p.n_experts_used;
  shared := Length(L.shGate.parts) > 0;
  reuse:=(n=1) and FReuseRoute;
  if reuse then
  begin
    if Length(FDecodeWork)=0 then
    begin
      SetLength(FDecodeWork,k+2);
      SetLength(FRouteLogits,p.n_experts);
      SetLength(FRouteWeights,k);
      SetLength(FRouteChosen,k);
      SetLength(FSharedScore,1);
      ReserveBatch(FDecodeInput,1,d);
      for j:=0 to High(FDecodeWork) do
      begin
        SetLength(FDecodeWork[j].tokens,1);
        SetLength(FDecodeWork[j].weights,1);
        SetLength(FDecodeWork[j].res,d);
        SetLength(FDecodeWork[j].gu,2*ff);
        SetLength(FDecodeWork[j].gv,ff);
        ReserveBatch(FDecodeWork[j].mid,1,ff);
      end;
    end;
    jobs:=FDecodeWork;
    logits:=FRouteLogits;
    weights:=FRouteWeights;
    chosen:=FRouteChosen;
    shs:=FSharedScore;
    batch:=FDecodeInput;
  end
  else
  begin
    batch:=Default(TBatch);
    SetLength(logits,p.n_experts);
    SetLength(weights,k);
    SetLength(chosen,k);
    SetLength(slot,p.n_experts);
    for e:=0 to p.n_experts-1 do slot[e]:=-1;
    SetLength(jobs,Min(p.n_experts,n*k)+2);
  end;
  { F32 routers only need the original vectors. Delay quantization until
    the partition tells us whether there are CPU expert projections. }
  lazyBatch:=VkPromptOn and FExpGpu and (n>1) and (n>=FExpMin) and
    (n<=FExpRows) and (L.router.parts[0].qtype=GT_F32) and
    (not shared or ((Length(L.shRouter.parts)=1) and
      (L.shRouter.parts[0].qtype=GT_F32) and (L.shRouter.parts[0].cols=d)));
  if not lazyBatch then PrepareBatch(batch,inp,n,d);
  if not reuse then SetLength(filled,Length(jobs));
  nJobs := 0;

  { route: the router is usually stored in F32; its scores are computed in parallel }
  if not FUseRoutes and (L.router.parts[0].qtype = GT_F32) then
  begin
    if not reuse then SetLength(allLogits, n * p.n_experts);
    ParallelFor(n * p.n_experts, 32, @RouterScores);
  end;
  for i := 0 to n - 1 do
  begin
    if FUseRoutes then
    begin
      total:=0;
      for j:=0 to k-1 do
      begin
        chosen[j]:=Round(FBatchRoutes[i*(2*k+1)+j]);
        if (chosen[j]<0) or (chosen[j]>=p.n_experts) then raise Exception.Create('Invalid GPU route');
        weights[j]:=FBatchRoutes[i*(2*k+1)+k+j];
        total:=total+weights[j];
      end;
    end
    else
    begin
      if L.router.parts[0].qtype = GT_F32 then
      begin
        if not reuse then Move(allLogits[i * p.n_experts], logits[0], p.n_experts * 4);
      end
      else
      begin
        PickBatch(routeBatch, batch, [i], 1);
        MatMul(L.router, routeBatch, @logits[0], p.n_experts);
      end;
      TopK(@logits[0], p.n_experts, k, chosen);
      total := 0;
      for j := 0 to k - 1 do
      begin
        weights[j] := Exp(Max(-80, logits[chosen[j]] - logits[chosen[0]]));
        total := total + weights[j];
      end;
    end;
    for j := 0 to k - 1 do
    begin
      e := chosen[j];
      if reuse or (slot[e] < 0) then
      begin
        if L.mergedGateUp then
          m := NewJob(SubRows(L.xGateUp, NativeInt(e) * 2 * ff, ff),
            SubRows(L.xGateUp, NativeInt(e) * 2 * ff + ff, ff), SubRows(L.xDown, NativeInt(e) * d, d))
        else
          m := NewJob(SubRows(L.xGate, NativeInt(e) * ff, ff),
            SubRows(L.xUp, NativeInt(e) * ff, ff), SubRows(L.xDown, NativeInt(e) * d, d));
        if not reuse then slot[e]:=m;
      end
      else m:=slot[e];
      jobs[m].expertId:=e;
      if reuse then
      begin
        { TopK visits each expert at most once for a single token. }
        jobs[m].tokens[0]:=0;
        jobs[m].weights[0]:=weights[j]/total;
      end
      else
      begin
        e:=filled[m]; Inc(filled[m]);
        if e=Length(jobs[m].tokens) then
        begin
          SetLength(jobs[m].tokens,Min(n,Max(8,e*2)));
          SetLength(jobs[m].weights,Length(jobs[m].tokens));
        end;
        jobs[m].tokens[e]:=i;
        jobs[m].weights[e]:=weights[j]/total;
      end;
    end;
  end;

  if not reuse then for j:=0 to nJobs-1 do
  begin
    SetLength(jobs[j].tokens,filled[j]);
    SetLength(jobs[j].weights,filled[j]);
  end;
  if shared then      // Qwen4's shared expert sees every token, scaled by a learned gate
  begin
    if not reuse then SetLength(shs, n);
    if FUseRoutes then
      for i:=0 to n-1 do shs[i]:=FBatchRoutes[i*(2*k+1)+2*k]
    else if lazyBatch then
      for i:=0 to n-1 do shs[i]:=DotF32(PSingle(L.shRouter.parts[0].data),inp+i*d,d)
    else MatMul(L.shRouter, batch, @shs[0], 1);
    j := NewJob(L.shGate.parts[0], L.shUp.parts[0], L.shDown.parts[0]);
    jobs[j].expertId := p.n_experts;
    if not reuse then
    begin
      SetLength(jobs[j].tokens,n);
      SetLength(jobs[j].weights,n);
    end;
    for i := 0 to n - 1 do
    begin
      jobs[j].tokens[i] := i;
      jobs[j].weights[i] := Sigmoid(shs[i]);
    end;
  end;

  blockRows := ff;
  if ff mod 64 = 0 then blockRows := 64 else if ff mod 32 = 0 then blockRows := 32;
  paired:=FastCpu and (n=1) and (ff mod 32=0);
  if paired then blockRows:=32;
  blocksFF := ff div blockRows;
  blocksD := d div blockRows;
  if d mod blockRows <> 0 then raise Exception.Create('Unsupported expert shape');

  { jobs the device takes: quantized experts that are already in a slot, or that get enough tokens to
    pay for the upload; the shared expert always. They are moved behind the CPU jobs. }
  nCpu := nJobs;
  if FExpGpu then VkExpertTick(n);
  gpuMode := 0;
  if FExpGpu and (FExpMin > 0) and (n <= FExpRows) then
    if n >= FExpMin then gpuMode := 1 else if FExpDecode then gpuMode := 2;
  if gpuMode > 0 then
  begin
    layerNo := (NativeInt(@L) - NativeInt(@FLayers[0])) div SizeOf(TLayer);
    for j := 0 to nJobs - 1 do
    begin
      e := jobs[j].expertId;
      m := layerNo * (p.n_experts + 1) + e;
      VkExpertNote(m, Length(jobs[j].tokens));
      if gpuMode = 2 then VkExpertNoteDecode(m);
      if VkExpertType(jobs[j].gate.qtype) and VkExpertType(jobs[j].up.qtype) and VkExpertType(jobs[j].down.qtype) and
        ((gpuMode = 1) and ((e = p.n_experts) or VkExpertCached(m) or (Length(jobs[j].tokens) >= 6) or (VkPromptOn and (frameOff>=0) and (n>1) and (n>=VkFullMin))) or
         (gpuMode = 2) and VkExpertAdmit(m)) then
        jobs[j].mid.n := 1
      else
        jobs[j].mid.n := 0;
    end;
    nGpu := 0;
    for j := 0 to nJobs - 1 do Inc(nGpu, jobs[j].mid.n);
    if (gpuMode = 2) and (nGpu < 2) then            // too little to pay for the device round trip
      for j := 0 to nJobs - 1 do jobs[j].mid.n := 0;
    nCpu := 0;                               // stable partition: CPU jobs first
    for j := 0 to nJobs - 1 do
      if jobs[j].mid.n = 0 then
      begin
        if j <> nCpu then
        begin
          tmp := jobs[nCpu];
          jobs[nCpu] := jobs[j];
          jobs[j] := tmp;
        end;
        Inc(nCpu);
      end;
  end;

  {$I CUDA/dispatch.inc}
  if FUseRoutes and (nCpu>0) then raise Exception.Create('GPU route requires resident frame inputs');
  if lazyBatch and (nCpu>0) then PrepareBatch(batch,inp,n,d);
  promptGpu:=(gpuMode=1) and (n>1) and (nCpu<nJobs) and VkPromptOn;
  VkCountLayer(nCpu = 0);
  for j := 0 to nJobs - 1 do
  begin
    VkCountExpert(Length(jobs[j].tokens), j >= nCpu, jobs[j].expertId = p.n_experts);
    { everything the parallel steps write to is allocated here, on this thread:
      memory allocated by a worker and freed by this thread is very slow to release }
    if (cudaRun or promptGpu) and (j>=nCpu) then Continue;
    if not reuse then SetLength(jobs[j].res, Length(jobs[j].tokens) * d);
    if j >= nCpu then Continue;
    if reuse then
    begin
      jobs[j].sub:=batch;
      Continue;
    end;
    SetLength(jobs[j].gu, Length(jobs[j].tokens) * 2 * ff);
    SetLength(jobs[j].gv, Length(jobs[j].tokens) * ff);
    ReserveBatch(jobs[j].mid, Length(jobs[j].tokens), ff);
    PickBatch(jobs[j].sub, batch, jobs[j].tokens, Length(jobs[j].tokens));
  end;

  Inc(ExpertStepUs[0], NowUs - tStep); tStep := NowUs;
  reduced:=False; hybrid:=False;
  if (nCpu < nJobs) and not cudaRun then
  begin
    SetLength(gjobs, nJobs - nCpu);
    for j := nCpu to nJobs - 1 do
      with gjobs[j - nCpu] do
      begin
        e := jobs[j].expertId;
        key := layerNo * (p.n_experts + 1) + e;
        pin := e = p.n_experts;
        gate := jobs[j].gate.data;
        gT := jobs[j].gate.qtype;
        uT := jobs[j].up.qtype;
        dT := jobs[j].down.qtype;
        up := jobs[j].up.data;
        down := jobs[j].down.data;
        tokens := PLongInt(@jobs[j].tokens[0]);
        k := Length(jobs[j].tokens);
        if promptGpu then gjobs[j-nCpu].weights:=@jobs[j].weights[0]
        else res := PSingle(@jobs[j].res[0]);
      end;
    if (gpuMode=2) and (n=1) and (Length(gjobs)<=Length(gpuWeights)) then
    begin
      for j:=nCpu to nJobs-1 do gpuWeights[j-nCpu]:=jobs[j].weights[0];
      if (nCpu>VkHybridMax) or not VkLinkExperts then frameOff:=-1;
      hybrid:=(nCpu>0) and (frameOff>=0);
      reduced:=VkTryExpertPlan(@gjobs[0],Length(gjobs),inp,@gpuWeights[0],frameOff,hybrid);
      hybrid:=hybrid and reduced;
      if reduced and (frameOff>=0) and not hybrid then
      begin
        ExpertsT1:=NowUs;
        Inc(ExpertStepUs[0],ExpertsT1-tStep);
        Exit;
      end;
    end;
    if promptGpu then
    begin
      promptSrc:=-1; promptOut:=-1;
      if frameOff>=0 then
      begin
        promptSrc:=FBp.oMIX;
        if nCpu=0 then promptOut:=frameOff;
      end;
      VkExpertsRun(@gjobs[0],Length(gjobs),inp,False,n,outp,promptSrc,promptOut);
      FPromptInFrame:=promptOut>=0;
    end
    else if not reduced then VkExpertsRun(@gjobs[0], Length(gjobs), inp, gpuMode = 2);
    if gpuMode = 1 then
    begin
      Inc(ExpertStepUs[4], NowUs - tStep); tStep := NowUs;
    end;
  end;
  if paired then ParallelFor(nCpu*blocksFF,1,@PairedProject)
  else ParallelFor(nCpu * 2 * blocksFF, 1, @Project);
  Inc(ExpertStepUs[1], NowUs - tStep); tStep := NowUs;
  ParallelFor(nCpu, 1, @Activate);
  Inc(ExpertStepUs[2], NowUs - tStep); tStep := NowUs;
  ParallelFor(nCpu * blocksD, 1, @Down);
  Inc(ExpertStepUs[3], NowUs - tStep); tStep := NowUs;
  { CPU results are ready. Accumulate them before waiting for the GPU. }
  if cudaRun then
  begin
    if not CudaMoEFinish(outp,n) then
    begin
      Experts(L,inp,outp,n,frameOff);
      Exit;
    end;
  end
  else if promptGpu then VkExpertsFinish else FillChar(outp^, n * d * 4, 0);
  for j := 0 to nCpu - 1 do
    for i := 0 to High(jobs[j].tokens) do
      Axpy(outp + jobs[j].tokens[i] * d, @jobs[j].res[i * d], jobs[j].weights[i], d);
  if hybrid then VkStageSubtotal(outp)
  else if (nCpu<nJobs) and not promptGpu and not cudaRun then
  begin
    VkExpertsFinish;
    if reduced then Axpy(outp,@jobs[nCpu].res[0],1.0,d)
    else for j:=nCpu to nJobs-1 do
      for i:=0 to High(jobs[j].tokens) do
        Axpy(outp+jobs[j].tokens[i]*d,@jobs[j].res[i*d],jobs[j].weights[i],d);
  end;
  Inc(ExpertStepUs[4], NowUs - tStep);
  ExpertsT1 := NowUs;
end;

{ ------------------------------------------------------- hyper-connections }

{ Normalize the hc streams and gate them down to one [dim] block input. }
procedure TTransformer.HyperPre(const h: THyper; x, mixed, inject: PSingle; n: Integer);
var
  batch: TBatch;
  xn, lo, lp, gate: TSingleArray;
  wide, rank, loRows: Integer;
  inv: Single;

  procedure Norms(first, limit: NativeInt);
  var
    i, s, j: NativeInt;
  begin
    for i := first to limit - 1 do
      for s := 0 to p.hc - 1 do
      begin
        j := i * wide + s * p.dim;
        RMSNorm(@xn[j], x + j, @h.norm[s * p.dim], p.dim, p.eps);
      end;
  end;

  { gates of the injection and the low-rank part, token by token }
  procedure Pack(first, limit: NativeInt);
  var
    i, s, j: NativeInt;
  begin
    for i := first to limit - 1 do
    begin
      if h.hasInject then
        for s := 0 to p.hc - 1 do
          inject[i * p.hc + s] := 2 * Sigmoid(lo[i * loRows + rank + s] * inv);
      for j := 0 to rank - 1 do
        lp[i * rank + j] := lo[i * loRows + j] * inv;
    end;
  end;

  procedure Mix(first, limit: NativeInt);
  var
    i, s, j: NativeInt;
  begin
    for i := first to limit - 1 do
    begin
      FillChar((mixed + i * p.dim)^, p.dim * 4, 0);
      for s := 0 to p.hc - 1 do
      begin
        j := i * wide + s * p.dim;
        SigmoidMulAdd(mixed + i * p.dim, @gate[j], @xn[j], inv, p.dim);
      end;
    end;
  end;

begin
  if h.cuda.ready then
  begin
    CudaMix(h.cuda,x,mixed,inject,n);
    Exit;
  end;
  wide := p.hc * p.dim;
  inv := 1 / p.hc;
  rank := h.up.cols;
  loRows := h.down.rows;              // rank, plus hc injection rows
  SetLength(xn, n * wide);
  ParallelFor(n, TokenGrain(n), @Norms);

  batch := Default(TBatch);
  PrepareBatch(batch, @xn[0], n, wide);
  SetLength(lo, n * loRows);
  MatMul(h.down, batch, @lo[0], loRows);
  { pack the low-rank part of every token back to back }
  SetLength(lp, n * rank);
  ParallelFor(n, TokenGrain(n), @Pack);
  SiluMul(@lp[0], @lp[0], Ones(n * rank), n * rank);
  PrepareBatch(batch, @lp[0], n, rank);
  SetLength(gate, n * wide);
  MatMul(h.up, batch, @gate[0], wide);

  ParallelFor(n, TokenGrain(n), @Mix);
end;

{ Scatter a block's output back into the streams. }
procedure TTransformer.Combine(x, block, inject: PSingle; n: Integer);

  procedure Work(first, limit: NativeInt);
  var
    i, s: NativeInt;
  begin
    for i := first to limit - 1 do
      for s := 0 to p.hc - 1 do
        Axpy(x + (i * p.hc + s) * p.dim, block + i * p.dim, inject[i * p.hc + s], p.dim);
  end;

begin
  ParallelFor(n, TokenGrain(n), @Work);
end;

{ --------------------------------------------------- n-gram embeddings }

procedure TTransformer.Ple(x: PSingle; tokens: PLongInt; n: Integer);
var
  batch: TBatch;
  emb, key, value, gvn, kn, qn, hist: TSingleArray;
  history: array of LongInt;
  i, s, c, h, g, tap, ng, width, wide, ctx, stateLen, t, src, pos, shift: Integer;
  ids: array[0..15] of Int64;
  mixedId: Int64;
  pairPtr:PSingle;
  gate, sum: Single;
  blocked: Boolean;
  gv: TSingleArray;

  { n-gram table lookups, one token per iteration; tokens are independent }
  procedure Lookup(first, limit: NativeInt);
  var
    ti, ts, th, tg, tn, tpos: Integer;
    tids: array[0..15] of Int64;
    tmix: Int64;
    tblocked: Boolean;
  begin
    for ti := first to limit - 1 do
    begin
      tpos := ctx + ti;
      tblocked := False;
      tids[0] := history[tpos];
      for ts := 1 to ctx do
      begin
        if history[tpos - ts] = p.ple_eos then tblocked := True;
        if tblocked then tids[ts] := p.ple_eos else tids[ts] := history[tpos - ts];
      end;
      th := 0;
      for tn := 2 to p.ple_ngram do
      begin
        tmix := tids[0] * FPleMult[0];
        for ts := 1 to tn - 1 do tmix := tmix xor (tids[ts] * FPleMult[ts]);
        for tg := 0 to p.ple_heads div ctx - 1 do
        begin
          RowToFloat(FPleTable, FPleOffset[th] + tmix mod FPleSize[th],
            @emb[(ti * p.ple_heads + th) * width]);
          Inc(th);
        end;
      end;
    end;
  end;

  { gating of the shared value and normalization, per token and stream }
  procedure Gating(first, limit: NativeInt);
  var
    ti, ts, tc, tj: Integer;
    tk, tq: TSingleArray;
    tg: Single;
  begin
    SetLength(tk, p.dim);
    SetLength(tq, p.dim);
    for ti := first to limit - 1 do
      for ts := 0 to p.hc - 1 do
      begin
        tc := ti * wide + ts * p.dim;
        RMSNorm(@tk[0], @key[tc], @FPleNormKey[ts * p.dim], p.dim, p.eps);
        RMSNorm(@tq[0], x + tc, @FPleNormQuery[ts * p.dim], p.dim, p.eps);
        tg := DotF32(@tk[0], @tq[0], p.dim) / Sqrt(p.dim);
        if tg < 0 then tg := -Sqrt(Max(Abs(tg), 1e-6))
        else if tg > 0 then tg := Sqrt(Max(tg, 1e-6));
        tg := Sigmoid(tg);
        for tj := 0 to p.dim - 1 do gv[tc + tj] := tg * value[ti * p.dim + tj];
        RMSNorm(@gvn[tc], @gv[tc], @FPleNormConv[ts * p.dim], p.dim, p.eps);
      end;
  end;

  { dilated causal convolution over the gated values; tokens are independent }
  procedure Convolve(first, limit: NativeInt);
  var
    tt, tc, ttap, tsrc: Integer;
    tsum: Single;
  begin
    for tt := first to limit - 1 do
      for tc := 0 to wide - 1 do
      begin
        tsum := 0;
        for ttap := 0 to p.ple_conv - 1 do
        begin
          tsrc := stateLen + tt - (p.ple_conv - 1 - ttap) * p.ple_ngram;
          tsum := tsum + FPleWeight[tc * p.ple_conv + ttap] * hist[tsrc * wide + tc];
        end;
        x[tt * wide + tc] := x[tt * wide + tc] + gv[tt * wide + tc] + SiLU(tsum);
      end;
  end;

begin
  wide := p.hc * p.dim;
  width := FPleTable.cols;
  ctx := p.ple_ngram - 1;
  SetLength(history, ctx + n);
  for i := 0 to ctx - 1 do history[i] := FPleContext[i];
  for i := 0 to n - 1 do history[ctx + i] := tokens[i];

  SetLength(emb, n * width * p.ple_heads);
  ParallelFor(n, TokenGrain(n), @Lookup);
  for i := 0 to ctx - 1 do FPleContext[i] := history[n + i];
  if FPleScale <> 1 then
    for i := 0 to High(emb) do emb[i] := emb[i] * FPleScale;

  SetLength(key, n * wide);
  SetLength(value, n * p.dim);
  if FPlePair and FFrameOn and (n=1) and (Length(emb)=FPleKey.cols) then
  begin
    VkFrameBegin(p.n_layers+2);
    VkFramePut(@emb[0],FGp.oXN,Length(emb));
    VkFrameMul(FPleKH[0],FGp.oXN,FBp.oX,1,False);
    VkFrameMul(FPleVH[0],FGp.oXN,FBp.oX+wide);
    pairPtr:=VkFrameGet(FBp.oX,wide+p.dim);
    VkFrameSubmit;
    VkReadFrame(pairPtr,@key[0],wide*4);
    VkReadFrame(pairPtr+wide,@value[0],p.dim*4);
  end
  else
  begin
    batch := Default(TBatch);
    PrepareBatch(batch, @emb[0], n, width * p.ple_heads);
    MatMul(FPleKey, batch, @key[0], wide);
    MatMul(FPleValue, batch, @value[0], p.dim);
  end;

  { gate the shared value once per stream }
  SetLength(gv, n * wide);
  SetLength(gvn, n * wide);
  ParallelFor(n, TokenGrain(n), @Gating);

  { dilated causal convolution (dilation = n-gram size) over the gated values }
  stateLen := (p.ple_conv - 1) * p.ple_ngram;
  if Length(FPleHist) = 0 then SetLength(FPleHist, stateLen * wide);
  SetLength(hist, (stateLen + n) * wide);
  Move(FPleHist[0], hist[0], stateLen * wide * 4);
  Move(gvn[0], hist[stateLen * wide], n * wide * 4);
  ParallelFor(n, TokenGrain(n), @Convolve);
  Move(hist[n * wide], FPleHist[0], stateLen * wide * 4);
end;

{ ----------------------------------------------------------------- forward }

function TTransformer.EvalNative(tokens: PLongInt; n: Integer): PSingle;
var
  x, xn, block, inject, last: TSingleArray;
  i, l, s, done, m, d: Integer;
  mark, parMark, tCall: Int64;
  batch: TBatch;
  useGpu: Boolean;
  pinX, pinXn, pinBlock: Boolean;
  df: File;

  procedure Lap(ph: TPhase);
  var
    now: Int64;
  begin
    now := NowUs;
    Inc(PhaseUs[ph], now - mark);
    Inc(PhaseSerialUs[ph], now - mark - (ParallelUs - parMark));
    parMark := ParallelUs;
    mark := now;
  end;

  procedure RunBlock(var Layer: TLayer; attention: Boolean; frameOff:NativeInt=-1);
  begin
    if not attention then
    begin
      if p.n_experts > 0 then
      begin
        tCall := NowUs;
        Experts(Layer, @xn[0], @block[0], m,frameOff);
        Inc(ExpertStepUs[5], ExpertsT0 - tCall);
        Inc(ExpertStepUs[6], NowUs - ExpertsT1);
      end
      else FeedForward(Layer, @xn[0], @block[0], m);
    end
    else if Layer.recurrent then LinearAttention(Layer, @xn[0], @block[0], m)
    else Self.Attention(Layer, @xn[0], @block[0], m);
    if not attention then
    begin
      if p.n_experts > 0 then Lap(phExperts) else Lap(phDenseFFN);
    end
    else if Layer.recurrent then Lap(phLinearAttn)
    else Lap(phSparseAttn);
  end;

{$I Vulkan/frame_steps.inc}

begin
  if n < 1 then raise Exception.Create('Nothing to evaluate');
  if FPos + n > p.seq_len then raise Exception.Create('Context window exceeded');
  for i := 0 to n - 1 do
    if (tokens[i] < 0) or (tokens[i] >= p.vocab_size) then
      raise Exception.Create('Token id out of range');
  Grow(FPos + n);
  if FAttnOn and (FPos + n > FKvCap) then GpuKvDown;
  d := p.dim;
  done := 0;
  mark := NowUs;
  parMark := ParallelUs;
  while done < n do
  begin
    m := Min(n - done, MAX_BATCH);
    if FFrameOn and FBatchOn and (m > FBCap) then m := FBCap;
    SetLength(x, m * p.hc * d);
    SetLength(xn, m * d);
    SetLength(block, m * d);
    SetLength(inject, m * p.hc);
    pinX := False; pinXn := False; pinBlock := False;
    if m >= 64 then
    begin
      pinX := CudaPinHost(@x[0], Length(x) * 4);
      pinXn := CudaPinHost(@xn[0], Length(xn) * 4);
      pinBlock := CudaPinHost(@block[0], Length(block) * 4);
    end;
    try
    for i := 0 to m - 1 do
    begin
      RowToFloat(FTokEmbd, tokens[done + i], @x[i * p.hc * d]);
      for s := 1 to p.hc - 1 do
        Move(x[i * p.hc * d], x[(i * p.hc + s) * d], d * 4);
    end;

    useGpu := FFrameOn and (FBatchOn or (m = 1)) and ((p.arch=archQwen4) or FAttnOn);
    if useGpu <> FGpuState then
      if useGpu then GpuStateUp else GpuStateDown;
    if useGpu then
    begin
      if p.arch=archQwen3 then
      begin
        DenseForward(@x[0],m);
        Lap(phGpuDense);
      end
      else if m = 1 then RunFrame else RunFrameBatch;
    end
    else
    for l := 0 to p.n_layers - 1 do
    begin
      if p.arch = archQwen4 then
      begin
        if l = p.ple_layer then
        begin
          Lap(phMixers);
          Ple(@x[0], tokens + done, m);
          Lap(phNgram);
        end;
        if FLayers[l].sparse.ready and FLayers[l].hcAttn.cuda.ready and
           (FPos+m<=FLayers[l].sparse.capacity) then
        begin
          Lap(phMixers);
          CudaSparseRun(FLayers[l].sparse,@x[0],@block[0],m,FPos,
            @FLayers[l].hcAttn.cuda,@inject[0]);
          Lap(phSparseAttn);
        end
        else if FLayers[l].cudaRec.ready and FLayers[l].hcAttn.cuda.ready then
        begin
          Lap(phMixers);
          CudaLinear(FLayers[l].cudaRec,@x[0],@block[0],m,
            @FLayers[l].hcAttn.cuda,@inject[0]);
          Lap(phGpu);
        end
        else
        begin
          HyperPre(FLayers[l].hcAttn, @x[0], @xn[0], @inject[0], m);
          Lap(phMixers);
          RunBlock(FLayers[l], True);
        end;
        Combine(@x[0], @block[0], @inject[0], m);
        HyperPre(FLayers[l].hcFfn, @x[0], @xn[0], @inject[0], m);
        Lap(phMixers);
        RunBlock(FLayers[l], False);
        Combine(@x[0], @block[0], @inject[0], m);
      end
      else
      begin
        for i := 0 to m - 1 do
          RMSNorm(@xn[i * d], @x[i * d], @FLayers[l].attnNorm[0], d, p.eps);
        RunBlock(FLayers[l], True);
        for i := 0 to m * d - 1 do x[i] := x[i] + block[i];
        for i := 0 to m - 1 do
          RMSNorm(@xn[i * d], @x[i * d], @FLayers[l].ffnNorm[0], d, p.eps);
        RunBlock(FLayers[l], False);
        for i := 0 to m * d - 1 do x[i] := x[i] + block[i];
      end;
    end;
    Inc(FPos, m);
    Inc(done, m);
    finally
      if pinX then CudaUnpinHost(@x[0]);
      if pinXn then CudaUnpinHost(@xn[0]);
      if pinBlock then CudaUnpinHost(@block[0]);
    end;
  end;

  { only the last token needs logits }
  SetLength(last, d);
  if p.arch = archQwen4 then
    HyperPre(FHead, @x[(m - 1) * p.hc * d], @last[0], nil, 1)
  else
    RMSNorm(@last[0], @x[(m - 1) * d], @FNormOut[0], d, p.eps);
  batch := Default(TBatch);
  PrepareBatch(batch, @last[0], 1, d);
  MatMul(FOutput, batch, @FLogits[0], FOutput.rows);
  Lap(phOutput);
  Result := @FLogits[0];
  if DumpName <> '' then       // test hook: QWEN_DUMP_LOGITS=file appends every set of logits
  begin
    Assign(df, DumpName);
    if FileExists(DumpName) then System.Reset(df, 1) else System.Rewrite(df, 1);
    Seek(df, FileSize(df));
    BlockWrite(df, FLogits[0], Length(FLogits) * 4);
    Close(df);
  end;
end;

initialization
  DumpName := GetEnvironmentVariable('QWEN_DUMP_LOGITS');

end.
