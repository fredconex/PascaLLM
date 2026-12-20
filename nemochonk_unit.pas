{ NemoChonk (Mistral 5 Nano) forward pass, GGUF architecture "nemochonk".

  Follows llama.cpp src/models/nemochonk.cpp:
    - 3 residual streams with static (learned) read / write / mix weights,
    - recurrent layers: Gated DeltaProduct (3 Householder updates per token),
    - attention layers: one KV head, no RoPE, lightning-indexer top-k key selection,
    - feed-forward: dense relu-clamp-squared, or latent mixture of experts
      (sigmoid router, no gate matrix, shared expert) with relu-clamp-squared.
  The MTP block is not loaded.

  Everything runs through Tensor_Unit's MatMul, so the dense matrices use the Vulkan
  or CUDA offload of the host program when it is active. The expert matrices use
  MatMulSerial, which never offloads: they stay on the CPU. }
unit NemoChonk_Unit;

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}
{$POINTERMATH ON}

interface

uses
  SysUtils, Math, Quant_Unit, Tensor_Unit, Threads_Unit, GGUFLoader;

type
  TNcFloats = array of Single;

  TNcLayer = record
    recurrent: Boolean;
    attnNorm: TNcFloats;
    hcAttnRead, hcAttnWrite, hcAttnMix: TNcFloats;      // 3, 3, 3x3
    { mixer: first-stage projections that read the normalized stream sum }
    proj: TLinear;
    projRows: NativeInt;
    wo: TLinear;
    { recurrent }
    conv, dtBias, ssmA, ssmNorm: TNcFloats;
    rec: TNcFloats;                 // [heads][64][128]
    convHist: TNcFloats;            // [3][channels]
    { attention }
    nHead, headDim: Integer;
    iqNormW, iqNormB, ikNormW, ikNormB: TNcFloats;
    iqB: TLinear;
    kvK, kvV, kvI: TNcFloats;       // [positions][headDim], [positions][headDim], [positions][idxDim]
    { feed-forward }
    hasFfn, hasMoe: Boolean;
    ffnNorm, preExpNorm, routedNorm, expBias: TNcFloats;
    hcFfnRead, hcFfnWrite, hcFfnMix, hcMoeRead: TNcFloats;
    ffnUp, ffnDown: TLinear;       // dense
    route: TLinear;                // router logits and latent down projection, one pass
    latUp: TLinear;
    shUp, shDown: TLinear;
    expUp, expDown: TMatrix;       // all experts stacked by row
    nExpert, nUsed, ff: Integer;
  end;

  TNcExpert = record
    cnt: Integer;
    toks: array of Integer;
    wts: TNcFloats;
    xin, mid, res: TNcFloats;
    bIn, bMid: TBatch;
    yUp, yDown: array of PSingle;
  end;

  TNemoChonk = class
  private
    FModel: TGGUFModel;
    FLayers: array of TNcLayer;
    FTokEmbd: TMatrix;
    FOutput: TLinear;
    FHeadRead, FOutNorm: TNcFloats;
    FPos: NativeInt;
    FSeqLen: NativeInt;
    FCap: NativeInt;               // positions held by the attention caches
    FLogits: TNcFloats;
    { sizes }
    FDim, FHeads, FConvK, FChannels: Integer;
    FIdxHeads, FIdxDim, FTopK: Integer;
    FLatent: Integer;
    FRmsEps, FLnEps, FWeightScale, FDecayMin: Single;
    FWeightNorm, FBiasOnLogits: Boolean;
    FVocab: Integer;
    { scratch of one chunk of tokens }
    FMax: Integer;
    FTrace: Boolean;
    FGpuExp: Boolean;
    FGpuMin: Integer;
    FGpuNote: Boolean;
    FStreams, FCur, FShort, FUpd, FProj, FMixed, FAttnOut, FBig, FBig2: TNcFloats;
    FBIn, FBIn2: TBatch;
    FExp: array of TNcExpert;
    procedure Grow(needed: NativeInt);
    procedure ReadStreams(const w, norm: TNcFloats; dst: PSingle; m: Integer);
    procedure WriteStreams(const mix, wgt: TNcFloats; upd: PSingle; m: Integer);
    procedure Recurrent(var L: TNcLayer; x, outp: PSingle; m: Integer);
    procedure Attention(var L: TNcLayer; x, outp: PSingle; m: Integer);
    procedure DenseFfn(var L: TNcLayer; x, outp: PSingle; m: Integer);
    procedure Moe(var L: TNcLayer; x, routed, outp: PSingle; m: Integer);
    procedure TraceBuf(il: Integer; const what: string; p: PSingle; n: NativeInt);
    procedure Trace(il: Integer; const what: string; m: Integer);
    procedure LoadLayer(i: Integer);
    procedure Run(tokens: PLongInt; m: Integer; wantLogits: Boolean);
  public
    name: string;
    nLayers: Integer;
    nHeadMax, nKvHeads: Integer;
    constructor Create(model: TGGUFModel; ctxLength: Integer);
    procedure Reset;
    function GpuExpertsInit(out msg: string): Boolean;
    function Eval(tokens: PLongInt; n: Integer): PSingle;
    property Position: NativeInt read FPos;
    property Width: Integer read FDim;
    property Vocab: Integer read FVocab;
    property SeqLen: NativeInt read FSeqLen;
  end;

var
  { tokens evaluated together while a prompt is processed }
  NemoBatch: Integer = 128;

implementation

uses Vulkan_Unit;

const
  GDP_D = 128;          // key width and padded state width
  GDP_V = 64;           // value width per head
  GDP_R = 3;            // Householder updates per token
  NC_STREAMS = 3;
  RELU_LIMIT = 16.0;
  ROWCHUNK = 32;        // rows of an expert matrix per parallel piece

function Grain(n: NativeInt): NativeInt;
begin
  Result := n div (ThreadCount * 4);
  if Result < 1 then Result := 1;
end;

function Sigm(x: Single): Single; inline;
begin
  Result := 1 / (1 + Exp(-x));
end;

function SiluF(x: Single): Single; inline;
begin
  Result := x / (1 + Exp(-x));
end;

function SoftplusF(x: Single): Single; inline;
begin
  if x > 20 then Result := x else Result := Ln(1 + Exp(x));
end;

{ relu(16 tanh(x / 16)) squared }
function ReluClamp2(x: Single): Single; inline;
var
  t: Single;
begin
  t := x * (1 / RELU_LIMIT);
  if t > 15 then t := 1
  else if t < -15 then t := -1
  else
  begin
    t := Exp(2 * t);
    t := (t - 1) / (t + 1);
  end;
  t := t * RELU_LIMIT;
  if t > 0 then Result := t * t else Result := 0;
end;

function MakeLinear(const m: TMatrix): TLinear;
begin
  Result := Default(TLinear);
  AddPart(Result, m);
end;

procedure RmsNorm(dst, src: PSingle; w: PSingle; n: Integer; eps: Single);
var
  i: Integer;
  ss, s: Single;
begin
  ss := DotF32(src, src, n);
  s := 1 / Sqrt(ss / n + eps);
  if w <> nil then
    for i := 0 to n - 1 do dst[i] := src[i] * s * w[i]
  else
    for i := 0 to n - 1 do dst[i] := src[i] * s;
end;

procedure LayerNormRow(dst, src, w, b: PSingle; n: Integer; eps: Single);
var
  i: Integer;
  mean, v, s: Single;
begin
  mean := 0;
  for i := 0 to n - 1 do mean := mean + src[i];
  mean := mean / n;
  v := 0;
  for i := 0 to n - 1 do v := v + Sqr(src[i] - mean);
  s := 1 / Sqrt(v / n + eps);
  for i := 0 to n - 1 do dst[i] := (src[i] - mean) * s * w[i] + b[i];
end;

{ ------------------------------------------------------------------ loading }

constructor TNemoChonk.Create(model: TGGUFModel; ctxLength: Integer);
var
  a: string;
  i: Integer;
  trainCtx: Int64;
  bias: string;
  decay: Double;
begin
  FModel := model;
  a := model.Architecture;
  name := model.GetStr('general.name', 'NemoChonk');
  FDim := model.GetInt(a + '.embedding_length');
  nLayers := model.GetInt(a + '.block_count') - model.GetInt(a + '.nextn_predict_layers', 0);
  FHeads := model.GetInt(a + '.ssm.group_count');
  FConvK := model.GetInt(a + '.ssm.conv_kernel');
  if model.GetInt(a + '.ssm.state_size') <> GDP_D then
    raise Exception.Create('NemoChonk: ssm.state_size must be 128');
  if model.GetInt(a + '.ssm.inner_size') <> GDP_V * FHeads then
    raise Exception.Create('NemoChonk: ssm.inner_size must be 64 * group_count');
  if FConvK <> 4 then raise Exception.Create('NemoChonk: ssm.conv_kernel must be 4');
  if model.GetInt(a + '.hyper_connection.count') <> NC_STREAMS then
    raise Exception.Create('NemoChonk: hyper_connection.count must be 3');
  FChannels := FHeads * (GDP_D + GDP_R * (GDP_D + GDP_V));
  FIdxHeads := model.GetInt(a + '.attention.indexer.head_count');
  FIdxDim := model.GetInt(a + '.attention.indexer.key_length');
  FTopK := model.GetInt(a + '.attention.indexer.top_k');
  if (FTopK <= 0) or (FIdxHeads <= 0) or (FIdxDim <= 0) then
    raise Exception.Create('NemoChonk: indexer parameters missing');
  FLatent := model.GetInt(a + '.moe_latent_size', 0);
  FRmsEps := model.GetFloat(a + '.attention.layer_norm_rms_epsilon', 1e-5);
  FLnEps := model.GetFloat(a + '.attention.layer_norm_epsilon', 1e-5);
  FWeightScale := model.GetFloat(a + '.expert_weights_scale', 1.0);
  FWeightNorm := model.GetInt(a + '.expert_weights_norm', 0) <> 0;
  decay := model.GetFloat(a + '.ssm.decay_min', 0);
  FDecayMin := decay;
  bias := model.GetStr(a + '.router_bias_space', 'score');
  FBiasOnLogits := bias = 'logit';
  if (bias <> 'score') and (bias <> 'logit') then
    raise Exception.Create('NemoChonk: unsupported router_bias_space ' + bias);

  trainCtx := model.GetInt(a + '.context_length', 131072);
  if (ctxLength > 0) and (ctxLength < trainCtx) then FSeqLen := ctxLength
  else FSeqLen := trainCtx;

  FTokEmbd := model.GetMatrix('token_embd.weight');
  FVocab := FTokEmbd.rows;
  if model.HasTensor('output.weight') then FOutput := model.GetLinear('output.weight')
  else FOutput := model.GetLinear('token_embd.weight');
  FHeadRead := model.GetVector('hc_head_read.weight', NC_STREAMS);
  FOutNorm := model.GetVector('output_norm.weight', FDim);

  SetLength(FLayers, nLayers);
  for i := 0 to nLayers - 1 do LoadLayer(i);
  SetLength(FLogits, FVocab);
  nHeadMax := 0;
  nKvHeads := 1;
  for i := 0 to nLayers - 1 do
    if (not FLayers[i].recurrent) and (FLayers[i].nHead > nHeadMax) then nHeadMax := FLayers[i].nHead;
  if nHeadMax = 0 then nHeadMax := FHeads;
  FMax := 0;
  FTrace := GetEnvironmentVariable('QWEN_NC_TRACE') = '1';
  Reset;
end;

procedure TNemoChonk.LoadLayer(i: Integer);
var
  m: TGGUFModel;
  pre, a: string;
  t: TGGUFTensor;
  hk: Integer;
  mq, mk, mv: TMatrix;

  function V(const n: string; cnt: NativeInt): TNcFloats;
  begin
    Result := m.GetVector(pre + n, cnt);
  end;
  procedure Merge(var l: TLinear; const n: string);
  begin
    AddPart(l, m.GetMatrix(pre + n));
  end;

begin
  m := FModel;
  a := m.Architecture;
  pre := Format('blk.%d.', [i]);
  with FLayers[i] do
  begin
    recurrent := m.HasTensor(pre + 'ssm_conv1d.weight');
    attnNorm := V('attn_norm.weight', FDim);
    hcAttnRead := V('hc_attn_read.weight', NC_STREAMS);
    hcAttnWrite := V('hc_attn_write.weight', NC_STREAMS);
    hcAttnMix := V('hc_attn_mix.weight', NC_STREAMS * NC_STREAMS);
    proj := Default(TLinear);
    if recurrent then
    begin
      { q | k | v | output gate | decay input | beta }
      Merge(proj, 'attn_q.weight');
      Merge(proj, 'attn_k.weight');
      Merge(proj, 'attn_v.weight');
      Merge(proj, 'attn_gate.weight');
      Merge(proj, 'ssm_alpha.weight');
      Merge(proj, 'ssm_beta.weight');
      if proj.rows <> FChannels + GDP_V * FHeads + FHeads + FHeads * GDP_R then
        raise Exception.CreateFmt('NemoChonk layer %d: unexpected recurrent projection size %d', [i, proj.rows]);
      wo := m.GetLinear(pre + 'attn_output.weight');
      conv := V('ssm_conv1d.weight', Int64(FConvK) * FChannels);
      if m.HasTensor(pre + 'ssm_dt.bias') then dtBias := V('ssm_dt.bias', FHeads)
      else dtBias := V('ssm_dt.weight', FHeads);
      if m.HasTensor(pre + 'ssm_a.weight') then ssmA := V('ssm_a.weight', FHeads)
      else ssmA := V('ssm_a', FHeads);
      ssmNorm := V('ssm_norm.weight', GDP_V * FHeads);
      SetLength(rec, Int64(FHeads) * GDP_V * GDP_D);
      SetLength(convHist, Int64(FConvK - 1) * FChannels);
    end
    else
    begin
      mq := m.GetMatrix(pre + 'attn_q.weight');
      mk := m.GetMatrix(pre + 'attn_k.weight');
      mv := m.GetMatrix(pre + 'attn_v.weight');
      { one KV head: its width is the head size }
      hk := mk.rows;
      headDim := hk;
      if (mv.rows <> hk) or (mq.rows mod hk <> 0) then
        raise Exception.CreateFmt('NemoChonk layer %d: expected one KV head of %d values', [i, hk]);
      nHead := mq.rows div hk;
      AddPart(proj, mq);
      AddPart(proj, mk);
      AddPart(proj, mv);
      Merge(proj, 'indexer.attn_k.weight');
      Merge(proj, 'indexer.proj.weight');
      if proj.rows <> Int64(nHead) * hk + 2 * hk + FIdxDim + FIdxHeads then
        raise Exception.CreateFmt('NemoChonk layer %d: unexpected attention projection size %d', [i, proj.rows]);
      wo := m.GetLinear(pre + 'attn_output.weight');
      iqB := m.GetLinear(pre + 'indexer.attn_q_b.weight');
      iqNormW := V('indexer.q_norm.weight', FDim);
      iqNormB := V('indexer.q_norm.bias', FDim);
      ikNormW := V('indexer.k_norm.weight', FIdxDim);
      ikNormB := V('indexer.k_norm.bias', FIdxDim);
    end;
    projRows := proj.rows;

    hasFfn := m.HasTensor(pre + 'ffn_norm.weight');
    hasMoe := False;
    if hasFfn then
    begin
      ffnNorm := V('ffn_norm.weight', FDim);
      hcFfnRead := V('hc_ffn_read.weight', NC_STREAMS);
      hcFfnWrite := V('hc_ffn_write.weight', NC_STREAMS);
      hcFfnMix := V('hc_ffn_mix.weight', NC_STREAMS * NC_STREAMS);
      hasMoe := m.HasTensor(pre + 'hc_moe_read.weight');
      if not hasMoe then
      begin
        ffnUp := m.GetLinear(pre + 'ffn_up.weight');
        ffnDown := m.GetLinear(pre + 'ffn_down.weight');
      end
      else
      begin
        hcMoeRead := V('hc_moe_read.weight', NC_STREAMS);
        preExpNorm := V('ffn_pre_exp_norm.weight', FDim);
        route := Default(TLinear);
        Merge(route, 'ffn_gate_inp.weight');
        nExpert := route.rows;
        Merge(route, 'ffn_latent_down.weight');
        if FLatent = 0 then FLatent := route.rows - nExpert;
        if route.rows - nExpert <> FLatent then
          raise Exception.CreateFmt('NemoChonk layer %d: latent size mismatch', [i]);
        expBias := V('exp_probs_b.bias', nExpert);
        latUp := m.GetLinear(pre + 'ffn_latent_up.weight');
        routedNorm := V('ffn_routed_norm.weight', FLatent);
        expUp := m.GetMatrix(pre + 'ffn_up_exps.weight');
        expDown := m.GetMatrix(pre + 'ffn_down_exps.weight');
        t := m.Tensor(pre + 'ffn_up_exps.weight');
        ff := t.dims[1];
        if (expUp.rows <> Int64(ff) * nExpert) or (expDown.rows <> Int64(FLatent) * nExpert) or
           (expUp.cols <> FLatent) or (expDown.cols <> ff) then
          raise Exception.CreateFmt('NemoChonk layer %d: expert tensor shapes do not match', [i]);
        nUsed := m.GetIntAt(a + '.expert_used_count', i);
        shUp := m.GetLinear(pre + 'ffn_up_shexp.weight');
        shDown := m.GetLinear(pre + 'ffn_down_shexp.weight');
      end;
    end;
  end;
end;

procedure TNemoChonk.Reset;
var
  i: Integer;
begin
  FPos := 0;
  for i := 0 to High(FLayers) do
    with FLayers[i] do
    begin
      if Length(rec) > 0 then FillChar(rec[0], Length(rec) * 4, 0);
      if Length(convHist) > 0 then FillChar(convHist[0], Length(convHist) * 4, 0);
    end;
end;

procedure TNemoChonk.Grow(needed: NativeInt);
var
  cap: NativeInt;
  i: Integer;
begin
  if needed <= FCap then Exit;
  cap := FCap * 2;
  if cap < 1024 then cap := 1024;
  while cap < needed do cap := cap * 2;
  if cap > FSeqLen then cap := FSeqLen;
  if cap < needed then cap := needed;
  for i := 0 to High(FLayers) do
    if not FLayers[i].recurrent then
      with FLayers[i] do
      begin
        SetLength(kvK, cap * headDim);
        SetLength(kvV, cap * headDim);
        SetLength(kvI, cap * FIdxDim);
      end;
  FCap := cap;
end;

{ ------------------------------------------------------------------ streams }

{ dst[t] := RMSNorm(sum_s w[s] * stream[t][s]) * norm }
procedure TNemoChonk.ReadStreams(const w, norm: TNcFloats; dst: PSingle; m: Integer);
var
  dim: Integer;
  w0, w1, w2: Single;

  procedure Work(first, limit: NativeInt);
  var
    t: NativeInt;
    e: Integer;
    s0, s1, s2, d: PSingle;
  begin
    for t := first to limit - 1 do
    begin
      s0 := @FStreams[t * NC_STREAMS * dim];
      s1 := s0 + dim;
      s2 := s1 + dim;
      d := dst + t * dim;
      for e := 0 to dim - 1 do d[e] := w0 * s0[e] + w1 * s1[e] + w2 * s2[e];
      RmsNorm(d, d, @norm[0], dim, FRmsEps);
    end;
  end;

begin
  dim := FDim;
  w0 := w[0];
  w1 := w[1];
  w2 := w[2];
  ParallelFor(m, Grain(m), @Work);
end;

{ stream[s'] := sum_s mix[s'][s] * stream[s] + wgt[s'] * upd }
procedure TNemoChonk.WriteStreams(const mix, wgt: TNcFloats; upd: PSingle; m: Integer);
var
  dim: Integer;

  procedure Work(first, limit: NativeInt);
  var
    t: NativeInt;
    e: Integer;
    s0, s1, s2: PSingle;
    a, b, c, u: Single;
  begin
    for t := first to limit - 1 do
    begin
      s0 := @FStreams[t * NC_STREAMS * dim];
      s1 := s0 + dim;
      s2 := s1 + dim;
      for e := 0 to dim - 1 do
      begin
        a := s0[e];
        b := s1[e];
        c := s2[e];
        u := upd[t * dim + e];
        s0[e] := mix[0] * a + mix[1] * b + mix[2] * c + wgt[0] * u;
        s1[e] := mix[3] * a + mix[4] * b + mix[5] * c + wgt[1] * u;
        s2[e] := mix[6] * a + mix[7] * b + mix[8] * c + wgt[2] * u;
      end;
    end;
  end;

begin
  dim := FDim;
  ParallelFor(m, Grain(m), @Work);
end;

{ ------------------------------------------------------------------ recurrent layer }

procedure TNemoChonk.Recurrent(var L: TNcLayer; x, outp: PSingle; m: Integer);
var
  rowW, chan, h, gateOff, alphaOff, betaOff, convK: NativeInt;
  scale: Single;
  P, mixed, ao: PSingle;
  lp: ^TNcLayer;

  procedure Conv(first, limit: NativeInt);
  var
    c, j: NativeInt;
    t: Integer;
    w: PSingle;
    s: Single;
    h0, h1, h2, x0, x1, x2, x3: Single;
  begin
    for c := first to limit - 1 do
    begin
      w := @lp^.conv[c * convK];
      h0 := lp^.convHist[c];
      h1 := lp^.convHist[chan + c];
      h2 := lp^.convHist[2 * chan + c];
      for t := 0 to m - 1 do
      begin
        x0 := h0;
        x1 := h1;
        x2 := h2;
        x3 := P[t * rowW + c];
        s := w[0] * x0 + w[1] * x1 + w[2] * x2 + w[3] * x3;
        mixed[t * chan + c] := SiluF(s);
        h0 := h1;
        h1 := h2;
        h2 := x3;
      end;
      lp^.convHist[c] := h0;
      lp^.convHist[chan + c] := h1;
      lp^.convHist[2 * chan + c] := h2;
    end;
  end;

  procedure Heads(first, limit: NativeInt);
  var
    hd, j, s: NativeInt;
    t: Integer;
    S0: PSingle;
    q, k: array[0..GDP_D - 1] of Single;
    ks: array[0..GDP_R - 1, 0..GDP_D - 1] of Single;
    delta, kv: array[0..GDP_V - 1] of Single;
    v: PSingle;
    g, decay, beta, nq: Single;
    mp: PSingle;

    procedure L2(p: PSingle; dst: PSingle);
    var
      i: Integer;
      sum, sc: Single;
    begin
      sum := DotF32(p, p, GDP_D);
      sum := Sqrt(sum);
      if sum < 1e-6 then sum := 1e-6;
      sc := 1 / sum;
      for i := 0 to GDP_D - 1 do dst[i] := p[i] * sc;
    end;

  begin
    for hd := first to limit - 1 do
    begin
      S0 := @lp^.rec[hd * GDP_V * GDP_D];
      for t := 0 to m - 1 do
      begin
        mp := mixed + t * chan;
        L2(mp + hd * GDP_D, @q[0]);
        for s := 0 to GDP_R - 1 do
          L2(mp + h * GDP_D + (s * h + hd) * GDP_D, @ks[s][0]);
        g := SoftplusF(P[t * rowW + alphaOff + hd] + lp^.dtBias[hd]) * lp^.ssmA[hd];
        if FDecayMin < 0 then g := Max(FDecayMin, Min(g, 0));
        decay := Exp(g);
        for j := 0 to GDP_V * GDP_D - 1 do S0[j] := S0[j] * decay;
        for s := 0 to GDP_R - 1 do
        begin
          v := mp + h * GDP_D * (1 + GDP_R) + (s * h + hd) * GDP_V;
          beta := Sigm(P[t * rowW + betaOff + s * h + hd]);
          for j := 0 to GDP_V - 1 do
          begin
            kv[j] := DotF32(S0 + j * GDP_D, @ks[s][0], GDP_D);
            delta[j] := (v[j] - kv[j]) * beta;
          end;
          for j := 0 to GDP_V - 1 do Axpy(S0 + j * GDP_D, @ks[s][0], delta[j], GDP_D);
        end;
        for j := 0 to GDP_V - 1 do
          ao[t * (GDP_V * h) + hd * GDP_V + j] := DotF32(S0 + j * GDP_D, @q[0], GDP_D) * scale;
      end;
    end;
  end;

  procedure Gate(first, limit: NativeInt);
  var
    t, hd: NativeInt;
    j: Integer;
    o: PSingle;
    gt: PSingle;
  begin
    for t := first to limit - 1 do
    begin
      gt := P + t * rowW + gateOff;
      for hd := 0 to h - 1 do
      begin
        o := ao + t * (GDP_V * h) + hd * GDP_V;
        for j := 0 to GDP_V - 1 do o[j] := o[j] * SiluF(gt[hd * GDP_V + j]);
        RmsNorm(o, o, nil, GDP_V, FRmsEps);
        for j := 0 to GDP_V - 1 do o[j] := o[j] * lp^.ssmNorm[hd * GDP_V + j];
      end;
    end;
  end;

begin
  lp := @L;
  h := FHeads;
  chan := FChannels;
  rowW := L.projRows;
  convK := FConvK;
  gateOff := chan;
  alphaOff := gateOff + GDP_V * h;
  betaOff := alphaOff + h;
  scale := 1 / Sqrt(GDP_D);
  P := @FProj[0];
  mixed := @FMixed[0];
  ao := @FAttnOut[0];

  PrepareBatch(FBIn, x, m, FDim);
  MatMul(L.proj, FBIn, P, rowW);
  ParallelFor(chan, Grain(chan), @Conv);
  ParallelFor(h, 1, @Heads);
  ParallelFor(m, Grain(m), @Gate);
  PrepareBatch(FBIn2, ao, m, GDP_V * h);
  MatMul(L.wo, FBIn2, outp, FDim);
end;

{ ------------------------------------------------------------------ attention layer }

procedure TNemoChonk.Attention(var L: TNcLayer; x, outp: PSingle; m: Integer);
var
  R, nh, hd, qOff, kOff, vOff, ikOff, ipOff, ctxW: NativeInt;
  P, ctx, iq: PSingle;
  pos0: NativeInt;
  lp: ^TNcLayer;
  needIdx: Boolean;
  attnScale, idxScale: Single;
  xq: TNcFloats;

  procedure Store(first, limit: NativeInt);
  var
    t: NativeInt;
  begin
    for t := first to limit - 1 do
    begin
      Move(P[t * R + kOff], lp^.kvK[(pos0 + t) * hd], hd * 4);
      Move(P[t * R + vOff], lp^.kvV[(pos0 + t) * hd], hd * 4);
      LayerNormRow(@lp^.kvI[(pos0 + t) * FIdxDim], P + t * R + ikOff, @lp^.ikNormW[0], @lp^.ikNormB[0],
        FIdxDim, FLnEps);
    end;
  end;

  procedure QNorm(first, limit: NativeInt);
  var
    t: NativeInt;
  begin
    for t := first to limit - 1 do
      LayerNormRow(@xq[t * FDim], x + t * FDim, @lp^.iqNormW[0], @lp^.iqNormB[0], FDim, FLnEps);
  end;

  { attention of token t over the keys it may see }
  procedure One(t: NativeInt);
  var
    P0, nk, ns, i, s, ih: NativeInt;
    sel: array of Integer;
    sc: array of Single;
    hp: array of Integer;          // min-heap of positions by score
    hv: array of Single;
    cnt: NativeInt;
    wgt: PSingle;
    qi: PSingle;
    acc, d: Single;

    procedure HeapUp(c: NativeInt);
    var
      pr: NativeInt;
      tv: Single;
      ti: Integer;
    begin
      while c > 0 do
      begin
        pr := (c - 1) div 2;
        if hv[pr] <= hv[c] then Break;
        tv := hv[pr]; hv[pr] := hv[c]; hv[c] := tv;
        ti := hp[pr]; hp[pr] := hp[c]; hp[c] := ti;
        c := pr;
      end;
    end;

    procedure HeapDown(c: NativeInt);
    var
      l, r, sm: NativeInt;
      tv: Single;
      ti: Integer;
    begin
      while True do
      begin
        l := 2 * c + 1;
        r := l + 1;
        sm := c;
        if (l < cnt) and (hv[l] < hv[sm]) then sm := l;
        if (r < cnt) and (hv[r] < hv[sm]) then sm := r;
        if sm = c then Break;
        tv := hv[sm]; hv[sm] := hv[c]; hv[c] := tv;
        ti := hp[sm]; hp[sm] := hp[c]; hp[c] := ti;
        c := sm;
      end;
    end;

    procedure ScoreKeys(first, limit: NativeInt);
    var
      s2, ih2: NativeInt;
      a2, d2: Single;
    begin
      for s2 := first to limit - 1 do
      begin
        a2 := 0;
        for ih2 := 0 to FIdxHeads - 1 do
        begin
          d2 := DotF32(qi + ih2 * FIdxDim, @lp^.kvI[s2 * FIdxDim], FIdxDim);
          if d2 > 0 then a2 := a2 + wgt[ih2] * idxScale * d2;
        end;
        sc[s2] := a2;
      end;
    end;

    procedure HeadWork(first, limit: NativeInt);
    var
      hq, j: NativeInt;
      sc2: array of Single;
      q: PSingle;
      mx, sum: Single;
      o: PSingle;
    begin
      SetLength(sc2, ns);
      for hq := first to limit - 1 do
      begin
        q := P + t * R + qOff + hq * hd;
        mx := -1e30;
        for j := 0 to ns - 1 do
        begin
          sc2[j] := DotF32(q, @lp^.kvK[Int64(sel[j]) * hd], hd) * attnScale;
          if sc2[j] > mx then mx := sc2[j];
        end;
        sum := 0;
        for j := 0 to ns - 1 do
        begin
          sc2[j] := Exp(sc2[j] - mx);
          sum := sum + sc2[j];
        end;
        o := ctx + t * ctxW + hq * hd;
        FillChar(o^, hd * 4, 0);
        for j := 0 to ns - 1 do Axpy(o, @lp^.kvV[Int64(sel[j]) * hd], sc2[j] / sum, hd);
      end;
    end;

  begin
    P0 := pos0 + t;
    nk := P0 + 1;
    if nk <= FTopK then
    begin
      ns := nk;
      SetLength(sel, ns);
      for i := 0 to ns - 1 do sel[i] := i;
    end
    else
    begin
      { lightning indexer: sum over heads of w_h * relu(q_h . k_s), keep the best FTopK }
      SetLength(sc, nk);
      SetLength(hp, FTopK);
      SetLength(hv, FTopK);
      cnt := 0;
      wgt := P + t * R + ipOff;
      qi := iq + t * (FIdxHeads * FIdxDim);
      if m = 1 then ParallelFor(nk, 2048, @ScoreKeys)
      else ScoreKeys(0, nk);
      for s := 0 to nk - 1 do
      begin
        acc := sc[s];
        if cnt < FTopK then
        begin
          hv[cnt] := acc;
          hp[cnt] := s;
          Inc(cnt);
          HeapUp(cnt - 1);
        end
        else if acc > hv[0] then
        begin
          hv[0] := acc;
          hp[0] := s;
          HeapDown(0);
        end;
      end;
      ns := cnt;
      SetLength(sel, ns);
      for i := 0 to ns - 1 do sel[i] := hp[i];
    end;
    if m = 1 then ParallelFor(nh, 1, @HeadWork)
    else HeadWork(0, nh);
  end;

  procedure Tokens(first, limit: NativeInt);
  var
    t: NativeInt;
  begin
    for t := first to limit - 1 do One(t);
  end;

begin
  lp := @L;
  nh := L.nHead;
  hd := L.headDim;
  R := L.projRows;
  qOff := 0;
  kOff := nh * hd;
  vOff := kOff + hd;
  ikOff := vOff + hd;
  ipOff := ikOff + FIdxDim;
  ctxW := nh * hd;
  pos0 := FPos;
  attnScale := 1 / Sqrt(hd);
  idxScale := 1 / Sqrt(Single(FIdxDim) * FIdxHeads);
  P := @FProj[0];
  ctx := @FAttnOut[0];
  needIdx := pos0 + m > FTopK;
  iq := nil;

  PrepareBatch(FBIn, x, m, FDim);
  MatMul(L.proj, FBIn, P, R);
  ParallelFor(m, Grain(m), @Store);
  if needIdx then
  begin
    SetLength(xq, m * FDim);
    ParallelFor(m, Grain(m), @QNorm);
    PrepareBatch(FBIn2, @xq[0], m, FDim);
    MatMul(L.iqB, FBIn2, @FBig[0], FIdxHeads * FIdxDim);
    iq := @FBig[0];
  end;
  if m > 1 then ParallelFor(m, 1, @Tokens)
  else One(0);
  PrepareBatch(FBIn2, ctx, m, ctxW);
  MatMul(L.wo, FBIn2, outp, FDim);
end;

{ ------------------------------------------------------------------ feed-forward }

procedure TNemoChonk.DenseFfn(var L: TNcLayer; x, outp: PSingle; m: Integer);
var
  ffw: NativeInt;
  mid: PSingle;

  procedure Act(first, limit: NativeInt);
  var
    i: NativeInt;
  begin
    for i := first * ffw to limit * ffw - 1 do mid[i] := ReluClamp2(mid[i]);
  end;

begin
  ffw := L.ffnUp.rows;
  mid := @FBig[0];
  PrepareBatch(FBIn, x, m, FDim);
  MatMul(L.ffnUp, FBIn, mid, ffw);
  ParallelFor(m, Grain(m), @Act);
  PrepareBatch(FBIn2, mid, m, ffw);
  MatMul(L.ffnDown, FBIn2, outp, FDim);
end;

procedure TNemoChonk.Moe(var L: TNcLayer; x, routed, outp: PSingle; m: Integer);
var
  nE, lat, nK, ff, stride: NativeInt;
  pr: PSingle;
  ids: array of Integer;
  wts: TNcFloats;
  active: array of Integer;
  acc, sh: TNcFloats;
  lp: ^TNcLayer;
  i, t, j, e, upChunks, downChunks: NativeInt;
  jobs: array of TVkNcJob;
  gpuDone: Boolean;

  procedure Route(first, limit: NativeInt);
  var
    tk, kk, c, best: NativeInt;
    lg: PSingle;
    sel: array of Single;
    prob: array of Single;
    taken: array of Boolean;
    sum, bv: Single;
  begin
    SetLength(sel, nE);
    SetLength(prob, nE);
    SetLength(taken, nE);
    for tk := first to limit - 1 do
    begin
      lg := pr + tk * stride;
      for c := 0 to nE - 1 do
      begin
        prob[c] := Sigm(lg[c]);
        if FBiasOnLogits then sel[c] := lg[c] + lp^.expBias[c]
        else sel[c] := prob[c] + lp^.expBias[c];
        taken[c] := False;
      end;
      sum := 0;
      for kk := 0 to nK - 1 do
      begin
        best := -1;
        bv := -3.4e38;
        for c := 0 to nE - 1 do
          if (not taken[c]) and (sel[c] > bv) then
          begin
            bv := sel[c];
            best := c;
          end;
        taken[best] := True;
        ids[tk * nK + kk] := best;
        wts[tk * nK + kk] := prob[best];
        sum := sum + prob[best];
      end;
      if FWeightNorm then
      begin
        if sum < 6.103515625e-5 then sum := 6.103515625e-5;
        for kk := 0 to nK - 1 do wts[tk * nK + kk] := wts[tk * nK + kk] / sum;
      end;
      if (FWeightScale <> 0) and (FWeightScale <> 1) then
        for kk := 0 to nK - 1 do wts[tk * nK + kk] := wts[tk * nK + kk] * FWeightScale;
    end;
  end;

  { the four steps of the experts; the matrix products are cut into row ranges so that a
    single token (ten experts) still keeps every thread busy. MulRows never offloads. }
  procedure QuantIn(first, limit: NativeInt);
  var
    a: NativeInt;
  begin
    for a := first to limit - 1 do
      with FExp[active[a]] do PrepareBatch(bIn, @xin[0], cnt, lat);
  end;

  procedure QuantMid(first, limit: NativeInt);
  var
    a, q: NativeInt;
  begin
    for a := first to limit - 1 do
      with FExp[active[a]] do
      begin
        for q := 0 to cnt * ff - 1 do mid[q] := ReluClamp2(mid[q]);
        PrepareBatch(bMid, @mid[0], cnt, ff);
      end;
  end;

  procedure UpRows(first, limit: NativeInt);
  var
    jb, a, r0, r1: NativeInt;
    eid: Integer;
  begin
    for jb := first to limit - 1 do
    begin
      a := jb div upChunks;
      r0 := (jb mod upChunks) * ROWCHUNK;
      r1 := Min(r0 + ROWCHUNK, ff);
      eid := active[a];
      MulRows(SubRows(lp^.expUp, Int64(eid) * ff, ff), FExp[eid].bIn, FExp[eid].yUp, r0, r1);
    end;
  end;

  procedure DownRows(first, limit: NativeInt);
  var
    jb, a, r0, r1: NativeInt;
    eid: Integer;
  begin
    for jb := first to limit - 1 do
    begin
      a := jb div downChunks;
      r0 := (jb mod downChunks) * ROWCHUNK;
      r1 := Min(r0 + ROWCHUNK, lat);
      eid := active[a];
      MulRows(SubRows(lp^.expDown, Int64(eid) * lat, lat), FExp[eid].bMid, FExp[eid].yDown, r0, r1);
    end;
  end;

  procedure Normalize(first, limit: NativeInt);
  var
    tk: NativeInt;
  begin
    for tk := first to limit - 1 do
      RmsNorm(@acc[tk * lat], @acc[tk * lat], @lp^.routedNorm[0], lat, FRmsEps);
  end;

  procedure ActShared(first, limit: NativeInt);
  var
    q: NativeInt;
    mid: PSingle;
  begin
    mid := @FBig[0];
    for q := first * ff to limit * ff - 1 do mid[q] := ReluClamp2(mid[q]);
  end;

begin
  lp := @L;
  nE := L.nExpert;
  lat := FLatent;
  nK := L.nUsed;
  ff := L.ff;
  stride := nE + lat;
  pr := @FBig2[0];

  { router logits and latent input from the same normalized read }
  PrepareBatch(FBIn, routed, m, FDim);
  MatMul(L.route, FBIn, pr, stride);

  SetLength(ids, m * nK);
  SetLength(wts, m * nK);
  ParallelFor(m, Grain(m), @Route);

  { group tokens by expert }
  if Length(FExp) < nE then SetLength(FExp, nE);
  for e := 0 to nE - 1 do FExp[e].cnt := 0;
  SetLength(active, 0);
  for t := 0 to m - 1 do
    for j := 0 to nK - 1 do
    begin
      e := ids[t * nK + j];
      if FExp[e].cnt = 0 then
      begin
        SetLength(active, Length(active) + 1);
        active[High(active)] := e;
      end;
      if Length(FExp[e].toks) <= FExp[e].cnt then
      begin
        SetLength(FExp[e].toks, FExp[e].cnt + 16 + FExp[e].cnt div 2);
        SetLength(FExp[e].wts, Length(FExp[e].toks));
      end;
      FExp[e].toks[FExp[e].cnt] := t;
      FExp[e].wts[FExp[e].cnt] := wts[t * nK + j];
      Inc(FExp[e].cnt);
    end;
  gpuDone := False;
  if FGpuExp and (m >= FGpuMin) and (m <= VkNcMaxTokens) then
  begin
    SetLength(jobs, Length(active));
    for i := 0 to High(active) do
    begin
      e := active[i];
      jobs[i].upData := lp^.expUp.data + Int64(e) * ff * lp^.expUp.rowBytes;
      jobs[i].downData := lp^.expDown.data + Int64(e) * lat * lp^.expDown.rowBytes;
      jobs[i].cnt := FExp[e].cnt;
      jobs[i].toks := PInteger(@FExp[e].toks[0]);
      jobs[i].wts := PSingle(@FExp[e].wts[0]);
    end;
    SetLength(acc, m * lat);
    gpuDone := VkNcRun(lp^.expUp.qtype, lp^.expDown.qtype, @jobs[0], Length(jobs), m, pr + nE, stride, @acc[0]);
    if gpuDone and not FGpuNote then
    begin
      FGpuNote := True;
      WriteLn(StdErr, Format('NemoChonk: routed experts of %d tokens ran on the GPU', [m]));
    end;
  end;
  if not gpuDone then
  begin
  for i := 0 to High(active) do
    with FExp[active[i]] do
    begin
      if Length(xin) < cnt * lat then SetLength(xin, cnt * lat + lat * 8);
      if Length(res) < cnt * lat then SetLength(res, cnt * lat + lat * 8);
      if Length(mid) < cnt * ff then SetLength(mid, cnt * ff + ff * 8);
      for t := 0 to cnt - 1 do Move(pr[toks[t] * stride + nE], xin[t * lat], lat * 4);
      ReserveBatch(bIn, cnt, lat);
      ReserveBatch(bMid, cnt, ff);
    end;
  upChunks := (ff + ROWCHUNK - 1) div ROWCHUNK;
  downChunks := (lat + ROWCHUNK - 1) div ROWCHUNK;
  for i := 0 to High(active) do
    with FExp[active[i]] do
    begin
      SetLength(yUp, cnt);
      SetLength(yDown, cnt);
      for t := 0 to cnt - 1 do
      begin
        yUp[t] := @mid[t * ff];
        yDown[t] := @res[t * lat];
      end;
    end;
  ParallelFor(Length(active), 1, @QuantIn);
  ParallelFor(Length(active) * upChunks, 1, @UpRows);
  ParallelFor(Length(active), 1, @QuantMid);
  ParallelFor(Length(active) * downChunks, 1, @DownRows);

  SetLength(acc, m * lat);
  FillChar(acc[0], Length(acc) * 4, 0);
  for i := 0 to High(active) do
    with FExp[active[i]] do
      for t := 0 to cnt - 1 do Axpy(@acc[toks[t] * lat], @res[t * lat], wts[t], lat);
  end;
  ParallelFor(m, Grain(m), @Normalize);

  { shared expert on the post-mixer read }
  PrepareBatch(FBIn, x, m, FDim);
  MatMul(L.shUp, FBIn, @FBig[0], L.shUp.rows);
  ff := L.shUp.rows;
  ParallelFor(m, Grain(m), @ActShared);
  PrepareBatch(FBIn2, @FBig[0], m, ff);
  MatMul(L.shDown, FBIn2, outp, FDim);

  PrepareBatch(FBIn, @acc[0], m, lat);
  SetLength(sh, m * FDim);
  MatMul(L.latUp, FBIn, @sh[0], FDim);
  for i := 0 to m * FDim - 1 do outp[i] := outp[i] + sh[i];
end;

procedure TNemoChonk.TraceBuf(il: Integer; const what: string; p: PSingle; n: NativeInt);
var
  i: NativeInt;
  s: Double;
begin
  s := 0;
  for i := 0 to n - 1 do s := s + Abs(p[i]);
  WriteLn(StdErr, Format('  [nc] layer %d %s: sum|x| = %.6f', [il, what, s]));
end;

procedure TNemoChonk.Trace(il: Integer; const what: string; m: Integer);
begin
  TraceBuf(il, 'streams ' + what, @FStreams[0], Int64(m) * NC_STREAMS * FDim);
end;

{ ------------------------------------------------------------------ forward }

procedure TNemoChonk.Run(tokens: PLongInt; m: Integer; wantLogits: Boolean);
var
  t, s, il: Integer;
  emb: TNcFloats;
  dim, widest: NativeInt;
  L: ^TNcLayer;
  maxProj, maxFf, maxE: NativeInt;
begin
  dim := FDim;
  if m > FMax then
  begin
    maxProj := 0;
    maxFf := 0;
    maxE := 0;
    for il := 0 to High(FLayers) do
      with FLayers[il] do
      begin
        if projRows > maxProj then maxProj := projRows;
        if hasFfn then
        begin
          if not hasMoe then
          begin
            if ffnUp.rows > maxFf then maxFf := ffnUp.rows;
          end
          else
          begin
            if shUp.rows > maxFf then maxFf := shUp.rows;
            if nExpert + FLatent > maxE then maxE := nExpert + FLatent;
          end;
        end;
      end;
    SetLength(FStreams, Int64(m) * NC_STREAMS * dim);
    SetLength(FCur, Int64(m) * dim);
    SetLength(FShort, Int64(m) * dim);
    SetLength(FUpd, Int64(m) * dim);
    SetLength(FProj, Int64(m) * maxProj);
    SetLength(FMixed, Int64(m) * FChannels);
    widest := GDP_V * FHeads;
    for il := 0 to High(FLayers) do
      if (not FLayers[il].recurrent) and (FLayers[il].nHead * FLayers[il].headDim > widest) then
        widest := FLayers[il].nHead * FLayers[il].headDim;
    SetLength(FAttnOut, Int64(m) * widest);
    { FBig: dense / shared expert activations, indexer queries }
    if maxFf < FIdxHeads * FIdxDim then maxFf := FIdxHeads * FIdxDim;
    SetLength(FBig, Int64(m) * maxFf);
    SetLength(FBig2, Int64(m) * maxE);
    FMax := m;
  end;
  if FPos + m > FSeqLen then
    raise Exception.CreateFmt('NemoChonk: context of %d tokens is full', [FSeqLen]);
  Grow(FPos + m);

  SetLength(emb, dim);
  for t := 0 to m - 1 do
  begin
    if (tokens[t] < 0) or (tokens[t] >= FVocab) then
      raise Exception.CreateFmt('NemoChonk: token id %d out of range', [tokens[t]]);
    RowToFloat(FTokEmbd, tokens[t], @emb[0]);
    for s := 0 to NC_STREAMS - 1 do
      Move(emb[0], FStreams[(Int64(t) * NC_STREAMS + s) * dim], dim * 4);
  end;

  for il := 0 to High(FLayers) do
  begin
    L := @FLayers[il];
    if FTrace then Trace(il, 'in', m);
    ReadStreams(L^.hcAttnRead, L^.attnNorm, @FCur[0], m);
    if L^.hasMoe then ReadStreams(L^.hcMoeRead, L^.preExpNorm, @FShort[0], m);
    if L^.recurrent then Recurrent(L^, @FCur[0], @FUpd[0], m)
    else Attention(L^, @FCur[0], @FUpd[0], m);
    if FTrace then TraceBuf(il, 'mixer out', @FUpd[0], m * FDim);
    WriteStreams(L^.hcAttnMix, L^.hcAttnWrite, @FUpd[0], m);
    if L^.hasFfn then
    begin
      ReadStreams(L^.hcFfnRead, L^.ffnNorm, @FCur[0], m);
      if L^.hasMoe then Moe(L^, @FCur[0], @FShort[0], @FUpd[0], m)
      else DenseFfn(L^, @FCur[0], @FUpd[0], m);
      if FTrace then TraceBuf(il, 'ffn out', @FUpd[0], m * FDim);
      WriteStreams(L^.hcFfnMix, L^.hcFfnWrite, @FUpd[0], m);
    end;
  end;
  Inc(FPos, m);

  if wantLogits then
  begin
    { head: read of the last token only }
    Move(FStreams[Int64(m - 1) * NC_STREAMS * dim], FStreams[0], NC_STREAMS * dim * 4);
    ReadStreams(FHeadRead, FOutNorm, @FCur[0], 1);
    PrepareBatch(FBIn, @FCur[0], 1, dim);
    MatMul(FOutput, FBIn, @FLogits[0], FVocab);
  end;
end;

function TNemoChonk.GpuExpertsInit(out msg: string): Boolean;
var
  i, ff, nK, lat: Integer;
begin
  Result := False;
  msg := '';
  FGpuExp := False;
  if GetEnvironmentVariable('QWEN_NC_GPU') = '0' then begin msg := 'disabled by QWEN_NC_GPU=0'; Exit; end;
  if not VkActive then begin msg := 'Vulkan is not active'; Exit; end;
  ff := 0; nK := 0;
  for i := 0 to High(FLayers) do
    if FLayers[i].hasMoe then
    begin
      if (VkNcCodec(FLayers[i].expUp.qtype) < 0) or (VkNcCodec(FLayers[i].expDown.qtype) < 0) then
      begin
        msg := Format('layer %d uses %s / %s experts, which the shader does not decode',
          [i + 1, TypeName(FLayers[i].expUp.qtype), TypeName(FLayers[i].expDown.qtype)]);
        Exit;
      end;
      ff := FLayers[i].ff;
      nK := FLayers[i].nUsed;
    end;
  if ff = 0 then begin msg := 'no expert layers'; Exit; end;
  lat := FLatent;
  FGpuMin := StrToIntDef(GetEnvironmentVariable('QWEN_NC_GPU_MIN'), 128);
  if not VkNcInit(4096, lat, ff, nK, msg) then Exit;
  FGpuExp := True;
  msg := msg + Format('; used from %d tokens per chunk', [FGpuMin]);
  Result := True;
end;

function TNemoChonk.Eval(tokens: PLongInt; n: Integer): PSingle;
var
  done, m, cap: Integer;
begin
  cap := NemoBatch;
  if cap < 1 then cap := 1;
  if FGpuExp then
  begin
    if cap > VkNcMaxTokens then cap := VkNcMaxTokens;
  end
  else if cap > 1024 then cap := 1024;
  done := 0;
  while done < n do
  begin
    m := n - done;
    if m > cap then m := cap;
    Run(tokens + done, m, done + m >= n);
    Inc(done, m);
  end;
  Result := @FLogits[0];
end;

end.
