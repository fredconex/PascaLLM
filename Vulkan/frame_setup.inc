function TTransformer.GpuFrameInit(out msg: string): Boolean;
var
  l, i: Integer;
  wide, rank, loRows, convDim, row, abRow, kd, vd, nk, nv: NativeInt;
  total, total0: NativeInt;
  tmp: TSingleArray;
  mats: Integer;
  lastBad: string;
  nAttn, nAttnOn, lidx: Integer;
  attnWanted: Boolean;
  nqA, nkA, inqA, ctxA, maxCap, kvLayerWords, ropeOff: NativeInt;
  ta: TIntArray;
  attnMsg: string;
  ropeTab: TSingleArray;

  function Reg(const lin: TLinear; out hs: TIntArray): Boolean;
  var
    j: Integer;
  begin
    SetLength(hs, Length(lin.parts));
    Result := Length(lin.parts) > 0;
    for j := 0 to High(lin.parts) do
    begin
      hs[j] := VkFrameMat(lin.parts[j].data, lin.parts[j].qtype, lin.parts[j].cols,
        lin.parts[j].rows, lin.parts[j].rowBytes);
      if hs[j] < 0 then
      begin
        Result := False;
        lastBad := Format('%s %dx%d', [TypeName(lin.parts[j].qtype), lin.parts[j].rows, lin.parts[j].cols]);
      end
      else Inc(mats);
    end;
  end;

begin
  if FNemo <> nil then
  begin
    msg := 'NemoChonk layers run on the CPU; the dense matrices are offloaded matrix by matrix';
    Exit(False);
  end;
  Result := False;
  FFrameOn := False;
  msg := '';
  mats := 0;
  if (p.arch=archQwen3) and VkActive then Exit(DenseInit(msg));
  if (p.arch <> archQwen4) or not VkActive then
  begin
    msg := 'whole-layer Vulkan requires supported dense Qwen3 or Qwen4';
    Exit;
  end;
  kd := p.gdn_k_dim;
  vd := p.gdn_v_dim;
  nk := p.gdn_k_heads;
  nv := p.gdn_v_heads;
  wide := p.hc * p.dim;
  convDim := 2 * kd * nk + vd * nv;
  row := convDim + vd * nv;
  abRow := 2 * nv;
  rank := 0;
  loRows := 0;
  if (kd > 256) or (vd > 256) or (p.hc > 8) or (p.dim mod 4 <> 0) or (p.gdn_conv < 2) then
  begin
    msg := 'unsupported layer shapes';
    Exit;
  end;
  for l := 0 to High(FLayers) do
    with FLayers[l] do
    begin
      if not (hcAttn.hasInject and hcFfn.hasInject) or (hcAttn.up.cols mod 4 <> 0) then
      begin
        msg := 'unsupported mixer';
        Exit;
      end;
      rank := Max(rank, Max(hcAttn.up.cols, hcFfn.up.cols));
      loRows := Max(loRows, Max(hcAttn.down.rows, hcFfn.down.rows));
      if recurrent and ((qkvz.rows <> row) or (ba.rows <> abRow) or (out_.cols <> nv * vd) or
        (out_.rows <> p.dim)) then
      begin
        msg := 'unexpected linear attention shapes';
        Exit;
      end;
    end;
  with FGp do
  begin
    oX := 0;
    oXN := oX + wide;
    oLO := oXN + wide;
    oLP := oLO + Al4(loRows);
    oGATE := oLP + Al4(rank);
    oMIX := oGATE + wide;
    oINJ1 := oMIX + Al4(p.dim);
    oINJ2 := oINJ1 + 8;
    oBLK := oINJ2 + 8;
    oQKVZ := oBLK + Al4(p.dim);
    oAB := oQKVZ + Al4(row);
    oCONV := oAB + Al4(abRow);
    oOV := oCONV + Al4(convDim);
    total := oOV + Al4(nv * vd);
    recLen := nv * kd * vd;
    convLen := (p.gdn_conv - 1) * convDim;
  end;
  { sparse attention with the keys and values on the device }
  attnWanted := (FKvWant > 0) and (p.arch = archQwen4) and (p.head_dim <= 256) and (p.head_dim mod 8 = 0) and
    (p.rope_dim mod 2 = 0) and (p.rope_dim <= p.head_dim) and (p.rope_dim <= p.idx_dim) and
    (p.idx_dim <= 256) and (p.idx_dim mod 4 = 0) and (p.idx_heads >= 1) and (p.idx_heads <= 8) and
    (p.idx_heads * p.idx_dim <= 1024) and (p.n_kv_heads >= 1) and (p.n_heads mod p.n_kv_heads = 0) and
    (p.idx_budget div p.idx_pool >= 1) and ((p.idx_budget div p.idx_pool + 1) * p.idx_pool <= 2560) and
    (p.rope_dim >= 2);
  nqA := p.n_heads * p.head_dim * 2;
  nkA := p.n_kv_heads * p.head_dim;
  inqA := p.idx_heads * p.idx_dim;
  ctxA := p.n_heads * p.head_dim;
  nAttn := 0;
  for l := 0 to High(FLayers) do
    if not FLayers[l].recurrent then Inc(nAttn);
  if nAttn = 0 then attnWanted := False;
  attnMsg := '';
  if attnWanted then
  begin
    { one buffer holds all the layers: keep it under 2 GB }
    maxCap := (Int64(2000) * 1048576) div (nAttn * nkA * 4);
    FKvCap := Min(Min(FKvWant, p.seq_len), maxCap);
    attnWanted := FKvCap >= 256;
  end
  else if FKvWant > 0 then attnMsg := 'the attention layers have a shape the device kernels do not cover';
  if attnWanted then
    with FGp do
    begin
      oQ := total;
      oK := oQ + Al4(nqA);
      oV := oK + Al4(nkA);
      oIQ := oV + Al4(nkA);
      oIK := oIQ + Al4(inqA);
      oCTX := oIK + Al4(p.idx_dim);
      total := oCTX + Al4(ctxA);
    end;
  { prompt batches: the same regions, FBCap tokens of each, laid out after the single-token ones }
  FBatchOn := False;
  FBCap := Min(MAX_BATCH, 4096);
  total0 := total;
  FLoStride := loRows;
  FLpStride := rank;
  repeat                                   // the batch follows -b as far as 1.4 GB of buffers allow
    total := total0;
    with FBp do
    begin
      oX := Al4(total);
      oXN := oX + FBCap * wide;
      oLO := oXN + FBCap * wide;
      oLP := oLO + Al4(FBCap * loRows);
      oGATE := oLP + Al4(FBCap * rank);
      oMIX := oGATE + FBCap * wide;
      oINJ1 := oMIX + Al4(FBCap * p.dim);
      oINJ2 := oINJ1 + Al4(FBCap * 8);
      oBLK := oINJ2 + Al4(FBCap * 8);
      oQKVZ := oBLK + Al4(FBCap * p.dim);
      oAB := oQKVZ + Al4(FBCap * row);
      oCONV := oAB + Al4(FBCap * abRow);
      oOV := oCONV + Al4(FBCap * convDim);
      total := oOV + Al4(FBCap * nv * vd);
      recLen := FGp.recLen;
      convLen := FGp.convLen;
    end;
    if attnWanted then
    begin
      FMaxGroups := FKvCap div p.idx_pool + 1;
      FScoreRows := Max(1, Min(FBCap, (Int64(8) shl 20) div FMaxGroups));
      with FBp do
      begin
        oQ := total;
        oK := oQ + Al4(FBCap * nqA);
        oV := oK + Al4(FBCap * nkA);
        oIQ := oV + Al4(FBCap * nkA);
        oIK := oIQ + Al4(FBCap * inqA);
        oCTX := oIK + Al4(FBCap * p.idx_dim);
        oSEL := oCTX + Al4(FBCap * ctxA);
        oSCORE := oSEL + Al4(FBCap * (p.idx_budget div p.idx_pool));
        total := oSCORE + Al4(FScoreRows * FMaxGroups);
      end;
      FGp.oSEL := FBp.oSEL;
      FGp.oSCORE := FBp.oSCORE;
    end;
    if (Int64(total) * 4 > Int64(1400) * 1048576) and (FBCap > 256) then
      FBCap := FBCap div 2
    else
      Break;
  until False;
  if attnWanted and VkSplit then
  begin
    FGp.oSplit:=total;
    Inc(total,8*p.n_heads*(p.head_dim+2));
  end;
  if not VkFrameStart(total, FBCap * (wide + 2 * p.dim) + 4096) then
  begin
    msg := 'could not set up the device buffers';
    Exit;
  end;
  if attnWanted then
  begin
    kvLayerWords := FKvCap * nkA;               // keys and values as FP16, two per word
    if not VkFrameKvInit(Int64(nAttn) * kvLayerWords * 4) then
    begin
      attnWanted := False;
      attnMsg := 'no room on the device for the keys and values';
    end
    else
    begin
      ropeTab := FRope;                   // the CPU table keeps its own size
      FRope := nil;
      FillRope(0, FKvCap);
      ropeOff := VkFrameParams(@FRope[0], FKvCap * p.rope_dim);
      FRopeOff := ropeOff;
      FRope := ropeTab;
    end;
  end;
  VkPrepareBatchPipes;
  nAttnOn := 0;
  lidx := 0;
  if not attnWanted then kvLayerWords := 0;
  SetLength(FGp.layers, Length(FLayers));
  SetLength(tmp, 2 * nv + vd);
  for l := 0 to High(FLayers) do
  begin
    with FLayers[l], FGp.layers[l] do
    begin
      if not (Reg(hcAttn.down, hAD) and Reg(hcAttn.up, hAU) and Reg(hcFfn.down, hFD) and
        Reg(hcFfn.up, hFU)) then
      begin
        msg := Format('layer %d: a mixer matrix (%s) does not fit on the device', [l, lastBad]);
        Exit;
      end;
      { The shared router follows the expert rows without padding. The two
        output ranges reuse dead mixer scratch only after FFN mixing. }
      routerReady:=VkBatchRouter and (p.dim mod 32=0) and (p.n_experts>0)
        and (p.n_experts+1<=p.dim) and (p.n_experts_used in [1..8])
        and (p.n_experts_used<=p.n_experts)
        and (Int64(p.n_layers)*(p.n_experts+1)*p.dim<=24*1024*1024)
        and (Length(router.parts)=1) and (router.parts[0].qtype=GT_F32)
        and (router.parts[0].rows=p.n_experts) and (router.parts[0].cols=p.dim)
        and (Length(shRouter.parts)=1) and (shRouter.parts[0].qtype=GT_F32)
        and (shRouter.parts[0].rows=1) and (shRouter.parts[0].cols=p.dim)
        and (Length(shGate.parts)>0) and (Length(shUp.parts)>0) and (Length(shDown.parts)>0)
        and VkExpertType(shGate.parts[0].qtype) and VkExpertType(shUp.parts[0].qtype)
        and VkExpertType(shDown.parts[0].qtype) and VkExpertType(xDown.qtype)
        and ((mergedGateUp and VkExpertType(xGateUp.qtype)) or
          (not mergedGateUp and VkExpertType(xGate.qtype) and VkExpertType(xUp.qtype)));
      if routerReady then
      begin
        routerP:=VkFrameParams(PSingle(router.parts[0].data),p.n_experts*p.dim);
        VkFrameParams(PSingle(shRouter.parts[0].data),p.dim);
      end;
      normA := VkFrameParams(@hcAttn.norm[0], wide);
      normF := VkFrameParams(@hcFfn.norm[0], wide);
      if recurrent then
      begin
        if not (Reg(qkvz, gQkvz) and Reg(ba, gBa) and Reg(out_, gOut)) then
        begin
          msg := Format('layer %d: a linear attention matrix (%s) does not fit on the device', [l, lastBad]);
          Exit;
        end;
        if (Length(gQkvz)=1) and (Length(gBa)=1) and (ba.parts[0].qtype=GT_Q8_0) then
          pairReady:=VkPairRegister(gQkvz[0],ba.parts[0].data,ba.cols,ba.rows,ba.parts[0].rowBytes);
        convP := VkFrameParams(@conv[0], convDim * p.gdn_conv);
        for i := 0 to nv - 1 do
        begin
          tmp[i] := ssmA[i];
          tmp[nv + i] := dtBias[i];
        end;
        for i := 0 to vd - 1 do tmp[2 * nv + i] := ssmNorm[i];
        ssmP := VkFrameParams(@tmp[0], Length(tmp));
        recS := VkFrameStateAlloc(FGp.recLen + FGp.convLen);
        convS := recS + FGp.recLen;
      end
      else
      begin
        attnOn := False;
        if attnWanted then
        begin
          if (Length(wq.parts) = 1) and (Length(wk.parts) = 1) and (Length(wv.parts) = 1) and
            (Length(wo.parts) = 1) and (Length(iq.parts) = 1) and (Length(ik.parts) = 1) and
            (wq.parts[0].rows = nqA) and (wk.parts[0].rows = nkA) and (wv.parts[0].rows = nkA) and
            (wo.parts[0].rows = p.dim) and (wo.parts[0].cols = ctxA) and (iq.parts[0].rows = inqA) and
            (ik.parts[0].rows = p.idx_dim) and (Length(bq) = 0) and (Length(qnorm) = p.head_dim) and
            (Length(knorm) = p.head_dim) and (Length(iqNorm) = p.idx_dim) and (Length(ikNorm) = p.idx_dim) then
          begin
            attnOn := Reg(wq, ta);
            aQ := ta[0];
            attnOn := Reg(wk, ta) and attnOn;
            aK := ta[0];
            attnOn := Reg(wv, ta) and attnOn;
            aV := ta[0];
            attnOn := Reg(wo, ta) and attnOn;
            aO := ta[0];
            attnOn := Reg(iq, ta) and attnOn;
            aIQ := ta[0];
            attnOn := Reg(ik, ta) and attnOn;
            aIK := ta[0];
          end;
          if attnOn then
          begin
            SetLength(tmp, 2 * p.head_dim + 2 * p.idx_dim);
            Move(qnorm[0], tmp[0], p.head_dim * 4);
            Move(knorm[0], tmp[p.head_dim], p.head_dim * 4);
            Move(iqNorm[0], tmp[2 * p.head_dim], p.idx_dim * 4);
            Move(ikNorm[0], tmp[2 * p.head_dim + p.idx_dim], p.idx_dim * 4);
            pQn := VkFrameParams(@tmp[0], Length(tmp));
            pKn := pQn + p.head_dim;
            pIqN := pKn + p.head_dim;
            pIkN := pIqN + p.idx_dim;
            SetLength(tmp, 2 * nv + vd);
            kvKW := lidx * kvLayerWords;
            kvVW := kvKW + kvLayerWords div 2;
            poolS := VkFrameStateAlloc((FKvCap div p.idx_pool + 1) * p.idx_dim);
            tailS := VkFrameStateAlloc(p.idx_pool * p.idx_dim);
            Inc(nAttnOn);
          end;
          Inc(lidx);
        end;
      end;
    end;
  end;
  FPlePair:=(GetEnvironmentVariable('QWEN_PLE9')<>'0') and (Length(FPleKey.parts)=1)
    and (Length(FPleValue.parts)=1) and (FPleKey.cols=FPleValue.cols)
    and (FPleKey.cols<=wide) and (FPleKey.rows=wide) and (FPleValue.rows=p.dim)
    and Reg(FPleKey,FPleKH) and Reg(FPleValue,FPleVH);
  if not VkFrameFinish then
  begin
    msg := 'the parameters did not fit on the device';
    Exit;
  end;
  FBatchOn := FBCap >= 1;
  for l := 0 to High(FLayers) do
    with FLayers[l] do
    begin
      if (hcAttn.down.rows <> loRows) or (hcFfn.down.rows <> loRows) or (hcAttn.up.cols <> rank) or
        (hcFfn.up.cols <> rank) or (hcAttn.up.rows <> wide) or (hcFfn.up.rows <> wide) or
        (Length(hcAttn.down.parts) <> 1) or (Length(hcAttn.up.parts) <> 1) or
        (Length(hcFfn.down.parts) <> 1) or (Length(hcFfn.up.parts) <> 1) then FBatchOn := False;
      if recurrent and ((Length(qkvz.parts) <> 1) or (Length(ba.parts) <> 1) or (Length(out_.parts) <> 1)) then
        FBatchOn := False;
    end;
  FFrameOn := True;
  FGpuState := False;
  FAttnOn := False;
  if (nAttnOn > 0) and FBatchOn then
  begin
    FAttnOn := True;
    attnMsg := Format('; sparse attention of %d layers on the device, %d tokens of FP16 keys/values (%d MB)',
      [nAttnOn, FKvCap, (Int64(nAttn) * kvLayerWords * 4) div 1048576]);
  end
  else
  begin
    for l := 0 to High(FGp.layers) do FGp.layers[l].attnOn := False;
    if attnMsg = '' then attnMsg := '; attention stays on the CPU';
  end;
  FAttnReady := FAttnOn;
  msg := Format('%d matrices for whole-layer steps%s', [mats, attnMsg]);
  if FPlePair then msg:=msg+'; paired PLE';
  for l:=0 to High(FGp.layers) do if FGp.layers[l].pairReady then
  begin msg:=msg+'; paired Q8 projections'; Break; end;
  if VkBatchRec and (kd=128) and (vd mod 16=0) and (vd<=128) then msg:=msg+'; batch recurrence';
  if (Length(FGp.layers)>0) and FGp.layers[0].routerReady then msg:=msg+'; GPU top-k available';
  Result := True;
end;

procedure TTransformer.GpuStateUp;
var
  l: Integer;
begin
  for l := 0 to High(FLayers) do
    if FLayers[l].recurrent then
    begin
      VkFrameStateSet(FGp.layers[l].recS, @FLayers[l].rec[0], FGp.recLen);
      VkFrameStateSet(FGp.layers[l].convS, @FLayers[l].convHist[0], FGp.convLen);
    end;
  FGpuState := True;
end;

procedure TTransformer.GpuStateDown;
var
  l: Integer;
begin
  for l := 0 to High(FLayers) do
    if FLayers[l].recurrent then
    begin
      VkFrameStateGet(FGp.layers[l].recS, @FLayers[l].rec[0], FGp.recLen);
      VkFrameStateGet(FGp.layers[l].convS, @FLayers[l].convHist[0], FGp.convLen);
    end;
  FGpuState := False;
end;

function HalfToSingle(h: Word): Single;
var
  e, m, r: LongWord;
begin
  e := (h shr 10) and $1F;
  m := h and $3FF;
  if e = 0 then
  begin
    Result := m * 5.9604644775390625E-8;
    if h and $8000 <> 0 then Result := -Result;
    Exit;
  end;
  if e = 31 then r := $7F800000 or (m shl 13)
  else r := ((e + 112) shl 23) or (m shl 13);
  if h and $8000 <> 0 then r := r or $80000000;
  Move(r, Result, 4);
end;

{ The context outgrew the device cache: move the keys and values back to the CPU, which then does
  all the attention work until the next Reset. }
procedure TTransformer.GpuKvDown;
var
  l, j: Integer;
  nk: NativeInt;
  hb: array of Word;
  groups: NativeInt;
begin
  nk := p.n_kv_heads * p.head_dim;
  if p.arch=archQwen4 then groups := FPos div p.idx_pool else groups:=0;
  for l := 0 to High(FLayers) do
    if FGp.layers[l].attnOn then
      with FLayers[l], FGp.layers[l] do
      begin
        AllocCache(l, FCapacity);
        if FPos > 0 then
        begin
          SetLength(hb, FPos * nk);
          if p.arch=archQwen3 then VkDenseSelect(l);
          VkFrameKvGet(Int64(kvKW) * 4, @hb[0], Int64(FPos) * nk * 2);
          for j := 0 to FPos * nk - 1 do kvK[j] := HalfToSingle(hb[j]);
          VkFrameKvGet(Int64(kvVW) * 4, @hb[0], Int64(FPos) * nk * 2);
          for j := 0 to FPos * nk - 1 do kvV[j] := HalfToSingle(hb[j]);
          if groups > 0 then VkFrameStateGet(poolS, @pool[0], groups * p.idx_dim);
          if p.arch=archQwen4 then VkFrameStateGet(tailS, @tail[0], p.idx_pool * p.idx_dim);
        end;
      end;
  FAttnOn := False;
end;

