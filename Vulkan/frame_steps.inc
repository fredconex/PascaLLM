  { One token through every layer, with the mixers and linear attention on the device. The
    streams stay there; only the block input and output cross over for the CPU parts. }
  procedure GMul(const lin: TLinear; const hs: TIntArray; xOff, yOff: NativeInt);
  var
    j: Integer;
    r: NativeInt;
  begin
    r := 0;
    for j := 0 to High(hs) do
    begin
      VkFrameMul(hs[j], xOff, yOff + r);
      Inc(r, lin.parts[j].rows);
    end;
  end;

  procedure GHyper(const h: THyper; const hd, hu: TIntArray; normOff, injOff, addOff: NativeInt);
  var
    rank: NativeInt;
  begin
    rank := h.up.cols;
    if addOff >= 0 then
      VkFrameOp(14, [FGp.oX, FGp.oXN, normOff, p.dim, FGp.oBLK, addOff], p.eps, 0, p.hc)
    else VkFrameOp(0, [FGp.oX, FGp.oXN, normOff, p.dim], p.eps, 0, p.hc);
    GMul(h.down, hd, FGp.oXN, FGp.oLO);
    VkFrameOp(1, [FGp.oLO, FGp.oLP, injOff, rank, p.hc, 1], 0, 1 / p.hc, 1);
    GMul(h.up, hu, FGp.oLP, FGp.oGATE);
    VkFrameOp(2, [FGp.oGATE, FGp.oXN, FGp.oMIX, p.dim, p.hc], 0, 1 / p.hc, (p.dim + 255) div 256);
  end;

  procedure GCombine(injOff: NativeInt);
  begin
    VkFrameOp(3, [FGp.oX, FGp.oBLK, injOff, p.dim, p.hc], 0, 0, (p.dim * p.hc + 255) div 256);
  end;

  { Sparse attention of one layer for cnt tokens, all on the device: projections, norms and rotary
    embedding, the FP16 key/value cache, the indexer (pooling, scoring, top-k) and the attention
    itself.  The result is in the block output of the plan, ready to be combined. }
  procedure AttnGpu(l: Integer; const pl: TGpuPlan; cnt: Integer);
  var
    gl: TGpuLayer;
    nq, nk, inq, ctxn, take, hd, f, cc, last: NativeInt;
  begin
    gl := FGp.layers[l];
    hd := p.head_dim;
    nq := p.n_heads * hd * 2;
    nk := p.n_kv_heads * hd;
    inq := p.idx_heads * p.idx_dim;
    ctxn := p.n_heads * hd;
    take := p.idx_budget div p.idx_pool;
    { Disjoint outputs and one read-only input. The final IK barrier covers all five. }
    VkFrameMul(gl.aQ, pl.oMIX, pl.oQ, cnt, False);
    VkFrameMul(gl.aK, pl.oMIX, pl.oK, cnt, False);
    VkFrameMul(gl.aV, pl.oMIX, pl.oV, cnt, False);
    VkFrameMul(gl.aIQ, pl.oMIX, pl.oIQ, cnt, False);
    VkFrameMul(gl.aIK, pl.oMIX, pl.oIK, cnt);
    VkFrameOpB(8, [pl.oQ, pl.oK, pl.oV, gl.pQn, gl.pKn, FRopeOff, hd, p.rope_dim, p.n_heads,
      p.n_kv_heads, gl.kvKW, gl.kvVW, FPos], [nq, nk, nk], p.eps, 0, p.n_heads + p.n_kv_heads, cnt, cnt);
    VkFrameOpB(9, [pl.oIQ, pl.oIK, gl.pIqN, gl.pIkN, FRopeOff, p.idx_heads, p.idx_dim, p.rope_dim,
      p.idx_pool, gl.poolS, gl.tailS, FPos], [inq, p.idx_dim], p.eps, 0, p.idx_heads + 1, cnt, cnt);
    VkFrameOpB(10, [pl.oIK, gl.tailS, p.idx_dim, p.idx_pool, FPos], [0, p.idx_dim], 0, 0,
      (p.idx_dim + 255) div 256, cnt, cnt);
    f := 0;
    while f < cnt do
    begin
      cc := Min(FScoreRows, cnt - f);
      last := (FPos + f + cc) div p.idx_pool;      // complete groups seen by the block's last token
      if last > take then
      begin
        VkFrameOpB(11, [pl.oIQ + f * inq, gl.poolS, pl.oSCORE, p.idx_heads, p.idx_dim, p.idx_pool, take,
          FPos + f, FMaxGroups], [inq], 0, 0, (last + 255) div 256, cc, cc);
        VkFrameOpB(12, [pl.oSCORE, pl.oSEL + f * take, take, p.idx_pool, FPos + f, FMaxGroups], [], 0, 0,
          1, cc, cc);
      end;
      Inc(f, cc);
    end;
    if VkSplit and (cnt=1) and (pl.oSplit>0) and (FPos>=511) and (take*p.idx_pool>=512) then
    begin
      VkFrameOp(15,[pl.oQ,pl.oCTX,pl.oSEL,gl.kvKW,gl.kvVW,hd,p.n_heads,p.n_kv_heads,take,
        p.idx_pool,FPos,pl.oSplit],0,1/Sqrt(hd),8*p.n_heads);
      VkFrameOp(16,[pl.oQ,pl.oCTX,0,0,0,hd,0,0,0,0,0,pl.oSplit],0,0,p.n_heads);
    end
    else VkFrameOpB(13, [pl.oQ, pl.oCTX, pl.oSEL, gl.kvKW, gl.kvVW, hd, p.n_heads, p.n_kv_heads, take,
      p.idx_pool, FPos], [nq, ctxn, take], 0, 1 / Sqrt(hd), p.n_heads, cnt, cnt);
    VkFrameMul(gl.aO, pl.oCTX, pl.oBLK, cnt);
  end;

  procedure RunFrame;
  var
    l, wide: Integer;
    pending: Boolean;
    pm: PSingle;
    gl: TGpuLayer;
    convDim: NativeInt;
  begin
    wide := p.hc * p.dim;
    convDim := 2 * p.gdn_k_dim * p.gdn_k_heads + p.gdn_v_dim * p.gdn_v_heads;
    pending := False;               // a feed-forward block waits in block[] to be added
    VkFrameBegin;
    VkFramePut(@x[0], FGp.oX, wide);
    for l := 0 to p.n_layers - 1 do
    begin
      gl := FGp.layers[l];
      if pending then
      begin
        VkFramePut(@block[0], FGp.oBLK, p.dim);
        if (l = p.ple_layer) or not VkFuse then
        begin
          GCombine(FGp.oINJ2);
          pending := False;
        end;
      end;
      if l = p.ple_layer then
      begin
        pm := VkFrameGet(FGp.oX, wide);
        VkFrameSubmit;
        Lap(phGpu);
        VkReadFrame(pm, @x[0], wide * 4);
        Ple(@x[0], tokens + done, 1);
        Lap(phNgram);
        VkFrameBegin;
        VkFramePut(@x[0], FGp.oX, wide);
      end;
      if pending then
        GHyper(FLayers[l].hcAttn, gl.hAD, gl.hAU, gl.normA, FGp.oINJ1, FGp.oINJ2)
      else GHyper(FLayers[l].hcAttn, gl.hAD, gl.hAU, gl.normA, FGp.oINJ1, -1);
      if FLayers[l].recurrent then
      begin
        if gl.pairReady then
        begin
          VkPairMul(gl.gQkvz[0],FGp.oMIX,FGp.oQKVZ,FGp.oAB);
        end
        else
        begin
          GMul(FLayers[l].qkvz, gl.gQkvz, FGp.oMIX, FGp.oQKVZ);
          GMul(FLayers[l].ba, gl.gBa, FGp.oMIX, FGp.oAB);
        end;
        VkFrameOp(4, [FGp.oQKVZ, FGp.oCONV, gl.convP, convDim, p.gdn_conv, gl.convS], 0, 0,
          (convDim + 255) div 256);
        VkFrameOp(5, [FGp.oCONV, p.gdn_k_dim, p.gdn_k_heads], 0, 0, 2 * p.gdn_k_heads);
        if VkRecFast and (p.gdn_k_dim=128) and (p.gdn_v_dim mod 32=0)
           and (p.gdn_v_dim<=256) then
        begin
          VkFrameOpB(17,[FGp.oCONV,FGp.oAB,FGp.oQKVZ,FGp.oOV,p.gdn_v_heads,128,
            p.gdn_v_dim,p.gdn_k_heads,gl.recS,gl.ssmP,convDim],[],p.eps,0,p.gdn_v_dim div 32,p.gdn_v_heads,1);
          VkFrameOp(18,[FGp.oCONV,FGp.oAB,FGp.oQKVZ,FGp.oOV,p.gdn_v_heads,128,
            p.gdn_v_dim,p.gdn_k_heads,gl.recS,gl.ssmP,convDim],p.eps,0,p.gdn_v_heads);
        end
        else VkFrameOp(6, [FGp.oCONV, FGp.oAB, FGp.oQKVZ, FGp.oOV, p.gdn_v_heads, p.gdn_k_dim,
          p.gdn_v_dim, p.gdn_k_heads, gl.recS, gl.ssmP, convDim], p.eps, 0, p.gdn_v_heads);
        GMul(FLayers[l].out_, gl.gOut, FGp.oOV, FGp.oBLK);
      end
      else if FAttnOn and gl.attnOn then
      begin
        AttnGpu(l, FGp, 1);
      end
      else
      begin
        pm := VkFrameGet(FGp.oMIX, p.dim);
        VkFrameSubmit;
        Lap(phGpu);
        VkReadFrame(pm, @xn[0], p.dim * 4);
        Self.Attention(FLayers[l], @xn[0], @block[0], 1);
        Lap(phSparseAttn);
        VkFrameBegin;
        VkFramePut(@block[0], FGp.oBLK, p.dim);
      end;
      if VkFuse then
        GHyper(FLayers[l].hcFfn, gl.hFD, gl.hFU, gl.normF, FGp.oINJ2, FGp.oINJ1)
      else
      begin
        GCombine(FGp.oINJ1);
        GHyper(FLayers[l].hcFfn, gl.hFD, gl.hFU, gl.normF, FGp.oINJ2, -1);
      end;
      pm := VkFrameGet(FGp.oMIX, p.dim);
      VkFrameSubmit;
      Lap(phGpu);
      VkReadFrame(pm, @xn[0], p.dim * 4);
      RunBlock(FLayers[l], False,FGp.oBLK);
      { Only interior recurrent layers have fixed commands, a single
        block input and one mixer output. PLE and attention depend on position. }
      if (l+1<p.n_layers) and (l+1<>p.ple_layer) and FLayers[l+1].recurrent then
        VkFrameBegin(l+1)
      else VkFrameBegin;
      pending := True;
    end;
    VkFramePut(@block[0], FGp.oBLK, p.dim);
    GCombine(FGp.oINJ2);
    pm := VkFrameGet(FGp.oX, wide);
    VkFrameSubmit;
    Lap(phGpu);
    VkReadFrame(pm, @x[0], wide * 4);
  end;

  { A prompt batch of m tokens through every layer on the device; sparse attention, the n-gram
    layer and the experts run on the CPU (or the expert cache) between submissions. }
  procedure RunFrameBatch;
  var
    l, wide: Integer;
    pending: Boolean;
    pm: PSingle;
    gl: TGpuLayer;
    convDim, rank: NativeInt;

    procedure BMul(const lin: TLinear; const hs: TIntArray; xOff, yOff: NativeInt);
    begin
      VkFrameMul(hs[0], xOff, yOff, m);
    end;

    procedure BHyper(const h: THyper; const hd, hu: TIntArray; normOff, injOff: NativeInt);
    begin
      VkFrameOpB(0, [FBp.oX, FBp.oXN, normOff, p.dim], [wide, wide], p.eps, 0, p.hc, m, 1);
      BMul(h.down, hd, FBp.oXN, FBp.oLO);
      VkFrameOpB(1, [FBp.oLO, FBp.oLP, injOff, rank, p.hc, 1], [FLoStride, FLpStride, 8], 0, 1 / p.hc, 1, m, 1);
      BMul(h.up, hu, FBp.oLP, FBp.oGATE);
      VkFrameOpB(2, [FBp.oGATE, FBp.oXN, FBp.oMIX, p.dim, p.hc], [wide, wide, p.dim], 0, 1 / p.hc,
        (p.dim + 255) div 256, m, 1);
    end;

    procedure BCombine(injOff: NativeInt);
    begin
      VkFrameOpB(3, [FBp.oX, FBp.oBLK, injOff, p.dim, p.hc], [wide, p.dim, 8], 0, 0,
        (p.dim * p.hc + 255) div 256, m, 1);
    end;

  begin
    wide := p.hc * p.dim;
    rank := FLpStride;
    convDim := 2 * p.gdn_k_dim * p.gdn_k_heads + p.gdn_v_dim * p.gdn_v_heads;
    pending := False;
    VkFrameBegin;
    VkFramePut(@x[0], FBp.oX, m * wide);
    for l := 0 to p.n_layers - 1 do
    begin
      gl := FGp.layers[l];
      if pending then
      begin
        if not FPromptInFrame then VkFramePut(@block[0], FBp.oBLK, m * p.dim);
        BCombine(FBp.oINJ2);
        pending := False;
      end;
      if l = p.ple_layer then
      begin
        pm := VkFrameGet(FBp.oX, m * wide);
        VkFrameSubmit;
        Lap(phGpu);
        VkReadFrame(pm, @x[0], m * wide * 4);
        Ple(@x[0], tokens + done, m);
        Lap(phNgram);
        VkFrameBegin;
        VkFramePut(@x[0], FBp.oX, m * wide);
      end;
      BHyper(FLayers[l].hcAttn, gl.hAD, gl.hAU, gl.normA, FBp.oINJ1);
      if FLayers[l].recurrent then
      begin
        BMul(FLayers[l].qkvz, gl.gQkvz, FBp.oMIX, FBp.oQKVZ);
        BMul(FLayers[l].ba, gl.gBa, FBp.oMIX, FBp.oAB);
        VkFrameOpB(4, [FBp.oQKVZ, FBp.oCONV, gl.convP, convDim, p.gdn_conv, gl.convS],
          [FLayers[l].qkvz.rows, convDim], 0, 0, (convDim + 255) div 256, 1, m);
        VkFrameOpB(5, [FBp.oCONV, p.gdn_k_dim, p.gdn_k_heads], [convDim], 0, 0, 2 * p.gdn_k_heads, m, 1);
        if VkBatchRec and (p.gdn_k_dim=128) and (p.gdn_v_dim mod 16=0) and (p.gdn_v_dim<=128) then
        begin
          VkFrameOpB(23,[FBp.oCONV,FBp.oAB,FBp.oQKVZ,FBp.oOV,p.gdn_v_heads,p.gdn_k_dim,
            p.gdn_v_dim,p.gdn_k_heads,gl.recS,gl.ssmP,convDim],
            [convDim,FLayers[l].ba.rows,FLayers[l].qkvz.rows,p.gdn_v_heads*p.gdn_v_dim],p.eps,0,
            p.gdn_v_dim div 16,p.gdn_v_heads,m);
          VkFrameOpB(24,[FBp.oCONV,FBp.oAB,FBp.oQKVZ,FBp.oOV,p.gdn_v_heads,p.gdn_k_dim,
            p.gdn_v_dim,p.gdn_k_heads,gl.recS,gl.ssmP,convDim],
            [convDim,FLayers[l].ba.rows,FLayers[l].qkvz.rows,p.gdn_v_heads*p.gdn_v_dim],p.eps,0,
            p.gdn_v_heads,m,m);
        end
        else VkFrameOpB(6, [FBp.oCONV, FBp.oAB, FBp.oQKVZ, FBp.oOV, p.gdn_v_heads, p.gdn_k_dim,
          p.gdn_v_dim, p.gdn_k_heads, gl.recS, gl.ssmP, convDim],
          [convDim, FLayers[l].ba.rows, FLayers[l].qkvz.rows, p.gdn_v_heads * p.gdn_v_dim], p.eps, 0,
          p.gdn_v_heads, 1, m);
        BMul(FLayers[l].out_, gl.gOut, FBp.oOV, FBp.oBLK);
        BCombine(FBp.oINJ1);
      end
      else if FAttnOn and gl.attnOn then
      begin
        AttnGpu(l, FBp, m);
        BCombine(FBp.oINJ1);
      end
      else
      begin
        pm := VkFrameGet(FBp.oMIX, m * p.dim);
        VkFrameSubmit;
        Lap(phGpu);
        VkReadFrame(pm, @xn[0], m * p.dim * 4);
        Self.Attention(FLayers[l], @xn[0], @block[0], m);
        Lap(phSparseAttn);
        VkFrameBegin;
        VkFramePut(@block[0], FBp.oBLK, m * p.dim);
        BCombine(FBp.oINJ1);
      end;
      BHyper(FLayers[l].hcFfn, gl.hFD, gl.hFU, gl.normF, FBp.oINJ2);
      FUseRoutes:=gl.routerReady and VkPromptOn and FExpGpu and (m>=VkFullMin)
        and (m>1) and (FExpMin>0) and (m>=FExpMin) and (m<=FExpRows);
      if FUseRoutes then
      begin
        pm:=RecordRoutes(gl.routerP,m);
      end
      else pm := VkFrameGet(FBp.oMIX, m * p.dim);
      VkFrameSubmit;
      Lap(phGpu);
      if FUseRoutes then VkReadFrame(pm,@FBatchRoutes[0],Length(FBatchRoutes)*4)
      else VkReadFrame(pm, @xn[0], m * p.dim * 4);
      FPromptInFrame:=False;
      try
        RunBlock(FLayers[l], False, FBp.oBLK);
      finally
        FUseRoutes:=False;
      end;
      VkFrameBegin;
      pending := True;
    end;
    if not FPromptInFrame then VkFramePut(@block[0], FBp.oBLK, m * p.dim);
    BCombine(FBp.oINJ2);
    pm := VkFrameGet(FBp.oX, m * wide);
    VkFrameSubmit;
    Lap(phGpu);
    VkReadFrame(pm, @x[0], m * wide * 4);
  end;

