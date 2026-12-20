{ NemoChonk routed experts on the GPU (prefill). Each layer's experts are copied from RAM in batches,
  decoded by the shader straight from their GGUF bytes, and the weighted sums come back to the CPU. }

var
  ncOk: Boolean = False;
  ncW, ncIO, ncMid, ncJobs, ncS: TVkBuf;
  ncSet, ncPool: VkHandle;
  ncMaxM, ncLat, ncFf, ncK, ncMidPairs: Integer;
  ncWCap, ncHalf, ncWRegion, ncRead, ncJobsOff: QWord;
  ncUs, ncLayers, ncBytes: Int64;

function VkNcCodec(qtype: Integer): Integer;
begin
  case qtype of
    GT_Q8_0: Result := 0;
    GT_Q4_K: Result := 1;
    GT_Q5_K: Result := 2;
    GT_Q6_K: Result := 3;
    GT_IQ4_XS: Result := 4;
    GT_Q2_K: Result := 5;
    GT_Q3_K: Result := 6;
    GT_IQ3_XXS: Result := 7;
    GT_IQ3_S: Result := 8;
    GT_IQ2_S: Result := 9;
    GT_MXFP4: Result := 10;
  else
    Result := -1;
  end;
end;

function VkNcReady: Boolean;
begin
  Result := ncOk and vkOn;
end;

function VkNcMaxTokens: Integer;
begin
  if VkNcReady then Result := ncMaxM else Result := 0;
end;

procedure VkNcStats(out layers: Int64; out seconds: Double; out bytes: Int64);
begin
  layers := ncLayers;
  seconds := ncUs / 1e6;
  bytes := ncBytes;
end;

function VkNcInit(maxM, lat, ff, nK: Integer; out msg: string): Boolean;
var
  ps: TPoolSize;
  poolI: TPoolInfo;
  sai: TSetAllocInfo;
  aMax, ioBytes, midBytes, total: QWord;
  try1: Integer;
begin
  Result := False;
  msg := '';
  if ncOk then Exit(True);
  if not vkOn then begin msg := 'Vulkan is not active'; Exit; end;
  try
    ncLat := lat; ncFf := ff; ncK := nK;
    ncMidPairs := 8192;
    ncWCap := QWord(256) shl 20;
    if StrToIntDef(GetEnvironmentVariable('QWEN_NC_WCAP_KB'), 0) > 0 then
      ncWCap := QWord(StrToInt(GetEnvironmentVariable('QWEN_NC_WCAP_KB'))) * 1024;
    ncHalf := ncWCap div 2;
    try1 := maxM;
    while try1 >= 256 do
    begin
      ncMaxM := try1;
      aMax := (QWord(try1) * lat + QWord(3) * try1 * nK) * 4;
      ioBytes := (QWord(try1) * lat * 2 + QWord(try1) * nK * 3 + QWord(try1) * nK * lat) * 4;
      midBytes := QWord(ncMidPairs) * ff * 4;
      ncJobsOff := (aMax + 4095) and not QWord(4095);
      ncRead := ncJobsOff + 32768;
      ncWRegion := (ncRead + QWord(try1) * lat * 4 + 4095) and not QWord(4095);
      total := ioBytes + midBytes + ncWCap + 16384;
      if (vkUsed + Int64(total) <= Int64(heapBytes) - Int64(640) * 1048576) and
         MakeBuffer(ncIO, ioBytes, VK_BUFFER_USAGE_STORAGE or VK_BUFFER_USAGE_TRANSFER_SRC or VK_BUFFER_USAGE_TRANSFER_DST,
           VK_MEM_DEVICE_LOCAL, False, True) then
      begin
        if MakeBuffer(ncMid, midBytes, VK_BUFFER_USAGE_STORAGE, VK_MEM_DEVICE_LOCAL, False, True) and
           MakeBuffer(ncW, ncWCap, VK_BUFFER_USAGE_STORAGE or VK_BUFFER_USAGE_TRANSFER_DST, VK_MEM_DEVICE_LOCAL, False, True) and
           MakeBuffer(ncJobs, 16384, VK_BUFFER_USAGE_STORAGE or VK_BUFFER_USAGE_TRANSFER_DST, VK_MEM_DEVICE_LOCAL, False, True) and
           MakeBuffer(ncS, ncWRegion + ncWCap, VK_BUFFER_USAGE_TRANSFER_SRC or VK_BUFFER_USAGE_TRANSFER_DST,
             VK_MEM_HOST_VISIBLE or VK_MEM_HOST_COHERENT, True, True) then
        begin
          Inc(vkUsed, Int64(total));
          Break;
        end;
        FreeBuffer(ncMid); FreeBuffer(ncW); FreeBuffer(ncJobs); FreeBuffer(ncS);
        FreeBuffer(ncIO);
      end;
      try1 := try1 div 2;
    end;
    if try1 < 256 then begin msg := 'not enough device memory for the expert buffers'; Exit; end;
    ps.typ := VK_DESCRIPTOR_STORAGE_BUFFER;
    ps.descriptorCount := 8;
    FillChar(poolI, SizeOf(poolI), 0);
    poolI.sType := VK_ST_DESCRIPTOR_POOL_CREATE_INFO;
    poolI.maxSets := 2;
    poolI.poolSizeCount := 1;
    poolI.pPoolSizes := @ps;
    Chk(vkCreateDescriptorPool(dev, @poolI, nil, ncPool), 'vkCreateDescriptorPool');
    FillChar(sai, SizeOf(sai), 0);
    sai.sType := VK_ST_DESCRIPTOR_SET_ALLOCATE_INFO;
    sai.descriptorPool := ncPool;
    sai.descriptorSetCount := 1;
    sai.pSetLayouts := @setLayout;
    Chk(vkAllocateDescriptorSets(dev, @sai, ncSet), 'vkAllocateDescriptorSets');
    WriteSet(ncSet, ncW.buf, ncIO.buf, ncMid.buf, ncJobs.buf);
    MakePipeline(113, SpvNcMM, SizeOf(SpvNcMM));
    MakePipeline(114, SpvNcRed, SizeOf(SpvNcRed));
    ncOk := True;
    msg := Format('GPU experts: up to %d tokens per chunk, %.0f MB of device memory', [ncMaxM, total / 1048576.0]);
    Result := True;
  except
    on e: Exception do
    begin
      msg := 'GPU experts failed to start: ' + e.Message;
      ncOk := False;
    end;
  end;
end;

{ jobs: experts with tokens; x: [m][lat] rows at xStride floats; acc: [m][lat] result }
type
  TNcPlan = record
    first, limit, pairs, widest, pairBase: Integer;
    bytes: QWord;
  end;

function VkNcRun(upType, downType: Integer; jobs: PVkNcJob; nJobs, m: Integer; x: PSingle;
  xStride: NativeInt; acc: PSingle): Boolean;
var
  upC, downC: Integer;
  upRow, downRow, upBytes, downBytes: QWord;
  pairs, i, j, b0, b1, tk, p, nb, maxCnt, pc0, bi, half: Integer;
  plan: array of TNcPlan;
  inFlight: Boolean;
  wBase: QWord;
  oPTok, oTpair, oWgt, oPairOut, oAcc: QWord;
  stat: PLongWord;
  fill: array of Integer;
  pOff: array of Integer;
  need, wOffs: QWord;
  t0: Int64;
  pd: TPushOps;
  jobRec: PLongWord;

  procedure CopyWeights(first, limit: NativeInt);
  var
    k, jj: NativeInt;
    base: PByte;
  begin
    for k := first to limit - 1 do
    begin
      jj := b0 + k div 2;
      base := PByte(ncS.mapped) + wBase + (QWord(jj - b0) * (upBytes + downBytes));
      if k mod 2 = 0 then Move(jobs[jj].upData^, base^, upBytes)
      else Move(jobs[jj].downData^, (base + upBytes)^, downBytes);
    end;
  end;

  procedure Push(mode: Integer);
  begin
    vkCmdPushConstants(cmd, pipeLayout, VK_STAGE_COMPUTE, 0, SizeOf(pd), @pd);
  end;

begin
  Result := False;
  if not VkNcReady then Exit;
  if (m <= 0) or (m > ncMaxM) then Exit;
  upC := VkNcCodec(upType);
  downC := VkNcCodec(downType);
  if (upC < 0) or (downC < 0) then Exit;
  upRow := QWord(ncLat) div BlockElems(upType) * BlockBytes(upType);
  downRow := QWord(ncFf) div BlockElems(downType) * BlockBytes(downType);
  upBytes := upRow * ncFf;
  downBytes := downRow * ncLat;
  if (ncLat mod 256 <> 0) and (upC >= 1) and (upC <= 9) then Exit;
  if (ncFf mod 256 <> 0) and (downC >= 1) and (downC <= 9) then Exit;
  if upBytes + downBytes > ncHalf then Exit;
  pairs := 0;
  for i := 0 to nJobs - 1 do Inc(pairs, jobs[i].cnt);
  if pairs <> m * ncK then Exit;
  t0 := NowUs;
  try
    oPTok := QWord(m) * ncLat;
    oTpair := oPTok + pairs;
    oWgt := oTpair + pairs;
    oPairOut := oWgt + pairs;
    oAcc := oPairOut + QWord(pairs) * ncLat;
    { static data: x rows, token of every pair, pair of every (token, slot), weight of it }
    for tk := 0 to m - 1 do Move((x + tk * xStride)^, (PSingle(ncS.mapped) + tk * ncLat)^, ncLat * 4);
    SetLength(fill, m);
    FillChar(fill[0], m * SizeOf(Integer), 0);
    p := 0;
    stat := PLongWord(ncS.mapped);
    for i := 0 to nJobs - 1 do
      for j := 0 to jobs[i].cnt - 1 do
      begin
        tk := jobs[i].toks[j];
        stat[oPTok + p] := tk;
        stat[oTpair + tk * ncK + fill[tk]] := p;
        PSingle(stat)[oWgt + tk * ncK + fill[tk]] := jobs[i].wts[j];
        Inc(fill[tk]);
        Inc(p);
      end;
    { batches of experts, planned first; the copy of batch k+1 overlaps the GPU work of batch k }
    SetLength(plan, 0);
    b0 := 0;
    while b0 < nJobs do
    begin
      b1 := b0;
      need := 0;
      nb := 0;
      maxCnt := 0;
      while (b1 < nJobs) and (need + upBytes + downBytes <= ncHalf) and
            (nb + jobs[b1].cnt <= ncMidPairs) and (b1 - b0 < 1024) do
      begin
        Inc(need, upBytes + downBytes);
        Inc(nb, jobs[b1].cnt);
        if jobs[b1].cnt > maxCnt then maxCnt := jobs[b1].cnt;
        Inc(b1);
      end;
      if b1 = b0 then Exit;
      SetLength(plan, Length(plan) + 1);
      with plan[High(plan)] do
      begin
        first := b0; limit := b1; bytes := need; pairs := nb; widest := maxCnt;
        if High(plan) = 0 then pairBase := 0 else pairBase := plan[High(plan) - 1].pairBase + plan[High(plan) - 1].pairs;
      end;
      b0 := b1;
    end;
    inFlight := False;
    for bi := 0 to High(plan) do
    begin
      half := bi and 1;
      b0 := plan[bi].first;
      b1 := plan[bi].limit;
      need := plan[bi].bytes;
      pc0 := plan[bi].pairBase;
      wBase := ncWRegion + QWord(half) * ncHalf;
      ParallelFor((b1 - b0) * 2, 1, @CopyWeights);
      jobRec := PLongWord(PByte(ncS.mapped) + ncJobsOff + QWord(half) * 16384);
      p := pc0;
      for i := b0 to b1 - 1 do
      begin
        wOffs := QWord(i - b0) * (upBytes + downBytes) + QWord(half) * ncHalf;
        jobRec[(i - b0) * 4] := wOffs;
        jobRec[(i - b0) * 4 + 1] := wOffs + upBytes;
        jobRec[(i - b0) * 4 + 2] := p;
        jobRec[(i - b0) * 4 + 3] := jobs[i].cnt;
        Inc(p, jobs[i].cnt);
      end;
      if inFlight then WaitSubmitted;
      inFlight := False;
      BeginCmd;
      if bi = 0 then CopyBuf(ncS.buf, ncIO.buf, 0, 0, oPairOut * 4);
      CopyBuf(ncS.buf, ncJobs.buf, ncJobsOff + QWord(half) * 16384, 0, QWord(b1 - b0) * 16);
      CopyBuf(ncS.buf, ncW.buf, wBase, QWord(half) * ncHalf, need);
      Barrier(VK_PIPE_TRANSFER, VK_PIPE_COMPUTE, VK_ACCESS_TRANSFER_WRITE, VK_ACCESS_SHADER_READ or VK_ACCESS_SHADER_WRITE);
      vkCmdBindDescriptorSets(cmd, 1, pipeLayout, 0, 1, @ncSet, 0, nil);
      FillChar(pd, SizeOf(pd), 0);
      pd.u[0] := upC; pd.u[1] := ncFf; pd.u[2] := ncLat; pd.u[3] := upRow; pd.u[4] := 0;
      pd.u[5] := 0; pd.u[6] := 0; pd.u[7] := oPTok; pd.u[8] := oPairOut; pd.u[10] := pc0;
      vkCmdBindPipeline(cmd, 1, pipes[113]);
      Push(0);
      vkCmdDispatch(cmd, (ncFf + 63) div 64, b1 - b0, (plan[bi].widest + 15) div 16);
      Barrier(VK_PIPE_COMPUTE, VK_PIPE_COMPUTE, VK_ACCESS_SHADER_WRITE, VK_ACCESS_SHADER_READ or VK_ACCESS_SHADER_WRITE);
      pd.u[0] := downC; pd.u[1] := ncLat; pd.u[2] := ncFf; pd.u[3] := downRow; pd.u[4] := 1;
      Push(0);
      vkCmdDispatch(cmd, (ncLat + 63) div 64, b1 - b0, (plan[bi].widest + 15) div 16);
      if bi = High(plan) then
      begin
        Barrier(VK_PIPE_COMPUTE, VK_PIPE_COMPUTE, VK_ACCESS_SHADER_WRITE, VK_ACCESS_SHADER_READ or VK_ACCESS_SHADER_WRITE);
        FillChar(pd, SizeOf(pd), 0);
        pd.u[1] := m; pd.u[2] := ncLat; pd.u[3] := ncK; pd.u[4] := oTpair; pd.u[5] := oWgt;
        pd.u[8] := oPairOut; pd.u[9] := oAcc;
        vkCmdBindPipeline(cmd, 1, pipes[114]);
        Push(1);
        vkCmdDispatch(cmd, (m * ncLat + 255) div 256, 1, 1);
        Barrier(VK_PIPE_COMPUTE, VK_PIPE_TRANSFER, VK_ACCESS_SHADER_WRITE, VK_ACCESS_TRANSFER_READ);
        CopyBuf(ncIO.buf, ncS.buf, oAcc * 4, ncRead, QWord(m) * ncLat * 4);
        Barrier(VK_PIPE_TRANSFER, VK_PIPE_HOST, VK_ACCESS_TRANSFER_WRITE, VK_ACCESS_HOST_READ);
      end;
      SubmitOnly;
      inFlight := True;
      Inc(ncBytes, Int64(need));
    end;
    if inFlight then WaitSubmitted;
    Move((PByte(ncS.mapped) + ncRead)^, acc^, QWord(m) * ncLat * 4);
    Inc(ncLayers);
    Inc(ncUs, NowUs - t0);
    Result := True;
  except
    on e: Exception do
    begin
      ncOk := False;
      WriteLn(StdErr, 'Vulkan GPU experts switched off: ', e.Message);
    end;
  end;
end;
