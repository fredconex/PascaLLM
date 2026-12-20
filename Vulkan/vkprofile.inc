{ One command buffer and fence are shared by all Vulkan paths. Read the
  timestamp pairs only after that fence signals, before reusing the pool. }
const
  MaxPairs = 512;
  KernelName: array[0..43] of string[24] = (
    'RMSNorm','inject gates','mix','residual','conv','QK norm','recurrent',
    'expert activation','QK RoPE/KV','index norm','index tail','index scores',
    'index selection','attention','residual + RMSNorm','frame matvec','frame GEMM',
    'expert gate','expert up','expert down','repack','dense matvec','dense GEMM',
    'group gate/up/SiLU','group down','attention slices','attention merge',
    'recurrent update','recurrent norm','expert reduction',
    'dense QK RoPE/KV','causal attention','causal merge','dense residual',
    'prompt gather','prompt weighted sum','prompt gate/up/SiLU','prompt down',
    'batch state update','batch state norm','router projection','router top-k','Q8 row','Q8 paired projections');
type
  TQueryInfo = record
    sType: LongWord; pNext: Pointer; flags, queryType, queryCount, statistics: LongWord;
  end;
var
  vkCreateQueryPool: function(d: VkHandle; info, alloc: Pointer; var pool: VkHandle): VkResult; cdecl;
  vkCmdResetQueryPool: procedure(c, pool: VkHandle; first, count: LongWord); cdecl;
  vkCmdWriteTimestamp: procedure(c: VkHandle; stage: LongWord; pool: VkHandle; idx: LongWord); cdecl;
  vkGetQueryPoolResults: function(d, pool: VkHandle; first, count: LongWord; bytes: NativeUInt;
    data: Pointer; stride: QWord; flags: LongWord): VkResult; cdecl;
  queryPool: VkHandle;
  tickNs: Single;
  tickMask: QWord;
  pairCount,queryBase,linkedPairs: Integer;
  linkedKinds: array[0..18] of Byte;
  pairKind: array[0..MaxPairs-1] of Byte;
  ticks: array[0..MaxPairs*2-1] of QWord;
  kernelNs: array[0..43] of Double;
  kernelCalls: array[0..43] of Int64;
  dropped, gpuRows, cpuRows, sharedRows, sharedGpu, fullLayers, layerCalls: Int64;
  baseHits, baseUploads: Int64;

procedure InitQueries(bits: LongWord; period: Single);
var info: TQueryInfo;
begin
  if not VkDetailed then Exit;
  if (bits > 0) and (bits <= 64) and (period > 0) then
  begin
    tickMask := High(QWord) shr (64 - bits);
    tickNs := period;
    Pointer(vkCreateQueryPool) := Proc('vkCreateQueryPool');
    Pointer(vkCmdResetQueryPool) := Proc('vkCmdResetQueryPool');
    Pointer(vkCmdWriteTimestamp) := Proc('vkCmdWriteTimestamp');
    Pointer(vkGetQueryPoolResults) := Proc('vkGetQueryPoolResults');
    FillChar(info, SizeOf(info), 0);
    info.sType := 11;  // VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO
    info.queryType := 2; // VK_QUERY_TYPE_TIMESTAMP
    info.queryCount := MaxPairs*2+38;
    if vkCreateQueryPool(dev, @info, nil, queryPool) <> 0 then queryPool := nil;
  end;
  if queryPool = nil then WriteLn(StdErr, 'GPU timestamps unavailable. Using host counters.');
end;

procedure TimedDispatch(kind: Integer; x,y,z: LongWord); inline;
begin
  if (queryPool = nil) or (pairCount >= MaxPairs) then
  begin
    if queryPool <> nil then Inc(dropped);
    vkCmdDispatch(cmd,x,y,z);
    Exit;
  end;
  pairKind[pairCount] := kind;
  vkCmdWriteTimestamp(cmd, $2000, queryPool, queryBase+2*pairCount); // bottom of pipe
  vkCmdDispatch(cmd,x,y,z);
  vkCmdWriteTimestamp(cmd, $2000, queryPool, queryBase+2*pairCount+1);
  Inc(pairCount);
end;

procedure CollectQueries(firstQuery: Integer=0);
var i,k: Integer; delta: QWord;
begin
  if pairCount = 0 then Exit;
  if vkGetQueryPoolResults(dev, queryPool, firstQuery, pairCount*2, pairCount*16, @ticks, 8, 1) = 0 then
    for i := 0 to pairCount-1 do
    begin
      k := pairKind[i];
      delta := (ticks[2*i+1] - ticks[2*i]) and tickMask;
      kernelNs[k] := kernelNs[k] + Double(delta) * tickNs;
      Inc(kernelCalls[k]);
    end
  else Inc(dropped,pairCount);
  pairCount := 0;
end;

procedure VkCountExpert(rows: Integer; gpu, shared: Boolean);
begin
  if shared then
  begin
    Inc(sharedRows,rows);
    if gpu then Inc(sharedGpu,rows);
  end
  else if gpu then Inc(gpuRows,rows) else Inc(cpuRows,rows);
end;

procedure VkCountLayer(allGpu: Boolean);
begin
  Inc(layerCalls);
  if allGpu then Inc(fullLayers);
end;
