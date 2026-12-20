{ Prompt staging. Each parity owns its host route table until the fence signals.
  Device inputs and sums persist across all chunks of one layer. }
type
  TPromptGroup=record
    segment,pipe,table,tiles:Integer;
  end;
  TPromptChunk=record
    groups:array[0..2*NativeChunk-1] of TPromptGroup;
    count,downStart,words:Integer;
    fused:Boolean;
  end;
var
  promptBatch,promptMap:TVkBuf;
  promptHost:array[0..1] of TVkBuf;
  promptSet:VkHandle;
  promptMM:array of VkHandle;
  promptFused:Boolean;
  promptPending:Integer;
  promptDst:PSingle;
  promptCalls,promptRows,promptTokens,promptLinked:Int64;
  routeScratch:array of LongWord;

procedure InitPrompt;
var i:Integer; bytes:QWord;
begin
  if not nativeOn or (GetEnvironmentVariable('QWEN_PREFILL')='0') or
    (eRows>65535) or (eRows<1) or (eD mod 64<>0) or (eFf mod 64<>0) or
    (Int64(eRows)*eD*8>128*1048576) then Exit;
  try
    bytes:=QWord(eRows)*12*4;
    SetLength(routeScratch,eRows*12);
    if not MakeBuffer(promptBatch,QWord(eRows)*eD*8,VK_BUFFER_USAGE_STORAGE or
      VK_BUFFER_USAGE_TRANSFER_SRC or VK_BUFFER_USAGE_TRANSFER_DST,VK_MEM_DEVICE_LOCAL,False,True)
      then raise Exception.Create('insufficient batch memory');
    if not MakeBuffer(promptMap,bytes,VK_BUFFER_USAGE_STORAGE or VK_BUFFER_USAGE_TRANSFER_DST,
      VK_MEM_DEVICE_LOCAL,False,True) then raise Exception.Create('insufficient route memory');
    for i:=0 to 1 do
      MakeBuffer(promptHost[i],bytes,VK_BUFFER_USAGE_TRANSFER_SRC,
        VK_MEM_HOST_VISIBLE or VK_MEM_HOST_COHERENT,True,False);
    promptSet:=NewSet;
    WriteSet(promptSet,promptBatch.buf,promptMap.buf,eArena.buf,eArena.buf);
    MakePipeline(85,SpvPrompt85,SizeOf(SpvPrompt85));
    MakePipeline(86,SpvPrompt86,SizeOf(SpvPrompt86));
    VkPromptOn:=True;
    if GetEnvironmentVariable('QWEN_PROMPT_GEMM')='0' then Exit;
    SetLength(promptMM,Length(eSegs));
    for i:=0 to High(eSegs) do
    begin
      promptMM[i]:=NewSet;
      WriteSet(promptMM[i],eSegs[i].q.buf,promptMap.buf,eArena.buf,eArena.buf);
    end;
    {$I promptpipes.inc}
    promptFused:=True;
  except
    on ex:Exception do WriteLn(StdErr,'Vulkan prompt fallback: ',ex.Message);
  end;
end;

procedure BuildPrompt(var pc:TPromptChunk; parity,rows,tokens,num:Integer;
  jobs:PVkExpJob; const slots,rowOf:array of Integer);
var meta:PLongWord; i,j,t,r,w,pass,codec,seg,tile,pipe,gi,offset,off2,k:Integer;
    used:array[0..NativeChunk-1] of Boolean;
    job:PVkExpJob;
begin
  { Build lists in cached RAM, then stream once to the mapped staging buffer. }
  meta:=@routeScratch[0];
  pc.count:=0;
  pc.fused:=promptFused;
  w:=3*rows+tokens;
  FillChar(meta[3*rows],tokens*4,0);
  for i:=num-1 downto 0 do
  begin
    job:=jobs+i;
    if job^.gT<>job^.uT then pc.fused:=False;
    for j:=job^.k-1 downto 0 do
    begin
      r:=rowOf[i]+j;
      t:=job^.tokens[j];
      if (t<0) or (t>=tokens) then raise Exception.Create('invalid expert token index');
      meta[3*r]:=t;
      meta[3*r+1]:=PLongWord(job^.weights+j)^;
      meta[3*r+2]:=meta[3*rows+t];
      meta[3*rows+t]:=r+1;
    end;
  end;
  { Pack one descriptor per tile, grouped by physical weight segment and codec.
    Only the descriptor order changes. Output rows keep their original order. }
  if pc.fused then for pass:=0 to 1 do
  begin
    if pass=1 then pc.downStart:=pc.count;
    FillChar(used,SizeOf(used),0);
    for i:=0 to num-1 do if not used[i] then
    begin
      seg:=locations[slots[i]].segment;
      if pass=0 then codec:=jobs[i].gT else codec:=jobs[i].dT;
      pipe:=87+pass*5+RepackCode(codec);
      tile:=32;
      if jobs[i].k<=16 then begin tile:=16; Inc(pipe,10); end;
      gi:=pc.count; Inc(pc.count);
      pc.groups[gi].segment:=seg;
      pc.groups[gi].pipe:=pipe;
      pc.groups[gi].table:=w;
      for j:=i to num-1 do
      begin
        job:=jobs+j;
        if used[j] or (locations[slots[j]].segment<>seg) or
          ((job^.k<=16)<>(tile=16)) or
          ((pass=0) and (job^.gT<>codec)) or ((pass=1) and (job^.dT<>codec)) then Continue;
        used[j]:=True;
        offset:=locations[slots[j]].offset;
        off2:=offset+RawBytesOf(job^.gT,eD,eFf);
        if pass=1 then offset:=off2+RawBytesOf(job^.uT,eD,eFf);
        k:=0;
        while k<job^.k do
        begin
          meta[w]:=rowOf[j]+k;
          meta[w+1]:=Min(tile,job^.k-k);
          meta[w+2]:=offset;
          meta[w+3]:=off2;
          Inc(w,4); Inc(k,tile);
        end;
      end;
      pc.groups[gi].tiles:=(w-pc.groups[gi].table) div 4;
    end;
  end;
  Move(meta^,promptHost[parity].mapped^,w*4);
  pc.words:=w;
end;

procedure PromptRoute(scatter,first:Boolean; rows,tokens,src:Integer);
var po:TPushOps;
begin
  FillChar(po,SizeOf(po),0);
  po.u[0]:=eD div 4; po.u[1]:=rows; po.u[2]:=tokens*eD div 4;
  po.u[3]:=Ord(first); po.u[4]:=src div 4;
  vkCmdBindDescriptorSets(cmd,1,pipeLayout,0,1,@promptSet,0,nil);
  vkCmdPushConstants(cmd,pipeLayout,VK_STAGE_COMPUTE,0,SizeOf(po),@po);
  vkCmdBindPipeline(cmd,1,pipes[85+Ord(scatter)]);
  if scatter then TimedDispatch(35,tokens,1,1) else TimedDispatch(34,rows,1,1);
end;

procedure PromptMul(const pc:TPromptChunk; hidden,dest:Integer);
var i:Integer; po:TPushOps;
begin
  FillChar(po,SizeOf(po),0);
  po.u[0]:=eFf; po.u[1]:=eD; po.u[3]:=hidden;
  for i:=0 to pc.count-1 do with pc.groups[i] do
  begin
    if i=pc.downStart then
    begin
      DispatchBarrier;
      po.u[0]:=eD; po.u[1]:=eFf; po.u[2]:=hidden div 4; po.u[3]:=dest;
    end;
    po.u[4]:=table;
    vkCmdBindDescriptorSets(cmd,1,pipeLayout,0,1,@promptMM[segment],0,nil);
    vkCmdPushConstants(cmd,pipeLayout,VK_STAGE_COMPUTE,0,SizeOf(po),@po);
    vkCmdBindPipeline(cmd,1,pipes[pipe]);
    TimedDispatch(36+Ord(i>=pc.downStart),po.u[0] div 64,tiles,1);
  end;
end;
