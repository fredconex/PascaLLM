{ A plan is identified by the ordered segment/codec/count of each dispatch.
  Weights, physical addresses and output row indices change every step and
  travel with the input in a compact staging prefix. }
const
  PlanVectors=3+2*MaxGrouped;
  PlanWays=4;
type
  TPlanKey=record
    frameOff:NativeInt;
    hybrid:Boolean;
    counts:array[0..1] of Integer;
    groups:array[0..1,0..MaxGrouped-1] of record
      segment,pipe,count:Integer;
      codecs:LongWord;
    end;
  end;
  TPlanEntry=record
    key:TPlanKey;
    handle:VkHandle;
    last:Int64;
    pairs:Integer;
    kinds:array[0..2*MaxGrouped] of Byte;
  end;
var
  hybridLinks:Int64;
  plans:array[0..1023] of TPlanEntry;
  planClock:Int64;

{ The linked command has been recorded but is submitted only with the next
  frame. Append the CPU result to its coherent staging buffer before submit. }
procedure VkStageSubtotal(src:PSingle);
begin
  if linkedCmd=nil then raise Exception.Create('Missing linked expert command');
  Move(src^,(PSingle(eInP[0].mapped)+PlanVectors*4+eD)^,eD*4);
  Inc(hybridLinks);
end;

function VkTryExpertPlan(jobs:PVkExpJob; count:Integer; inp,weights:PSingle; frameOff:NativeInt=-1; hybrid:Boolean=False):Boolean;
var
  slots:array[0..MaxGrouped-1] of Integer;
  groups:array[0..1] of TGroupList;
  key:TPlanKey;
  i,b,g,idx,base,chosen,meta,pipe:Integer;
  hash:LongWord;
  hidden,output,reduced:NativeInt;
  p:PLongWord;
  info:TCmdAllocInfo;
  po:TPushOps;
  hit,fresh:Boolean;
  oldCmd:VkHandle;
  ts:Int64;
begin
  Result:=False;
  if not planOn or not groupedOn or not nativeOn or (count<2) or
     (count>MaxGrouped) or (count>eRows) or (eD<256) or ePend then Exit;
  if (frameOff>=0) and (not VkLinkExperts or (fArena.buf=nil) or
    (QWord(frameOff+eD)*4>fArena.size)) then Exit;
  if hybrid and ((frameOff<0) or (count>=eRows) or
    (QWord(PlanVectors*4+2*eD)*4>eInP[0].size)) then Exit;
  ts:=NowUs;
  for i:=0 to count-1 do
  begin
    if (jobs[i].k<>1) or (jobs[i].tokens^<>0) or not VkExpertCached(jobs[i].key) then Exit;
    slots[i]:=eSlotOfKey[jobs[i].key];
  end;
  reduced:=NativeInt(eRows)*eD;
  hidden:=reduced+NativeInt(2)*eRows*eFf;
  output:=hidden+NativeInt(eRows)*eFf;
  FillChar(key,SizeOf(key),0);
  p:=PLongWord(eInP[0].mapped);
  Move(weights^,p^,count*4);
  Move(inp^,p[PlanVectors*4],eD*4);
  key.frameOff:=frameOff;
  key.hybrid:=hybrid;
  if hybrid then p[count]:=$3F800000;
  hash:=count+Ord(frameOff>=0)*17;
  for b:=0 to 1 do
  begin
    key.counts[b]:=BuildGroups(jobs,slots,count,hidden,output,b=0,groups[b]);
    meta:=3+b*MaxGrouped;
    for g:=0 to key.counts[b]-1 do
    begin
      key.groups[b,g].segment:=groups[b,g].segment;
      key.groups[b,g].pipe:=groups[b,g].pipeline;
      key.groups[b,g].count:=groups[b,g].count;
      key.groups[b,g].codecs:=groups[b,g].pc.codecs;
      hash:=((hash shl 5) xor (hash shr 5) xor (groups[b,g].segment*97+
        groups[b,g].pipeline*11+groups[b,g].count)) and $FFFF;
      for i:=0 to groups[b,g].count-1 do
      begin
        p[(meta+i)*4]:=groups[b,g].pc.job[i,0];
        p[(meta+i)*4+1]:=groups[b,g].pc.job[i,1];
      end;
      groups[b,g].pc.job[0,0]:=meta;
      groups[b,g].pc.job[0,1]:=0;
      if b=0 then groups[b,g].pc.xbase:=PlanVectors;
      Inc(meta,groups[b,g].count);
    end;
  end;
  base:=((hash xor (hash shr 6)) mod (Length(plans) div PlanWays))*PlanWays;
  chosen:=base;
  hit:=False;
  for idx:=base to base+PlanWays-1 do
  begin
    if (plans[idx].last>0) and CompareMem(@key,@plans[idx].key,SizeOf(key)) then
    begin
      chosen:=idx; hit:=True; Break;
    end;
    if plans[idx].last<plans[chosen].last then chosen:=idx;
  end;
  if plans[chosen].handle=nil then
  begin
    FillChar(info,SizeOf(info),0);
    info.sType:=VK_ST_COMMAND_BUFFER_ALLOCATE_INFO;
    info.commandPool:=cmdPool;
    info.commandBufferCount:=1;
    if vkAllocateCommandBuffers(dev,@info,plans[chosen].handle)<>0 then
    begin
      planOn:=False;
      Exit;
    end;
  end;
  Inc(eChunk);
  eWeak:=-2;
  for i:=0 to count-1 do TakeSlot(jobs[i].key,jobs[i].pin,fresh);
  Inc(planClock);
  plans[chosen].last:=planClock;
  ePendT0:=ts;
  Inc(eTPrep,NowUs-ts);
  ts:=NowUs;
  oldCmd:=cmd;
  cmd:=plans[chosen].handle;
  try
    if hit then
    begin
      Inc(planHits);
      replaying:=True;
      if VkDetailed then
      begin
        hostPhase:=hpExpert;
        startCmd:=NowUs;
        pairCount:=plans[chosen].pairs;
        Move(plans[chosen].kinds,pairKind,pairCount);
      end;
    end
    else
    begin
      Inc(planMiss);
      if frameOff>=0 then queryBase:=2*MaxPairs;
      BeginCmd(hpExpert,True);
      CopyBuf(eInP[0].buf,eArena.buf,0,0,(PlanVectors*4+eD)*4);
      if hybrid then CopyBuf(eInP[0].buf,eArena.buf,(PlanVectors*4+eD)*4,
        (output+count*eD)*4,eD*4);
      Barrier(VK_PIPE_TRANSFER,VK_PIPE_COMPUTE,VK_ACCESS_TRANSFER_WRITE,VK_ACCESS_SHADER_READ);
      DispatchBarrier;
      for b:=0 to 1 do
      begin
        for g:=0 to key.counts[b]-1 do
        begin
          idx:=groups[b,g].segment;
          pipe:=groups[b,g].pipeline-54+67;
          vkCmdBindDescriptorSets(cmd,1,pipeLayout,0,1,@eSegs[idx].setMM,0,nil);
          vkCmdPushConstants(cmd,pipeLayout,VK_STAGE_COMPUTE,0,32,@groups[b,g].pc);
          vkCmdBindPipeline(cmd,1,pipes[pipe]);
          TimedDispatch(23+b,groups[b,g].pc.rows,groups[b,g].count,1);
        end;
        DispatchBarrier;
      end;
      FillChar(po,SizeOf(po),0);
      po.u[0]:=eD; po.u[1]:=count+Ord(hybrid); po.u[2]:=output; po.u[3]:=reduced;
      vkCmdBindDescriptorSets(cmd,1,pipeLayout,0,1,@eOpsSet,0,nil);
      vkCmdPushConstants(cmd,pipeLayout,VK_STAGE_COMPUTE,0,SizeOf(po),@po);
      vkCmdBindPipeline(cmd,1,pipes[78]);
      TimedDispatch(29,(eD+255) div 256,1,1);
      Barrier(VK_PIPE_COMPUTE,VK_PIPE_TRANSFER,VK_ACCESS_SHADER_WRITE,VK_ACCESS_TRANSFER_READ);
      if frameOff>=0 then
      begin
        CopyBuf(eArena.buf,fArena.buf,reduced*4,frameOff*4,eD*4);
        Barrier(VK_PIPE_TRANSFER,VK_PIPE_COMPUTE,VK_ACCESS_TRANSFER_WRITE,
          VK_ACCESS_SHADER_READ or VK_ACCESS_SHADER_WRITE);
      end
      else
      begin
        CopyBuf(eArena.buf,eOutP[0].buf,reduced*4,0,eD*4);
        Barrier(VK_PIPE_TRANSFER,VK_PIPE_HOST,VK_ACCESS_TRANSFER_WRITE,VK_ACCESS_HOST_READ);
      end;
      plans[chosen].key:=key;
      plans[chosen].pairs:=pairCount;
      Move(pairKind,plans[chosen].kinds,pairCount);
    end;
    if frameOff>=0 then
    begin
      if not hit then Chk(vkEndCommandBuffer(cmd),'end expert link');
      linkedCmd:=cmd;
      linkedPairs:=pairCount;
      Move(pairKind,linkedKinds,pairCount);
      pairCount:=0;
      Inc(planLinks);
      Inc(eJobsRun,count);
      if VkDetailed then Inc(hostStats[hpExpert].recordUs,NowUs-startCmd);
    end
    else SubmitOnly;
  finally
    queryBase:=0;
    cmd:=oldCmd;
    replaying:=False;
  end;
  Inc(eTLaunch,NowUs-ts);
  if frameOff>=0 then Exit(True);
  ePendJobs:=jobs;
  ePendCount:=count;
  ePendReduced:=True;
  ePend:=True;
  Result:=True;
end;
