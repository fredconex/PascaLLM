const MaxGrouped = 9;
type
  TGroupPush = record
    rows,cols,xbase,ybase,upBytes,codecs: LongWord;
    job: array[0..MaxGrouped-1,0..1] of LongWord;
  end;
  TGroup = record
    segment, pipeline, count: Integer;
    pc: TGroupPush;
  end;
  TGroupList=array[0..MaxGrouped-1] of TGroup;
var groupedOn: Boolean;

procedure InitGrouped;
begin
  groupedOn:=False;
  if GetEnvironmentVariable('QWEN_GROUPED')='0' then Exit;
  try
    MakePipeline(32,SpvGrouped0,SizeOf(SpvGrouped0));
    MakePipeline(33,SpvGrouped1,SizeOf(SpvGrouped1));
    MakePipeline(34,SpvGrouped2,SizeOf(SpvGrouped2));
    MakePipeline(35,SpvGrouped3,SizeOf(SpvGrouped3));
    MakePipeline(36,SpvGrouped4,SizeOf(SpvGrouped4));
    MakePipeline(37,SpvGrouped5,SizeOf(SpvGrouped5));
    MakePipeline(38,SpvGrouped6,SizeOf(SpvGrouped6));
    MakePipeline(39,SpvGrouped7,SizeOf(SpvGrouped7));
    MakePipeline(40,SpvGrouped8,SizeOf(SpvGrouped8));
    MakePipeline(41,SpvGrouped9,SizeOf(SpvGrouped9));
    MakePipeline(42,SpvGrouped10,SizeOf(SpvGrouped10));
    groupedOn:=True;
  except
    on ex: Exception do WriteLn(StdErr,'Grouped decode unavailable, using individual kernels. ',ex.Message);
  end;
end;

{ Build the two group lists separately. Down matrices may share a format
  even when the gate/up pairs use different layouts. }
function BuildGroups(first: PVkExpJob; const slots: array of Integer;
  count: Integer; hidden,output: NativeInt; fused: Boolean; out groups:TGroupList): Integer;
var
  i,g,used,seg,pipe: Integer;
  offset,gBytes,uBytes,types: LongWord;
  jobp: PVkExpJob;
begin
  used:=0;
  for i:=0 to count-1 do
  begin
    jobp:=first+i;
    seg:=locations[slots[i]].segment;
    offset:=locations[slots[i]].offset;
    gBytes:=RawBytesOf(jobp^.gT,eD,eFf);
    if fused then
    begin
      types:=RepackCode(jobp^.gT) or (RepackCode(jobp^.uT) shl 8);
      if jobp^.gT=jobp^.uT then pipe:=32+RepackCode(jobp^.gT) else pipe:=37;
    end
    else
    begin
      uBytes:=RawBytesOf(jobp^.uT,eD,eFf);
      Inc(offset,gBytes+uBytes);
      types:=0;
      pipe:=38+RepackCode(jobp^.dT);
    end;
    if useSG then Inc(pipe,22);
    g:=0;
    while (g<used) and ((groups[g].segment<>seg) or
      (groups[g].pipeline<>pipe) or (groups[g].pc.codecs<>types)) do Inc(g);
    if g=used then
    begin
      Inc(used);
      groups[g].count:=0;
      groups[g].segment:=seg;
      groups[g].pipeline:=pipe;
      with groups[g].pc do
      begin
        codecs:=types;
        if fused then
        begin
          rows:=eFf; cols:=eD; xbase:=0; ybase:=hidden; upBytes:=gBytes;
        end
        else
        begin
          rows:=eD; cols:=eFf; xbase:=hidden div 4; ybase:=output; upBytes:=0;
        end;
      end;
    end;
    groups[g].pc.job[groups[g].count,0]:=offset;
    groups[g].pc.job[groups[g].count,1]:=i;
    Inc(groups[g].count);
  end;
  Result:=used;
end;

procedure GroupedPass(first: PVkExpJob; const slots: array of Integer;
  count: Integer; hidden,output: NativeInt; fused: Boolean);
var groups:TGroupList; g,used,kind:Integer;
begin
  used:=BuildGroups(first,slots,count,hidden,output,fused,groups);
  if fused then kind:=23 else kind:=24;
  for g:=0 to used-1 do
  begin
    vkCmdBindDescriptorSets(cmd,1,pipeLayout,0,1,@eSegs[groups[g].segment].setMM,0,nil);
    vkCmdPushConstants(cmd,pipeLayout,VK_STAGE_COMPUTE,0,24+8*groups[g].count,@groups[g].pc);
    vkCmdBindPipeline(cmd,1,pipes[groups[g].pipeline]);
    TimedDispatch(kind,groups[g].pc.rows,groups[g].count,1);
  end;
end;
