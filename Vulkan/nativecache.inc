{ A class groups triples of equal byte size, even if their codecs differ.
  Reserve space for all shared experts and two 32-job chunks per class.
  Smaller classes can hold their entire population. }
const NativeChunk = 32;
type
  TSizeClass = record
    bytes: Int64;
    population, pins, capacity, first, resident: Integer;
  end;
  TNativeSlot = record
    segment: Integer;
    offset: LongWord;
  end;
var
  nativeOn: Boolean;
  classes: array of TSizeClass;
  keyClass: array of Integer;
  locations: array of TNativeSlot;
  nativeBytes: Int64;
  weakClass: Integer = -1;

function AllocateNative(const layout: array of TExpertLayout; budget: Int64): Boolean;
var
  i,k,c,idx,firstSlot: Integer;
  stride,total,extra,remaining,used: Int64;
  seg: TExpSeg;
  function Flush: Boolean;
  begin
    if used=0 then Exit(True);
    FillChar(seg,SizeOf(seg),0);
    if not MakeBuffer(seg.q,used+16,VK_BUFFER_USAGE_STORAGE or VK_BUFFER_USAGE_TRANSFER_DST,
      VK_MEM_DEVICE_LOCAL,False,True) then Exit(False);
    seg.slots := idx-firstSlot;
    SetLength(eSegs,Length(eSegs)+1);
    eSegs[High(eSegs)] := seg;
    Inc(nativeBytes,used);
    firstSlot:=idx;
    used:=0;
    Result:=True;
  end;
begin
  Result:=False;
  if (Length(layout)<>eKeyMax) or (eD mod 256<>0) or (eFf mod 256<>0) then Exit;
  SetLength(classes,0);
  SetLength(keyClass,eKeyMax);
  for i:=0 to High(layout) do
  begin
    keyClass[i]:=-1;
    with layout[i] do
    begin
      if not (VkExpertType(g) and VkExpertType(u) and VkExpertType(down)) then Continue;
      stride:=RawBytesOf(g,eD,eFf)+RawBytesOf(u,eD,eFf)+RawBytesOf(down,eD,eFf);
    end;
    if (stride<=0) or (stride>48*1048576) or (stride mod 4<>0) then Exit;
    c:=0;
    while (c<Length(classes)) and (classes[c].bytes<>stride) do Inc(c);
    if c=Length(classes) then
    begin
      SetLength(classes,c+1);
      classes[c].bytes:=stride;
    end;
    keyClass[i]:=c;
    Inc(classes[c].population);
    if layout[i].shared then Inc(classes[c].pins);
  end;
  if Length(classes)=0 then Exit;
  total:=0; extra:=0;
  for c:=0 to High(classes) do with classes[c] do
  begin
    capacity:=Min(population,pins+2*NativeChunk);
    Inc(total,capacity*bytes);
    Inc(extra,(population-capacity)*bytes);
  end;
  if total>budget then Exit;
  remaining:=Min(extra,budget-total);
  eSlots:=0;
  for c:=0 to High(classes) do with classes[c] do
  begin
    if extra>0 then Inc(capacity,Trunc((population-capacity)*(remaining/extra)));
    first:=eSlots;
    resident:=first;
    if capacity<population then Inc(resident,Min(16,(capacity-pins) div 4));
    Inc(eSlots,capacity);
  end;
  SetLength(locations,eSlots);
  firstSlot:=0; idx:=0; used:=0; nativeBytes:=0;
  for c:=0 to High(classes) do
    for k:=1 to classes[c].capacity do
    begin
      if (used+classes[c].bytes>1024*1024*1024-16) and not Flush then Exit;
      locations[idx].segment:=Length(eSegs);
      locations[idx].offset:=used;
      Inc(used,classes[c].bytes);
      Inc(idx);
    end;
  Result:=Flush;
end;

procedure NativePipelines;
begin
  MakePipeline(22, SpvNative0, SizeOf(SpvNative0));
  MakePipeline(23, SpvNative1, SizeOf(SpvNative1));
  MakePipeline(24, SpvNative2, SizeOf(SpvNative2));
  MakePipeline(25, SpvNative3, SizeOf(SpvNative3));
  MakePipeline(26, SpvNative4, SizeOf(SpvNative4));
  MakePipeline(27, SpvNative5, SizeOf(SpvNative5));
  MakePipeline(28, SpvNative6, SizeOf(SpvNative6));
  MakePipeline(29, SpvNative7, SizeOf(SpvNative7));
  MakePipeline(30, SpvNative8, SizeOf(SpvNative8));
  MakePipeline(31, SpvNative9, SizeOf(SpvNative9));
end;
