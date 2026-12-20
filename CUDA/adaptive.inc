{ Track every selected expert, including CPU misses. The score halves
  every 32 decode visits to its layer. Stagger eligibility across layers
  so a normal one-token pass can transfer at most one expert. }
procedure CudaAdaptStart(layer:Integer);
var i:Integer;
begin
  if not adaptive then Exit;
  Inc(ticks[layer]);
  if ticks[layer] mod 32=0 then
    for i:=layer*moeKeys to (layer+1)*moeKeys-1 do heat[i]:=heat[i] shr 1;
  candidate:=-1;
end;

procedure CudaAdaptNote(key:Integer; const job:TCudaExpert);
var layer:Integer;
begin
  if not adaptive or (key mod moeKeys=moeKeys-1) then Exit;
  layer:=key div moeKeys;
  Inc(heat[key]);
  lastUsed[key]:=ticks[layer];
  if (ticks[layer] mod moeLayers<>layer) or (heat[key]<4) or
    (resident[key].gate<>nil) or ((candidate>=0) and (heat[key]<=heat[candidate])) then Exit;
  if not (CudaSupported(job.gt) and CudaSupported(job.ut) and CudaSupported(job.dt)) then Exit;
  candidate:=key;
  promotion:=job;
end;

procedure CudaAdaptFinish(layer:Integer);
var i,victim:Integer; bytes,gb,ub,db,stamp:Int64; row:TResident;
  function Raw(q:Integer):Int64;
  begin
    Result:=Int64(moeD)*moeF;
    if q=GT_Q8_0 then Result:=Result div 32*34
    else Result:=Result div 256*BlockBytes(q);
  end;
begin
  if not adaptive or (candidate<0) then Exit;
  gb:=Raw(promotion.gt); ub:=Raw(promotion.ut); db:=Raw(promotion.dt);
  bytes:=gb+ub+db;
  victim:=-1;
  if occupied[layer]+bytes<=layerBytes then
    row.gate:=moeScratch+scratchSpan+
      layer*layerBytes+occupied[layer]
  else
  begin
    for i:=layer*moeKeys to (layer+1)*moeKeys-2 do
      if (resident[i].gate<>nil) and (slotBytes[i]=bytes) and
         (lastUsed[i]<>ticks[layer]) and (heat[candidate]>=heat[i]+3) and
         ((victim<0) or (heat[i]<heat[victim]) or
          ((heat[i]=heat[victim]) and (lastUsed[i]<lastUsed[victim]))) then victim:=i;
    if victim<0 then Exit;
    row.gate:=resident[victim].gate;
  end;
  row.up:=row.gate+gb;
  row.down:=row.up+ub;
  stamp:=NowUs;
  try
    Check(cudaMemcpy(row.gate,promotion.gate,gb,cudaMemcpyHostToDevice),'promote gate');
    Check(cudaMemcpy(row.up,promotion.up,ub,cudaMemcpyHostToDevice),'promote up');
    Check(cudaMemcpy(row.down,promotion.down,db,cudaMemcpyHostToDevice),'promote down');
    { The decode stream is nonblocking. Publish only after the default
      stream has completed all pageable host transfers. }
    Check(cudaDeviceSynchronize(),'publish expert');
    if victim>=0 then
    begin
      resident[victim]:=Default(TResident);
      slotBytes[victim]:=0;
      Inc(evictions);
    end
    else Inc(occupied[layer],bytes);
    resident[candidate]:=row;
    slotBytes[candidate]:=bytes;
    Inc(expertBytes,bytes); Inc(expertUploads); Inc(promotions);
    Inc(adaptUs,NowUs-stamp);
  except
    on ex:Exception do StopExperts(ex.Message);
  end;
end;
