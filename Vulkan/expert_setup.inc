function TTransformer.GpuExpertsInit(minTokens: Integer; decode: Boolean; out msg: string): Boolean;
var
  l: Integer;
  profDir: string;
  layout: array of TExpertLayout;
  j,base: Integer;
  ok: Boolean;
begin
  if FNemo <> nil then Exit(FNemo.GpuExpertsInit(msg));
  Result := False;
  msg := '';
  FExpGpu := False;
  if p.n_experts = 0 then Exit;
  ok := False;
  for l := 0 to p.n_layers - 1 do
    if (Length(FLayers[l].router.parts) > 0) and VkExpertType(FLayers[l].xDown.qtype) then ok := True;
  if not ok then
  begin
    msg := 'the expert types are not supported (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS)';
    Exit;
  end;
  if (p.dim mod 256 <> 0) or (p.expert_dim mod 256 <> 0) then
  begin
    msg := 'unsupported expert shape';
    Exit;
  end;
  FExpRows := StrToIntDef(GetEnvironmentVariable('QWEN_EXPROWS'), 4096);
  SetLength(layout,p.n_layers*(p.n_experts+1));
  for l:=0 to p.n_layers-1 do with FLayers[l] do
  begin
    if Length(router.parts)=0 then Continue;
    base:=l*(p.n_experts+1);
    for j:=base to base+p.n_experts-1 do
    begin
      if mergedGateUp then
      begin
        layout[j].g:=xGateUp.qtype;
        layout[j].u:=xGateUp.qtype;
      end
      else
      begin
        layout[j].g:=xGate.qtype;
        layout[j].u:=xUp.qtype;
      end;
      layout[j].down:=xDown.qtype;
    end;
    if Length(shGate.parts)>0 then
    begin
      j:=base+p.n_experts;
      layout[j].g:=shGate.parts[0].qtype;
      layout[j].u:=shUp.parts[0].qtype;
      layout[j].down:=shDown.parts[0].qtype;
      layout[j].shared:=True;
    end;
  end;
  if not VkExpertInit(p.dim, p.expert_dim, p.n_layers * (p.n_experts + 1), FExpRows,
    VkExpertBudget - Int64(300) * 1048576, msg, layout) then Exit;
  profDir := GetEnvironmentVariable('LOCALAPPDATA');
  if profDir = '' then profDir := GetEnvironmentVariable('HOME') + '/.cache';
  if profDir <> '' then
    VkExpertProfile(IncludeTrailingPathDelimiter(profDir) + 'pascallm' + PathDelim + 'experts-' +
      IntToStr(p.n_layers) + 'x' + IntToStr(p.n_experts) + '-' + IntToStr(p.dim) + 'x' + IntToStr(p.expert_dim) + '.prof');
  FExpMin := minTokens;
  FExpDecode := decode;
  FExpGpu := True;
  Result := True;
end;

