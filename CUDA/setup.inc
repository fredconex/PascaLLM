function TTransformer.CudaExpertsInit(minTokens:Integer; decode:Boolean; out msg:string):Boolean;
begin
  if FNemo<>nil then begin msg:='NemoChonk experts stay on the CPU'; Exit(False); end;
  Result:=False;
  msg:='';
  if (p.n_experts<=0) or (minTokens<=0) then Exit;
  FExpRows:=Min(MAX_BATCH,8192);
  FExpMin:=minTokens;
  FExpDecode:=decode;
  Result:=CudaMoEInit(p.dim,p.expert_dim,p.n_layers,p.n_experts+1,FExpRows,p.n_experts_used,msg);
end;


procedure TTransformer.CudaLayersInit;
var i,mixers,linear,maxWidth,cap,nSparse:Integer; useMix,useLinear,useSparse:Boolean; ropeTable:Pointer;

  function Projection(const w:TLinear; rows,cols:Integer; const labelText:string='projection'):Pointer;
  begin
    try
      if (Length(w.parts)<>1) or (w.rows<>rows) or (w.cols<>cols) then
        raise ECuda.CreateFmt('expected one %dx%d matrix, found %d parts, %dx%d',
          [rows,cols,Length(w.parts),w.rows,w.cols]);
      Result:=CudaLayerWeight(w.parts[0].data,w.parts[0].qtype,cols,rows,w.parts[0].rowBytes);
    except
      on e:ECuda do raise ECuda.CreateFmt('layer %d %s: %s',[i,labelText,e.Message]);
    end;
  end;

  procedure InitMixer(var h:THyper);
  var wide:Integer;
  begin
    if not useMix or not h.hasInject then Exit;
    wide:=p.hc*p.dim;
    with h.cuda do
    begin
      dim:=p.dim; heads:=p.hc; eps:=p.eps; rank:=h.up.cols;
      if (rank<1) or (rank+heads>maxWidth) or (Length(h.norm)<>wide) then
        raise ECuda.Create('unsupported mixer shape');
      w1:=Projection(h.down,rank+heads,wide);
      w2:=Projection(h.up,wide,rank);
      norm:=CudaLayerBuffer(@h.norm[0],wide);
      ready:=True;
      Inc(mixers);
    end;
  end;

  procedure InitRec(var layer:TLayer);
  var channels:Integer;
  begin
    if not useLinear or not layer.recurrent then Exit;
    with layer.cudaRec do
    begin
      dim:=p.dim; heads:=p.gdn_v_heads; groups:=p.gdn_k_heads;
      width:=p.gdn_k_dim; taps:=p.gdn_conv; eps:=p.eps;
      channels:=(2*groups+heads)*width;
      if (width<1) or (width>128) or (width<>p.gdn_v_dim) or
        (groups<1) or (heads<1) or (taps<2) or
        (Length(layer.conv)<>taps*channels) or (Length(layer.dtBias)<>heads) or
        (Length(layer.ssmA)<>heads) or (Length(layer.ssmNorm)<>width) then
        raise ECuda.Create('unsupported recurrent shape');
      w1:=Projection(layer.qkvz,channels+heads*width,dim);
      w2:=Projection(layer.ba,2*heads,dim);
      w3:=Projection(layer.out_,dim,heads*width);
      conv:=CudaLayerBuffer(@layer.conv[0],channels*taps);
      bias:=CudaLayerBuffer(@layer.dtBias[0],heads);
      ssm:=CudaLayerBuffer(@layer.ssmA[0],heads);
      norm:=CudaLayerBuffer(@layer.ssmNorm[0],width);
      state:=CudaLayerBuffer(nil,heads*width*width);
      hist:=CudaLayerBuffer(nil,(taps-1)*channels);
      ready:=True;
      Inc(linear);
    end;
  end;

  procedure InitSparse(var l:TLayer);
  var norms:TSingleArray;
  begin
    if l.recurrent then Exit;
    with l.sparse.cfg do
    begin
      d:=p.head_dim; h:=p.n_heads; kv:=p.n_kv_heads; r:=p.rope_dim;
      ih:=p.idx_heads; id:=p.idx_dim; pool:=p.idx_pool; eps:=p.eps;
      if (pool<2) or (pool>256) or (p.idx_budget<pool) or (p.idx_budget>16384) or
         (d<1) or (d>256) or (h<1) or (h>128) or (kv<1) or (h mod kv<>0) or
         (ih<1) or (ih>64) or (id<r) or (id>256) or (r>d) or (r<2) or Odd(r) or
         (Length(l.bq)>0) or (Length(l.qnorm)<>d) or (Length(l.knorm)<>d) or
         (Length(l.iqNorm)<>id) or (Length(l.ikNorm)<>id) or
         (Int64(cap)*kv*d>500000000) then raise ECuda.Create('unsupported sparse attention shape');
      take:=p.idx_budget div pool;
      l.sparse.dim:=p.dim; l.sparse.capacity:=cap;
      l.sparse.wq:=Projection(l.wq,2*h*d,p.dim,'wq');
      l.sparse.wk:=Projection(l.wk,kv*d,p.dim,'wk');
      l.sparse.wv:=Projection(l.wv,kv*d,p.dim,'wv');
      l.sparse.wo:=Projection(l.wo,p.dim,h*d,'wo');
      l.sparse.iq:=Projection(l.iq,ih*id,p.dim,'iq');
      l.sparse.ik:=Projection(l.ik,id,p.dim,'ik');
      SetLength(norms,2*d+2*id);
      Move(l.qnorm[0],norms[0],4*d);
      Move(l.knorm[0],norms[d],4*d);
      Move(l.iqNorm[0],norms[2*d],4*id);
      Move(l.ikNorm[0],norms[2*d+id],4*id);
      l.sparse.rope:=ropeTable;
      CudaSparseInit(l.sparse,@norms[0]);
      Inc(nSparse);
    end;
  end;

begin
  if FNemo<>nil then Exit;
  if (p.arch<>archQwen4) or (FPos<>0) or not GpuActive or GpuVerify then Exit;
  useMix:=GetEnvironmentVariable('QWEN_CUDA_MIX')<>'0';
  useLinear:=GetEnvironmentVariable('QWEN_CUDA_LINEAR')<>'0';
  cap:=Min(Min(FKvWant,p.seq_len),131072);
  useSparse:=(cap>0) and (GetEnvironmentVariable('QWEN_CUDA_SPARSE')<>'0');
  nSparse:=0;
  if not (useMix or useLinear or useSparse) then Exit;
  mixers:=0; linear:=0;
  maxWidth:=Max(Max(p.hc*p.dim,p.dim+p.hc),2*(p.gdn_k_heads+p.gdn_v_heads)*p.gdn_k_dim);
  try
    CudaLayerStart(maxWidth);
    for i:=0 to High(FLayers) do
    begin
      InitRec(FLayers[i]);
      InitMixer(FLayers[i].hcAttn);
      InitMixer(FLayers[i].hcFfn);
    end;
    if useSparse then
    begin
      FillRope(0,Max(cap,FCapacity));
      ropeTable:=CudaLayerBuffer(@FRope[0],cap*p.rope_dim);
      for i:=0 to High(FLayers) do
        try
          InitSparse(FLayers[i]);
        except
          on e:ECuda do WriteLn(StdErr,'CUDA sparse fallback for layer ',i,': ',e.Message);
        end;
    end;
  except
    on e:Exception do WriteLn(StdErr,'CUDA layer setup stopped, remaining blocks use original path: ',e.Message);
  end;
  if useSparse then WriteLn(StdErr,'CUDA sparse: ',nSparse,' layers, ',cap,' FP16 KV positions per layer');
  WriteLn(StdErr,'CUDA layers: ',linear,' recurrent, ',mixers,' mixers');
end;

{$IFDEF TEST_ROUTING}
procedure TTransformer.CheckSparse(var layer:TLayer; x,y:PSingle; n,pos:Integer; setup:Boolean);
begin
  FPos:=pos;
  if setup then
  begin
    SetLength(FLayers,1);
    FLayers[0]:=layer;
    CudaLayersInit;
    layer:=FLayers[0];
    if not layer.sparse.ready then raise Exception.Create('CUDA sparse setup failed');
  end;
  FillRope(0,p.seq_len);
  if Length(FLayers)=0 then Attention(layer,x,y,n)
  else
  begin
    Attention(FLayers[0],x,y,n);
    layer:=FLayers[0];
  end;
end;

procedure TTransformer.CheckCudaLayer(var layer:TLayer; x,mixed,inject,y:PSingle; n:Integer; setup:Boolean);
begin
  if setup then
  begin
    SetLength(FLayers,1);
    FLayers[0]:=layer;
    CudaLayersInit;
    layer:=FLayers[0];
    if not (layer.cudaRec.ready and layer.hcAttn.cuda.ready) then
      raise Exception.Create('CUDA layers missing');
  end;
  HyperPre(layer.hcAttn,x,mixed,inject,n);
  LinearAttention(layer,mixed,y,n);
end;
{$ENDIF}
