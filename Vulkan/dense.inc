{ Dense Qwen3 with standard per-head Q/K RMS normalization and RoPE.
  All layer activations and the FP16 KV cache stay on the Vulkan device. }
function TTransformer.DenseInit(out msg:string):Boolean;
var
  d,h,hd,nq,nk,total,scale,l,bytesPerToken:NativeInt;
  maxKV,available:Int64;
  oldRope:TSingleArray;
  function RegisterMat(const a:TLinear; cols,rows:NativeInt; out id:Integer):Boolean;
  begin
    Result:=False;
    if (Length(a.parts)<>1) or (a.rows<>rows) or (a.cols<>cols) then Exit;
    with a.parts[0] do id:=VkFrameMat(data,qtype,cols,rows,rowBytes);
    Result:=id>=0;
  end;
  function Space(width:NativeInt):NativeInt;
  begin
    Result:=total;
    Inc(total,width*FBCap);
  end;
begin
  Result:=False;
  msg:='unsupported dense Qwen3 layout or GPU cache disabled';
  d:=p.dim; hd:=p.head_dim; h:=p.hidden_dim;
  if (FKvWant<=0) or (GetEnvironmentVariable('QWEN_DENSE')='0') or
     (p.n_experts<>0) or (p.n_layers<1) or (p.n_layers>256) or
     (p.n_heads<1) or (p.n_heads>128) or (p.n_kv_heads<1) or
     (p.n_heads mod p.n_kv_heads<>0) or not ((hd=64) or (hd=128)) or
     (p.rope_dim<2) or (p.rope_dim mod 2<>0) or (p.rope_dim>hd) or
     (d mod 4<>0) or (h<4) or (h mod 4<>0) then Exit;
  nq:=hd*p.n_heads; nk:=hd*p.n_kv_heads;
  bytesPerToken:=nk*4*p.n_layers;
  maxKV:=Min(Int64(32768),Min(Int64(FKvWant),Int64(p.seq_len)));
  maxKV:=Min(maxKV,Int64(128*1048576) div (4*nk));
  scale:=(maxKV+2047) div 2048;
  FBCap:=1024;
  repeat
    total:=0;
    with FGp do
    begin
      oX:=Space(d); oXN:=Space(d); oBLK:=Space(d);
      oQ:=Space(nq); oK:=Space(nk); oV:=Space(nk); oCTX:=Space(nq);
      oGATE:=Space(h); oLO:=Space(h);
      oSplit:=Space(scale*p.n_heads*(hd+2));
    end;
    if total<=48*1024*1024 then Break;
    FBCap:=FBCap div 2;
  until FBCap<128;
  msg:='insufficient Vulkan memory for dense layers';
  if (FBCap<128) or (total*5>VkExpertBudget) then Exit;
  if not VkFrameStart(total,FBCap*d) then Exit;
  SetLength(FGp.layers,p.n_layers);
  for l:=0 to p.n_layers-1 do
    with FLayers[l],FGp.layers[l] do
    begin
      if (Length(bq)>0) or (Length(qnorm)<>hd) or (Length(knorm)<>hd)
        or (Length(attnNorm)<>d) or (Length(ffnNorm)<>d) then Exit;
      if not (RegisterMat(wq,d,nq,aQ) and RegisterMat(wk,d,nk,aK) and
        RegisterMat(wv,d,nk,aV) and RegisterMat(wo,nq,d,aO) and
        RegisterMat(gate,d,h,aGate) and RegisterMat(up,d,h,aUp) and
        RegisterMat(down,h,d,aDown)) then Exit;
      normA:=VkFrameParams(@attnNorm[0],d);
      normF:=VkFrameParams(@ffnNorm[0],d);
      pQn:=VkFrameParams(@qnorm[0],hd);
      pKn:=VkFrameParams(@knorm[0],hd);
    end;
  available:=VkExpertBudget-total-8*1048576;
  if available<=0 then Exit;
  FKvCap:=Min(maxKV,available div (bytesPerToken+4*p.rope_dim));
  if FKvCap<Min(128,p.seq_len) then Exit;
  oldRope:=FRope; FRope:=nil;
  try
    FillRope(0,FKvCap);
    FRopeOff:=VkFrameParams(@FRope[0],FKvCap*p.rope_dim);
  finally
    FRope:=oldRope;
  end;
  if not VkFrameFinish or not VkDenseInit(p.n_layers,FKvCap*nk*4) then Exit;
  for l:=0 to p.n_layers-1 do
  begin
    FGp.layers[l].attnOn:=True;
    FGp.layers[l].kvKW:=0;
    FGp.layers[l].kvVW:=FKvCap*nk div 2;
  end;
  FFrameOn:=True; FBatchOn:=True; FAttnOn:=True; FAttnReady:=True;
  msg:=Format('dense Qwen3, %d GPU layers, %d tokens per GPU batch, %d FP16 KV positions',
    [p.n_layers,FBCap,FKvCap]);
  Result:=True;
end;

procedure TTransformer.DenseForward(x:PSingle; count:Integer);
var
  l,d,h,hd,nh,nk,nq,span,parts:NativeInt;
  dst:PSingle;
begin
  d:=p.dim; h:=p.hidden_dim; hd:=p.head_dim;
  nh:=p.n_heads; nk:=p.n_kv_heads*hd; nq:=nh*hd;
  if count<=8 then span:=256 else span:=2048;
  parts:=(FPos+count+span-1) div span;
  VkFrameBegin;
  with FGp do
  begin
    VkFramePut(x,oX,d*count);
    for l:=0 to p.n_layers-1 do with layers[l] do
    begin
      VkDenseSelect(l);
      VkFrameOpB(0,[oX,oXN,normA,d],[d,d],p.eps,0,1,count,count);
      VkFrameMul(aQ,oXN,oQ,count,False);
      VkFrameMul(aK,oXN,oK,count,False);
      VkFrameMul(aV,oXN,oV,count);
      VkFrameOpB(19,[oQ,oK,oV,pQn,pKn,FRopeOff,hd,nh,p.n_kv_heads,FPos,p.rope_dim,kvVW div 4],
        [],p.eps,0,nh+p.n_kv_heads,count,count);
      VkFrameOpB(20,[oQ,oSplit,hd,nh,p.n_kv_heads,FPos,parts,span,kvVW div 4],
        [],0,1/Sqrt(hd),nh*parts,count,count);
      VkFrameOpB(21,[oSplit,oCTX,hd,nh,0,FPos,parts,span],[],0,0,nh,count,count);
      VkFrameMul(aO,oCTX,oBLK,count);
      VkFrameOp(22,[oX,oBLK,count*d],0,0,(count*d+255) div 256);
      VkFrameOpB(0,[oX,oXN,normF,d],[d,d],p.eps,0,1,count,count);
      VkFrameMul(aGate,oXN,oGATE,count,False);
      VkFrameMul(aUp,oXN,oLO,count);
      VkFrameOp(7,[oGATE,oLO,oGATE,count*h],0,0,(count*h+255) div 256);
      VkFrameMul(aDown,oGATE,oBLK,count);
      VkFrameOp(22,[oX,oBLK,count*d],0,0,(count*d+255) div 256);
    end;
    dst:=VkFrameGet(oX+(count-1)*d,d);
  end;
  VkFrameSubmit;
  VkReadFrame(dst,x+(count-1)*d,d*4);
end;
