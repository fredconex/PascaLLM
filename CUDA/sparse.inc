procedure CudaSparseInit(var s:TCudaSparse; norms:PSingle);
var perToken:Integer;
begin
  with s.cfg do
  begin
    stride:=s.capacity div pool+1;
    parts:=((take+1)*pool+127) div 128;
    perToken:=Max(h*parts*(d+2),Max(stride,Max(2*h*d,Max(ih*id,take))));
    s.batch:=Min(LayerTile,tileFloats div perToken);
    if (s.batch<1) or ((s.batch+pool)*id>tileFloats) then
      raise ECuda.Create('sparse tile too large');
    s.norm:=CudaLayerBuffer(norms,2*d+2*id);
    s.keys:=CudaLayerBuffer(nil,stride*id);
    s.tail:=CudaLayerBuffer(nil,pool*id);
    s.cache:=CudaLayerBuffer(nil,s.capacity*kv*d);
  end;
  s.ready:=True;
end;

procedure CudaSparseRun(const s:TCudaSparse; x,y:PSingle; n,pos:Integer;
  mixer:PCudaLayer; inject:PSingle);
var c:TSparseConfig; m,size,prefix,groups,remain,w,limit:Integer;
    raw,cache,norm,rope,keys:Pointer;
begin
  c:=s.cfg;
  cache:=s.cache; norm:=s.norm; rope:=s.rope; keys:=s.keys;
  if (pos<0) or (pos+n>s.capacity) then raise ECuda.Create('sparse cache bounds');
  while n>0 do
  begin
    m:=Min(n,s.batch); size:=m*s.dim;
    c.pos:=pos; c.n:=m;
    prefix:=pos mod c.pool;
    remain:=(pos+m) mod c.pool;
    groups:=(pos+m) div c.pool;
    limit:=Min(pos+m,(c.take+1)*c.pool-1);
    c.parts:=(limit+127) div 128;
    if mixer<>nil then MixTile(mixer^,x,m)
    else Check(cudaMemcpy(tile[0],x,size*4,cudaMemcpyHostToDevice),'sparse input');
    RunKernel(7,(size+127) div 128,1,[@tile[0],@tile[1],@size]);
    LayerProduct(s.wq,tile[1],tile[2],2*c.h*c.d,s.dim,m);
    LayerProduct(s.wk,tile[1],tile[3],c.kv*c.d,s.dim,m);
    LayerProduct(s.wv,tile[1],tile[4],c.kv*c.d,s.dim,m);
    RunKernel(16,(c.h+c.kv+3) div 4,m,[@c,@tile[2],@tile[3],@tile[4],@norm,@rope,@cache]);
    LayerProduct(s.iq,tile[1],tile[4],c.ih*c.id,s.dim,m);
    if prefix>0 then Check(cudaMemcpy(tile[5],s.tail,prefix*c.id*4,cudaMemcpyDeviceToDevice),'index prefix');
    raw:=PSingle(tile[5])+prefix*c.id;
    LayerProduct(s.ik,tile[1],raw,c.id,s.dim,m);
    w:=m*c.ih+(prefix+m) div c.pool;
    RunKernel(17,(w+3) div 4,1,[@c,@tile[4],@tile[5],@norm,@rope,@keys]);
    if remain>0 then Check(cudaMemcpy(s.tail,PSingle(tile[5])+(prefix+m-remain)*c.id,
      remain*c.id*4,cudaMemcpyDeviceToDevice),'index tail');
    if groups>c.take then
    begin
      RunKernel(18,(groups+3) div 4,m,[@c,@tile[4],@keys,@tile[3]]);
      RunKernel(19,m,1,[@c,@tile[3],@tile[1]]);
    end;
    RunKernel(20,c.parts,m*c.h,[@c,@tile[2],@cache,@tile[1],@tile[5]]);
    RunKernel(21,m*c.h,1,[@c,@tile[2],@tile[5],@tile[4]]);
    LayerProduct(s.wo,tile[4],tile[0],s.dim,c.h*c.d,m);
    if mixer<>nil then
    begin
      DownloadLayer(y,inject,size,m*mixer^.heads);
      Inc(inject,m*mixer^.heads);
      Inc(x,size*mixer^.heads);
    end
    else
    begin
      DownloadLayer(y,nil,size,0);
      Inc(x,size);
    end;
    Inc(y,size); Inc(pos,m); Dec(n,m);
  end;
end;

{ The first request crossing -K transfers the existing prefix once. The
  remaining tokens use the CPU cache until Reset starts a new sequence. }
procedure CudaSparseExport(const s:TCudaSparse; pos:Integer; k,v,pool,tail:PSingle);
var words:array of Word; a,i,j,n,width:Integer;
begin
  if pos=0 then Exit;
  width:=s.cfg.kv*s.cfg.d;
  SetLength(words,2*width*256);
  a:=0;
  while a<pos do
  begin
    n:=Min(256,pos-a);
    Check(cudaMemcpy(@words[0],PWord(s.cache)+2*a*width,n*width*4,cudaMemcpyDeviceToHost),'KV export');
    for i:=0 to n-1 do for j:=0 to width-1 do
    begin
      k[(a+i)*width+j]:=F16ToF32(words[i*2*width+j]);
      v[(a+i)*width+j]:=F16ToF32(words[(i*2+1)*width+j]);
    end;
    Inc(a,n);
  end;
  Check(cudaMemcpy(pool,s.keys,(pos div s.cfg.pool)*s.cfg.id*4,cudaMemcpyDeviceToHost),'pool export');
  Check(cudaMemcpy(tail,s.tail,(pos mod s.cfg.pool)*s.cfg.id*4,cudaMemcpyDeviceToHost),'tail export');
end;
