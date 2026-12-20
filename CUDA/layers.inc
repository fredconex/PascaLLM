{ All layer operations use the cuBLAS default stream. The final blocking
  download completes each tile before its shared workspace is reused. }
const LayerTile=256;
var
  tileFloats:Integer;
  resultHost:Pointer;
  resultCapacity:PtrUInt;
  tile:array[0..5] of Pointer;

function CudaLayerBuildID:string;
begin
  Result:='5.1';
end;

function CudaLayerBuffer(src:Pointer; count:Integer):Pointer;
var bytes:Int64;
begin
  bytes:=Int64(count)*4;
  if (count<=0) or (gpuUsed+bytes>gpuBudget) then
    raise ECuda.Create('CUDA layer memory budget exceeded');
  Check(cudaMalloc(Result,bytes),'layer allocation');
  Inc(gpuUsed,bytes);
  if src<>nil then Check(cudaMemcpy(Result,src,bytes,cudaMemcpyHostToDevice),'layer vector')
  else Check(cudaMemset(Result,0,bytes),'zero layer buffer');
end;

procedure CudaLayerStart(maxWidth:Integer);
var i:Integer; base:PByte;
begin
  if not gpuOn then raise ECuda.Create('CUDA inactive');
  LoadExperts;
  if (maxWidth<1) or (maxWidth>65536) then raise ECuda.Create('unsupported layer width');
  tileFloats:=LayerTile*maxWidth;
  GrowHost(resultHost,resultCapacity,LayerTile*maxWidth*4);
  base:=CudaLayerBuffer(nil,LayerTile*maxWidth*Length(tile));
  for i:=0 to High(tile) do tile[i]:=base+i*LayerTile*maxWidth*4;
end;

function CudaLayerWeight(data:PByte; q,cols,rows,stride:Integer):Pointer;
var idx:Integer; typ:LongInt;
begin
  if FindMat(PtrUInt(data),idx) and (gpuMats[idx].mat.dev<>nil) then
  begin
    if (gpuMats[idx].mat.rows<>rows) or (gpuMats[idx].mat.cols<>cols) then
      raise ECuda.CreateFmt('cached projection shape %dx%d, expected %dx%d',
        [gpuMats[idx].mat.rows,gpuMats[idx].mat.cols,rows,cols]);
    if gpuMats[idx].mat.wtype=CUDA_R_16F then Exit(gpuMats[idx].mat.dev);
    if (gpuMats[idx].mat.wtype<>CUDA_R_16BF) or (q<>GT_BF16) then
      raise ECuda.CreateFmt('unexpected cached CUDA type %d for GGUF type %d',
        [gpuMats[idx].mat.wtype,q]);
  end;
  if not UploadMatrix(data,q,cols,rows,stride,Result,typ,True) then
    raise ECuda.CreateFmt('cannot allocate FP16 projection %dx%d, GGUF type %d, %.1f MiB budget left',
      [rows,cols,q,(gpuBudget-gpuUsed)/1048576.0]);
  Inc(gpuUsed,Int64(rows)*cols*2);
end;

procedure CudaLayerReset(const layer:TCudaLayer);
begin
  if not layer.ready then Exit;
  with layer do
  begin
    Check(cudaMemset(state,0,heads*width*width*4),'clear recurrent state');
    Check(cudaMemset(hist,0,(taps-1)*(2*groups+heads)*width*4),'clear convolution history');
  end;
end;

procedure LayerProduct(w,x,y:Pointer; rows,cols,n:Integer);
begin
  CheckBlas(Gemm(w,CUDA_R_16F,x,CUDA_R_16F,y,rows,cols,n),'layer projection');
end;

procedure DownloadLayer(y,inject:PSingle; count,gates:Integer);
begin
  Check(cudaMemcpy(resultHost,tile[0],(count+gates)*4,cudaMemcpyDeviceToHost),'layer output');
  Move(resultHost^,y^,count*4);
  if gates>0 then Move((PSingle(resultHost)+count)^,inject^,gates*4);
end;

procedure MixTile(const layer:TCudaLayer; x:PSingle; m:Integer);
var d,h,r,wide:Integer; eps:Single; norm,gates:Pointer;
begin
  d:=layer.dim; h:=layer.heads; r:=layer.rank;
  wide:=d*h; norm:=layer.norm; eps:=layer.eps;
  { The input can be overwritten after normalization. The gates remain
    immediately after the output even when a recurrent projection follows. }
  gates:=PSingle(tile[0])+m*d;
  Check(cudaMemcpy(tile[0],x,m*wide*4,cudaMemcpyHostToDevice),'mixer input');
  RunKernel(8,(h+3) div 4,m,[@tile[0],@norm,@tile[1],@tile[2],@d,@h,@eps]);
  LayerProduct(layer.w1,tile[2],tile[3],r+h,wide,m);
  RunKernel(9,(r+h+127) div 128,m,[@tile[3],@tile[2],@gates,@r,@h]);
  LayerProduct(layer.w2,tile[2],tile[3],wide,r,m);
  RunKernel(10,(d+127) div 128,m,[@tile[1],@tile[3],@tile[0],@d,@h]);
end;

procedure CudaMix(const layer:TCudaLayer; x,y,inject:PSingle; n:Integer);
var m:Integer;
begin
  while n>0 do
  begin
    m:=Min(n,LayerTile);
    MixTile(layer,x,m);
    DownloadLayer(y,inject,m*layer.dim,m*layer.heads);
    Inc(x,m*layer.dim*layer.heads); Inc(y,m*layer.dim);
    Inc(inject,m*layer.heads); Dec(n,m);
  end;
end;

procedure CudaLinear(const layer:TCudaLayer; x,y:PSingle; n:Integer; mixer:PCudaLayer; inject:PSingle);
var m,d,k,v,taps,width,row,size:Integer; eps:Single;
    norm,conv,bias,a,state,hist:Pointer;
begin
  d:=layer.width; k:=layer.groups; v:=layer.heads; taps:=layer.taps;
  width:=(2*k+v)*d; row:=width+v*d;
  norm:=layer.norm; conv:=layer.conv; bias:=layer.bias; a:=layer.ssm;
  state:=layer.state; hist:=layer.hist; eps:=layer.eps;
  while n>0 do
  begin
    m:=Min(n,LayerTile); size:=m*layer.dim;
    if mixer<>nil then MixTile(mixer^,x,m)
    else Check(cudaMemcpy(tile[0],x,size*4,cudaMemcpyHostToDevice),'linear input');
    RunKernel(7,(size+127) div 128,1,[@tile[0],@tile[1],@size]);
    LayerProduct(layer.w1,tile[1],tile[2],row,layer.dim,m);
    LayerProduct(layer.w2,tile[1],tile[3],2*v,layer.dim,m);
    RunKernel(11,(width+127) div 128,m,[@tile[2],@conv,@hist,@tile[4],@width,@row,@taps]);
    RunKernel(12,(width+127) div 128,1,[@tile[2],@hist,@width,@row,@taps,@m]);
    RunKernel(13,(2*k+3) div 4,m,[@tile[4],@d,@k,@width]);
    RunKernel(14,(d+3) div 4,v,[@tile[4],@tile[3],@bias,@a,@state,@tile[5],@d,@k,@v,@m]);
    RunKernel(15,(v+3) div 4,m,[@tile[5],@tile[2],@norm,@tile[1],@d,@k,@v,@eps]);
    LayerProduct(layer.w3,tile[1],tile[0],layer.dim,v*d,m);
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
    Inc(y,size); Dec(n,m);
  end;
end;
