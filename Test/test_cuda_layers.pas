program test_cuda_layers;
{$mode objfpc}{$H+}{$pointermath on}
uses {$IFDEF UNIX}cthreads,{$ENDIF} SysUtils,Math,Quant_Unit,Tensor_Unit,
  Threads_Unit,Transformer_Unit,Qwen_Cuda_Backend;
const
  d=64; streams=4; rank=32; hd=128; nk=2; nv=4; taps=4;
  channels=(2*nk+nv)*hd; total=260;
var
  model:TTransformer;
  layer:TLayer;
  weights:array of Word;
  offset:Integer;
  x,m,inj,y,mRef,iRef,yRef:TSingleArray;
  msg:string;

procedure Projection(var w:TLinear; cols,rows:Integer);
var i:Integer;
begin
  for i:=0 to cols*rows-1 do weights[offset+i]:=FloatToHalf((Random-0.5)*2/Sqrt(cols));
  AddPart(w,Matrix(@weights[offset],GT_F16,cols,rows));
  Inc(offset,cols*rows);
end;

procedure Vector(var a:TSingleArray; count:Integer; center:Single);
var i:Integer;
begin
  SetLength(a,count);
  for i:=0 to count-1 do a[i]:=center+0.5*(Random-0.5);
end;

procedure Compare(const name:string; const actual,expected:TSingleArray; start,count:Integer);
var i:Integer; err,power:Double;
begin
  err:=0; power:=0;
  for i:=start to start+count-1 do
  begin
    if IsNan(actual[i]) or IsInfinite(actual[i]) then Halt(2);
    err:=err+Sqr(actual[i]-expected[i]);
    power:=power+Sqr(expected[i]);
  end;
  WriteLn(name,' relative RMS ',Sqrt(err/Max(power,1e-30)):0:6);
  if (power<=0) or (err>0.0004*power) then Halt(3);
end;

procedure Run(start,count:Integer; setup:Boolean);
begin
  model.CheckCudaLayer(layer,@x[start*d*streams],@m[start*d],@inj[start*streams],
    @y[start*d],count,setup);
  Compare('mix',m,mRef,start*d,count*d);
  Compare('inject',inj,iRef,start*streams,count*streams);
  Compare('linear',y,yRef,start*d,count*d);
end;

begin
  InitThreads(3);
  RandSeed:=732;
  model:=TTransformer(TTransformer.NewInstance);
  try
    with model.p do
    begin
      arch:=archQwen4; dim:=d; hc:=streams; hc_rank:=rank; eps:=1e-6;
      gdn_k_dim:=hd; gdn_v_dim:=hd; gdn_k_heads:=nk; gdn_v_heads:=nv;
      gdn_conv:=taps; n_layers:=1; ple_layer:=-1;
    end;
    SetLength(weights,500000);
    layer.recurrent:=True;
    layer.hcAttn.hasInject:=True;
    Vector(layer.hcAttn.norm,d*streams,1);
    Projection(layer.hcAttn.down,d*streams,rank+streams);
    Projection(layer.hcAttn.up,rank,d*streams);
    Projection(layer.qkvz,d,channels+nv*hd);
    Projection(layer.ba,d,2*nv);
    Projection(layer.out_,nv*hd,d);
    Vector(layer.conv,channels*taps,0.25);
    Vector(layer.dtBias,nv,-1); Vector(layer.ssmA,nv,-0.5);
    Vector(layer.ssmNorm,hd,1);
    SetLength(layer.rec,nv*hd*hd);
    SetLength(layer.convHist,(taps-1)*channels);
    Vector(x,total*d*streams,0);
    SetLength(m,total*d); SetLength(inj,total*streams); SetLength(y,total*d);
    SetLength(mRef,total*d); SetLength(iRef,total*streams); SetLength(yRef,total*d);
    model.CheckCudaLayer(layer,@x[0],@mRef[0],@iRef[0],@yRef[0],total,False);
    model.Reset;
    if not GpuStart(512,msg) then raise Exception.Create(msg);
    Run(0,257,True);
    Run(257,1,False);
    Run(258,2,False);
    model.Reset;
    Run(0,1,False);
    Run(1,total-1,False);
    model.Reset;
    FillChar(y[0],Length(y)*4,0);
    FillChar(inj[0],Length(inj)*4,0);
    CudaLinear(layer.cudaRec,@x[0],@y[0],total-1,@layer.hcAttn.cuda,@inj[0]);
    CudaLinear(layer.cudaRec,@x[(total-1)*d*streams],@y[(total-1)*d],1,
      @layer.hcAttn.cuda,@inj[(total-1)*streams]);
    Compare('linked gates',inj,iRef,0,total*streams);
    Compare('linked output',y,yRef,0,total*d);
    Compare('linked decode',y,yRef,(total-1)*d,d);
    WriteLn('CUDA layer checks passed');
  finally
    model.Free;
    DoneThreads;
  end;
end.
