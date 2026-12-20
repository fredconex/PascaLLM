{$I experts.inc}
type
  TRouteEntry=packed record token:LongInt; coeff:Single; end;
  TResident=record gate,up,down:PByte; end;
  TDecodeEntry=packed record
    data:TResident;
    gt,ut,dt:LongInt;
    coeff:Single;
  end;
var
  compileCreate:function(var prog:Pointer; src,title:PAnsiChar; nh:LongInt; headers,names:Pointer):LongInt;cdecl;
  compileRun:function(prog:Pointer; count:LongInt; opts:Pointer):LongInt;cdecl;
  compileSize,logSize:function(prog:Pointer; var len:PtrUInt):LongInt;cdecl;
  compileCode,logCode:function(prog,buf:Pointer):LongInt;cdecl;
  compileDestroy:function(var prog:Pointer):LongInt;cdecl;
  modLoad:function(var handle:Pointer; code:Pointer):LongInt;cdecl;
  modFunc:function(var fn:Pointer; handle:Pointer; sym:PAnsiChar):LongInt;cdecl;
  launch:function(fn:Pointer; gx,gy,gz,bx,by,bz,sm:LongWord; stream,args,extra:Pointer):LongInt;cdecl;
  kernels:array[0..21] of Pointer;
  expertModule:Pointer;
  moeOn:Boolean;
  moeD,moeF,moeRows,moeLayers,moeKeys:Integer;
  moeBase,moeScratch,moeX,moeY,moeW,moeInput,moeHidden,moeG,moeU,moeOut,moeMap:PByte;
  layerBytes:Int64;
  resident:array of TResident;
  occupied,slotBytes,ticks,lastUsed:array of Int64;
  heat:array of Integer;
  adaptive:Boolean;
  promotion:TCudaExpert;
  candidate,promotions,evictions:Integer;
  adaptUs:Int64;
  hostMap:array of TRouteEntry;
  decodeJobs:array of TDecodeEntry;
  expertHits,expertUploads,expertBytes,expertCalls,expertAssignments,expertFallback:Int64;

  streamCreate:function(var stream:Pointer;flags:LongWord):LongInt;cdecl;
  streamSync,streamQuery,streamDestroy:function(stream:Pointer):LongInt;cdecl;
  copyAsync:function(dst,src:Pointer;bytes:PtrUInt;kind:LongInt;stream:Pointer):LongInt;cdecl;
  decodeStream,pinnedIn,pinnedOut:Pointer;
  profileHits,profileUploads,profileCalls,profileBytes:Int64;
  inputUs,kernelUs,waitUs,copyUs,decCalls,submitUs:Int64;
  gateUs,downUs,combineUs:Int64;
  slowCount,observed,stallLimit:Integer;
  paused,syncTrace:Boolean;
const
  PIPE_STAGES=4;   { pinned staging buffers for prompt-time expert uploads }
  PIPE_SCRATCH=3;  { device scratch slots for experts that do not fit the cache }
var
  scratchSlot,scratchSpan:Int64;
  pipeOn:Boolean;
  copyStream:Pointer;
  stagePin:array[0..PIPE_STAGES-1] of Pointer;
  stageEv:array[0..PIPE_STAGES-1] of Pointer;
  stageBusy:array[0..PIPE_STAGES-1] of Boolean;
  scratchEv:array[0..PIPE_SCRATCH-1] of Pointer;
  scratchBusy:array[0..PIPE_SCRATCH-1] of Boolean;
  stageNext,scratchNext:Integer;
  copyThreads,pinChecked,pinReported:Boolean;
  hostReg:function(p:Pointer;bytes:PtrUInt;flags:LongWord):LongInt;cdecl;
  hostUnreg:function(p:Pointer):LongInt;cdecl;
  evCreate:function(var ev:Pointer;flags:LongWord):LongInt;cdecl;
  evRecord:function(ev,stream:Pointer):LongInt;cdecl;
  evSync:function(ev:Pointer):LongInt;cdecl;
  streamWait:function(stream,ev:Pointer;flags:LongWord):LongInt;cdecl;

function CudaDecodeAllowed:Boolean;
begin
  Result:=not paused;
end;

procedure CudaResetStats;
begin
  promotions:=0; evictions:=0; adaptUs:=0;
  profileHits:=expertHits; profileUploads:=expertUploads;
  profileBytes:=expertBytes;profileCalls:=expertCalls;
  inputUs:=0;kernelUs:=0;waitUs:=0;copyUs:=0;decCalls:=0;
  gateUs:=0;downUs:=0;combineUs:=0;
end;

procedure CudaPrintStats(tokens:Integer);
var divBy:Double;
begin
  if (tokens<1) or (moeBase=nil) then Exit;
  divBy:=1000.0*tokens;
  WriteLn(StdErr,Format('  CUDA expert interval: %d batches, %d hits, %d uploads, %.2f MiB',
    [expertCalls-profileCalls,expertHits-profileHits,expertUploads-profileUploads,(expertBytes-profileBytes)/1048576.0]));
  if promotions>0 then WriteLn(StdErr,Format('  CUDA adaptive: %d promotions, %d evictions, %.3f ms/token',
    [promotions,evictions,adaptUs/divBy]));
  if decCalls>0 then WriteLn(StdErr,Format('  CUDA decode host ms/token: inputs %.3f, launches %.3f, wait %.3f, result %.3f (%d calls)',
    [inputUs/divBy,kernelUs/divBy,waitUs/divBy,copyUs/divBy,decCalls]));
  if syncTrace and (decCalls>0) then WriteLn(StdErr,Format('  CUDA synchronized launch ms/token: gate/up %.3f, down %.3f, sum %.3f',
    [gateUs/divBy,downUs/divBy,combineUs/divBy]));
  if paused then WriteLn(StdErr,'  CUDA decode guard active. Expert decode on CPU, prompt offload retained.');
end;

procedure InitDecodeStream(d,top:Integer);
begin
  stallLimit:=Max(0,StrToIntDef(GetEnvironmentVariable('QWEN_CUDA_STALL_US'),1000));
  syncTrace:=GetEnvironmentVariable('QWEN_CUDA_TRACE')='1';
  if GetEnvironmentVariable('QWEN_CUDA_ASYNC')='0' then Exit;
  try
    Pointer(streamCreate):=Sym(hRt,'cudaStreamCreateWithFlags');
    Pointer(streamSync):=Sym(hRt,'cudaStreamSynchronize');
    Pointer(streamQuery):=Sym(hRt,'cudaStreamQuery');
    Pointer(streamDestroy):=Sym(hRt,'cudaStreamDestroy');
    Pointer(copyAsync):=Sym(hRt,'cudaMemcpyAsync');
    Check(streamCreate(decodeStream,1),'nonblocking stream');
    Check(cudaMallocHost(pinnedIn,d*4+40*(top+1)),'decode input staging');
    Check(cudaMallocHost(pinnedOut,d*4),'decode output staging');
  except on ex:Exception do
    begin
      if pinnedIn<>nil then cudaFreeHost(pinnedIn);
      if decodeStream<>nil then streamDestroy(decodeStream);
      pinnedIn:=nil;decodeStream:=nil;
      WriteLn(StdErr,'CUDA synchronous fallback: ',ex.Message);
    end;
  end;
end;

procedure InitPipe;
var i:Integer;
begin
  pipeOn:=False;
  copyThreads:=GetEnvironmentVariable('QWEN_CUDA_COPYTHREADS')<>'0';
  if GetEnvironmentVariable('QWEN_CUDA_PIPE')='0' then Exit;
  try
    Pointer(streamCreate):=Sym(hRt,'cudaStreamCreateWithFlags');
    Pointer(copyAsync):=Sym(hRt,'cudaMemcpyAsync');
    Pointer(evCreate):=Sym(hRt,'cudaEventCreateWithFlags');
    Pointer(evRecord):=Sym(hRt,'cudaEventRecord');
    Pointer(evSync):=Sym(hRt,'cudaEventSynchronize');
    Pointer(streamWait):=Sym(hRt,'cudaStreamWaitEvent');
    Check(streamCreate(copyStream,1),'copy stream');
    for i:=0 to PIPE_STAGES-1 do
    begin
      Check(cudaMallocHost(stagePin[i],PtrUInt(scratchSlot)),'expert staging');
      Check(evCreate(stageEv[i],2),'stage event');  { 2 = cudaEventDisableTiming }
      stageBusy[i]:=False;
    end;
    for i:=0 to PIPE_SCRATCH-1 do
    begin
      Check(evCreate(scratchEv[i],2),'scratch event');
      scratchBusy[i]:=False;
    end;
    stageNext:=0; scratchNext:=0;
    pipeOn:=True;
  except on ex:Exception do
    begin
      pipeOn:=False;
      WriteLn(StdErr,'CUDA prompt upload pipeline disabled: ',ex.Message);
    end;
  end;
end;

{ Copy three source ranges back to back into dst using the thread pool. One
  thread reads mapped file pages at only a few GB/s, which became the limit
  once the copies overlapped GPU work. }
procedure ParallelCopy3(dst,a:PByte;na:Int64;b:PByte;nb:Int64;c:PByte;nc:Int64);
var total:Int64;
  procedure Work(first,limit:NativeInt);
  var lo,hi:Int64;
    procedure Part(src:PByte;off,len:Int64);
    begin
      lo:=first; if off>lo then lo:=off;
      hi:=limit; if off+len<hi then hi:=off+len;
      if hi>lo then Move((src+(lo-off))^,(dst+lo)^,hi-lo);
    end;
  begin
    Part(a,0,na); Part(b,na,nb); Part(c,na+nb,nc);
  end;
begin
  total:=na+nb+nc;
  if (total<262144) or not copyThreads then
  begin
    Move(a^,dst^,na); Move(b^,(dst+na)^,nb); Move(c^,(dst+na+nb)^,nc);
  end
  else ParallelFor(total,131072,@Work);
end;

{ Copy one expert (gate, up, down are contiguous at dst) to the device without
  stalling the compute stream: host memcpy into a pinned staging buffer, async
  copy on its own stream, and the compute stream waits on an event.  spill is
  the scratch slot index when dst is a temporary slot, otherwise -1. }
procedure PipeUpload(dst:PByte; const job:TCudaExpert; gb,ub,db:Int64; spill:Integer);
var k:Integer; p:PByte;
begin
  k:=stageNext mod PIPE_STAGES; Inc(stageNext);
  if stageBusy[k] then Check(evSync(stageEv[k]),'stage wait');
  p:=PByte(stagePin[k]);
  ParallelCopy3(p,job.gate,gb,job.up,ub,job.down,db);
  { a scratch slot may still be read by the previous expert that used it }
  if (spill>=0) and scratchBusy[spill] then
    Check(streamWait(copyStream,scratchEv[spill],0),'scratch wait');
  Check(copyAsync(dst,p,gb+ub+db,cudaMemcpyHostToDevice,copyStream),'expert copy');
  Check(evRecord(stageEv[k],copyStream),'stage record');
  stageBusy[k]:=True;
  Check(streamWait(nil,stageEv[k],0),'compute wait');
end;

{ Page-lock a large host array (activations) so cudaMemcpy to and from it runs
  at full PCIe speed instead of through the driver's pageable staging. Returns
  False, harmlessly, when unavailable or refused. QWEN_CUDA_PINACT=0 disables. }
function CudaPinHost(p:Pointer;bytes:PtrUInt):Boolean;
var code:LongInt;
begin
  Result:=False;
  if not gpuOn or (p=nil) or (bytes<1048576) then Exit;
  if not pinChecked then
  begin
    pinChecked:=True;
    hostReg:=nil;hostUnreg:=nil;
    if GetEnvironmentVariable('QWEN_CUDA_PINACT')<>'0' then
    try
      Pointer(hostReg):=Sym(hRt,'cudaHostRegister');
      Pointer(hostUnreg):=Sym(hRt,'cudaHostUnregister');
    except hostReg:=nil;hostUnreg:=nil; end;
  end;
  if not Assigned(hostReg) or not Assigned(hostUnreg) then Exit;
  code:=hostReg(p,bytes,1);
  Result:=code=0;
  if not pinReported then
  begin
    pinReported:=True;
    if Result then WriteLn(StdErr,'CUDA: activation buffers are page-locked for transfers')
    else WriteLn(StdErr,'CUDA: could not page-lock activation buffers (error ',code,'), using pageable transfers');
  end;
end;

procedure CudaUnpinHost(p:Pointer);
begin
  if Assigned(hostUnreg) and (p<>nil) then hostUnreg(p);
end;

procedure AwaitDecode;
var start:Int64; status:Integer;
begin
  if decodeStream=nil then begin Check(cudaDeviceSynchronize(),'decode sync');Exit;end;
  start:=NowUs;
  repeat
    status:=streamQuery(decodeStream);
    if status=0 then Exit;
    if status<>600 then Check(status,'decode query');
  until NowUs-start>=200;
  Check(streamSync(decodeStream),'decode sync');
end;

procedure DriverCheck(code:LongInt; const op:string);
begin
  if code<>0 then raise ECuda.CreateFmt('%s returned %d',[op,code]);
end;

procedure LoadExperts;
const labels:array[0..21] of PAnsiChar=('unpack','gather','activate','scatter','gatevec','downvec','combine','toHalf','hcNorm','hcPack','hcMix','causal','history','qkNorm','deltaScan','outputGate','sparseStore','sparseIndex','sparseScores','sparseChoose','sparsePart','sparseMerge');
var rtc:TLibHandle; lib:string; prog:Pointer; code,option:AnsiString; opts:array[0..1] of PAnsiChar;
    major,minor,status,i:LongInt; len:PtrUInt;
begin
  if kernels[High(kernels)]<>nil then Exit;
  {$IFDEF WINDOWS}
  if Pos('_13',nameRt)>0 then
    rtc:=TryLoad(['nvrtc64_130_0.dll','nvrtc64_13.dll','nvrtc64_120_0.dll'],lib)
  else rtc:=TryLoad(['nvrtc64_120_0.dll','nvrtc64_112_0.dll'],lib);
  {$ELSE}
  if Pos('.13',nameRt)>0 then rtc:=TryLoad(['libnvrtc.so.13','libnvrtc.so.12','libnvrtc.so'],lib)
  else rtc:=TryLoad(['libnvrtc.so.12','libnvrtc.so.11.2','libnvrtc.so'],lib);
  {$ENDIF}
  if rtc=NilHandle then raise ECuda.Create('NVRTC missing. Add the CUDA Toolkit bin directory to PATH.');
  Pointer(compileCreate):=Sym(rtc,'nvrtcCreateProgram');
  Pointer(compileRun):=Sym(rtc,'nvrtcCompileProgram');
  Pointer(compileSize):=Sym(rtc,'nvrtcGetPTXSize');
  Pointer(compileCode):=Sym(rtc,'nvrtcGetPTX');
  Pointer(logSize):=Sym(rtc,'nvrtcGetProgramLogSize');
  Pointer(logCode):=Sym(rtc,'nvrtcGetProgramLog');
  Pointer(compileDestroy):=Sym(rtc,'nvrtcDestroyProgram');
  Pointer(modLoad):=Sym(hDriver,'cuModuleLoadData');
  Pointer(modFunc):=Sym(hDriver,'cuModuleGetFunction');
  Pointer(launch):=Sym(hDriver,'cuLaunchKernel');
  Check(cudaDeviceGetAttribute(major,cudaDevAttrComputeCapabilityMajor,0),'compute major');
  Check(cudaDeviceGetAttribute(minor,cudaDevAttrComputeCapabilityMinor,0),'compute minor');
  if major<7 then raise ECuda.Create('CUDA expert kernels require SM 7.0 or newer');
  option:='--gpu-architecture=compute_'+IntToStr(Min(86,major*10+minor));
  opts[0]:=PAnsiChar(option); opts[1]:='--std=c++14';
  prog:=nil;
  DriverCheck(compileCreate(prog,PAnsiChar(ExpertSource),'experts.cu',0,nil,nil),'NVRTC create');
  try
    status:=compileRun(prog,2,@opts[0]);
    if status<>0 then
    begin
      len:=0; logSize(prog,len); SetLength(code,len);
      if len>0 then logCode(prog,PAnsiChar(code));
      raise ECuda.CreateFmt('NVRTC compile %d %s',[status,code]);
    end;
    DriverCheck(compileSize(prog,len),'NVRTC PTX size');
    SetLength(code,len);
    DriverCheck(compileCode(prog,PAnsiChar(code)),'NVRTC PTX');
    DriverCheck(modLoad(expertModule,PAnsiChar(code)),'CUDA module load');
    for i:=0 to High(kernels) do DriverCheck(modFunc(kernels[i],expertModule,labels[i]),string(labels[i]));
  finally
    compileDestroy(prog);
  end;
end;

procedure RunKernel(id,gx,gy:Integer; const args:array of Pointer);
begin
  if (id>=4) and (id<=6) then
    DriverCheck(launch(kernels[id],gx,gy,1,128,1,1,0,decodeStream,@args[0],nil),'decode launch')
  else DriverCheck(launch(kernels[id],gx,gy,1,128,1,1,0,nil,@args[0],nil),'prompt launch');
end;

function CudaMoEInit(d,f,layers,keys,rows,top:Integer; out msg:string):Boolean;
var freeB,totalB:PtrUInt; bytes,limit,reserve:Int64; mem:Pointer;
  function Take(size:Int64):PByte;
  begin
    Result:=moeBase+bytes;
    Inc(bytes,(size+255) and not Int64(255));
  end;
  procedure Layout;
  begin
    bytes:=0;
    moeX:=Take(Int64(d)*rows*4); moeY:=Take(Int64(d)*rows*4);
    moeInput:=Take(Int64(d)*rows*2);
    moeHidden:=Take(Int64(f)*rows*2);
    moeG:=Take(Int64(f)*Max(rows,top+1)*4); moeU:=Take(Int64(f)*rows*4);
    moeOut:=Take(Int64(d)*Max(rows,top+1)*4);
    moeW:=Take(Int64(d)*f*2);
    moeMap:=Take(Int64(Max(rows,5))*(top+1)*8);
    scratchSlot:=(Int64(d)*f*3*34 div 32+255) and not Int64(255);
    scratchSpan:=scratchSlot*PIPE_SCRATCH;
    moeScratch:=Take(scratchSpan);
  end;
begin
  Result:=False; msg:='unsupported layout or disabled';
  if not gpuOn or moeOn or (d<=0) or (f<=0) or (d mod 256<>0) or (f mod 256<>0)
    or (layers<1) or (keys<1) or (top<1) or (top>keys) or (rows<1) or (rows>8192) or (Int64(rows)*Max(d,f)>High(Integer) div 4)
    or (Int64(d)*f>High(Integer) div 4) or (GetEnvironmentVariable('QWEN_CUDA_MOE')='0') then Exit;
  try
    LoadExperts;
    Layout;
    Check(cudaMemGetInfo(freeB,totalB),'expert memory');
    reserve:=Max(Int64(Max(256,StrToIntDef(GetEnvironmentVariable('QWEN_CUDA_RESERVE_MB'),1792)))*1048576,Int64(rows)*Max(d,f)*48);
    limit:=Min(gpuBudget-gpuUsed,Int64(freeB)-reserve);
    layerBytes:=((limit-bytes) div layers) and not Int64(255);
    if layerBytes<d*f*4 then raise ECuda.Create('insufficient expert memory after dense weights and scratch reserve');
    limit:=bytes+layerBytes*layers;
    SetLength(resident,layers*keys);
    SetLength(occupied,layers);
    SetLength(ticks,layers);
    SetLength(heat,layers*keys);
    SetLength(lastUsed,layers*keys);
    SetLength(slotBytes,layers*keys);
    adaptive:=GetEnvironmentVariable('QWEN_CUDA_ADAPT')<>'0';
    SetLength(hostMap,rows*(top+1));
    SetLength(decodeJobs,top+1);
    Check(cudaMalloc(mem,limit),'expert arena');
    moeBase:=mem;
    Layout;
    Inc(gpuUsed,limit);
    moeD:=d; moeF:=f; moeLayers:=layers; moeKeys:=keys; moeRows:=rows;
    InitDecodeStream(d,top);
    InitPipe;
    moeOn:=True;
    msg:=Format('native GGUF experts, %.0f MiB cache, %.0f MiB workspace, %d rows',[layerBytes*layers/1048576.0,bytes/1048576.0,rows]);
    msg:=msg+Format(', reserve %.0f MiB, async=%s, stall guard %d us',[reserve/1048576.0,BoolToStr(decodeStream<>nil,True),stallLimit]);
    msg:=msg+', adaptive='+BoolToStr(adaptive,True)+', upload pipeline='+BoolToStr(pipeOn,True);
    Result:=True;
  except on ex:Exception do msg:=ex.Message; end;
end;

function CudaMoEActive:Boolean;
begin
  Result:=gpuOn and moeOn;
end;

function CudaSupported(q:Integer):Boolean;
begin
  Result:=q in [GT_Q8_0,GT_Q4_K,GT_Q5_K,GT_Q6_K,GT_IQ4_XS];
end;

function CudaCached(key:Integer):Boolean;
begin
  Result:=CudaMoEActive and (key>=0) and (key<Length(resident)) and (resident[key].gate<>nil);
end;

procedure StopExperts(const reason:string);
begin
  if decodeStream<>nil then streamSync(decodeStream);
  moeOn:=False;
  Inc(expertFallback);
  WriteLn(StdErr,'CUDA experts disabled, retrying on CPU: ',reason);
end;

{$I adaptive.inc}
function CudaMoEBegin(const jobs:array of TCudaExpert; inp:PSingle; n:Integer):Boolean;
var i,j,t,total,offset,layer,elems,idx:Integer;
    row:TResident; job:TCudaExpert;
    gb,ub,db,bytes:Int64; ptr:PByte; jobCount:LongInt; started,stamp,prev:Int64; spill:Integer;
  function Raw(q:Integer):Int64;
  begin
    if q=GT_Q8_0 then Result:=Int64(elems) div 32*34
    else Result:=Int64(elems) div 256*BlockBytes(q);
  end;
  procedure Project(src:PByte; typ,m,k:Integer; x,y:PByte);
  begin
    RunKernel(0,(elems+127) div 128,1,[@src,@typ,@elems,@moeW]);
    CheckBlas(Gemm(moeW,CUDA_R_16F,x,CUDA_R_16F,y,m,k,job.count),'expert GEMM');
  end;
begin
  Result:=False;
  if not CudaMoEActive or (n<1) or (n>moeRows) or (Length(jobs)=0) then Exit;
  elems:=moeD*moeF;
  total:=0;
  for i:=0 to High(jobs) do
  begin
    job:=jobs[i];
    if (job.key<0) or (job.key>=Length(resident)) or (job.count<1) or (job.count>n) or
       not CudaSupported(job.gt) or not CudaSupported(job.ut) or not CudaSupported(job.dt) then Exit;
    if (n=1) and not CudaCached(job.key) then Exit;
    if total+job.count>Length(hostMap) then Exit;
    for j:=0 to job.count-1 do
    begin
      t:=job.tokens[j];
      if (t<0) or (t>=n) or ((j>0) and (t<=job.tokens[j-1])) then Exit;
      hostMap[total].token:=t;
      hostMap[total].coeff:=job.weights[j];
      Inc(total);
    end;
  end;
  try
    if n=1 then
    begin
      started:=NowUs;
      jobCount:=Length(jobs);
      if (jobCount>Length(decodeJobs)) or (SizeOf(TDecodeEntry)<>40) then Exit;
      for i:=0 to High(jobs) do
      begin
        job:=jobs[i];
        with decodeJobs[i] do
        begin
          data:=resident[job.key];gt:=job.gt;ut:=job.ut;dt:=job.dt;coeff:=job.weights^;
        end;
      end;
      if decodeStream<>nil then
      begin
        Move(inp^,pinnedIn^,moeD*4);
        Move(decodeJobs[0],(PByte(pinnedIn)+moeD*4)^,jobCount*40);
        Check(copyAsync(moeX,pinnedIn,moeD*4,cudaMemcpyHostToDevice,decodeStream),'decode input');
        Check(copyAsync(moeMap,PByte(pinnedIn)+moeD*4,jobCount*40,cudaMemcpyHostToDevice,decodeStream),'decode jobs');
      end
      else
      begin
        Check(cudaMemcpy(moeX,inp,moeD*4,cudaMemcpyHostToDevice),'decode input');
        Check(cudaMemcpy(moeMap,@decodeJobs[0],jobCount*40,cudaMemcpyHostToDevice),'decode jobs');
      end;
      if syncTrace then AwaitDecode;
      stamp:=NowUs; Inc(inputUs,stamp-started);prev:=stamp;
      RunKernel(4,moeF div 4,jobCount,[@moeMap,@moeX,@moeD,@moeF,@moeG]);
      if syncTrace then begin AwaitDecode;Inc(gateUs,NowUs-prev);prev:=NowUs;end;
      RunKernel(5,moeD div 4,jobCount,[@moeMap,@moeG,@moeD,@moeF,@moeOut]);
      if syncTrace then begin AwaitDecode;Inc(downUs,NowUs-prev);prev:=NowUs;end;
      RunKernel(6,moeD div 128,1,[@moeOut,@jobCount,@moeD,@moeY]);
      if syncTrace then begin AwaitDecode;Inc(combineUs,NowUs-prev);end;
      if decodeStream<>nil then
        Check(copyAsync(pinnedOut,moeY,moeD*4,cudaMemcpyDeviceToHost,decodeStream),'decode download');
      submitUs:=NowUs-started; Inc(kernelUs,NowUs-stamp);Inc(decCalls);
      Inc(expertHits,jobCount);Inc(expertCalls);Inc(expertAssignments,total);
      Exit(True);
    end;
    Check(cudaMemcpy(moeX,inp,n*moeD*4,cudaMemcpyHostToDevice),'expert inputs');
    Check(cudaMemset(moeY,0,n*moeD*4),'expert clear');
    Check(cudaMemcpy(moeMap,@hostMap[0],total*8,cudaMemcpyHostToDevice),'expert routes');
    offset:=0;
    for i:=0 to High(jobs) do
    begin
      job:=jobs[i];idx:=job.key; layer:=idx div moeKeys;
      row:=resident[idx];
      spill:=-1;
      if row.gate=nil then
      begin
        gb:=Raw(job.gt); ub:=Raw(job.ut); db:=Raw(job.dt); bytes:=gb+ub+db;
        if occupied[layer]+bytes<=layerBytes then
        begin
          row.gate:=moeScratch+scratchSpan+layer*layerBytes+occupied[layer];
          Inc(occupied[layer],bytes);
          row.up:=row.gate+gb; row.down:=row.up+ub;
          resident[idx]:=row; slotBytes[idx]:=bytes;
        end
        else
        begin
          if pipeOn then begin spill:=scratchNext mod PIPE_SCRATCH; Inc(scratchNext); end;
          if spill>0 then row.gate:=moeScratch+spill*scratchSlot else row.gate:=moeScratch;
          row.up:=row.gate+gb; row.down:=row.up+ub;
        end;
        if pipeOn then PipeUpload(row.gate,job,gb,ub,db,spill)
        else
        begin
          Check(cudaMemcpy(row.gate,job.gate,gb,cudaMemcpyHostToDevice),'expert gate');
          Check(cudaMemcpy(row.up,job.up,ub,cudaMemcpyHostToDevice),'expert up');
          Check(cudaMemcpy(row.down,job.down,db,cudaMemcpyHostToDevice),'expert down');
        end;
        Inc(expertBytes,bytes); Inc(expertUploads);
      end
      else Inc(expertHits);
      ptr:=moeMap+offset*8;
      RunKernel(1,moeD div 128,job.count,[@moeX,@ptr,@moeD,@moeInput]);
      Project(row.gate,job.gt,moeF,moeD,moeInput,moeG);
      Project(row.up,job.ut,moeF,moeD,moeInput,moeU);
      t:=moeF*job.count;
      RunKernel(2,(t+127) div 128,1,[@moeG,@moeU,@t,@moeHidden]);
      Project(row.down,job.dt,moeD,moeF,moeHidden,moeOut);
      RunKernel(3,moeD div 128,job.count,[@moeOut,@ptr,@moeD,@moeY]);
      if spill>=0 then
      begin
        Check(evRecord(scratchEv[spill],nil),'scratch record');
        scratchBusy[spill]:=True;
      end;
      Inc(offset,job.count);
    end;
    Inc(expertCalls); Inc(expertAssignments,total);
    Result:=True;
  except on ex:Exception do StopExperts(ex.Message); end;
end;

function CudaMoEFinish(dst:PSingle;n:Integer):Boolean;
var start,done:Int64;
begin
  Result:=False;
  try
    if n=1 then
    begin
      start:=NowUs;
      if decodeStream<>nil then AwaitDecode;
      done:=NowUs;
      Inc(waitUs,done-start);
      if decodeStream<>nil then Move(pinnedOut^,dst^,moeD*4)
      else Check(cudaMemcpy(dst,moeY,moeD*4,cudaMemcpyDeviceToHost),'expert result');
      Inc(copyUs,NowUs-done);
      { Exclude CPU work between Begin and Finish. Ignore the first token
        and require a majority of slow layers across a full window. }
      Inc(observed);
      if (stallLimit>0) and (observed>moeLayers) then
      begin
        if submitUs+NowUs-start>stallLimit then Inc(slowCount);
        if (observed-moeLayers) mod 64=0 then
        begin
          if slowCount>=48 then
          begin
            paused:=True;
            WriteLn(StdErr,'CUDA decode guard: ',slowCount,' of 64 expert calls exceeded ',stallLimit,' us. Switching single-token experts to CPU.');
          end;
          slowCount:=0;
        end;
      end;
    end
    else Check(cudaMemcpy(dst,moeY,n*moeD*4,cudaMemcpyDeviceToHost),'expert result');
    Result:=True;
  except on ex:Exception do StopExperts(ex.Message); end;
end;

function CudaExpertStats:string;
begin
  if moeBase=nil then Exit('');
  Result:=Format('; CUDA MoE %d batches, %d assignments, %d hits, %d uploads (%.2f GB), %d failures',
    [expertCalls,expertAssignments,expertHits,expertUploads,expertBytes/1e9,expertFallback]);
end;
