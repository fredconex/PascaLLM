  cudaRun:=False;
  if CudaMoEActive and (n<=FExpRows) and (((n>1) and (n>=FExpMin)) or ((n=1) and FExpDecode and CudaDecodeAllowed)) then
  begin
    layerNo:=(NativeInt(@L)-NativeInt(@FLayers[0])) div SizeOf(TLayer);
    if n=1 then
    begin
      CudaAdaptStart(layerNo);
      for j:=0 to nJobs-1 do
      begin
        with adaptJob do
        begin
          gt:=jobs[j].gate.qtype; ut:=jobs[j].up.qtype; dt:=jobs[j].down.qtype;
          gate:=jobs[j].gate.data; up:=jobs[j].up.data; down:=jobs[j].down.data;
        end;
        CudaAdaptNote(layerNo*(p.n_experts+1)+jobs[j].expertId,adaptJob);
      end;
      CudaAdaptFinish(layerNo);
    end;
    nCpu:=0;
    for j:=0 to nJobs-1 do
    begin
      m:=layerNo*(p.n_experts+1)+jobs[j].expertId;
      if not (CudaSupported(jobs[j].gate.qtype) and CudaSupported(jobs[j].up.qtype)
        and CudaSupported(jobs[j].down.qtype) and
        (((n>1) and (Length(jobs[j].tokens)>=6)) or CudaCached(m))) then
      begin
        tmp:=jobs[nCpu];jobs[nCpu]:=jobs[j];jobs[j]:=tmp;Inc(nCpu);
      end;
    end;
    if nCpu<nJobs then
    begin
      { Give the busiest experts first choice of persistent space in this layer. }
      if n>1 then for j:=nCpu+1 to nJobs-1 do
      begin
        tmp:=jobs[j];i:=j;
        while (i>nCpu) and (Length(jobs[i-1].tokens)<Length(tmp.tokens)) do
        begin jobs[i]:=jobs[i-1]; Dec(i); end;
        jobs[i]:=tmp;
      end;
      SetLength(cjobs,nJobs-nCpu);
      for j:=nCpu to nJobs-1 do with cjobs[j-nCpu] do
      begin
        key:=layerNo*(p.n_experts+1)+jobs[j].expertId;
        gt:=jobs[j].gate.qtype;ut:=jobs[j].up.qtype;dt:=jobs[j].down.qtype;
        gate:=jobs[j].gate.data;up:=jobs[j].up.data;down:=jobs[j].down.data;
        count:=Length(jobs[j].tokens);tokens:=@jobs[j].tokens[0];weights:=@jobs[j].weights[0];
      end;
      Inc(ExpertStepUs[0],NowUs-tStep); tStep:=NowUs;
      cudaRun:=CudaMoEBegin(cjobs,inp,n);
      Inc(ExpertStepUs[4],NowUs-tStep);tStep:=NowUs;
      if not cudaRun then nCpu:=nJobs;
    end;
  end;
