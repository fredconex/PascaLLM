procedure TTransformer.CheckFrameRoute(const layer:TLayer; x,y:PSingle; tokens,routerOff:Integer; useRouter:Boolean);
var ptr:PSingle; width:Integer;
begin
  SetLength(FLayers,1);
  FLayers[0]:=layer;
  FExpGpu:=True; FExpMin:=48; FExpRows:=128;
  width:=tokens*p.dim;
  FBp.oMIX:=0; FBp.oXN:=width; FBp.oGATE:=2*width; FBp.oBLK:=3*width;
  VkFrameBegin;
  VkFramePut(x,0,width);
  if useRouter then ptr:=RecordRoutes(routerOff,tokens);
  VkFrameSubmit;
  if useRouter then VkReadFrame(ptr,@FBatchRoutes[0],Length(FBatchRoutes)*4);
  FUseRoutes:=useRouter;
  FPromptInFrame:=False;
  try
    Experts(FLayers[0],x,y,tokens,FBp.oBLK);
  finally
    FUseRoutes:=False;
  end;
  if (tokens>1) and not FPromptInFrame then raise Exception.Create('Missing GPU output');
  VkFrameBegin;
  ptr:=VkFrameGet(FBp.oBLK,width);
  VkFrameSubmit;
  VkReadFrame(ptr,y,width*4);
end;

procedure TTransformer.CheckRoute(const layer:TLayer; x,y:PSingle; reuse,gpu:Boolean; tokens:Integer=1);
begin
  SetLength(FLayers,1);
  FLayers[0]:=layer;
  FReuseRoute:=reuse;
  FExpGpu:=gpu; FExpMin:=48; FExpRows:=128; FExpDecode:=True;
  Experts(FLayers[0],x,y,tokens);
end;
