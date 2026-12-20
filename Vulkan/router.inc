function TTransformer.RecordRoutes(routerOff,tokens:NativeInt):PSingle;
var m:NativeInt;
begin
  m:=tokens;
  SetLength(FBatchRoutes,m*(2*p.n_experts_used+1));
  VkFrameOpB(25,[FBp.oMIX,FBp.oXN,routerOff,p.dim,p.n_experts,p.n_experts_used,FBp.oGATE],
    [],0,0,(p.n_experts+32) div 32,(m+31) div 32,m);
  VkFrameOpB(26,[FBp.oMIX,FBp.oXN,routerOff,p.dim,p.n_experts,p.n_experts_used,FBp.oGATE],
    [],0,0,(m+63) div 64,1,m);
  Result:=VkFrameGet(FBp.oGATE,Length(FBatchRoutes));
end;

