type
  TSubgroupProps=record
    sType: LongWord; pNext: Pointer;
    size,stages,operations,quad: LongWord;
  end;
  TProps2=record
    sType: LongWord; pNext: Pointer;
    props: array[0..2047] of Byte;
  end;
var
  singleBase: Integer;
  useSG,allowReplay: Boolean;

function HasArithmetic: Boolean;
var
  get2: procedure(device:VkHandle; props:Pointer); cdecl;
  p: TProps2;
  sg: TSubgroupProps;
begin
  Result:=False;
  Pointer(get2):=getProc(inst,'vkGetPhysicalDeviceProperties2');
  if not Assigned(get2) then Exit;
  FillChar(p,SizeOf(p),0);
  FillChar(sg,SizeOf(sg),0);
  p.sType:=1000059001;
  p.pNext:=@sg;
  sg.sType:=1000094000;
  get2(phys,@p);
  Result:=((sg.stages and VK_STAGE_COMPUTE)<>0) and ((sg.operations and 5)=5)
    and (sg.size>=4) and (sg.size<=64);
end;

procedure FastInit(version: LongWord);
begin
  allowReplay:=GetEnvironmentVariable('QWEN_REPLAY')<>'0';
  if GetEnvironmentVariable('QWEN_SINGLE')<>'0' then
  try
    MakePipeline(43,SpvFast43,SizeOf(SpvFast43));
    MakePipeline(44,SpvFast44,SizeOf(SpvFast44));
    MakePipeline(45,SpvFast45,SizeOf(SpvFast45));
    singleBase:=43;
  except on e:Exception do WriteLn(StdErr,'Single-token fallback: ',e.Message); end;
  if (version >= $401000) and (GetEnvironmentVariable('QWEN_SUBGROUP')<>'0') and HasArithmetic then
  try
    MakePipeline(46,SpvFast46,SizeOf(SpvFast46));
    MakePipeline(47,SpvFast47,SizeOf(SpvFast47));
    MakePipeline(48,SpvFast48,SizeOf(SpvFast48));
    MakePipeline(49,SpvFast49,SizeOf(SpvFast49));
    MakePipeline(50,SpvFast50,SizeOf(SpvFast50));
    MakePipeline(51,SpvFast51,SizeOf(SpvFast51));
    MakePipeline(52,SpvFast52,SizeOf(SpvFast52));
    MakePipeline(53,SpvFast53,SizeOf(SpvFast53));
    MakePipeline(54,SpvFast54,SizeOf(SpvFast54));
    MakePipeline(55,SpvFast55,SizeOf(SpvFast55));
    MakePipeline(56,SpvFast56,SizeOf(SpvFast56));
    MakePipeline(57,SpvFast57,SizeOf(SpvFast57));
    MakePipeline(58,SpvFast58,SizeOf(SpvFast58));
    MakePipeline(59,SpvFast59,SizeOf(SpvFast59));
    MakePipeline(60,SpvFast60,SizeOf(SpvFast60));
    MakePipeline(61,SpvFast61,SizeOf(SpvFast61));
    MakePipeline(62,SpvFast62,SizeOf(SpvFast62));
    MakePipeline(63,SpvFast63,SizeOf(SpvFast63));
    MakePipeline(64,SpvFast64,SizeOf(SpvFast64));
    useSG:=True;
    if singleBase>0 then singleBase:=46;
  except on e:Exception do WriteLn(StdErr,'Subgroup fallback: ',e.Message); end;
  if GetEnvironmentVariable('QWEN_SPLIT')<>'0' then
  try
    MakePipeline(65,SpvFast65,SizeOf(SpvFast65));
    MakePipeline(66,SpvFast66,SizeOf(SpvFast66));
    VkSplit:=True;
  except on e:Exception do WriteLn(StdErr,'Attention fallback: ',e.Message); end;
end;

function MatvecPipe(kind,n:Integer):VkHandle; inline;
begin
  if n=1 then Inc(kind,singleBase);
  Result:=pipes[kind];
end;
