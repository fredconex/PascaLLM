{ Optional GPU support through Vulkan (any vendor).  The Vulkan loader
  (vulkan-1.dll on Windows, libvulkan.so.1 on Linux) is looked up when the
  program runs.  The compute shaders are compiled to SPIR-V ahead of time
  (shaders/matmul.comp, genshaders.py) and embedded in vkshaders.inc.

  Weights stay in their file format where the shader can read it directly:
  Q8_0 and BF16/F16.  Other quantization types are widened to F16 on upload. }
unit Vulkan_Unit;

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}
{$R-}{$Q-}
{$packrecords c}

interface

uses
  SysUtils, Qwen_Cuda_Backend;

{ budgetMB: memory in MB that is left free on the device; the weights may use the rest. }
function VkStart(budgetMB: Integer; out msg: string): Boolean;
function VkActive: Boolean;
{ Same contract as GpuTryMul in Qwen_Cuda_Backend. }
function VkTryMul(data: PByte; qtype, cols, rows, rowBytes: NativeInt; batchId: Int64;
  xs: PPSingle; n: Integer; ys: PPSingle): Boolean;
var VkLinkExperts:Boolean;
    VkRecFast: Boolean = False;
    VkPromptOn:Boolean=False;
    VkBatchRec,VkBatchRouter:Boolean;
    VkRow9,VkNorm9:Boolean;
    VkHybridMax:Integer=1;
    VkFullMin:Integer=MaxInt;
    VkSplit: Boolean = False;
    VkDetailed: Boolean = False;
    VkFuse: Boolean = True;
procedure VkReadFrame(src,dest: PSingle; bytes: NativeInt);
procedure VkResetProfile;
procedure VkPrintProfile(tokens: Integer);
procedure VkCountExpert(rows: Integer; gpu, shared: Boolean);
procedure VkCountLayer(allGpu: Boolean);
function VkSummary: string;

{ Single-token forward pass on the device: a work arena of floats, constant parameters, recurrent
  state and a list of small kernels, so a whole layer needs one submission. Offsets are in floats. }
function VkDenseInit(layers:Integer; bytes:Int64):Boolean;
procedure VkDenseSelect(layer:Integer);
procedure VkPrepareBatchPipes;
function VkFrameStart(arenaFloats, inFloats: NativeInt): Boolean;
function VkFrameParams(src: PSingle; count: NativeInt): NativeInt;
function VkFrameStateAlloc(count: NativeInt): NativeInt;
function VkFrameMat(data: PByte; qtype, cols, rows, rowBytes: NativeInt): Integer;
function VkFrameFinish: Boolean;
{ the FP16 key/value cache of the attention layers (binding 3 of the small kernels): call before VkFrameFinish }
function VkFrameKvInit(bytes: Int64): Boolean;
procedure VkFrameKvGet(byteOff: Int64; dst: PByte; bytes: Int64);
function VkPairRegister(h:Integer; data:PByte; cols,rows,rowBytes:Integer):Boolean;
procedure VkPairMul(h:Integer; xOff,yOff,tailDst:NativeInt);
procedure VkFrameBegin(layer: Integer = -1);
procedure VkFramePut(src: PSingle; arenaOff, count: NativeInt);
function VkFrameGet(arenaOff, count: NativeInt): PSingle;
procedure VkFrameMul(h: Integer; xOff, yOff: NativeInt; n: Integer = 1; syncAfter: Boolean = True);
procedure VkFrameOp(mode: Integer; const u: array of NativeInt; eps, sc: Single; groups: Integer);
procedure VkFrameOpB(mode: Integer; const u, strides: array of NativeInt; eps, sc: Single; gx, gy, tokens: Integer);
procedure VkFrameSubmit;
procedure VkFrameStateSet(off: NativeInt; src: PSingle; count: NativeInt);
procedure VkFrameStateGet(off: NativeInt; dst: PSingle; count: NativeInt);

{ Expert cache: quantized experts of d x ff in device slots; see VkExpertsRun. }
type
  TExpertLayout = record
    g,u,down: Integer;
    shared: Boolean;
  end;
  TVkExpJob = record
    key: Integer;                   // unique per expert (layer * (experts + 1) + expert)
    pin: Boolean;                   // keep the slot for good (shared experts)
    gate, up, down: PByte;          // rows exactly as in the file
    gT, uT, dT: Integer;            // their types: Q8_0, Q4_K, Q5_K, Q6_K or IQ4_XS
    weights: PSingle;
    tokens: PLongInt;               // row of the input of each of the k vectors
    k: Integer;
    res: PSingle;                   // k * d results
  end;
  PVkExpJob = ^TVkExpJob;
function VkExpertInit(d, ff, nKeys, maxRows: Integer; budgetBytes: Int64; out msg: string; const layout: array of TExpertLayout): Boolean;
function VkExpertCached(key: Integer): Boolean;
procedure VkExpertNote(key, tokens: Integer);
procedure VkExpertNoteDecode(key: Integer);
procedure VkExpertProfile(const path: string);
procedure VkExpertProfileSave;
procedure VkExpertTick(tokens: Integer);
function VkExpertAdmit(key: Integer): Boolean;
function VkExpertType(t: Integer): Boolean;
function VkExpertSlots: Integer;
procedure VkExpertsRun(jobs: PVkExpJob; count: Integer; inp: PSingle; async: Boolean = False; tokens:Integer=0; dst:PSingle=nil; srcOff:NativeInt=-1; dstOff:NativeInt=-1);
procedure VkStageSubtotal(src:PSingle);
function VkTryExpertPlan(jobs:PVkExpJob; count:Integer; inp,weights:PSingle; frameOff:NativeInt=-1; hybrid:Boolean=False):Boolean;
procedure VkExpertsFinish;
function VkExpertBudget: Int64;
{ Self test and timings (command line: pascallm vkinfo). }
type
  TVkNcJob = record
    upData, downData: PByte;
    cnt: Integer;
    toks: PInteger;
    wts: PSingle;
  end;
  PVkNcJob = ^TVkNcJob;

function VkNcCodec(qtype: Integer): Integer;
function VkNcReady: Boolean;
function VkNcMaxTokens: Integer;
function VkNcInit(maxM, lat, ff, nK: Integer; out msg: string): Boolean;
function VkNcRun(upType, downType: Integer; jobs: PVkNcJob; nJobs, m: Integer; x: PSingle;
  xStride: NativeInt; acc: PSingle): Boolean;
procedure VkNcStats(out layers: Int64; out seconds: Double; out bytes: Int64);

procedure VkProbe;

implementation

uses
  Math, StrUtils, dynlibs, Threads_Unit, Quant_Unit;

{$I vkshaders.inc}
{$I vknative.inc}
{$I vkgrouped.inc}
{$I vkfast.inc}
{$I vkphase5.inc}
{$I vkprompt.inc}
{$I vkpre7.inc}
{$I vkdecode9.inc}
{$I vknc.inc}

const
  VK_SUCCESS = 0;
  VK_ST_APPLICATION_INFO = 0;
  VK_ST_INSTANCE_CREATE_INFO = 1;
  VK_ST_DEVICE_QUEUE_CREATE_INFO = 2;
  VK_ST_DEVICE_CREATE_INFO = 3;
  VK_ST_SUBMIT_INFO = 4;
  VK_ST_MEMORY_ALLOCATE_INFO = 5;
  VK_ST_FENCE_CREATE_INFO = 8;
  VK_ST_BUFFER_CREATE_INFO = 12;
  VK_ST_SHADER_MODULE_CREATE_INFO = 16;
  VK_ST_PIPELINE_SHADER_STAGE_CREATE_INFO = 18;
  VK_ST_COMPUTE_PIPELINE_CREATE_INFO = 29;
  VK_ST_PIPELINE_LAYOUT_CREATE_INFO = 30;
  VK_ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32;
  VK_ST_DESCRIPTOR_POOL_CREATE_INFO = 33;
  VK_ST_DESCRIPTOR_SET_ALLOCATE_INFO = 34;
  VK_ST_WRITE_DESCRIPTOR_SET = 35;
  VK_ST_COMMAND_POOL_CREATE_INFO = 39;
  VK_ST_COMMAND_BUFFER_ALLOCATE_INFO = 40;
  VK_ST_COMMAND_BUFFER_BEGIN_INFO = 42;
  VK_ST_MEMORY_BARRIER = 46;

  VK_BUFFER_USAGE_TRANSFER_SRC = 1;
  VK_BUFFER_USAGE_TRANSFER_DST = 2;
  VK_BUFFER_USAGE_STORAGE = $20;
  VK_MEM_DEVICE_LOCAL = 1;
  VK_MEM_HOST_VISIBLE = 2;
  VK_MEM_HOST_COHERENT = 4;
  VK_MEM_HOST_CACHED = 8;
  VK_DESCRIPTOR_STORAGE_BUFFER = 7;
  VK_STAGE_COMPUTE = $20;
  VK_PIPE_TRANSFER = $1000;
  VK_PIPE_COMPUTE = $800;
  VK_PIPE_HOST = $4000;
  VK_ACCESS_SHADER_READ = $20;
  VK_ACCESS_SHADER_WRITE = $40;
  VK_ACCESS_TRANSFER_READ = $800;
  VK_ACCESS_TRANSFER_WRITE = $1000;
  VK_ACCESS_HOST_READ = $2000;
  VK_QUEUE_COMPUTE = 2;
  VK_WHOLE_SIZE = High(QWord);

  TILE = 4;              // vectors per workgroup in the matrix-vector shader (NVT)
  GEMM_MIN = 16;         // from this many vectors on the tiled matrix-matrix shader is used
  ROWS_PER_GROUP_X = 32768;

type
  VkResult = LongInt;
  VkHandle = Pointer;

  TAppInfo = record
    sType: LongWord; pNext: Pointer; pApplicationName: PAnsiChar; applicationVersion: LongWord;
    pEngineName: PAnsiChar; engineVersion: LongWord; apiVersion: LongWord;
  end;
  TInstanceInfo = record
    sType: LongWord; pNext: Pointer; flags: LongWord; pApplicationInfo: ^TAppInfo;
    enabledLayerCount: LongWord; ppEnabledLayerNames: Pointer;
    enabledExtensionCount: LongWord; ppEnabledExtensionNames: Pointer;
  end;
  TQueueFamily = record
    queueFlags, queueCount, timestampValidBits, gx, gy, gz: LongWord;
  end;
  TQueueInfo = record
    sType: LongWord; pNext: Pointer; flags: LongWord; queueFamilyIndex: LongWord;
    queueCount: LongWord; pQueuePriorities: PSingle;
  end;
  TDeviceInfo = record
    sType: LongWord; pNext: Pointer; flags: LongWord; queueCreateInfoCount: LongWord;
    pQueueCreateInfos: ^TQueueInfo; enabledLayerCount: LongWord; ppEnabledLayerNames: Pointer;
    enabledExtensionCount: LongWord; ppEnabledExtensionNames: Pointer; pEnabledFeatures: Pointer;
  end;
  TBufferInfo = record
    sType: LongWord; pNext: Pointer; flags: LongWord; size: QWord; usage: LongWord;
    sharingMode: LongWord; queueFamilyIndexCount: LongWord; pQueueFamilyIndices: Pointer;
  end;
  TMemReq = record
    size, alignment: QWord; memoryTypeBits: LongWord;
  end;
  TAllocInfo = record
    sType: LongWord; pNext: Pointer; allocationSize: QWord; memoryTypeIndex: LongWord;
  end;
  TShaderInfo = record
    sType: LongWord; pNext: Pointer; flags: LongWord; codeSize: PtrUInt; pCode: Pointer;
  end;
  TBinding = record
    binding, descriptorType, descriptorCount, stageFlags: LongWord; pImmutableSamplers: Pointer;
  end;
  TSetLayoutInfo = record
    sType: LongWord; pNext: Pointer; flags: LongWord; bindingCount: LongWord; pBindings: ^TBinding;
  end;
  TPushRange = record
    stageFlags, offset, size: LongWord;
  end;
  TPipeLayoutInfo = record
    sType: LongWord; pNext: Pointer; flags: LongWord; setLayoutCount: LongWord;
    pSetLayouts: ^VkHandle; pushConstantRangeCount: LongWord; pPushConstantRanges: ^TPushRange;
  end;
  TStageInfo = record
    sType: LongWord; pNext: Pointer; flags: LongWord; stage: LongWord; module: VkHandle;
    pName: PAnsiChar; pSpecializationInfo: Pointer;
  end;
  TComputeInfo = record
    sType: LongWord; pNext: Pointer; flags: LongWord; stage: TStageInfo; layout: VkHandle;
    basePipelineHandle: VkHandle; basePipelineIndex: LongInt;
  end;
  TPoolSize = record
    typ, descriptorCount: LongWord;
  end;
  TPoolInfo = record
    sType: LongWord; pNext: Pointer; flags: LongWord; maxSets: LongWord; poolSizeCount: LongWord;
    pPoolSizes: ^TPoolSize;
  end;
  TSetAllocInfo = record
    sType: LongWord; pNext: Pointer; descriptorPool: VkHandle; descriptorSetCount: LongWord;
    pSetLayouts: ^VkHandle;
  end;
  TDescBuffer = record
    buffer: VkHandle; offset, range: QWord;
  end;
  TWriteSet = record
    sType: LongWord; pNext: Pointer; dstSet: VkHandle; dstBinding, dstArrayElement,
    descriptorCount, descriptorType: LongWord; pImageInfo: Pointer; pBufferInfo: ^TDescBuffer;
    pTexelBufferView: Pointer;
  end;
  TCmdPoolInfo = record
    sType: LongWord; pNext: Pointer; flags: LongWord; queueFamilyIndex: LongWord;
  end;
  TCmdAllocInfo = record
    sType: LongWord; pNext: Pointer; commandPool: VkHandle; level: LongWord; commandBufferCount: LongWord;
  end;
  TCmdBeginInfo = record
    sType: LongWord; pNext: Pointer; flags: LongWord; pInheritanceInfo: Pointer;
  end;
  TSubmitInfo = record
    sType: LongWord; pNext: Pointer; waitSemaphoreCount: LongWord; pWaitSemaphores: Pointer;
    pWaitDstStageMask: Pointer; commandBufferCount: LongWord; pCommandBuffers: ^VkHandle;
    signalSemaphoreCount: LongWord; pSignalSemaphores: Pointer;
  end;
  TFenceInfo = record
    sType: LongWord; pNext: Pointer; flags: LongWord;
  end;
  TBufferCopy = record
    srcOffset, dstOffset, size: QWord;
  end;
  TMemBarrier = record
    sType: LongWord; pNext: Pointer; srcAccessMask, dstAccessMask: LongWord;
  end;
  TMemRange = record
    sType: LongWord; pNext: Pointer; memory: VkHandle; offset, size: QWord;
  end;
  TPushData = record
    rows, cols, n, xoff, yoff: LongWord;      // xoff in groups of four floats, yoff in floats
    woffq, woffs: LongWord;                   // weight offsets in words / floats (expert slots)
  end;
  TPushOps = record
    u: array[0..13] of LongWord;
    eps, sc: Single;
    s: array[0..7] of LongWord;     // per-token strides; s[7] = tokens (see ops.comp)
  end;

  TGetProc = function(inst: VkHandle; name: PAnsiChar): Pointer; cdecl;

  { a buffer together with its memory }
  TVkBuf = record
    buf, mem: VkHandle;
    size: QWord;
    mapped: Pointer;
  end;

  TVkMat = record
    kind: Integer;               // -1 not on the GPU, 0 Q8_0, 1 BF16, 2 F16
    w, s: TVkBuf;
    rows, cols: NativeInt;
  end;
  TVkEntry = record
    key: PtrUInt;
    mat: TVkMat;
  end;

var
  vkSpin: Boolean = True;
  lib: TLibHandle;
  getProc: TGetProc;
  inst, phys, dev, queue, cmdPool, cmd, fence, descPool, descSet, setLayout, pipeLayout: VkHandle;
  pipes: array[0..114] of VkHandle;
  queueFamily: LongWord;
  memProps: array[0..1023] of Byte;
  devName: string;
  heapBytes: QWord;
  vkOn: Boolean = False;
  vkReady: Boolean = False;
  vkBudget, vkUsed: Int64;
  vkMats: array of TVkEntry;
  vkMatCount: Integer = 0;
  stage: TVkBuf;                 // host visible staging for uploads
  xDev, yDev, xHost, yHost: TVkBuf;
  cachedId: Int64 = -1;
  cachedN, cachedCols: NativeInt;
  yNeedsInvalidate: Boolean = False;
  vkCalls, vkUs: Int64;

  vkCreateInstance: function(info: Pointer; alloc: Pointer; var inst: VkHandle): VkResult; cdecl;
  vkEnumeratePhysicalDevices: function(inst: VkHandle; var count: LongWord; devs: Pointer): VkResult; cdecl;
  vkGetPhysicalDeviceProperties: procedure(phys: VkHandle; props: Pointer); cdecl;
  vkGetPhysicalDeviceMemoryProperties: procedure(phys: VkHandle; props: Pointer); cdecl;
  vkGetPhysicalDeviceQueueFamilyProperties: procedure(phys: VkHandle; var count: LongWord; props: Pointer); cdecl;
  vkCreateDevice: function(phys: VkHandle; info: Pointer; alloc: Pointer; var dev: VkHandle): VkResult; cdecl;
  vkGetDeviceQueue: procedure(dev: VkHandle; family, index: LongWord; var queue: VkHandle); cdecl;
  vkCreateBuffer: function(dev: VkHandle; info: Pointer; alloc: Pointer; var buf: VkHandle): VkResult; cdecl;
  vkDestroyBuffer: procedure(dev, buf: VkHandle; alloc: Pointer); cdecl;
  vkGetBufferMemoryRequirements: procedure(dev, buf: VkHandle; var req: TMemReq); cdecl;
  vkAllocateMemory: function(dev: VkHandle; info: Pointer; alloc: Pointer; var mem: VkHandle): VkResult; cdecl;
  vkFreeMemory: procedure(dev, mem: VkHandle; alloc: Pointer); cdecl;
  vkBindBufferMemory: function(dev, buf, mem: VkHandle; offset: QWord): VkResult; cdecl;
  vkMapMemory: function(dev, mem: VkHandle; offset, size: QWord; flags: LongWord; var p: Pointer): VkResult; cdecl;
  vkCreateShaderModule: function(dev: VkHandle; info: Pointer; alloc: Pointer; var m: VkHandle): VkResult; cdecl;
  vkCreateDescriptorSetLayout: function(dev: VkHandle; info: Pointer; alloc: Pointer; var l: VkHandle): VkResult; cdecl;
  vkCreatePipelineLayout: function(dev: VkHandle; info: Pointer; alloc: Pointer; var l: VkHandle): VkResult; cdecl;
  vkCreateComputePipelines: function(dev, cache: VkHandle; count: LongWord; info: Pointer; alloc: Pointer; var p: VkHandle): VkResult; cdecl;
  vkCreateDescriptorPool: function(dev: VkHandle; info: Pointer; alloc: Pointer; var p: VkHandle): VkResult; cdecl;
  vkAllocateDescriptorSets: function(dev: VkHandle; info: Pointer; var s: VkHandle): VkResult; cdecl;
  vkUpdateDescriptorSets: procedure(dev: VkHandle; writeCount: LongWord; writes: Pointer; copyCount: LongWord; copies: Pointer); cdecl;
  vkCreateCommandPool: function(dev: VkHandle; info: Pointer; alloc: Pointer; var p: VkHandle): VkResult; cdecl;
  vkAllocateCommandBuffers: function(dev: VkHandle; info: Pointer; var c: VkHandle): VkResult; cdecl;
  vkBeginCommandBuffer: function(c: VkHandle; info: Pointer): VkResult; cdecl;
  vkEndCommandBuffer: function(c: VkHandle): VkResult; cdecl;
  vkResetCommandBuffer: function(c: VkHandle; flags: LongWord): VkResult; cdecl;
  vkCmdBindPipeline: procedure(c: VkHandle; point: LongWord; pipe: VkHandle); cdecl;
  vkCmdBindDescriptorSets: procedure(c: VkHandle; point: LongWord; layout: VkHandle; first, count: LongWord;
    sets: Pointer; dynCount: LongWord; dyn: Pointer); cdecl;
  vkCmdPushConstants: procedure(c, layout: VkHandle; stages, offset, size: LongWord; values: Pointer); cdecl;
  vkCmdDispatch: procedure(c: VkHandle; x, y, z: LongWord); cdecl;
  vkCmdCopyBuffer: procedure(c, src, dst: VkHandle; count: LongWord; region: Pointer); cdecl;
  vkCmdPipelineBarrier: procedure(c: VkHandle; srcStage, dstStage, flags: LongWord;
    memCount: LongWord; mem: Pointer; bufCount: LongWord; bufs: Pointer;
    imgCount: LongWord; imgs: Pointer); cdecl;
  vkCreateFence: function(dev: VkHandle; info: Pointer; alloc: Pointer; var f: VkHandle): VkResult; cdecl;
  vkGetFenceStatus: function(device,f:VkHandle):VkResult; cdecl;
  vkWaitForFences: function(dev: VkHandle; count: LongWord; f: Pointer; waitAll: LongWord; timeout: QWord): VkResult; cdecl;
  vkResetFences: function(dev: VkHandle; count: LongWord; f: Pointer): VkResult; cdecl;
  vkQueueSubmit: function(q: VkHandle; count: LongWord; info: Pointer; f: VkHandle): VkResult; cdecl;
  vkDeviceWaitIdle: function(dev: VkHandle): VkResult; cdecl;
  vkInvalidateMappedMemoryRanges: function(dev: VkHandle; count: LongWord; ranges: Pointer): VkResult; cdecl;

procedure Chk(r: VkResult; const what: string);
begin
  if r <> VK_SUCCESS then raise Exception.CreateFmt('Vulkan %s failed (error %d)', [what, r]);
end;

function Proc(const name: string): Pointer;
begin
  Result := getProc(inst, PAnsiChar(AnsiString(name)));
  if Result = nil then raise Exception.Create('Vulkan function missing: ' + name);
end;

{$I vkprofile.inc}

function HalfToFloat(h: Word): Single;
var
  e, m: LongWord;
  u: LongWord;
begin
  e := (h shr 10) and $1F;
  m := h and $3FF;
  if e = 0 then
  begin
    Result := m * (1 / 16777216.0);
    if h and $8000 <> 0 then Result := -Result;
    Exit;
  end;
  if e = 31 then u := (LongWord(h and $8000) shl 16) or $7F800000 or (m shl 13)
  else u := (LongWord(h and $8000) shl 16) or ((e + 112) shl 23) or (m shl 13);
  Result := PSingle(@u)^;
end;

{ ------------------------------------------------------------ memory }

function FindMemType(typeBits: LongWord; want: LongWord): Integer;
var
  i, count: Integer;
  flags: LongWord;
begin
  count := PLongWord(@memProps[0])^;
  for i := 0 to count - 1 do
  begin
    flags := PLongWord(@memProps[4 + i * 8])^;
    if (typeBits and (LongWord(1) shl i) <> 0) and (flags and want = want) then Exit(i);
  end;
  Result := -1;
end;

{ ok = False instead of an exception when the device runs out of memory }
function MakeBuffer(var b: TVkBuf; size: QWord; usage, props: LongWord; map: Boolean; soft: Boolean): Boolean;
var
  bi: TBufferInfo;
  req: TMemReq;
  ai: TAllocInfo;
  r: VkResult;
  mt: Integer;
begin
  Result := False;
  FillChar(b, SizeOf(b), 0);
  FillChar(bi, SizeOf(bi), 0);
  bi.sType := VK_ST_BUFFER_CREATE_INFO;
  bi.size := size;
  bi.usage := usage;
  Chk(vkCreateBuffer(dev, @bi, nil, b.buf), 'vkCreateBuffer');
  vkGetBufferMemoryRequirements(dev, b.buf, req);
  mt := FindMemType(req.memoryTypeBits, props);
  if mt < 0 then
  begin
    vkDestroyBuffer(dev, b.buf, nil);
    b.buf := nil;
    if soft then Exit;
    raise Exception.Create('Vulkan: no suitable memory type');
  end;
  FillChar(ai, SizeOf(ai), 0);
  ai.sType := VK_ST_MEMORY_ALLOCATE_INFO;
  ai.allocationSize := req.size;
  ai.memoryTypeIndex := mt;
  r := vkAllocateMemory(dev, @ai, nil, b.mem);
  if r <> VK_SUCCESS then
  begin
    vkDestroyBuffer(dev, b.buf, nil);
    b.buf := nil;
    b.mem := nil;
    if soft then Exit;
    Chk(r, 'vkAllocateMemory');
  end;
  Chk(vkBindBufferMemory(dev, b.buf, b.mem, 0), 'vkBindBufferMemory');
  if map then Chk(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, b.mapped), 'vkMapMemory');
  b.size := size;
  Result := True;
end;

procedure FreeBuffer(var b: TVkBuf);
begin
  if b.buf <> nil then vkDestroyBuffer(dev, b.buf, nil);
  if b.mem <> nil then vkFreeMemory(dev, b.mem, nil);
  FillChar(b, SizeOf(b), 0);
end;

{ ---------------------------------------------------------- commands }

type
  THostPhase=(hpOther,hpFrame,hpExpert);
  THostStats=record
    calls,recordUs,submitUs,waitUs,queriesUs,readUs: Int64;
  end;
var
  hostStats: array[THostPhase] of THostStats;
  hostPhase: THostPhase;
  planOn,ePendReduced:Boolean;
  planHits,planMiss,planLinks:Int64;
  linkedCmd:VkHandle;
  startCmd: Int64;
  { A cached frame owns its primary buffer. The queue is serial and the
    previous submission has completed before staging memory is overwritten. }
  savedCmd: VkHandle;
  replayIndex: Integer = -1;
  replaying: Boolean;
  replayHits: Int64;
  frames: array of record
    handle: VkHandle;
    ready: Boolean;
    pairs: Integer;
    kinds: array[0..MaxPairs-1] of Byte;
  end;

procedure VkReadFrame(src,dest: PSingle; bytes: NativeInt);
var t: Int64;
begin
  if VkDetailed then t:=NowUs;
  Move(src^,dest^,bytes);
  if VkDetailed then Inc(hostStats[hpFrame].readUs,NowUs-t);
end;

procedure BeginCmd(phase: THostPhase=hpOther; reusable:Boolean=False);
var
  bi: TCmdBeginInfo;
begin
  if VkDetailed then
  begin
    hostPhase:=phase;
    startCmd:=NowUs;
  end;
  Chk(vkResetCommandBuffer(cmd, 0), 'vkResetCommandBuffer');
  FillChar(bi, SizeOf(bi), 0);
  bi.sType := VK_ST_COMMAND_BUFFER_BEGIN_INFO;
  if (replayIndex<0) and not reusable then bi.flags := 1;
  Chk(vkBeginCommandBuffer(cmd, @bi), 'vkBeginCommandBuffer');
  if queryPool<>nil then
    if queryBase=0 then vkCmdResetQueryPool(cmd,queryPool,0,2*MaxPairs)
    else vkCmdResetQueryPool(cmd,queryPool,queryBase,38);
end;

procedure SubmitOnly;
var
  si: TSubmitInfo;
  chain: array[0..1] of VkHandle;
begin
  if not replaying then Chk(vkEndCommandBuffer(cmd), 'vkEndCommandBuffer');
  FillChar(si, SizeOf(si), 0);
  si.sType := VK_ST_SUBMIT_INFO;
  si.commandBufferCount := 1;
  si.pCommandBuffers := @cmd;
  if linkedCmd<>nil then
  begin
    chain[0]:=linkedCmd; chain[1]:=cmd;
    si.commandBufferCount:=2;
    si.pCommandBuffers:=@chain[0];
    linkedCmd:=nil;
  end;
  if VkDetailed then
  begin
    Inc(hostStats[hostPhase].calls);
    Inc(hostStats[hostPhase].recordUs,NowUs-startCmd);
    startCmd:=NowUs;
  end;
  Chk(vkQueueSubmit(queue, 1, @si, fence), 'vkQueueSubmit');
  if VkDetailed then Inc(hostStats[hostPhase].submitUs,NowUs-startCmd);
end;

{ a blocking wait goes through the scheduler and costs 0.1-0.3 ms to wake up on Windows: poll for the
  first few milliseconds (a layer step takes far less), then block }
procedure WaitFence;
var
  t0: Int64;
  r: VkResult;
begin
  if vkSpin then
  begin
    t0 := NowUs;
    repeat
      if Assigned(vkGetFenceStatus) then
      begin
        r:=vkGetFenceStatus(dev,fence);
        if r=0 then Exit;
        if r<>1 then Break; // VK_NOT_READY
      end
      else
      begin
        r:=vkWaitForFences(dev,1,@fence,1,0);
        if r=0 then Exit;
        if r<>2 then Break; // VK_TIMEOUT
      end;
    until NowUs-t0>4000;
  end;
  Chk(vkWaitForFences(dev, 1, @fence, 1, High(QWord)), 'vkWaitForFences');
end;

procedure WaitSubmitted;
var t: Int64;
begin
  if VkDetailed then t:=NowUs;
  WaitFence;
  if VkDetailed then
  begin
    Inc(hostStats[hostPhase].waitUs,NowUs-t);
    t:=NowUs;
  end;
  if queryPool<>nil then
  begin
    CollectQueries;
    if linkedPairs>0 then
    begin
      pairCount:=linkedPairs;
      Move(linkedKinds,pairKind,pairCount);
      linkedPairs:=0;
      CollectQueries(2*MaxPairs);
    end;
  end;
  Chk(vkResetFences(dev,1,@fence),'vkResetFences');
  if VkDetailed then Inc(hostStats[hostPhase].queriesUs,NowUs-t);
end;

procedure SubmitAndWait;
begin
  SubmitOnly;
  WaitSubmitted;
end;

procedure Barrier(srcStage, dstStage, srcAccess, dstAccess: LongWord);
var
  mb: TMemBarrier;
begin
  FillChar(mb, SizeOf(mb), 0);
  mb.sType := VK_ST_MEMORY_BARRIER;
  mb.srcAccessMask := srcAccess;
  mb.dstAccessMask := dstAccess;
  vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 1, @mb, 0, nil, 0, nil);
end;

procedure CopyBuf(src, dst: VkHandle; srcOff, dstOff, size: QWord);
var
  r: TBufferCopy;
begin
  r.srcOffset := srcOff;
  r.dstOffset := dstOff;
  r.size := size;
  vkCmdCopyBuffer(cmd, src, dst, 1, @r);
end;

{ copy size bytes at the start of the staging buffer to dst at dstOff }
procedure FlushStage(const dst: TVkBuf; dstOff, size: QWord; stageOff: QWord);
begin
  BeginCmd;
  CopyBuf(stage.buf, dst.buf, stageOff, dstOff, size);
  SubmitAndWait;
end;

{ --------------------------------------------------------------- setup }

procedure MakePipeline(index: Integer; const code; bytes: Integer);
var
  sm: VkHandle;
  si: TShaderInfo;
  ci: TComputeInfo;
begin
  FillChar(si, SizeOf(si), 0);
  si.sType := VK_ST_SHADER_MODULE_CREATE_INFO;
  si.codeSize := bytes;
  si.pCode := @code;
  Chk(vkCreateShaderModule(dev, @si, nil, sm), 'vkCreateShaderModule');
  FillChar(ci, SizeOf(ci), 0);
  ci.sType := VK_ST_COMPUTE_PIPELINE_CREATE_INFO;
  ci.stage.sType := VK_ST_PIPELINE_SHADER_STAGE_CREATE_INFO;
  ci.stage.stage := VK_STAGE_COMPUTE;
  ci.stage.module := sm;
  ci.stage.pName := 'main';
  ci.layout := pipeLayout;
  ci.basePipelineIndex := -1;
  Chk(vkCreateComputePipelines(dev, nil, 1, @ci, nil, pipes[index]), 'vkCreateComputePipelines');
end;

{$I fast.inc}

function VkInit(out msg: string): Boolean;
var
  ai: TAppInfo;
  ii: TInstanceInfo;
  count, i: LongWord;
  devs: array[0..15] of VkHandle;
  props: array[0..2047] of Byte;
  fams: array[0..31] of TQueueFamily;
  qi: TQueueInfo;
  di: TDeviceInfo;
  prio: Single;
  bnd: array[0..3] of TBinding;
  sli: TSetLayoutInfo;
  pr: TPushRange;
  pli: TPipeLayoutInfo;
  ps: TPoolSize;
  poolI: TPoolInfo;
  sai: TSetAllocInfo;
  cpi: TCmdPoolInfo;
  cai: TCmdAllocInfo;
  fi: TFenceInfo;
  heapCount: LongWord;
  h, bestType: Integer;
  best: QWord;
  flags: LongWord;
  size: QWord;
  pick: Integer;
begin
  Result := False;
  if vkReady then
  begin
    msg := '';
    Exit(vkOn);
  end;
  vkReady := True;
  { graphics drivers do floating point work that FPC would turn into exceptions }
  SetExceptionMask([exInvalidOp, exDenormalized, exZeroDivide, exOverflow, exUnderflow, exPrecision]);
  try
    {$IFDEF WINDOWS}
    lib := LoadLibrary('vulkan-1.dll');
    {$ELSE}
    lib := LoadLibrary('libvulkan.so.1');
    {$ENDIF}
    if lib = NilHandle then raise Exception.Create('the Vulkan loader was not found (no GPU driver with Vulkan?)');
    getProc := TGetProc(GetProcedureAddress(lib, 'vkGetInstanceProcAddr'));
    if getProc = nil then raise Exception.Create('vkGetInstanceProcAddr missing');
    Pointer(vkCreateInstance) := getProc(nil, 'vkCreateInstance');
    if vkCreateInstance = nil then raise Exception.Create('vkCreateInstance missing');

    FillChar(ai, SizeOf(ai), 0);
    ai.sType := VK_ST_APPLICATION_INFO;
    ai.pApplicationName := 'PascaLLM';
    ai.apiVersion := (1 shl 22) or (1 shl 12);     // Vulkan 1.1
    FillChar(ii, SizeOf(ii), 0);
    ii.sType := VK_ST_INSTANCE_CREATE_INFO;
    ii.pApplicationInfo := @ai;
    Chk(vkCreateInstance(@ii, nil, inst), 'vkCreateInstance');

    Pointer(vkEnumeratePhysicalDevices) := Proc('vkEnumeratePhysicalDevices');
    Pointer(vkGetPhysicalDeviceProperties) := Proc('vkGetPhysicalDeviceProperties');
    Pointer(vkGetPhysicalDeviceMemoryProperties) := Proc('vkGetPhysicalDeviceMemoryProperties');
    Pointer(vkGetPhysicalDeviceQueueFamilyProperties) := Proc('vkGetPhysicalDeviceQueueFamilyProperties');
    Pointer(vkCreateDevice) := Proc('vkCreateDevice');
    Pointer(vkGetDeviceQueue) := Proc('vkGetDeviceQueue');
    Pointer(vkCreateBuffer) := Proc('vkCreateBuffer');
    Pointer(vkDestroyBuffer) := Proc('vkDestroyBuffer');
    Pointer(vkGetBufferMemoryRequirements) := Proc('vkGetBufferMemoryRequirements');
    Pointer(vkAllocateMemory) := Proc('vkAllocateMemory');
    Pointer(vkFreeMemory) := Proc('vkFreeMemory');
    Pointer(vkBindBufferMemory) := Proc('vkBindBufferMemory');
    Pointer(vkMapMemory) := Proc('vkMapMemory');
    Pointer(vkCreateShaderModule) := Proc('vkCreateShaderModule');
    Pointer(vkCreateDescriptorSetLayout) := Proc('vkCreateDescriptorSetLayout');
    Pointer(vkCreatePipelineLayout) := Proc('vkCreatePipelineLayout');
    Pointer(vkCreateComputePipelines) := Proc('vkCreateComputePipelines');
    Pointer(vkCreateDescriptorPool) := Proc('vkCreateDescriptorPool');
    Pointer(vkAllocateDescriptorSets) := Proc('vkAllocateDescriptorSets');
    Pointer(vkUpdateDescriptorSets) := Proc('vkUpdateDescriptorSets');
    Pointer(vkCreateCommandPool) := Proc('vkCreateCommandPool');
    Pointer(vkAllocateCommandBuffers) := Proc('vkAllocateCommandBuffers');
    Pointer(vkBeginCommandBuffer) := Proc('vkBeginCommandBuffer');
    Pointer(vkEndCommandBuffer) := Proc('vkEndCommandBuffer');
    Pointer(vkResetCommandBuffer) := Proc('vkResetCommandBuffer');
    Pointer(vkCmdBindPipeline) := Proc('vkCmdBindPipeline');
    Pointer(vkCmdBindDescriptorSets) := Proc('vkCmdBindDescriptorSets');
    Pointer(vkCmdPushConstants) := Proc('vkCmdPushConstants');
    Pointer(vkCmdDispatch) := Proc('vkCmdDispatch');
    Pointer(vkCmdCopyBuffer) := Proc('vkCmdCopyBuffer');
    Pointer(vkCmdPipelineBarrier) := Proc('vkCmdPipelineBarrier');
    Pointer(vkCreateFence) := Proc('vkCreateFence');
    Pointer(vkWaitForFences) := Proc('vkWaitForFences');
    if GetEnvironmentVariable('QWEN_POLL9')<>'0' then Pointer(vkGetFenceStatus):=Proc('vkGetFenceStatus');
    Pointer(vkResetFences) := Proc('vkResetFences');
    Pointer(vkQueueSubmit) := Proc('vkQueueSubmit');
    Pointer(vkDeviceWaitIdle) := Proc('vkDeviceWaitIdle');
    Pointer(vkInvalidateMappedMemoryRanges) := Proc('vkInvalidateMappedMemoryRanges');

    count := 16;
    i := vkEnumeratePhysicalDevices(inst, count, @devs[0]);
    if (i <> VK_SUCCESS) and (i <> 5) then Chk(i, 'vkEnumeratePhysicalDevices');   // 5 = incomplete
    if count = 0 then raise Exception.Create('no Vulkan device found');

    { prefer a discrete GPU (type 2), then an integrated one (1); never a CPU (4) unless it is all there is }
    pick := 0;
    best := 0;
    for i := 0 to count - 1 do
    begin
      FillChar(props, SizeOf(props), 0);
      vkGetPhysicalDeviceProperties(devs[i], @props[0]);
      case PLongWord(@props[16])^ of
        2: size := 4;
        1: size := 3;
        3: size := 2;
        0: size := 1;
      else size := 0;
      end;
      if size > best then
      begin
        best := size;
        pick := i;
      end;
    end;
    phys := devs[pick];
    FillChar(props, SizeOf(props), 0);
    vkGetPhysicalDeviceProperties(phys, @props[0]);
    devName := string(PAnsiChar(@props[20]));

    FillChar(memProps, SizeOf(memProps), 0);
    vkGetPhysicalDeviceMemoryProperties(phys, @memProps[0]);
    { biggest device-local heap }
    heapBytes := 0;
    heapCount := PLongWord(@memProps[260])^;
    for h := 0 to Integer(heapCount) - 1 do
    begin
      size := PQWord(@memProps[264 + h * 16])^;
      flags := PLongWord(@memProps[264 + h * 16 + 8])^;
      if (flags and 1 <> 0) and (size > heapBytes) then heapBytes := size;
    end;

    count := 32;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, count, @fams[0]);
    queueFamily := High(LongWord);
    for i := 0 to count - 1 do
      if fams[i].queueFlags and VK_QUEUE_COMPUTE <> 0 then
      begin
        queueFamily := i;
        Break;
      end;
    if queueFamily = High(LongWord) then raise Exception.Create('no compute queue');

    prio := 1;
    FillChar(qi, SizeOf(qi), 0);
    qi.sType := VK_ST_DEVICE_QUEUE_CREATE_INFO;
    qi.queueFamilyIndex := queueFamily;
    qi.queueCount := 1;
    qi.pQueuePriorities := @prio;
    FillChar(di, SizeOf(di), 0);
    di.sType := VK_ST_DEVICE_CREATE_INFO;
    di.queueCreateInfoCount := 1;
    di.pQueueCreateInfos := @qi;
    Chk(vkCreateDevice(phys, @di, nil, dev), 'vkCreateDevice');
    vkGetDeviceQueue(dev, queueFamily, 0, queue);
    { offsetof(VkPhysicalDeviceProperties, limits.timestampPeriod), x86-64 ABI }
    InitQueries(fams[queueFamily].timestampValidBits, PSingle(@props[720])^);
    VkFuse := GetEnvironmentVariable('QWEN_FUSE') <> '0';

    { descriptor layout: weights, scales, x, y }
    for i := 0 to 3 do
    begin
      FillChar(bnd[i], SizeOf(TBinding), 0);
      bnd[i].binding := i;
      bnd[i].descriptorType := VK_DESCRIPTOR_STORAGE_BUFFER;
      bnd[i].descriptorCount := 1;
      bnd[i].stageFlags := VK_STAGE_COMPUTE;
    end;
    FillChar(sli, SizeOf(sli), 0);
    sli.sType := VK_ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount := 4;
    sli.pBindings := @bnd[0];
    Chk(vkCreateDescriptorSetLayout(dev, @sli, nil, setLayout), 'vkCreateDescriptorSetLayout');
    pr.stageFlags := VK_STAGE_COMPUTE;
    pr.offset := 0;
    pr.size := SizeOf(TPushOps);
    FillChar(pli, SizeOf(pli), 0);
    pli.sType := VK_ST_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount := 1;
    pli.pSetLayouts := @setLayout;
    pli.pushConstantRangeCount := 1;
    pli.pPushConstantRanges := @pr;
    Chk(vkCreatePipelineLayout(dev, @pli, nil, pipeLayout), 'vkCreatePipelineLayout');
    MakePipeline(0, SpvMatmul0, SizeOf(SpvMatmul0));
    MakePipeline(1, SpvMatmul1, SizeOf(SpvMatmul1));
    MakePipeline(2, SpvMatmul2, SizeOf(SpvMatmul2));
    MakePipeline(3, SpvGemm0, SizeOf(SpvGemm0));
    MakePipeline(4, SpvGemm1, SizeOf(SpvGemm1));
    MakePipeline(5, SpvGemm2, SizeOf(SpvGemm2));
    MakePipeline(6, SpvOps0, SizeOf(SpvOps0));
    MakePipeline(7, SpvOps1, SizeOf(SpvOps1));
    MakePipeline(8, SpvOps2, SizeOf(SpvOps2));
    MakePipeline(9, SpvOps3, SizeOf(SpvOps3));
    MakePipeline(10, SpvOps4, SizeOf(SpvOps4));
    MakePipeline(11, SpvOps5, SizeOf(SpvOps5));
    MakePipeline(12, SpvOps6, SizeOf(SpvOps6));
    MakePipeline(13, SpvOps7, SizeOf(SpvOps7));
    MakePipeline(14, SpvOps8, SizeOf(SpvOps8));
    MakePipeline(15, SpvOps9, SizeOf(SpvOps9));
    MakePipeline(16, SpvOps10, SizeOf(SpvOps10));
    MakePipeline(17, SpvOps11, SizeOf(SpvOps11));
    MakePipeline(18, SpvOps12, SizeOf(SpvOps12));
    MakePipeline(19, SpvOps13, SizeOf(SpvOps13));
    if VkFuse then MakePipeline(21, SpvOps14, SizeOf(SpvOps14));
    MakePipeline(20, SpvRepack, SizeOf(SpvRepack));
    FastInit(PLongWord(@props[0])^);
    if useSG and (singleBase<>0) and (GetEnvironmentVariable('QWEN_ROW9')<>'0') then
    try
      MakePipeline(111,SpvDecode111,SizeOf(SpvDecode111));
      VkRow9:=True;
    except on e:Exception do WriteLn(StdErr,'Row fallback: ',e.Message); end;
    if useSG and (GetEnvironmentVariable('QWEN_NORM9')<>'0') then
    try
      MakePipeline(112,SpvDecode112,SizeOf(SpvDecode112));
      VkNorm9:=True;
    except on e:Exception do WriteLn(StdErr,'Norm fallback: ',e.Message); end;
    if GetEnvironmentVariable('QWEN_REC_FAST')<>'0' then
    try
      MakePipeline(79,SpvP579,SizeOf(SpvP579));
      MakePipeline(80,SpvP580,SizeOf(SpvP580));
      VkRecFast:=True;
    except on ex:Exception do WriteLn(StdErr,'Recurrent fallback: ',ex.Message); end;

    ps.typ := VK_DESCRIPTOR_STORAGE_BUFFER;
    ps.descriptorCount := 4;
    FillChar(poolI, SizeOf(poolI), 0);
    poolI.sType := VK_ST_DESCRIPTOR_POOL_CREATE_INFO;
    poolI.maxSets := 1;
    poolI.poolSizeCount := 1;
    poolI.pPoolSizes := @ps;
    Chk(vkCreateDescriptorPool(dev, @poolI, nil, descPool), 'vkCreateDescriptorPool');
    FillChar(sai, SizeOf(sai), 0);
    sai.sType := VK_ST_DESCRIPTOR_SET_ALLOCATE_INFO;
    sai.descriptorPool := descPool;
    sai.descriptorSetCount := 1;
    sai.pSetLayouts := @setLayout;
    Chk(vkAllocateDescriptorSets(dev, @sai, descSet), 'vkAllocateDescriptorSets');

    FillChar(cpi, SizeOf(cpi), 0);
    cpi.sType := VK_ST_COMMAND_POOL_CREATE_INFO;
    cpi.flags := 2;
    cpi.queueFamilyIndex := queueFamily;
    Chk(vkCreateCommandPool(dev, @cpi, nil, cmdPool), 'vkCreateCommandPool');
    FillChar(cai, SizeOf(cai), 0);
    cai.sType := VK_ST_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool := cmdPool;
    cai.commandBufferCount := 1;
    Chk(vkAllocateCommandBuffers(dev, @cai, cmd), 'vkAllocateCommandBuffers');
    FillChar(fi, SizeOf(fi), 0);
    fi.sType := VK_ST_FENCE_CREATE_INFO;
    Chk(vkCreateFence(dev, @fi, nil, fence), 'vkCreateFence');

    MakeBuffer(stage, 32 shl 20, VK_BUFFER_USAGE_TRANSFER_SRC or VK_BUFFER_USAGE_TRANSFER_DST,
      VK_MEM_HOST_VISIBLE or VK_MEM_HOST_COHERENT, True, False);
    msg := devName;
    vkOn := True;
    Result := True;
  except
    on e: Exception do
    begin
      msg := e.Message;
      vkOn := False;
    end;
  end;
end;

function VkStart(budgetMB: Integer; out msg: string): Boolean;
begin
  VkHybridMax:=Max(0,Min(7,StrToIntDef(GetEnvironmentVariable('QWEN_HYBRID_MAX'),1)));
  vkSpin := GetEnvironmentVariable('QWEN_SPIN') <> '0';
  Result := False;
  if not VkInit(msg) then Exit;
  { the option is a margin: the weights may use the device memory minus budgetMB }
  vkBudget := Int64(heapBytes) - Int64(Max(budgetMB, 0)) * 1048576;
  if vkBudget > Int64(heapBytes) - Int64(512) * 1048576 then
    vkBudget := Int64(heapBytes) - Int64(512) * 1048576;
  if vkBudget < Int64(256) * 1048576 then
  begin
    msg := Format('%s has only %.2f GB of device memory', [devName, heapBytes / 1073741824.0]);
    vkOn := False;
    Exit;
  end;
  WriteLn(StdErr,'Vulkan decode: single=',singleBase<>0,', subgroup=',useSG,', split=',VkSplit,', replay=',allowReplay,', recurrent=',VkRecFast,', row9=',VkRow9,', norm9=',VkNorm9);
  SetLength(vkMats, 0);
  GpuVerify := GetEnvironmentVariable('QWEN_GPU_VERIFY') = '1';
  msg := Format('%s (Vulkan), %.0f MB of %.0f MB used for weights', [devName,
    vkBudget / 1048576.0, heapBytes / 1048576.0]);
  Result := True;
end;

function VkActive: Boolean;
begin
  Result := vkOn;
end;

{ -------------------------------------------------------------- upload }

function FindMat(key: PtrUInt; out pos: Integer): Boolean;
var
  lo, hi, mid: Integer;
begin
  lo := 0;
  hi := Length(vkMats) - 1;
  while lo <= hi do
  begin
    mid := (lo + hi) div 2;
    if vkMats[mid].key = key then
    begin
      pos := mid;
      Exit(True);
    end;
    if vkMats[mid].key < key then lo := mid + 1 else hi := mid - 1;
  end;
  pos := lo;
  Result := False;
end;

procedure AddMat(key: PtrUInt; pos: Integer; const m: TVkMat);
var
  i: Integer;
begin
  SetLength(vkMats, Length(vkMats) + 1);
  for i := High(vkMats) downto pos + 1 do vkMats[i] := vkMats[i - 1];
  vkMats[pos].key := key;
  vkMats[pos].mat := m;
end;

{ Returns False when the device has no room (nothing is left allocated). }
function UploadMatrix(data: PByte; qtype, cols, rows, rowBytes: NativeInt; var m: TVkMat): Boolean;
var
  nb, blockRows, r0, cnt, qBytes, sBytes, wBytes: NativeInt;
  q8, raw: Boolean;
  dummy: TVkBuf;

  procedure FillQ8(first, limit: NativeInt);
  var
    r, b: NativeInt;
    src: PByte;
    dq: PByte;
    ds: PSingle;
  begin
    for r := first to limit - 1 do
    begin
      src := data + (r0 + r) * rowBytes;
      dq := PByte(stage.mapped) + r * nb * 32;
      ds := PSingle(PByte(stage.mapped) + cnt * nb * 32) + r * nb;
      for b := 0 to nb - 1 do
      begin
        ds[b] := HalfToFloat(PWord(src)^);
        Move((src + 2)^, (dq + b * 32)^, 32);
        Inc(src, 34);
      end;
    end;
  end;

  procedure FillHalf(first, limit: NativeInt);
  var
    r, i: NativeInt;
    tmp: PSingle;
    dst: PWord;
  begin
    tmp := nil;
    if not raw then GetMem(tmp, cols * SizeOf(Single));
    try
      for r := first to limit - 1 do
      begin
        dst := PWord(stage.mapped) + r * cols;
        if raw then Move((data + (r0 + r) * rowBytes)^, dst^, cols * 2)
        else
        begin
          DequantizeRow(qtype, data + (r0 + r) * rowBytes, tmp, cols);
          for i := 0 to cols - 1 do dst[i] := FloatToHalf(tmp[i]);
        end;
      end;
    finally
      if tmp <> nil then FreeMem(tmp);
    end;
  end;

begin
  Result := False;
  q8 := qtype = GT_Q8_0;
  raw := (qtype = GT_BF16) or (qtype = GT_F16);
  nb := cols div 32;
  if q8 then
  begin
    m.kind := 0;
    qBytes := rows * nb * 32;
    sBytes := rows * nb * 4;
    wBytes := qBytes + sBytes;
  end
  else
  begin
    if qtype = GT_BF16 then m.kind := 1 else m.kind := 2;
    qBytes := rows * cols * 2;
    sBytes := 0;
    wBytes := qBytes;
  end;
  if vkUsed + wBytes > vkBudget then Exit;
  if qBytes > Int64(2000) * 1048576 then Exit;
  FillChar(m.w, SizeOf(m.w), 0);
  FillChar(m.s, SizeOf(m.s), 0);
  if not MakeBuffer(m.w, qBytes, VK_BUFFER_USAGE_STORAGE or VK_BUFFER_USAGE_TRANSFER_DST,
    VK_MEM_DEVICE_LOCAL, False, True) then Exit;
  if q8 then
    if not MakeBuffer(m.s, sBytes, VK_BUFFER_USAGE_STORAGE or VK_BUFFER_USAGE_TRANSFER_DST,
      VK_MEM_DEVICE_LOCAL, False, True) then
    begin
      FreeBuffer(m.w);
      Exit;
    end;
  if not q8 then
    { the unused scale binding still needs some buffer }
    if not MakeBuffer(m.s, 256, VK_BUFFER_USAGE_STORAGE, VK_MEM_DEVICE_LOCAL, False, True) then
    begin
      FreeBuffer(m.w);
      Exit;
    end;

  if q8 then blockRows := (stage.size div (nb * 36))
  else blockRows := stage.size div (cols * 2);
  if blockRows < 1 then blockRows := 1;
  if blockRows > rows then blockRows := rows;
  r0 := 0;
  while r0 < rows do
  begin
    cnt := rows - r0;
    if cnt > blockRows then cnt := blockRows;
    if q8 then
    begin
      ParallelFor(cnt, Max(1, cnt div (ThreadCount * 4)), @FillQ8);
      BeginCmd;
      CopyBuf(stage.buf, m.w.buf, 0, r0 * nb * 32, cnt * nb * 32);
      CopyBuf(stage.buf, m.s.buf, cnt * nb * 32, r0 * nb * 4, cnt * nb * 4);
      SubmitAndWait;
    end
    else
    begin
      ParallelFor(cnt, Max(1, cnt div (ThreadCount * 4)), @FillHalf);
      FlushStage(m.w, r0 * cols * 2, cnt * cols * 2, 0);
    end;
    Inc(r0, cnt);
  end;
  Inc(vkUsed, wBytes);
  Result := True;
end;

{ ----------------------------------------------------------- products }

procedure GrowPair(var devB, hostB: TVkBuf; need: QWord; readback: Boolean);
begin
  if devB.size >= need then Exit;
  Chk(vkDeviceWaitIdle(dev), 'vkDeviceWaitIdle');
  FreeBuffer(devB);
  FreeBuffer(hostB);
  need := need + need div 4;
  MakeBuffer(devB, need, VK_BUFFER_USAGE_STORAGE or VK_BUFFER_USAGE_TRANSFER_DST or VK_BUFFER_USAGE_TRANSFER_SRC,
    VK_MEM_DEVICE_LOCAL, False, False);
  if readback then
  begin
    { reading uncached host memory is very slow: ask for cached memory first }
    if MakeBuffer(hostB, need, VK_BUFFER_USAGE_TRANSFER_SRC or VK_BUFFER_USAGE_TRANSFER_DST,
      VK_MEM_HOST_VISIBLE or VK_MEM_HOST_COHERENT or VK_MEM_HOST_CACHED, True, True) then
      yNeedsInvalidate := False
    else if MakeBuffer(hostB, need, VK_BUFFER_USAGE_TRANSFER_SRC or VK_BUFFER_USAGE_TRANSFER_DST,
      VK_MEM_HOST_VISIBLE or VK_MEM_HOST_CACHED, True, True) then
      yNeedsInvalidate := True
    else
    begin
      MakeBuffer(hostB, need, VK_BUFFER_USAGE_TRANSFER_SRC or VK_BUFFER_USAGE_TRANSFER_DST,
        VK_MEM_HOST_VISIBLE or VK_MEM_HOST_COHERENT, True, False);
      yNeedsInvalidate := False;
    end;
  end
  else
    MakeBuffer(hostB, need, VK_BUFFER_USAGE_TRANSFER_SRC or VK_BUFFER_USAGE_TRANSFER_DST,
      VK_MEM_HOST_VISIBLE or VK_MEM_HOST_COHERENT, True, False);
  cachedId := -1;
end;

procedure WriteSet(aSet, b0, b1, b2, b3: VkHandle);
var
  bi: array[0..3] of TDescBuffer;
  wr: array[0..3] of TWriteSet;
  i: Integer;
begin
  bi[0].buffer := b0; bi[0].offset := 0; bi[0].range := VK_WHOLE_SIZE;
  bi[1].buffer := b1; bi[1].offset := 0; bi[1].range := VK_WHOLE_SIZE;
  bi[2].buffer := b2; bi[2].offset := 0; bi[2].range := VK_WHOLE_SIZE;
  bi[3].buffer := b3; bi[3].offset := 0; bi[3].range := VK_WHOLE_SIZE;
  for i := 0 to 3 do
  begin
    FillChar(wr[i], SizeOf(TWriteSet), 0);
    wr[i].sType := VK_ST_WRITE_DESCRIPTOR_SET;
    wr[i].dstSet := aSet;
    wr[i].dstBinding := i;
    wr[i].descriptorCount := 1;
    wr[i].descriptorType := VK_DESCRIPTOR_STORAGE_BUFFER;
    wr[i].pBufferInfo := @bi[i];
  end;
  vkUpdateDescriptorSets(dev, 4, @wr[0], 0, nil);
end;

procedure BindAll(const m: TVkMat);
begin
  WriteSet(descSet, m.w.buf, m.s.buf, xDev.buf, yDev.buf);
end;

function VkTryMul(data: PByte; qtype, cols, rows, rowBytes: NativeInt; batchId: Int64;
  xs: PPSingle; n: Integer; ys: PPSingle): Boolean;
var
  m: TVkMat;
  at, v: Integer;
  elems: Int64;
  t0: Int64;
  pd: TPushData;
  mr: TMemRange;
  xBytes, yBytes: QWord;
begin
  Result := False;
  if not vkOn then Exit;
  try
    if FindMat(PtrUInt(data), at) then m := vkMats[at].mat
    else
    begin
      FillChar(m, SizeOf(m), 0);
      m.kind := -1;
      m.rows := rows;
      m.cols := cols;
      if (qtype <> GT_F32) and (rows * cols >= 262144) and (cols mod 32 = 0) then
        if not UploadMatrix(data, qtype, cols, rows, rowBytes, m) then m.kind := -1
        else Inc(vkMatCount);
      AddMat(PtrUInt(data), at, m);
    end;
    if (m.kind < 0) or (m.rows <> rows) or (m.cols <> cols) then Exit;
    elems := rows * cols;
    if (n = 1) and (elems < GpuGenMinElems) then Exit;
    if (n > 1) and (n < 8) and (elems < GpuGenMinElems div 4) then Exit;

    t0 := NowUs;
    xBytes := QWord(n) * cols * 4;
    yBytes := QWord(n) * rows * 4;
    GrowPair(xDev, xHost, xBytes, False);
    GrowPair(yDev, yHost, yBytes, True);
    BindAll(m);

    BeginCmd;
    if not ((batchId = cachedId) and (cachedN = n) and (cachedCols = cols)) then
    begin
      for v := 0 to n - 1 do Move(xs[v]^, (PSingle(xHost.mapped) + v * cols)^, cols * 4);
      CopyBuf(xHost.buf, xDev.buf, 0, 0, xBytes);
      Barrier(VK_PIPE_TRANSFER, VK_PIPE_COMPUTE, VK_ACCESS_TRANSFER_WRITE, VK_ACCESS_SHADER_READ);
      cachedId := batchId;
      cachedN := n;
      cachedCols := cols;
    end;
    pd.rows := rows;
    pd.cols := cols;
    pd.n := n;
    pd.xoff := 0;
    pd.yoff := 0;
    pd.woffq := 0;
    pd.woffs := 0;
    vkCmdBindDescriptorSets(cmd, 1, pipeLayout, 0, 1, @descSet, 0, nil);
    vkCmdPushConstants(cmd, pipeLayout, VK_STAGE_COMPUTE, 0, SizeOf(pd), @pd);
    if (n >= GEMM_MIN) and (((rows + 63) div 64) * ((n + 63) div 64) >= 160) then
    begin
      vkCmdBindPipeline(cmd, 1, pipes[3 + m.kind]);
      TimedDispatch(22, (rows + 63) div 64, (n + 63) div 64, 1);
    end
    else
    begin
      vkCmdBindPipeline(cmd, 1, MatvecPipe(m.kind,n));
      TimedDispatch(21, Min(rows, ROWS_PER_GROUP_X), (n + TILE - 1) div TILE,
        (rows + ROWS_PER_GROUP_X - 1) div ROWS_PER_GROUP_X);
    end;
    Barrier(VK_PIPE_COMPUTE, VK_PIPE_TRANSFER, VK_ACCESS_SHADER_WRITE, VK_ACCESS_TRANSFER_READ);
    CopyBuf(yDev.buf, yHost.buf, 0, 0, yBytes);
    Barrier(VK_PIPE_TRANSFER, VK_PIPE_HOST, VK_ACCESS_TRANSFER_WRITE, VK_ACCESS_HOST_READ);
    SubmitAndWait;

    if yNeedsInvalidate then
    begin
      FillChar(mr, SizeOf(mr), 0);
      mr.sType := 6;
      mr.memory := yHost.mem;
      mr.size := VK_WHOLE_SIZE;
      Chk(vkInvalidateMappedMemoryRanges(dev, 1, @mr), 'vkInvalidateMappedMemoryRanges');
    end;
    for v := 0 to n - 1 do
      Move((PSingle(yHost.mapped) + v * rows)^, ys[v]^, rows * 4);
    Inc(vkCalls);
    Inc(vkUs, NowUs - t0);
    Result := True;
  except
    on e: Exception do
    begin
      vkOn := False;
      WriteLn(StdErr, 'Vulkan GPU switched off: ', e.Message);
    end;
  end;
end;

{ ------------------------------------------------------------ decode frame }

type
  TFrameMat = record
    mat: TVkMat;
    aSet,pairSet: VkHandle;
    tailRows,tailOff:Integer;
  end;

var
  fArena, fOut, fIn, fParams, fState, fKv: TVkBuf;
  fPool, fOpsSet: VkHandle;
  fMats: array of TFrameMat;
  fParamHost: array of Single;
  fStateFloats: NativeInt;
  fInCur, fOutCur: QWord;
  fStarted: Boolean = False;
  fSubmits, fUs: Int64;

var batchRoutes,batchRouteBytes,batchInputBytes,batchRecurrent:Int64;
procedure VkPrepareBatchPipes;
begin
  VkFullMin:=StrToIntDef(GetEnvironmentVariable('QWEN_FULL_MIN'),1024);
  if VkFullMin<1 then VkFullMin:=MaxInt;
  if not VkBatchRec and (GetEnvironmentVariable('QWEN_BATCH_REC')<>'0') then
    try
      MakePipeline(107,SpvPre107,SizeOf(SpvPre107));
      MakePipeline(108,SpvPre108,SizeOf(SpvPre108));
      VkBatchRec:=True;
    except on e:Exception do WriteLn(StdErr,'Batch recurrence fallback: ',e.Message); end;
  if not VkBatchRouter and (VkFullMin<MaxInt) and (GetEnvironmentVariable('QWEN_BATCH_ROUTER')<>'0')
     and (GetEnvironmentVariable('QWEN_PREFILL')<>'0') and (GetEnvironmentVariable('QWEN_NATIVE')<>'0') then
    try
      MakePipeline(109,SpvPre109,SizeOf(SpvPre109));
      MakePipeline(110,SpvPre110,SizeOf(SpvPre110));
      VkBatchRouter:=True;
    except on e:Exception do WriteLn(StdErr,'Batch router fallback: ',e.Message); end;
end;

function VkFrameStart(arenaFloats, inFloats: NativeInt): Boolean;
var
  ps: TPoolSize;
  poolI: TPoolInfo;
begin
  Result := False;
  if not vkOn then Exit;
  if fStarted then Exit(True);
  try
    GrowPair(fArena, fOut, Int64(Max(Int64(arenaFloats) * 4, Int64(4) shl 20)), True);
    Inc(vkUsed, Int64(Max(Int64(arenaFloats) * 4, Int64(4) shl 20)));
    MakeBuffer(fIn, QWord(Max(Int64(inFloats) * 4, Int64(2) shl 20)), VK_BUFFER_USAGE_TRANSFER_SRC,
      VK_MEM_HOST_VISIBLE or VK_MEM_HOST_COHERENT, True, False);
    ps.typ := VK_DESCRIPTOR_STORAGE_BUFFER;
    ps.descriptorCount := 4 * 4096;
    FillChar(poolI, SizeOf(poolI), 0);
    poolI.sType := VK_ST_DESCRIPTOR_POOL_CREATE_INFO;
    poolI.maxSets := 4096;
    poolI.poolSizeCount := 1;
    poolI.pPoolSizes := @ps;
    Chk(vkCreateDescriptorPool(dev, @poolI, nil, fPool), 'vkCreateDescriptorPool');
    fStarted := True;
    Result := True;
  except
    on e: Exception do
    begin
      WriteLn(StdErr, 'Vulkan frame setup failed: ', e.Message);
      Result := False;
    end;
  end;
end;

function NewSet: VkHandle;
var
  sai: TSetAllocInfo;
begin
  FillChar(sai, SizeOf(sai), 0);
  sai.sType := VK_ST_DESCRIPTOR_SET_ALLOCATE_INFO;
  sai.descriptorPool := fPool;
  sai.descriptorSetCount := 1;
  sai.pSetLayouts := @setLayout;
  Chk(vkAllocateDescriptorSets(dev, @sai, Result), 'vkAllocateDescriptorSets');
end;

function VkFrameParams(src: PSingle; count: NativeInt): NativeInt;
begin
  Result := (Length(fParamHost) + 3) and not 3;
  SetLength(fParamHost, Result + count);
  Move(src^, fParamHost[Result], count * 4);
end;

function VkFrameStateAlloc(count: NativeInt): NativeInt;
begin
  Result := (fStateFloats + 3) and not 3;
  fStateFloats := Result + count;
end;

{ A device matrix for the frame (shared with the ordinary products); -1 when it does not fit. }
function VkFrameMat(data: PByte; qtype, cols, rows, rowBytes: NativeInt): Integer;
var
  m: TVkMat;
  at: Integer;
  found: Boolean;
begin
  Result := -1;
  if not fStarted then Exit;
  try
    found := FindMat(PtrUInt(data), at);
    if found then m := vkMats[at].mat;
    if not found or (m.kind < 0) then
    begin
      { small matrices are skipped by the ordinary products; the frame needs them all }
      FillChar(m, SizeOf(m), 0);
      m.kind := -1;
      m.rows := rows;
      m.cols := cols;
      if ((qtype = GT_Q8_0) and (cols mod 32 = 0)) or ((qtype <> GT_Q8_0) and (qtype <> GT_F32) and (cols mod 4 = 0)) then
        if not UploadMatrix(data, qtype, cols, rows, rowBytes, m) then m.kind := -1
        else Inc(vkMatCount);
      if found then vkMats[at].mat := m else AddMat(PtrUInt(data), at, m);
    end;
    if (m.kind < 0) or (m.rows <> rows) or (m.cols <> cols) then Exit;
    SetLength(fMats, Length(fMats) + 1);
    fMats[High(fMats)].mat := m;
    fMats[High(fMats)].aSet := NewSet;
    WriteSet(fMats[High(fMats)].aSet, m.w.buf, m.s.buf, fArena.buf, fArena.buf);
    Result := High(fMats);
  except
    on e: Exception do WriteLn(StdErr, 'Vulkan frame matrix failed: ', e.Message);
  end;
end;

function VkFrameKvInit(bytes: Int64): Boolean;
begin
  Result := False;
  if not fStarted or (bytes <= 0) then Exit;
  if vkUsed + bytes > vkBudget + Int64(512) * 1048576 then Exit;
  try
    if not MakeBuffer(fKv, QWord(bytes), VK_BUFFER_USAGE_STORAGE or VK_BUFFER_USAGE_TRANSFER_SRC,
      VK_MEM_DEVICE_LOCAL, False, True) then Exit;
    Inc(vkUsed, bytes);
    Result := True;
  except
    on e: Exception do WriteLn(StdErr, 'Vulkan KV cache failed: ', e.Message);
  end;
end;

{ upload the collected parameters and create the zeroed state }
function VkPairRegister(h:Integer; data:PByte; cols,rows,rowBytes:Integer):Boolean;
begin
  Result:=False;
  if not VkRow9 or (h<0) or (h>High(fMats)) or (GetEnvironmentVariable('QWEN_PAIR9')='0') then Exit;
  with fMats[h] do
  begin
    if (mat.kind<>0) or (mat.cols<>cols) or (cols mod 64<>0) or
       (rowBytes<>cols div 32*34) or (rows<=0) or (rows>512) then Exit;
    tailOff:=VkFrameParams(PSingle(data),rows*rowBytes div 4);
    tailRows:=rows;
  end;
  Result:=True;
end;

function VkFrameFinish: Boolean;
var
  i:Integer;
  bytes, done, chunk: QWord;
begin
  Result := False;
  if not fStarted then Exit;
  try
    bytes := Int64(Max(Length(fParamHost), 4)) * 4;
    if vkUsed + Int64(bytes) + Int64(fStateFloats) * 4 > vkBudget + Int64(512) * 1048576 then Exit;
    if not MakeBuffer(fParams, bytes, VK_BUFFER_USAGE_STORAGE or VK_BUFFER_USAGE_TRANSFER_DST,
      VK_MEM_DEVICE_LOCAL, False, True) then Exit;
    if not MakeBuffer(fState, Int64(Max(fStateFloats, 4)) * 4, VK_BUFFER_USAGE_STORAGE or
      VK_BUFFER_USAGE_TRANSFER_DST or VK_BUFFER_USAGE_TRANSFER_SRC, VK_MEM_DEVICE_LOCAL, False, True) then Exit;
    Inc(vkUsed, Int64(bytes) + Int64(fStateFloats) * 4);
    done := 0;
    while done < Length(fParamHost) * 4 do
    begin
      chunk := stage.size;
      if QWord(Length(fParamHost)) * 4 - done < chunk then chunk := QWord(Length(fParamHost)) * 4 - done;
      Move(PByte(@fParamHost[0])[done], stage.mapped^, chunk);
      FlushStage(fParams, done, chunk, 0);
      Inc(done, chunk);
    end;
    FillChar(stage.mapped^, stage.size, 0);
    done := 0;
    while done < fState.size do
    begin
      chunk := stage.size;
      if fState.size - done < chunk then chunk := fState.size - done;
      FlushStage(fState, done, chunk, 0);
      Inc(done, chunk);
    end;
    fOpsSet := NewSet;
    if fKv.buf <> nil then WriteSet(fOpsSet, fParams.buf, fState.buf, fArena.buf, fKv.buf)
    else WriteSet(fOpsSet, fParams.buf, fState.buf, fArena.buf, fArena.buf);
    for i:=0 to High(fMats) do with fMats[i] do
      if tailRows>0 then
      begin
        pairSet:=NewSet;
        WriteSet(pairSet,mat.w.buf,mat.s.buf,fArena.buf,fParams.buf);
      end;
    SetLength(fParamHost, 0);
    Result := True;
  except
    on e: Exception do WriteLn(StdErr, 'Vulkan frame setup failed: ', e.Message);
  end;
end;

var
  denseCaches: array of record
    kv:TVkBuf;
    desc:VkHandle;
  end;

function VkDenseInit(layers:Integer; bytes:Int64):Boolean;
var i:Integer;
begin
  Result:=False;
  if (bytes*layers>vkBudget-vkUsed) or (bytes<=0) then Exit;
  try
    MakePipeline(81,SpvP581,SizeOf(SpvP581));
    MakePipeline(82,SpvP582,SizeOf(SpvP582));
    MakePipeline(83,SpvP583,SizeOf(SpvP583));
    MakePipeline(84,SpvP584,SizeOf(SpvP584));
    SetLength(denseCaches,layers);
    for i:=0 to layers-1 do with denseCaches[i] do
    begin
      if not MakeBuffer(kv,bytes,VK_BUFFER_USAGE_STORAGE or VK_BUFFER_USAGE_TRANSFER_SRC,
        VK_MEM_DEVICE_LOCAL,False,True) then raise Exception.Create('dense KV allocation failed');
      desc:=NewSet;
      WriteSet(desc,fParams.buf,fState.buf,fArena.buf,kv.buf);
    end;
    Inc(vkUsed,layers*bytes);
    Result:=True;
  except
    on ex:Exception do
    begin
      for i:=0 to High(denseCaches) do FreeBuffer(denseCaches[i].kv);
      SetLength(denseCaches,0);
      WriteLn(StdErr,'Vulkan dense fallback: ',ex.Message);
    end;
  end;
end;

procedure VkDenseSelect(layer:Integer);
begin
  fOpsSet:=denseCaches[layer].desc;
  fKv:=denseCaches[layer].kv;
end;

procedure AllocateFrame(layer:Integer);
var info:TCmdAllocInfo;
begin
  FillChar(info,SizeOf(info),0);
  info.sType:=VK_ST_COMMAND_BUFFER_ALLOCATE_INFO;
  info.commandPool:=cmdPool;
  info.commandBufferCount:=1;
  if vkAllocateCommandBuffers(dev,@info,frames[layer].handle)<>0 then
  begin
    frames[layer].handle:=nil;
    allowReplay:=False;
  end;
end;

procedure VkFrameBegin(layer: Integer = -1);
begin
  { Linked frames receive their block from the preceding GPU command
    buffer. Keep their recordings separate from host-upload frames. }
  if layer>=0 then layer:=layer*2+Ord(linkedCmd<>nil);
  if allowReplay and (layer>=0) then
  begin
    if Length(frames)<=layer then SetLength(frames,layer+1);
    if frames[layer].handle=nil then AllocateFrame(layer);
    if frames[layer].handle<>nil then
    begin
      savedCmd:=cmd;
      cmd:=frames[layer].handle;
      replayIndex:=layer;
      replaying:=frames[layer].ready;
    end;
  end;
  if replaying then
  begin
    Inc(replayHits);
    if VkDetailed then
    begin
      hostPhase:=hpFrame;
      startCmd:=NowUs;
      pairCount:=frames[layer].pairs;
      Move(frames[layer].kinds,pairKind,pairCount);
    end;
  end
  else BeginCmd(hpFrame);
  fInCur := 0;
  fOutCur := 0;
end;

procedure VkFramePut(src: PSingle; arenaOff, count: NativeInt);
begin
  if linkedCmd<>nil then Exit;
  if fInCur + QWord(count) * 4 > fIn.size then raise Exception.Create('Vulkan frame: input too large');
  Move(src^, (PByte(fIn.mapped) + fInCur)^, count * 4);
  if replaying then Exit; // exactly one upload at offset zero
  CopyBuf(fIn.buf, fArena.buf, fInCur, QWord(arenaOff) * 4, QWord(count) * 4);
  Inc(fInCur, (QWord(count) * 4 + 15) and not QWord(15));
  Barrier(VK_PIPE_TRANSFER, VK_PIPE_COMPUTE, VK_ACCESS_TRANSFER_WRITE,
    VK_ACCESS_SHADER_READ or VK_ACCESS_SHADER_WRITE);
end;

{ the pointer is valid once the frame has been submitted }
function VkFrameGet(arenaOff, count: NativeInt): PSingle;
begin
  if replaying then Exit(PSingle(fOut.mapped)); // one readback at offset zero
  if fOutCur + QWord(count) * 4 > fOut.size then raise Exception.Create('Vulkan frame: output too large');
  Barrier(VK_PIPE_COMPUTE, VK_PIPE_TRANSFER, VK_ACCESS_SHADER_WRITE, VK_ACCESS_TRANSFER_READ);
  CopyBuf(fArena.buf, fOut.buf, QWord(arenaOff) * 4, fOutCur, QWord(count) * 4);
  Result := PSingle(PByte(fOut.mapped) + fOutCur);
  Inc(fOutCur, (QWord(count) * 4 + 15) and not QWord(15));
end;

procedure DispatchBarrier;
begin
  Barrier(VK_PIPE_COMPUTE, VK_PIPE_COMPUTE, VK_ACCESS_SHADER_WRITE,
    VK_ACCESS_SHADER_READ or VK_ACCESS_SHADER_WRITE);
end;

{ y := matrix * x for one vector; x and y are arena offsets (x a multiple of four) }
procedure VkPairMul(h:Integer; xOff,yOff,tailDst:NativeInt);
var pd:TPushData; total:Integer; ds:VkHandle;
begin
  if replaying then Exit;
  with fMats[h] do
  begin
    pd.rows:=mat.rows; pd.cols:=mat.cols;
    pd.xoff:=xOff div 4; pd.yoff:=yOff;
    pd.n:=0; pd.woffq:=0; pd.woffs:=0; ds:=aSet;
    if tailDst>=0 then
    begin
      pd.n:=tailRows; pd.woffq:=tailOff; pd.woffs:=tailDst; ds:=pairSet;
    end;
    total:=pd.rows+pd.n;
  end;
  vkCmdBindDescriptorSets(cmd,1,pipeLayout,0,1,@ds,0,nil);
  vkCmdPushConstants(cmd,pipeLayout,VK_STAGE_COMPUTE,0,SizeOf(pd),@pd);
  vkCmdBindPipeline(cmd,1,pipes[111]);
  TimedDispatch(42+Ord(tailDst>=0),Min(total,ROWS_PER_GROUP_X),1,(total+ROWS_PER_GROUP_X-1) div ROWS_PER_GROUP_X);
  if tailDst>=0 then DispatchBarrier;
end;

procedure VkFrameMul(h: Integer; xOff, yOff: NativeInt; n: Integer = 1; syncAfter: Boolean = True);
var
  pd: TPushData;
  m: TVkMat;
begin
  if replaying then Exit;
  if xOff and 3 <> 0 then raise Exception.Create('Vulkan frame: unaligned input');
  m := fMats[h].mat;
  if VkRow9 and (n=1) and (m.kind=0) then
  begin
    VkPairMul(h,xOff,yOff,-1);
    if syncAfter then DispatchBarrier;
    Exit;
  end;
  pd.rows := m.rows;
  pd.cols := m.cols;
  pd.n := n;
  pd.xoff := xOff div 4;
  pd.yoff := yOff;
  pd.woffq := 0;
  pd.woffs := 0;
  vkCmdBindDescriptorSets(cmd, 1, pipeLayout, 0, 1, @fMats[h].aSet, 0, nil);
  vkCmdPushConstants(cmd, pipeLayout, VK_STAGE_COMPUTE, 0, SizeOf(pd), @pd);
  if (n >= GEMM_MIN) and (((m.rows + 63) div 64) * ((n + 63) div 64) >= 160) then
  begin
    vkCmdBindPipeline(cmd, 1, pipes[3 + m.kind]);
    TimedDispatch(16, (m.rows + 63) div 64, (n + 63) div 64, 1);
  end
  else
  begin
    vkCmdBindPipeline(cmd, 1, MatvecPipe(m.kind,n));
    TimedDispatch(15, Min(m.rows, ROWS_PER_GROUP_X), (n + TILE - 1) div TILE,
      (m.rows + ROWS_PER_GROUP_X - 1) div ROWS_PER_GROUP_X);
  end;
  if syncAfter then DispatchBarrier;
end;

procedure VkFrameOpB(mode: Integer; const u, strides: array of NativeInt; eps, sc: Single; gx, gy, tokens: Integer);
var
  po: TPushOps;
  i: Integer;
begin
  FillChar(po, SizeOf(po), 0);
  if replaying then Exit;
  for i := 0 to High(u) do po.u[i] := LongWord(u[i]);
  for i := 0 to High(strides) do po.s[i] := LongWord(strides[i]);
  po.s[7] := tokens;
  po.eps := eps;
  po.sc := sc;
  vkCmdBindDescriptorSets(cmd, 1, pipeLayout, 0, 1, @fOpsSet, 0, nil);
  vkCmdPushConstants(cmd, pipeLayout, VK_STAGE_COMPUTE, 0, SizeOf(po), @po);
  if (mode=14) and VkNorm9 and (po.u[3]=2048) and (tokens=1) then vkCmdBindPipeline(cmd,1,pipes[112])
  else if mode>=23 then vkCmdBindPipeline(cmd,1,pipes[107+mode-23])
  else if mode>=19 then vkCmdBindPipeline(cmd,1,pipes[81+mode-19])
  else if mode=17 then vkCmdBindPipeline(cmd,1,pipes[79])
  else if mode=18 then vkCmdBindPipeline(cmd,1,pipes[80])
  else if mode=15 then vkCmdBindPipeline(cmd,1,pipes[65])
  else if mode=16 then vkCmdBindPipeline(cmd,1,pipes[66])
  else if mode = 14 then vkCmdBindPipeline(cmd, 1, pipes[21])
  else vkCmdBindPipeline(cmd, 1, pipes[6 + mode]);
  if mode=23 then Inc(batchRecurrent);
  if mode=26 then
  begin
    Inc(batchRoutes);
    Inc(batchRouteBytes,Int64(tokens)*(2*po.u[5]+1)*4);
    Inc(batchInputBytes,Int64(tokens)*po.u[3]*4);
  end;
  if mode>=23 then TimedDispatch(mode+15,gx,gy,1)
  else if mode>=19 then TimedDispatch(mode+11,gx,gy,1)
  else if mode>=15 then TimedDispatch(10+mode,gx,gy,1)
  else TimedDispatch(mode, gx, gy, 1);
  DispatchBarrier;
end;

procedure VkFrameOp(mode: Integer; const u: array of NativeInt; eps, sc: Single; groups: Integer);
begin
  VkFrameOpB(mode, u, [], eps, sc, groups, 1, 1);
end;

procedure InvalidateBuf(const b: TVkBuf);
var
  mr: TMemRange;
begin
  FillChar(mr, SizeOf(mr), 0);
  mr.sType := 6;
  mr.memory := b.mem;
  mr.size := VK_WHOLE_SIZE;
  Chk(vkInvalidateMappedMemoryRanges(dev, 1, @mr), 'vkInvalidateMappedMemoryRanges');
end;

procedure InvalidateOut;
begin
  if yNeedsInvalidate then InvalidateBuf(fOut);
end;

procedure VkFrameSubmit;
var
  t0,tRead: Int64;
begin
  t0 := NowUs;
  if not replaying then
  begin
    Barrier(VK_PIPE_TRANSFER,VK_PIPE_HOST,VK_ACCESS_TRANSFER_WRITE,VK_ACCESS_HOST_READ);
    if replayIndex>=0 then
    begin
      frames[replayIndex].pairs:=pairCount;
      Move(pairKind,frames[replayIndex].kinds,pairCount);
    end;
  end;
  SubmitAndWait;
  if replayIndex>=0 then
  begin
    frames[replayIndex].ready:=True;
    cmd:=savedCmd;
    replayIndex:=-1;
    replaying:=False;
  end;
  if VkDetailed then tRead:=NowUs;
  InvalidateOut;
  if VkDetailed then Inc(hostStats[hpFrame].readUs,NowUs-tRead);
  Inc(fSubmits);
  Inc(fUs, NowUs - t0);
end;

procedure VkFrameStateSet(off: NativeInt; src: PSingle; count: NativeInt);
var
  done, chunk: QWord;
begin
  done := 0;
  while done < QWord(count) * 4 do
  begin
    chunk := stage.size;
    if QWord(count) * 4 - done < chunk then chunk := QWord(count) * 4 - done;
    Move((PByte(src) + done)^, stage.mapped^, chunk);
    FlushStage(fState, QWord(off) * 4 + done, chunk, 0);
    Inc(done, chunk);
  end;
end;

procedure VkFrameStateGet(off: NativeInt; dst: PSingle; count: NativeInt);
var
  done, chunk: QWord;
begin
  done := 0;
  while done < QWord(count) * 4 do
  begin
    chunk := fOut.size;
    if QWord(count) * 4 - done < chunk then chunk := QWord(count) * 4 - done;
    BeginCmd;
    CopyBuf(fState.buf, fOut.buf, QWord(off) * 4 + done, 0, chunk);
    Barrier(VK_PIPE_TRANSFER, VK_PIPE_HOST, VK_ACCESS_TRANSFER_WRITE, VK_ACCESS_HOST_READ);
    SubmitAndWait;
    InvalidateOut;
    Move(fOut.mapped^, (PByte(dst) + done)^, chunk);
    Inc(done, chunk);
  end;
end;

{ read back part of the key/value cache (only when it has to move to the CPU) }
procedure VkFrameKvGet(byteOff: Int64; dst: PByte; bytes: Int64);
var
  done, chunk: QWord;
begin
  done := 0;
  while done < QWord(bytes) do
  begin
    chunk := fOut.size;
    if QWord(bytes) - done < chunk then chunk := QWord(bytes) - done;
    BeginCmd;
    CopyBuf(fKv.buf, fOut.buf, QWord(byteOff) + done, 0, chunk);
    Barrier(VK_PIPE_TRANSFER, VK_PIPE_HOST, VK_ACCESS_TRANSFER_WRITE, VK_ACCESS_HOST_READ);
    SubmitAndWait;
    InvalidateOut;
    Move(fOut.mapped^, (dst + done)^, chunk);
    Inc(done, chunk);
  end;
end;

{ --------------------------------------------------------- expert cache }

{ quantized experts (gate, up, down) are kept in device "slots" and used by every batch that
  routes enough tokens to them; the rest of the time they sit in the file in RAM. A slot holds
  three matrices in native GGUF or repacked int8 format. A least-frequently/least-recently
  used rule decides which slot is overwritten; shared experts are pinned. }

type
  TExpSeg = record
    q, s: TVkBuf;
    slots: Integer;
    setMM, setRP: VkHandle;
  end;

const
  DEC_WEIGHT = 24.0;
var
  eSegs: array of TExpSeg;
  eD, eFf, eRows, eSlots, eKeyMax: Integer;
  eSlotQb, eSlotSb: Int64;              // bytes per slot (quants, scales)
  eRawPerExpert: Int64;               // Q8_0 upper bound and profile compatibility tag
  eSlotOfKey, eKeyOfSlot, eBusy: array of Integer;
  eCnt, eDec: array of Single;
  eDecTotal: Double;
  eDecCalls: Integer;
  eProfPath: string;
  eScale: Single = 1;
  eLambda: Single;
  eTrans: Integer;
  eLast: array of Int64;
  ePinned: array of Boolean;
  eSerial: Int64;
  eArena, eOut, eRaw: TVkBuf;
  eStg, eInP, eOutP: array[0..1] of TVkBuf;      // host buffers of the two chunks that can be in flight
  eOn: Boolean = False;
  eHits, eMisses, eJobsRun, eUs, eUpBytes: Int64;
  eChunk: Integer;
  { -2 means unknown. During admission scores only increase, so a cached
    minimum is valid until its own score changes or eligibility changes. }
  eWeak: Integer = -2;
  eOpsSet: VkHandle;
  ePend: Boolean;
  eTPrep, eTWait, eTLaunch: Int64;
  ePendJobs: PVkExpJob;
  ePendCount: Integer;
  ePendRows: array of Integer;
  ePendT0: Int64;
  eDecayMark: Int64;

function RawBlock(t: Integer; out elems: Integer): Integer;
begin
  elems := 256;
  case t of
    8: begin elems := 32; Result := 34; end;
    12: Result := 144;
    13: Result := 176;
    14: Result := 210;
    23: Result := 136;
  else
    Result := 0;
  end;
end;

function VkExpertType(t: Integer): Boolean;
var
  e: Integer;
begin
  Result := RawBlock(t, e) > 0;
end;

function RawBytesOf(t: Integer; rows, cols: Int64): QWord;
var
  e, bb: Integer;
begin
  bb := RawBlock(t, e);
  Result := QWord(rows * cols div e) * QWord(bb);
end;

function RepackCode(t: Integer): Integer;
begin
  case t of
    12: Result := 1;
    13: Result := 2;
    14: Result := 3;
    23: Result := 4;
  else
    Result := 0;
  end;
end;

{$I nativecache.inc}
{$I grouped.inc}
{$I prefill.inc}

procedure ExpertFree;
var
  i: Integer;
begin
  for i := 0 to High(eSegs) do
  begin
    FreeBuffer(eSegs[i].q);
    FreeBuffer(eSegs[i].s);
  end;
  SetLength(eSegs, 0);
end;

{ d x ff experts; maxRows: most tokens of one batch; budgetBytes: device memory for slots. }
function VkExpertInit(d, ff, nKeys, maxRows: Integer; budgetBytes: Int64; out msg: string; const layout: array of TExpertLayout): Boolean;
var
  perSeg, nSeg, i, left, cnt: Integer;
  total: Int64;
  seg: TExpSeg;
  arenaBytes: QWord;
begin
  Result := False;
  msg := '';
  if not vkOn then
  begin
    msg := 'Vulkan is not active';
    Exit;
  end;
  try
    if not VkFrameStart(1, 1) then raise Exception.Create('device setup failed');
    eD := d;
    eFf := ff;
    eRows := maxRows;
    eKeyMax := nKeys;
    eSlotQb := Int64(3) * d * ff;
    eSlotSb := Int64(3) * d * ff div 8;                 // one float per 32 values
    eRawPerExpert := Int64(3) * d * ff div 32 * 34;
    arenaBytes := QWord(maxRows) * (2 * d + 3 * ff) * 4;
    total := budgetBytes - Int64(arenaBytes) - Int64(2) * 48 shl 20 - QWord(maxRows) * d * 4 * 2;
    if total < (eSlotQb + eSlotSb) * 4 then
    begin
      msg := 'not enough device memory left for an expert cache';
      Exit;
    end;
    nativeOn:=False;
    if (Length(layout)>0) and (GetEnvironmentVariable('QWEN_NATIVE')<>'0') then
    begin
      try
        if AllocateNative(layout,total) then
        begin
          NativePipelines;
          InitGrouped;
          if groupedOn and useSG and (GetEnvironmentVariable('QWEN_EXPERT_PLAN')<>'0') then
          try
            MakePipeline(67,SpvP567,SizeOf(SpvP567));
            MakePipeline(68,SpvP568,SizeOf(SpvP568));
            MakePipeline(69,SpvP569,SizeOf(SpvP569));
            MakePipeline(70,SpvP570,SizeOf(SpvP570));
            MakePipeline(71,SpvP571,SizeOf(SpvP571));
            MakePipeline(72,SpvP572,SizeOf(SpvP572));
            MakePipeline(73,SpvP573,SizeOf(SpvP573));
            MakePipeline(74,SpvP574,SizeOf(SpvP574));
            MakePipeline(75,SpvP575,SizeOf(SpvP575));
            MakePipeline(76,SpvP576,SizeOf(SpvP576));
            MakePipeline(77,SpvP577,SizeOf(SpvP577));
            MakePipeline(78,SpvP578,SizeOf(SpvP578));
            planOn:=True;
            VkLinkExperts:=GetEnvironmentVariable('QWEN_LINK')<>'0';
          except on ex:Exception do WriteLn(StdErr,'Expert plan fallback: ',ex.Message); end;
          nativeOn:=True;
        end;
      except
        on ex: Exception do WriteLn(StdErr,'Native cache setup: ',ex.Message);
      end;
      if not nativeOn then
      begin
        ExpertFree;
        WriteLn(StdErr,'Native cache unavailable, using repacked expert cache');
      end;
    end;
    if not nativeOn then
    begin
      perSeg := Int64(1) shl 30 div eSlotQb;              // about 1 GB of quants per buffer
      if perSeg < 1 then perSeg := 1;
      left := total div (eSlotQb + eSlotSb);
      if left > nKeys then left := nKeys;                // never more slots than experts
      eSlots := 0;
      while left > 0 do
      begin
        cnt := Min(left, perSeg);
        FillChar(seg, SizeOf(seg), 0);
        if not MakeBuffer(seg.q, QWord(cnt) * eSlotQb + 16, VK_BUFFER_USAGE_STORAGE, VK_MEM_DEVICE_LOCAL, False, True) then Break;
        if not MakeBuffer(seg.s, QWord(cnt) * eSlotSb + 16, VK_BUFFER_USAGE_STORAGE, VK_MEM_DEVICE_LOCAL, False, True) then
        begin
          FreeBuffer(seg.q);
          Break;
        end;
        seg.slots := cnt;
        Inc(eSlots, cnt);
        Dec(left, cnt);
        SetLength(eSegs, Length(eSegs) + 1);
        eSegs[High(eSegs)] := seg;
      end;
      if eSlots < 4 then
      begin
        ExpertFree;
        msg := 'could not allocate expert slots';
        Exit;
      end;
    end;
    GrowPair(eArena, eOutP[0], Max(Int64(arenaBytes), Int64(QWord(maxRows) * d * 4)), True);
    GrowPair(eRaw, eOutP[1], Int64(QWord(maxRows) * d * 4), True);     // eRaw is replaced right below
    FreeBuffer(eRaw);
    if not nativeOn then
      if not MakeBuffer(eRaw, QWord(48) shl 20 + 16, VK_BUFFER_USAGE_STORAGE or VK_BUFFER_USAGE_TRANSFER_DST,
      VK_MEM_DEVICE_LOCAL, False, True) then raise Exception.Create('no memory for the upload buffer');
    for i := 0 to 1 do
    begin
      MakeBuffer(eStg[i], QWord(48) shl 20, VK_BUFFER_USAGE_TRANSFER_SRC, VK_MEM_HOST_VISIBLE or VK_MEM_HOST_COHERENT, True, False);
      MakeBuffer(eInP[i], QWord(maxRows) * d * 4, VK_BUFFER_USAGE_TRANSFER_SRC, VK_MEM_HOST_VISIBLE or VK_MEM_HOST_COHERENT, True, False);
    end;
    eOpsSet := NewSet;
    WriteSet(eOpsSet, eArena.buf, eArena.buf, eArena.buf, eArena.buf);
    for i := 0 to High(eSegs) do
    begin
      eSegs[i].setMM := NewSet;
      if nativeOn then
      begin
        WriteSet(eSegs[i].setMM,eSegs[i].q.buf,eSegs[i].q.buf,eArena.buf,eArena.buf);
        Continue;
      end;
      WriteSet(eSegs[i].setMM, eSegs[i].q.buf, eSegs[i].s.buf, eArena.buf, eArena.buf);
      eSegs[i].setRP := NewSet;
      WriteSet(eSegs[i].setRP, eRaw.buf, eSegs[i].q.buf, eSegs[i].s.buf, eArena.buf);
    end;
    InitPrompt;
    SetLength(eSlotOfKey, nKeys);
    for i := 0 to nKeys - 1 do eSlotOfKey[i] := -1;
    SetLength(eKeyOfSlot, eSlots);
    SetLength(eBusy, eSlots);
    SetLength(eCnt, nKeys);
    SetLength(eDec, nKeys);
    for i := 0 to nKeys - 1 do
    begin
      eCnt[i] := 0;
      eDec[i] := 0;
    end;
    eDecTotal := 0;
    eDecCalls := 0;
    eProfPath := '';
    eScale := 1;
    eLambda := 0.6931 / (4096.0 * Max(1, nKeys div 257));      // half-life: 4096 tokens through every layer
    eTrans := Min(64, Max(2, eSlots div 4));
    SetLength(eLast, eSlots);
    SetLength(ePinned, eSlots);
    for i := 0 to eSlots - 1 do
    begin
      eKeyOfSlot[i] := -1;
      eBusy[i] := -2;  // eligible even before the first chunk is submitted
    end;
    eChunk := 0;
    eWeak := -2;
    eOn := True;
    if nativeOn then msg:=Format('%d native GGUF expert slots (%.0f MB, %d sizes)',[eSlots,nativeBytes/1048576.0,Length(classes)])
    else msg := Format('%d repacked expert slots (%.0f MB)', [eSlots, eSlots * (eSlotQb + eSlotSb) / 1048576.0]);
    if VkPromptOn then msg:=msg+', GPU prompt routing';
    if VkPromptOn and (VkFullMin<MaxInt) then msg:=msg+Format(', all eligible experts from %d tokens',[VkFullMin]);
    if promptFused then msg:=msg+', grouped prompt GEMM';
    if nativeOn and groupedOn then msg:=msg+', grouped decode';
    if planOn then msg:=msg+', expert plans';
    if VkLinkExperts then msg:=msg+', frame linking';
    Result := True;
  except
    on e: Exception do
    begin
      ExpertFree;
      msg := e.Message;
    end;
  end;
end;

function VkExpertCached(key: Integer): Boolean;
begin
  Result := eOn and (key >= 0) and (key < eKeyMax) and (eSlotOfKey[key] >= 0);
end;

function VkExpertSlots: Integer;
begin
  Result := eSlots;
end;

{ device memory still free for weights, in bytes }
function VkExpertBudget: Int64;
begin
  Result := vkBudget - vkUsed;
end;

{ Routing statistics: how many tokens went to every expert (halved now and then). The first eTrans
  slots are "transient": they take experts that are used once for a batch and are replaced in
  order of use. The others keep the experts used most; an expert gets one of them only when it is
  clearly more popular than the least popular resident one. }
{ every expert has a score that grows by the number of tokens routed to it and fades with time
  (half-life 4096 tokens): the "lifetime" of an expert is renewed whenever it is used }
{ Stored in "growing" units: a use at time t adds tokens * exp(lambda * t), so comparing two experts
  needs no exponential at all (the common factor exp(-lambda * now) is left out). }
function Score(key: Integer): Single; inline;
begin
  Result := eCnt[key] + DEC_WEIGHT * eDec[key] * eScale;
end;

procedure VkExpertNote(key, tokens: Integer);
begin
  if not eOn or (key < 0) or (key >= eKeyMax) then Exit;
  if (eWeak >= 0) and (eSlotOfKey[key] = eWeak) then eWeak := -2;
  eCnt[key] := eCnt[key] + tokens * eScale;
end;

{ Experts that generation (not the prompt) asks for count much more: they are what the cache is for,
  and they differ from what the prompt uses. These counts are kept between runs in a small file. }
procedure SaveProfile;
var
  f: file;
  hdr: array[0..3] of LongInt;
begin
  if (eProfPath = '') or not eOn then Exit;
  try
    AssignFile(f, eProfPath);
    Rewrite(f, 1);
    hdr[0] := $31505845; hdr[1] := Length(eDec); hdr[2] := eD * 4096 + eFf; hdr[3] := Integer(eRawPerExpert and $7FFFFFFF);
    BlockWrite(f, hdr, SizeOf(hdr));
    BlockWrite(f, eDec[0], Length(eDec) * SizeOf(Single));
    CloseFile(f);
  except
  end;
end;

procedure VkExpertProfile(const path: string);
var
  f: file;
  hdr: array[0..3] of LongInt;
  tmp: array of Single;
  i: Integer;
begin
  if not eOn then Exit;
  eProfPath := path;
  try
    ForceDirectories(ExtractFilePath(path));
    if FileExists(path) then
    begin
      AssignFile(f, path);
      Reset(f, 1);
      BlockRead(f, hdr, SizeOf(hdr));
      if (hdr[0] = $31505845) and (hdr[1] = Length(eDec)) and (hdr[2] = eD * 4096 + eFf) and
        (hdr[3] = Integer(eRawPerExpert and $7FFFFFFF)) then
      begin
        SetLength(tmp, Length(eDec));
        BlockRead(f, tmp[0], Length(tmp) * SizeOf(Single));
        eDecTotal := 0;
        for i := 0 to High(tmp) do
        begin
          if (tmp[i] < 0) or (tmp[i] > 1e9) or (tmp[i] <> tmp[i]) then tmp[i] := 0;
          eDec[i] := tmp[i];
          eDecTotal := eDecTotal + tmp[i];
        end;
      end;
      CloseFile(f);
    end;
  except
  end;
end;

procedure VkExpertProfileSave;
begin
  SaveProfile;
end;

procedure VkExpertNoteDecode(key: Integer);
var
  i: Integer;
begin
  if not eOn or (key < 0) or (key >= eKeyMax) then Exit;
  if (eWeak >= 0) and (eSlotOfKey[key] = eWeak) then eWeak := -2;
  eDec[key] := eDec[key] + 1;
  eDecTotal := eDecTotal + 1;
  Inc(eDecCalls);
  if eDecTotal > 400.0 * Length(eDec) then       // old habits fade
  begin
    for i := 0 to High(eDec) do eDec[i] := eDec[i] * 0.5;
    eDecTotal := eDecTotal * 0.5;
    eWeak := -2;
  end;
  if eDecCalls >= 8 * 40 * 256 then              // about every 256 generated tokens
  begin
    eDecCalls := 0;
    SaveProfile;
  end;
end;

{ call once per expert layer with the number of tokens of the batch }
procedure VkExpertTick(tokens: Integer);
var
  i: Integer;
begin
  if not eOn then Exit;
  eScale := eScale * Exp(eLambda * tokens);
  eWeak := -2;
  if eScale > 1e20 then
  begin
    for i := 0 to High(eCnt) do eCnt[i] := eCnt[i] * 1e-20;
    eScale := eScale * 1e-20;
  end;
end;

{ least popular resident slot that can be replaced now, -1 if none }
function ScanWeakest(c: Integer): Integer;
var
  i,lo,limit: Integer;
begin
  Result := -1;
  lo:=eTrans; limit:=eSlots;
  if c>=0 then
  begin
    lo:=classes[c].resident;
    limit:=classes[c].first+classes[c].capacity;
  end;
  for i := lo to limit - 1 do
    if (eBusy[i] < eChunk - 1) and not ePinned[i] then
    begin
      if eKeyOfSlot[i] < 0 then Exit(i);
      if (Result < 0) or (Score(eKeyOfSlot[i]) < Score(eKeyOfSlot[Result])) then Result := i;
    end;
end;

function WeakestResident(key: Integer): Integer;
var c: Integer;
begin
  c:=-1;
  if nativeOn then
  begin
    c:=keyClass[key];
    if c<0 then Exit(-1);
  end;
  if (eWeak = -2) or (weakClass<>c) then
  begin
    eWeak:=ScanWeakest(c);
    weakClass:=c;
  end;
  {$IFDEF VERIFY_EXPERT_CACHE}
  if eWeak <> ScanWeakest(c) then raise Exception.Create('Cached eviction candidate mismatch');
  {$ENDIF}
  Result := eWeak;
end;

function VkExpertAdmit(key: Integer): Boolean;
var
  w: Integer;
begin
  Result := False;
  if not eOn or (key < 0) or (key >= eKeyMax) then Exit;
  if eSlotOfKey[key] >= 0 then Exit(True);
  w := WeakestResident(key);
  Result := (w >= 0) and ((eKeyOfSlot[w] < 0) or (Score(key) > Score(eKeyOfSlot[w]) * 1.25 + 8 * eScale));
end;

{ a slot for key (existing or newly assigned); isNew tells the caller to upload }
function TakeSlot(key: Integer; pin: Boolean; out isNew: Boolean): Integer;
var
  i, best, w, lo, limit: Integer;
begin
  Inc(eSerial);
  Result := eSlotOfKey[key];
  isNew := Result < 0;
  if not isNew then
    Inc(eHits)
  else
  begin
    Inc(eMisses);
    best := -1;
    w := WeakestResident(key);
    if (w >= 0) and (pin or (eKeyOfSlot[w] < 0) or (Score(key) > Score(eKeyOfSlot[w]) * 1.25 + 8 * eScale)) then
      best := w
    else
    begin
      lo:=0; limit:=eTrans;
      if nativeOn then
      begin
        lo:=classes[keyClass[key]].first;
        limit:=classes[keyClass[key]].resident;
      end;
      for i := lo to limit - 1 do
        if (eBusy[i] < eChunk - 1) and not ePinned[i] then
          if (best < 0) or (eKeyOfSlot[i] < 0) and (eKeyOfSlot[best] >= 0) or
            (eKeyOfSlot[i] >= 0) and (eKeyOfSlot[best] >= 0) and (eLast[i] < eLast[best]) then
            best := i;
      if best < 0 then best := w;                  // no free transient slot: replace a resident one
    end;
    if best < 0 then raise Exception.Create('no expert slot available');
    if eKeyOfSlot[best] >= 0 then eSlotOfKey[eKeyOfSlot[best]] := -1;
    eSlotOfKey[key] := best;
    eKeyOfSlot[best] := key;
    ePinned[best] := pin;
    Result := best;
  end;
  if Result = eWeak then eWeak := -2;
  eBusy[Result] := eChunk;
  eLast[Result] := eSerial;
end;

procedure ExpertMul(job: PVkExpJob; slot, which, rows, cols, n: Integer; xOff, yOff: NativeInt);
var
  pd: TPushData;
  seg, local: Integer;
  per: Integer;
begin
  { slot offsets are resolved below }
  pd.rows := rows;
  pd.cols := cols;
  pd.n := n;
  pd.xoff := xOff div 4;
  pd.yoff := yOff;
  if nativeOn then
  begin
    seg:=locations[slot].segment;
    pd.woffq:=locations[slot].offset div 4;
    pd.woffs:=0;
    if which>=1 then Inc(pd.woffq,RawBytesOf(job^.gT,eD,eFf) div 4);
    if which>=2 then Inc(pd.woffq,RawBytesOf(job^.uT,eD,eFf) div 4);
    case which of
      0: local:=RepackCode(job^.gT);
      1: local:=RepackCode(job^.uT);
      else local:=RepackCode(job^.dT);
    end;
    vkCmdBindDescriptorSets(cmd,1,pipeLayout,0,1,@eSegs[seg].setMM,0,nil);
    vkCmdPushConstants(cmd,pipeLayout,VK_STAGE_COMPUTE,0,SizeOf(pd),@pd);
    if n>=GEMM_MIN then
    begin
      vkCmdBindPipeline(cmd,1,pipes[27+local]);
      TimedDispatch(17+which,(rows+63) div 64,(n+63) div 64,1);
    end
    else
    begin
      if useSG and (n=1) then vkCmdBindPipeline(cmd,1,pipes[49+local])
      else vkCmdBindPipeline(cmd,1,pipes[22+local]);
      TimedDispatch(17+which,rows,n,1);
    end;
    Exit;
  end;
  per := eSegs[0].slots;
  seg := slot div per;
  local := slot mod per;
  pd.woffq := (QWord(local) * eSlotQb + QWord(which) * eD * eFf) div 4;
  pd.woffs := (QWord(local) * eSlotSb + QWord(which) * eD * eFf div 8) div 4;
  vkCmdBindDescriptorSets(cmd, 1, pipeLayout, 0, 1, @eSegs[seg].setMM, 0, nil);
  vkCmdPushConstants(cmd, pipeLayout, VK_STAGE_COMPUTE, 0, SizeOf(pd), @pd);
  if n >= GEMM_MIN then
  begin
    vkCmdBindPipeline(cmd, 1, pipes[3]);
    TimedDispatch(17 + which, (rows + 63) div 64, (n + 63) div 64, 1);
  end
  else
  begin
    vkCmdBindPipeline(cmd, 1, pipes[0]);
    TimedDispatch(17 + which, rows, (n + TILE - 1) div TILE, 1);
  end;
end;

procedure RepackOp(slot, which: Integer; rawOff: QWord; blocks, typ: Integer);
var
  po: TPushOps;
  seg, local: Integer;
begin
  seg := slot div eSegs[0].slots;
  local := slot mod eSegs[0].slots;
  FillChar(po, SizeOf(po), 0);
  po.u[0] := rawOff;
  po.u[1] := blocks;
  po.u[2] := (QWord(local) * eSlotQb + QWord(which) * eD * eFf) div 4;
  po.u[3] := (QWord(local) * eSlotSb + QWord(which) * eD * eFf div 8) div 4;
  po.u[4] := RepackCode(typ);
  vkCmdBindDescriptorSets(cmd, 1, pipeLayout, 0, 1, @eSegs[seg].setRP, 0, nil);
  vkCmdPushConstants(cmd, pipeLayout, VK_STAGE_COMPUTE, 0, SizeOf(po), @po);
  vkCmdBindPipeline(cmd, 1, pipes[20]);
  TimedDispatch(20, (QWord(blocks) * 8 + 63) div 64, 1, 1);
end;

{ Run the experts of jobs[0..count-1] on the device; results land in each job's res. inp holds the
  token vectors (rows of d floats). }
procedure VkExpertsRun(jobs: PVkExpJob; count: Integer; inp: PSingle; async: Boolean = False; tokens:Integer=0; dst:PSingle=nil; srcOff:NativeInt=-1; dstOff:NativeInt=-1);
type
  TChunk = record
    pc:TPromptChunk;
    slots: array of Integer;
    isNew: array of Boolean;
    rowOf: array of Integer;
    upOff: array of QWord;
    j0, j1, rows, nUp: Integer;
    upBytes: QWord;
    t0: Int64;
  end;
var
  ck: array[0..1] of TChunk;
  par, i, j0: Integer;
  havePrev: Boolean;
  oG, oU, oH, oY: NativeInt;
  po: TPushOps;
  jb: PVkExpJob;
  gBytes, uBytes: QWord;
  xin: PSingle;
  cur: Integer;                          // chunk being prepared (parity)
  tq: Int64;

  procedure CopyRaw(first, limit: NativeInt);
  var
    q: NativeInt;
    jbq: PVkExpJob;
    off, gB, uB: QWord;
  begin
    for q := first to limit - 1 do
      if ck[cur].isNew[q] then
      begin
        jbq := jobs + ck[cur].j0 + q;
        off := ck[cur].upOff[q];
        gB := RawBytesOf(jbq^.gT, eFf, eD);
        uB := RawBytesOf(jbq^.uT, eFf, eD);
        Move(jbq^.gate^, (PByte(eStg[cur].mapped) + off)^, gB);
        Move(jbq^.up^, (PByte(eStg[cur].mapped) + off + gB)^, uB);
        Move(jbq^.down^, (PByte(eStg[cur].mapped) + off + gB + uB)^, RawBytesOf(jbq^.dT, eD, eFf));
      end;
  end;

  procedure Gather(first, limit: NativeInt);
  var
    q, t2: NativeInt;
    jbq: PVkExpJob;
  begin
    for q := first to limit - 1 do
    begin
      jbq := jobs + ck[cur].j0 + q;
      for t2 := 0 to jbq^.k - 1 do
        Move((inp + NativeInt(jbq^.tokens[t2]) * eD)^,
          (xin + (ck[cur].rowOf[q] + t2) * NativeInt(eD))^, eD * 4);
    end;
  end;

  { choose the jobs of the next chunk, give them slots and fill the host buffers }
  procedure Prepare(p: Integer; start: Integer);
  var
    j1, rows, nUp: Integer;
    upBytes, uploadSize: QWord;
    k: Integer;
  begin
    cur := p;
    Inc(eChunk);
    eWeak := -2;
    ck[p].t0 := NowUs;
    rows := 0;
    nUp := 0;
    upBytes := 0;
    j1 := start;
    SetLength(ck[p].slots, 0);
    SetLength(ck[p].isNew, 0);
    SetLength(ck[p].rowOf, 0);
    SetLength(ck[p].upOff, 0);
    while j1 < count do
    begin
      jb := jobs + j1;
      uploadSize:=eRawPerExpert;
      if nativeOn then
      begin
        if j1-start>=NativeChunk then Break;
        if (keyClass[jb^.key]<0) or
           (classes[keyClass[jb^.key]].bytes<>Int64(RawBytesOf(jb^.gT,eD,eFf)+
           RawBytesOf(jb^.uT,eD,eFf)+RawBytesOf(jb^.dT,eD,eFf))) then
          raise Exception.Create('Expert layout mismatch');
        uploadSize:=classes[keyClass[jb^.key]].bytes;
      end;
      if (rows + jb^.k > eRows) and (j1 > start) then Break;
      if (eSlotOfKey[jb^.key] < 0) and (upBytes + uploadSize > eStg[p].size) and (j1 > start) then Break;
      k := j1 - start;
      SetLength(ck[p].slots, k + 1);
      SetLength(ck[p].isNew, k + 1);
      SetLength(ck[p].rowOf, k + 1);
      SetLength(ck[p].upOff, k + 1);
      ck[p].slots[k] := TakeSlot(jb^.key, jb^.pin, ck[p].isNew[k]);
      ck[p].upOff[k] := upBytes;
      if ck[p].isNew[k] then
      begin
        Inc(upBytes, (RawBytesOf(jb^.gT, eFf, eD) + RawBytesOf(jb^.uT, eFf, eD) + RawBytesOf(jb^.dT, eD, eFf) + 3) and not QWord(3));
        Inc(nUp);
      end;
      ck[p].rowOf[k] := rows;
      Inc(rows, jb^.k);
      Inc(j1);
    end;
    if rows > eRows then raise Exception.Create('expert batch larger than the arena');
    ck[p].j0 := start;
    ck[p].j1 := j1;
    ck[p].rows := rows;
    ck[p].nUp := nUp;
    ck[p].upBytes := upBytes;
    xin := PSingle(eInP[p].mapped);
    if nUp > 0 then ParallelFor(j1 - start, 1, @CopyRaw);
    if tokens>0 then
    begin
      if (start=0) and (srcOff<0) then Move(inp^,xin^,tokens*eD*4);
      BuildPrompt(ck[p].pc,p,rows,tokens,j1-start,jobs+start,ck[p].slots,ck[p].rowOf);
    end
    else ParallelFor(j1 - start, 1, @Gather);
  end;

  { record the work of a prepared chunk and start it }
  procedure Launch(p: Integer);
  var
    n, i: Integer;
  begin
    BeginCmd(hpExpert);
    if ck[p].nUp > 0 then
    begin
      if not nativeOn then
      begin
        CopyBuf(eStg[p].buf, eRaw.buf, 0, 0, ck[p].upBytes);
        Barrier(VK_PIPE_TRANSFER, VK_PIPE_COMPUTE, VK_ACCESS_TRANSFER_WRITE, VK_ACCESS_SHADER_READ or VK_ACCESS_SHADER_WRITE);
      end;
      for i := ck[p].j0 to ck[p].j1 - 1 do
      begin
        n := i - ck[p].j0;
        if ck[p].isNew[n] then
        begin
          jb := jobs + i;
          if nativeOn then
          begin
            with locations[ck[p].slots[n]] do
              CopyBuf(eStg[p].buf,eSegs[segment].q.buf,ck[p].upOff[n],offset,classes[keyClass[jb^.key]].bytes);
            Continue;
          end;
          gBytes := RawBytesOf(jb^.gT, eFf, eD);
          uBytes := RawBytesOf(jb^.uT, eFf, eD);
          RepackOp(ck[p].slots[n], 0, ck[p].upOff[n], eFf * (eD div 32), jb^.gT);
          RepackOp(ck[p].slots[n], 1, ck[p].upOff[n] + gBytes, eFf * (eD div 32), jb^.uT);
          RepackOp(ck[p].slots[n], 2, ck[p].upOff[n] + gBytes + uBytes, eD * (eFf div 32), jb^.dT);
        end;
      end;
      Inc(eUpBytes, ck[p].upBytes);
    end;
    if tokens>0 then
    begin
      if ck[p].j0=0 then
        if srcOff>=0 then
        begin
          Barrier(VK_PIPE_COMPUTE or VK_PIPE_TRANSFER,VK_PIPE_TRANSFER,
            VK_ACCESS_SHADER_WRITE or VK_ACCESS_TRANSFER_WRITE,VK_ACCESS_TRANSFER_READ);
          CopyBuf(fArena.buf,promptBatch.buf,srcOff*4,0,tokens*eD*4);
        end
        else CopyBuf(eInP[p].buf,promptBatch.buf,0,0,tokens*eD*4);
      CopyBuf(promptHost[p].buf,promptMap.buf,0,0,ck[p].pc.words*4);
    end
    else CopyBuf(eInP[p].buf, eArena.buf, 0, 0, QWord(ck[p].rows) * eD * 4);
    Barrier(VK_PIPE_TRANSFER, VK_PIPE_COMPUTE, VK_ACCESS_TRANSFER_WRITE, VK_ACCESS_SHADER_READ or VK_ACCESS_SHADER_WRITE);
    Barrier(VK_PIPE_COMPUTE, VK_PIPE_COMPUTE, VK_ACCESS_SHADER_WRITE, VK_ACCESS_SHADER_READ or VK_ACCESS_SHADER_WRITE);
    if tokens>0 then
    begin
      PromptRoute(False,False,ck[p].rows,tokens,0);
      DispatchBarrier;
    end;
    if (tokens>0) and ck[p].pc.fused then PromptMul(ck[p].pc,oH,oY)
    else
    { Only decode batches with exactly one row per job use this layout. }
    if nativeOn and groupedOn and async and (ck[p].rows<=MaxGrouped) and
       (ck[p].rows=ck[p].j1-ck[p].j0) then
    begin
      GroupedPass(jobs+ck[p].j0,ck[p].slots,ck[p].rows,oH,oY,True);
      DispatchBarrier;
      GroupedPass(jobs+ck[p].j0,ck[p].slots,ck[p].rows,oH,oY,False);
    end
    else
    begin
      for i := ck[p].j0 to ck[p].j1 - 1 do
      begin
        n := i - ck[p].j0;
        jb := jobs + i;
        ExpertMul(jb,ck[p].slots[n], 0, eFf, eD, jb^.k, NativeInt(ck[p].rowOf[n]) * eD, oG + NativeInt(ck[p].rowOf[n]) * eFf);
        ExpertMul(jb,ck[p].slots[n], 1, eFf, eD, jb^.k, NativeInt(ck[p].rowOf[n]) * eD, oU + NativeInt(ck[p].rowOf[n]) * eFf);
      end;
      Barrier(VK_PIPE_COMPUTE, VK_PIPE_COMPUTE, VK_ACCESS_SHADER_WRITE, VK_ACCESS_SHADER_READ or VK_ACCESS_SHADER_WRITE);
      FillChar(po, SizeOf(po), 0);
      po.u[0] := oG;
      po.u[1] := oU;
      po.u[2] := oH;
      po.u[3] := ck[p].rows * eFf;
      vkCmdBindDescriptorSets(cmd, 1, pipeLayout, 0, 1, @eOpsSet, 0, nil);
      vkCmdPushConstants(cmd, pipeLayout, VK_STAGE_COMPUTE, 0, SizeOf(po), @po);
      vkCmdBindPipeline(cmd, 1, pipes[13]);
      TimedDispatch(7, (ck[p].rows * eFf + 255) div 256, 1, 1);
      Barrier(VK_PIPE_COMPUTE, VK_PIPE_COMPUTE, VK_ACCESS_SHADER_WRITE, VK_ACCESS_SHADER_READ or VK_ACCESS_SHADER_WRITE);
      for i := ck[p].j0 to ck[p].j1 - 1 do
      begin
        n := i - ck[p].j0;
        jb := jobs + i;
        ExpertMul(jb,ck[p].slots[n], 2, eD, eFf, jb^.k, oH + NativeInt(ck[p].rowOf[n]) * eFf, oY + NativeInt(ck[p].rowOf[n]) * eD);
      end;
    end;
    if tokens>0 then
    begin
      DispatchBarrier;
      PromptRoute(True,ck[p].j0=0,ck[p].rows,tokens,oY);
      if ck[p].j1<count then
      begin
        DispatchBarrier;
        SubmitOnly;
        Exit;
      end;
    end;
    Barrier(VK_PIPE_COMPUTE, VK_PIPE_TRANSFER, VK_ACCESS_SHADER_WRITE, VK_ACCESS_TRANSFER_READ);
    if (tokens>0) and (dstOff>=0) then
    begin
      CopyBuf(promptBatch.buf,fArena.buf,tokens*eD*4,dstOff*4,tokens*eD*4);
      Barrier(VK_PIPE_TRANSFER,VK_PIPE_COMPUTE or VK_PIPE_TRANSFER,VK_ACCESS_TRANSFER_WRITE,
        VK_ACCESS_SHADER_READ or VK_ACCESS_SHADER_WRITE or VK_ACCESS_TRANSFER_READ);
      SubmitOnly;
      Exit;
    end;
    if tokens>0 then CopyBuf(promptBatch.buf,eOutP[0].buf,tokens*eD*4,0,tokens*eD*4)
    else CopyBuf(eArena.buf, eOutP[p].buf, QWord(oY) * 4, 0, QWord(ck[p].rows) * eD * 4);
    Barrier(VK_PIPE_TRANSFER, VK_PIPE_HOST, VK_ACCESS_TRANSFER_WRITE, VK_ACCESS_HOST_READ);
    SubmitOnly;
  end;

  { wait for the chunk in flight and copy its results out }
  procedure Collect(p: Integer);
  var
    n: Integer;
    readStart: Int64;
  begin
    WaitSubmitted;
    if VkDetailed then readStart:=NowUs;
    if tokens>0 then
    begin
      Inc(eJobsRun,ck[p].j1-ck[p].j0);
      Inc(eUs,NowUs-ck[p].t0);
      Exit;
    end;
    if yNeedsInvalidate then InvalidateBuf(eOutP[p]);
    for n := 0 to ck[p].j1 - ck[p].j0 - 1 do
    begin
      jb := jobs + ck[p].j0 + n;
      Move((PSingle(eOutP[p].mapped) + NativeInt(ck[p].rowOf[n]) * eD)^, jb^.res^, QWord(jb^.k) * eD * 4);
    end;
    if VkDetailed then Inc(hostStats[hpExpert].readUs,NowUs-readStart);
    Inc(eJobsRun, ck[p].j1 - ck[p].j0);
    Inc(eUs, NowUs - ck[p].t0);
  end;

begin
  if tokens>0 then
  begin
    if not VkPromptOn or (tokens>eRows) or (dst=nil) or async or (count<1) then
      raise Exception.Create('Invalid GPU prompt batch');
    if ((srcOff>=0) and (QWord(srcOff+tokens*eD)*4>fArena.size)) or
       ((dstOff>=0) and (QWord(dstOff+tokens*eD)*4>fArena.size)) then
      raise Exception.Create('Prompt frame buffer too small');
    if dstOff>=0 then Inc(promptLinked);
    Inc(promptCalls); Inc(promptTokens,tokens);
    for i:=0 to count-1 do Inc(promptRows,jobs[i].k);
  end;
  oG := NativeInt(eRows) * eD;
  oU := oG + NativeInt(eRows) * eFf;
  oH := oU + NativeInt(eRows) * eFf;
  oY := oH + NativeInt(eRows) * eFf;
  j0 := 0;
  par := 0;
  havePrev := False;
  while j0 < count do
  begin
    tq := NowUs;
    Prepare(par, j0);                    // overlaps with the chunk that is still running on the device
    Inc(eTPrep, NowUs - tq);
    tq := NowUs;
    if havePrev then Collect(1 - par);
    Inc(eTWait, NowUs - tq);
    tq := NowUs;
    Launch(par);
    Inc(eTLaunch, NowUs - tq);
    j0 := ck[par].j1;
    if (tokens>0) and (j0=count) then
    begin
      promptPending:=tokens; promptDst:=dst;
      if dstOff>=0 then promptDst:=nil;
      ePendCount:=ck[par].j1-ck[par].j0; ePendT0:=ck[par].t0;
      ePend:=True;
      Exit;
    end;
    if async and (par=0) and (not havePrev) and (j0=count) then
    begin
      ePendJobs := jobs;
      ePendCount := count;
      ePendRows := Copy(ck[par].rowOf, 0, count);
      ePendT0 := ck[par].t0;
      ePend := True;
      Exit;
    end;
    havePrev := True;
    par := 1 - par;
  end;
  tq := NowUs;
  if havePrev then Collect(1 - par);
  Inc(eTWait, NowUs - tq);
end;

{$I plan.inc}

procedure VkExpertsFinish;
var
  i: Integer;
  jb: PVkExpJob;
  readStart: Int64;
begin
  if not ePend then Exit;
  ePend := False;
  readStart:=NowUs;
  WaitSubmitted;
  if promptPending>0 then Inc(eTWait,NowUs-readStart);
  if VkDetailed then readStart:=NowUs;
  if yNeedsInvalidate and ((promptPending=0) or (promptDst<>nil)) then InvalidateBuf(eOutP[0]);
  if promptPending>0 then
  begin
    if promptDst<>nil then Move(eOutP[0].mapped^,promptDst^,promptPending*eD*4);
    promptPending:=0;
  end
  else if ePendReduced then
  begin
    Move(eOutP[0].mapped^,ePendJobs^.res^,eD*4);
    ePendReduced:=False;
  end
  else for i := 0 to ePendCount - 1 do
  begin
    jb := ePendJobs + i;
    Move((PSingle(eOutP[0].mapped) + NativeInt(ePendRows[i]) * eD)^, jb^.res^, QWord(jb^.k) * eD * 4);
  end;
  if VkDetailed then Inc(hostStats[hpExpert].readUs,NowUs-readStart);
  Inc(eJobsRun, ePendCount);
  Inc(eUs, NowUs - ePendT0);
end;

function VkExpertSummary: string;
begin
  if not eOn then Exit('');
  Result := Format('; expert cache: %d slots, %d hits / %d uploads, %.1f GB uploaded, %.1f s in GPU expert batches (CPU copy and input %.1f s, recording %.1f s, waiting for the GPU %.1f s)',
    [eSlots, eHits, eMisses, eUpBytes / 1073741824.0, eUs / 1e6, eTPrep / 1e6, eTLaunch / 1e6, eTWait / 1e6]);
end;

procedure VkResetProfile;
begin
  planLinks:=0; planHits:=0; planMiss:=0;
  replayHits:=0;
  FillChar(hostStats,SizeOf(hostStats),0);
  FillChar(kernelNs,SizeOf(kernelNs),0);
  FillChar(kernelCalls,SizeOf(kernelCalls),0);
  dropped := 0;
  gpuRows := 0; cpuRows := 0; sharedRows := 0; sharedGpu := 0;
  CudaResetStats;
  hybridLinks:=0; batchRoutes:=0; batchRouteBytes:=0; batchInputBytes:=0; batchRecurrent:=0;
  promptLinked:=0; promptCalls:=0; promptTokens:=0; promptRows:=0;
  layerCalls := 0; fullLayers := 0;
  baseHits := eHits; baseUploads := eMisses;
end;

procedure VkPrintProfile(tokens: Integer);
const labels: array[THostPhase] of string[10]=('other','frame','expert');
var k: Integer; phase: THostPhase;
begin
  if tokens < 1 then Exit;
  if batchRoutes>0 then WriteLn(StdErr,Format('  GPU top-k: %d batches, %.2f MiB route readback, %.2f MiB full inputs avoided',
    [batchRoutes,batchRouteBytes/1048576.0,batchInputBytes/1048576.0]));
  if batchRecurrent>0 then WriteLn(StdErr,'  Batch recurrent updates: ',batchRecurrent);
  if promptCalls>0 then WriteLn(StdErr,'  Prompt GPU routing: ',promptCalls,' batches, ',promptRows,' assignments, ',promptTokens,' input/output vectors, ',promptLinked,' frame outputs');
  if hybridLinks>0 then WriteLn(StdErr,'  Mixed CPU/GPU links: ',hybridLinks);
  if planHits+planMiss>0 then WriteLn(StdErr,'  Expert plans: ',planHits,' replayed, ',planMiss,' recorded, ',planHits+planMiss-planLinks,' weighted readbacks, ',planLinks,' linked frames');
  if replayHits>0 then WriteLn(StdErr,'  Recurrent frames replayed: ',replayHits);
  if GpuActive then
  begin
    CudaPrintStats(tokens);
    if gpuRows+cpuRows>0 then WriteLn(StdErr,Format('  routed assignments: GPU %d, CPU %d (%.2f%% GPU), shared GPU %d/%d, all-GPU batches %d/%d',
      [gpuRows,cpuRows,100.0*gpuRows/(gpuRows+cpuRows),sharedGpu,sharedRows,fullLayers,layerCalls]));
  end
  else if gpuRows + cpuRows > 0 then
    WriteLn(StdErr, Format('  routed expert assignments: GPU %d, CPU %d (%.2f%% GPU), shared GPU %d/%d, all-GPU expert batches %d/%d, GPU job hits %d, uploads %d',
      [gpuRows,cpuRows,100.0*gpuRows/(gpuRows+cpuRows),sharedGpu,sharedRows,fullLayers,layerCalls,eHits-baseHits,eMisses-baseUploads]));
  if VkDetailed then
    for phase:=Low(THostPhase) to High(THostPhase) do with hostStats[phase] do
      if calls>0 then
        WriteLn(StdErr,Format('  Vulkan host %s (%d submissions) ms/token: record %.3f, submit %.3f, fence %.3f, queries+reset %.3f, readback %.3f',
          [labels[phase],calls,recordUs/1000/tokens,submitUs/1000/tokens,waitUs/1000/tokens,queriesUs/1000/tokens,readUs/1000/tokens]));
  if queryPool <> nil then
  begin
    WriteLn(StdErr,'  Vulkan dispatch intervals (profiling adds overhead, overlapping work may affect attribution)');
    for k := 0 to High(kernelCalls) do if kernelCalls[k] > 0 then
      WriteLn(StdErr, Format('    %-22s %8d calls %9.3f us/call %9.4f ms/token',
        [KernelName[k],kernelCalls[k],kernelNs[k]/1000/kernelCalls[k],kernelNs[k]/1e6/tokens]));
    if dropped > 0 then WriteLn(StdErr,'  Unmeasured dispatches: ',dropped);
  end;
end;

function VkSummary: string;
begin
  if not vkReady then Exit('Vulkan not in use');
  Result := Format('Vulkan %s: %d matrices (%.0f MB) on the device, %d products, %.1f s in GPU calls',
    [devName, vkMatCount, vkUsed / 1048576.0, vkCalls, vkUs / 1e6]) + GpuVerifyText;
  if fSubmits > 0 then
    Result := Result + Format('; whole-layer submissions: %d, %.1f s', [fSubmits, fUs / 1e6]);
  Result := Result + VkExpertSummary;
end;

{ --------------------------------------------------------------- probe }

procedure VkProbe;
const
  TestRows = 1301;
  TestCols = 224;
var
  msg: string;
  kind, v, r, c, b, nv: Integer;
  w: array of Byte;
  xs: array of Single;
  xp, yp: array of Pointer;
  y: array of Single;
  ref: array of Double;
  maxerr, scale, wv, sc: Double;
  rowBytes, qt: NativeInt;
  bits: Word;
  names: array[0..2] of string = ('Q8_0', 'BF16', 'F16');
  ok: Boolean;
  t0: Int64;
  bigRows, bigCols, i: Integer;
  big: array of Byte;
  bx: array of Single;
  bxp, byp: array of Pointer;
  by: array of Single;
  secs: Double;
  u: LongWord;
  s32: Single;
  procedure RunTests(count: Integer);
  var
    kind, v, r, c, b, nv, i: Integer;
    w: array of Byte;
    xs: array of Single;
    xp, yp: array of Pointer;
    y: array of Single;
    ref: array of Double;
    maxerr, scale, wv, sc: Double;
    rowBytes, qt: NativeInt;
    bits: Word;
    u: LongWord;
    s32: Single;
  begin
    nv := count;
    SetLength(xs, nv * TestCols);
    for i := 0 to High(xs) do xs[i] := ((i * 7919) mod 201 - 100) / 50.0;
    SetLength(xp, nv);
    SetLength(yp, nv);
    SetLength(y, nv * TestRows);
    for v := 0 to nv - 1 do
    begin
      xp[v] := @xs[v * TestCols];
      yp[v] := @y[v * TestRows];
    end;
    ok := True;
    for kind := 0 to 2 do
    begin
      if kind = 0 then
      begin
        rowBytes := TestCols div 32 * 34;
        qt := GT_Q8_0;
      end
      else
      begin
        rowBytes := TestCols * 2;
        if kind = 1 then qt := GT_BF16 else qt := GT_F16;
      end;
      SetLength(w, TestRows * rowBytes);
      SetLength(ref, nv * TestRows);
      FillChar(ref[0], Length(ref) * 8, 0);
      for r := 0 to TestRows - 1 do
      begin
        if kind = 0 then
          for b := 0 to TestCols div 32 - 1 do
          begin
            bits := FloatToHalf(0.01 + ((r * 13 + b * 7) mod 17) / 400.0);
            sc := HalfToFloat(bits);
            PWord(@w[r * rowBytes + b * 34])^ := bits;
            for c := 0 to 31 do
            begin
              w[r * rowBytes + b * 34 + 2 + c] := Byte(((r * 31 + b * 17 + c * 5) mod 255) - 127);
              wv := sc * ShortInt(w[r * rowBytes + b * 34 + 2 + c]);
              for v := 0 to nv - 1 do ref[v * TestRows + r] := ref[v * TestRows + r] + wv * xs[v * TestCols + b * 32 + c];
            end;
          end
        else
          for c := 0 to TestCols - 1 do
          begin
            scale := (((r * 29 + c * 11) mod 63) - 31) / 16.0;
            if kind = 1 then
            begin
              s32 := scale;
              bits := Word(PLongWord(@s32)^ shr 16);
              u := LongWord(bits) shl 16;
              wv := PSingle(@u)^;
            end
            else
            begin
              bits := FloatToHalf(scale);
              wv := HalfToFloat(bits);
            end;
            PWord(@w[r * rowBytes + c * 2])^ := bits;
            for v := 0 to nv - 1 do ref[v * TestRows + r] := ref[v * TestRows + r] + wv * xs[v * TestCols + c];
          end;
      end;
      for i := 0 to High(y) do y[i] := 0;
      if not VkTryMul(@w[0], qt, TestCols, TestRows, rowBytes, 1000 + kind + count * 10, @xp[0], nv, @yp[0]) then
      begin
        WriteLn('  ', names[kind], ': the product was not run on the GPU');
        ok := False;
        Continue;
      end;
      maxerr := 0;
      for i := 0 to High(y) do
        if Abs(y[i] - ref[i]) > maxerr then maxerr := Abs(y[i] - ref[i]);
      WriteLn(Format('  correctness %s, %d x %d, %d vectors: max error %.2e  %s',
        [names[kind], TestRows, TestCols, nv, maxerr, IfThen(maxerr < 1e-3, 'OK', 'WRONG')]));
      if maxerr >= 1e-3 then ok := False;
    end;

  end;

begin
  WriteLn('Vulkan probe');
  if not VkStart(1, msg) then
  begin
    WriteLn('  Vulkan is not usable: ', msg);
    Exit;
  end;
  WriteLn('  device: ', msg);
  GpuGenMinElems := 0;
  RunTests(6);
  RunTests(70);
  if not ok then Exit;

  { speed: one big Q8_0 matrix, a single vector and a batch }
  bigRows := 16384;
  bigCols := 2048;
  rowBytes := bigCols div 32 * 34;
  SetLength(big, Int64(bigRows) * rowBytes);
  for i := 0 to High(big) do big[i] := Byte(i * 2654435761);
  for r := 0 to bigRows - 1 do
    for b := 0 to bigCols div 32 - 1 do
      PWord(@big[r * rowBytes + b * 34])^ := $2400;
  SetLength(bx, 128 * bigCols);
  for i := 0 to High(bx) do bx[i] := ((i * 31) mod 101 - 50) / 50.0;
  SetLength(by, 128 * bigRows);
  SetLength(bxp, 128);
  SetLength(byp, 128);
  for v := 0 to 127 do
  begin
    bxp[v] := @bx[v * bigCols];
    byp[v] := @by[v * bigRows];
  end;
  WriteLn(Format('  timing, Q8_0 matrix %d x %d (%d MB):', [bigRows, bigCols, Length(big) div 1048576]));
  for nv in [1, 8, 128] do
  begin
    if not VkTryMul(@big[0], GT_Q8_0, bigCols, bigRows, rowBytes, 5000 + nv, @bxp[0], nv, @byp[0]) then
    begin
      WriteLn('  the big matrix did not fit on the device');
      Exit;
    end;
    t0 := NowUs;
    for i := 1 to 20 do
      VkTryMul(@big[0], GT_Q8_0, bigCols, bigRows, rowBytes, 6000 + nv * 100 + i, @bxp[0], nv, @byp[0]);
    secs := (NowUs - t0) / 1e6 / 20;
    if secs < 1e-9 then secs := 1e-9;
    WriteLn(Format('  %3d vectors: %7.3f ms per product (includes copying the input and the result), weights %.0f GB/s',
      [nv, secs * 1000, Length(big) / secs / 1e9]));
  end;
  WriteLn('probe finished');
end;

{$I ncexp.inc}

end.
