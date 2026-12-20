{ A small persistent thread pool with a parallel-for. Workers spin briefly
  between jobs (a forward pass issues hundreds of short jobs per token) and
  then sleep on an event. }
unit Threads_Unit;

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}

interface

type
  TRangeProc = procedure(first, limit: NativeInt) is nested;  // [first, limit)

procedure InitThreads(count: Integer);     // 0 = one per physical core
procedure DoneThreads;
function ThreadCount: Integer;
function NowUs: Int64;                    // high resolution clock
var
  ParallelUs: Int64 = 0;                  // wall time spent inside parallel loops (for the -x profile)
{ Run proc over [0, total) in pieces of at most grain items. Not re-entrant:
  calls made from inside a job run serially. }
procedure ParallelFor(total, grain: NativeInt; proc: TRangeProc);

implementation

uses
  {$IFDEF WINDOWS} Windows, SysUtils, {$ELSE} SysUtils, Linux, UnixType, {$ENDIF} Classes;

type
  TWorker = class(TThread)
  private
    FWake: PRTLEvent;
    FSeen: LongInt;
    FSleeping: LongInt;
  protected
    procedure Execute; override;
  public
    constructor Create;
    destructor Destroy; override;
  end;

var
  Workers: array of TWorker;
  Job: TRangeProc;
  JobTotal, JobGrain: NativeInt;
  NextPiece: LongInt = 0;
  Pending: LongInt = 0;
  Generation: LongInt = 0;
  Busy: Boolean = False;
  WorkerError: string = '';
  SpinLimit: Integer = 4000;

function NowUs: Int64;
{$IFDEF WINDOWS}
var
  t, f: Int64;
begin
  QueryPerformanceCounter(t);
  QueryPerformanceFrequency(f);
  Result := t * 1000000 div f;
end;
{$ELSE}
var
  ts: TimeSpec;
begin
  clock_gettime(CLOCK_MONOTONIC, @ts);
  Result := Int64(ts.tv_sec) * 1000000 + ts.tv_nsec div 1000;
end;
{$ENDIF}

procedure CpuRelax; assembler; nostackframe;
asm
  pause
end;

{ An exception inside a job must not kill the worker (the caller would wait for it forever):
  the first one is kept and raised again by ParallelFor on the calling thread. }
procedure RunPieces;
var
  first, limit: NativeInt;
begin
  try
    repeat
      first := NativeInt(InterlockedIncrement(NextPiece) - 1) * JobGrain;
      if first >= JobTotal then Break;
      limit := first + JobGrain;
      if limit > JobTotal then limit := JobTotal;
      Job(first, limit);
    until False;
  except
    on e: Exception do
      if WorkerError = '' then WorkerError := e.ClassName + ': ' + e.Message;
  end;
end;

constructor TWorker.Create;
begin
  FWake := RTLEventCreate;
  FSeen := Generation;
  inherited Create(False);
end;

destructor TWorker.Destroy;
begin
  inherited Destroy;
  RTLEventDestroy(FWake);
end;

{ Treat denormal floats as zero. Closed gates produce values near 1e-38, and
  each operation on a denormal costs on the order of a hundred cycles. }
procedure FlushDenormals;
begin
  SetMXCSR(GetMXCSR or $8040);      // flush-to-zero, denormals-are-zero
end;

procedure TWorker.Execute;
var
  spins: Integer;
begin
  FlushDenormals;
  while not Terminated do
  begin
    spins := 0;
    while (InterlockedCompareExchange(Generation, 0, 0) = FSeen) and not Terminated do
    begin
      Inc(spins);
      if spins < SpinLimit then CpuRelax
      else if spins < SpinLimit + 200 then ThreadSwitch
      else
      begin
        InterlockedExchange(FSleeping, 1);
        if InterlockedCompareExchange(Generation, 0, 0) = FSeen then
          RTLEventWaitFor(FWake, 20);
        InterlockedExchange(FSleeping, 0);
      end;
    end;
    if Terminated then Break;
    FSeen := Generation;
    RunPieces;
    InterlockedDecrement(Pending);
  end;
end;

function PhysicalCores: Integer;
{$IFDEF WINDOWS}
var
  info: TSystemInfo;
begin
  GetSystemInfo(info);
  Result := info.dwNumberOfProcessors;
  if Result > 4 then Result := Result div 2;   // assume hyper-threading
end;
{$ELSE}
var
  i: Integer;
  seen: TStringList;
  f: TextFile;
  s: string;
begin
  seen := TStringList.Create;
  seen.Sorted := True;
  seen.Duplicates := dupIgnore;
  i := 0;
  while FileExists(Format('/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list', [i])) do
  begin
    AssignFile(f, Format('/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list', [i]));
    Reset(f);
    ReadLn(f, s);
    CloseFile(f);
    seen.Add(s);
    Inc(i);
  end;
  Result := seen.Count;
  seen.Free;
  if Result < 1 then Result := 1;
end;
{$ENDIF}

procedure InitThreads(count: Integer);
var
  i: Integer;
begin
  DoneThreads;
  FlushDenormals;
  if count <= 0 then
  begin
    count := PhysicalCores;
    { leave a core for the GPU driver and the system: a busy thread that gets
      pre-empted makes every parallel step wait for it }
    if count >= 6 then Dec(count);
  end;
  // spinning only helps while every thread has a core of its own
  if count > PhysicalCores then SpinLimit := 0 else SpinLimit := 4000;
  SetLength(Workers, count - 1);
  for i := 0 to High(Workers) do Workers[i] := TWorker.Create;
end;

procedure DoneThreads;
var
  i: Integer;
begin
  for i := 0 to High(Workers) do
  begin
    Workers[i].Terminate;
    RTLEventSetEvent(Workers[i].FWake);
    Workers[i].WaitFor;
    Workers[i].Free;
  end;
  SetLength(Workers, 0);
end;

function ThreadCount: Integer;
begin
  Result := Length(Workers) + 1;
end;

procedure ParallelFor(total, grain: NativeInt; proc: TRangeProc);
var
  i, spins: Integer;
  t0: Int64;
  t: string;
begin
  if total <= 0 then Exit;
  if grain < 1 then grain := 1;
  if Busy or (Length(Workers) = 0) or (total <= grain) then
  begin
    proc(0, total);
    Exit;
  end;
  t0 := NowUs;
  Busy := True;
  Job := proc;
  JobTotal := total;
  JobGrain := grain;
  NextPiece := 0;
  Pending := Length(Workers);
  InterlockedIncrement(Generation);
  for i := 0 to High(Workers) do
    if Workers[i].FSleeping <> 0 then RTLEventSetEvent(Workers[i].FWake);
  RunPieces;
  spins := 0;
  while InterlockedCompareExchange(Pending, 0, 0) > 0 do
  begin
    Inc(spins);
    if spins < SpinLimit then CpuRelax else ThreadSwitch;
  end;
  Busy := False;
  Inc(ParallelUs, NowUs - t0);
  if WorkerError <> '' then
  begin
    NextPiece := High(NextPiece) div 2;
    t := WorkerError;
    WorkerError := '';
    raise Exception.Create('error inside a parallel job - ' + t);
  end;
end;

finalization
  DoneThreads;
end.
