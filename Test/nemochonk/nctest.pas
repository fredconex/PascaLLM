program nctest;
{$mode objfpc}{$H+}
uses {$IFDEF UNIX}cthreads,{$ENDIF} SysUtils, Threads_Unit, GGUFLoader, NemoChonk_Unit, Vulkan_Unit;
const
  Toks: array[0..13] of LongInt = (5, 17, 99, 3, 250, 42, 7, 7, 120, 61, 8, 199, 33, 1);
var
  g: TGGUFModel;
  m: TNemoChonk;
  ref, cur: array of Single;
  i, k, step: Integer;
  lp: PSingle;
  f: File;
  d, mx: Double;
  prefix: Integer;
  vmsg: string;
begin
  InitThreads(2);
  g := TGGUFModel.Create;
  g.LoadFromFile(ParamStr(1));
  m := TNemoChonk.Create(g, 0);
  if GetEnvironmentVariable('NC_VK') = '1' then
  begin
    if not VkStart(512, vmsg) then begin WriteLn('Vulkan: ', vmsg); Halt(2); end;
    if not m.GpuExpertsInit(vmsg) then begin WriteLn('GPU experts: ', vmsg); Halt(2); end;
    WriteLn(vmsg);
  end;
  WriteLn('layers ', m.nLayers, ' dim ', m.Width, ' vocab ', m.Vocab, ' seq ', m.SeqLen);
  SetLength(ref, m.Vocab);
  SetLength(cur, m.Vocab);
  { all at once }
  NemoBatch := 64;
  lp := m.Eval(@Toks[0], Length(Toks));
  Move(lp^, ref[0], m.Vocab * 4);
  AssignFile(f, ParamStr(2)); Rewrite(f, 1); BlockWrite(f, ref[0], m.Vocab * 4); CloseFile(f);
  WriteLn('position ', m.Position, ' logits[0..3] ', ref[0]:0:5, ' ', ref[1]:0:5, ' ', ref[2]:0:5, ' ', ref[3]:0:5);
  for step in [1, 3, 5] do
  begin
    m.Reset;
    NemoBatch := step;
    lp := m.Eval(@Toks[0], Length(Toks));
    mx := 0;
    for i := 0 to m.Vocab - 1 do begin d := Abs(lp[i] - ref[i]); if d > mx then mx := d; end;
    WriteLn('chunk ', step, ': max |diff| vs one batch = ', mx:0:8);
  end;
  { token by token with Eval(.,1) }
  m.Reset;
  for i := 0 to High(Toks) do lp := m.Eval(@Toks[i], 1);
  mx := 0;
  for i := 0 to m.Vocab - 1 do begin d := Abs(lp[i] - ref[i]); if d > mx then mx := d; end;
  WriteLn('token by token: max |diff| = ', mx:0:8);
  { prefix then rest }
  m.Reset;
  prefix := 6;
  m.Eval(@Toks[0], prefix);
  lp := m.Eval(@Toks[prefix], Length(Toks) - prefix);
  mx := 0;
  for i := 0 to m.Vocab - 1 do begin d := Abs(lp[i] - ref[i]); if d > mx then mx := d; end;
  WriteLn('6 + 8: max |diff| = ', mx:0:8);
end.
