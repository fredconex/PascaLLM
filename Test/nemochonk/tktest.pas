program tktest;
{$mode objfpc}{$H+}
uses {$IFDEF UNIX}cthreads,{$ENDIF} SysUtils, Classes, GGUFLoader, Tokenizer_Unit;
var
  g: TGGUFModel; t: TTokenizer; sl: TStringList; i, j: Integer; ids: TTokenArray; txt: string;
begin
  g := TGGUFModel.Create; g.LoadFromFile(ParamStr(1));
  t := TTokenizer.Create(g);
  sl := TStringList.Create; sl.LoadFromFile(ParamStr(2));
  for i := 0 to sl.Count - 1 do
  begin
    txt := StringReplace(StringReplace(sl[i], '\n', #10, [rfReplaceAll]), '\t', #9, [rfReplaceAll]);
    WriteLn(StdErr, '[text]', sl[i]);
    ids := t.Encode(txt, False);
    for j := 0 to High(ids) do Write(t.Decode(ids[j]));
    WriteLn;
  end;
end.
