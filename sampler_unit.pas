unit Sampler_unit;

{$mode objfpc}{$H+}
{$modeswitch advancedrecords}
{$HINTS OFF}
{$NOTES OFF}

interface

uses
  SysUtils,
  Math,
  Classes,
  fgl;

type
  { Probability index for sampling }
  TProbIndex = record
    prob: single;
    index: longint;
  end;
  PProbIndex = ^TProbIndex;
  
  TSampler = class
  public
    vocab_size: longint;
    probindex: PProbIndex;
    temperature: single;
    topp: single;
    constructor Create(_vocab_size: longint; _temperature: single; _topp: single;  _seed: Cardinal);
    destructor Destroy; override;
    function Sample(logits: PSingle): longint;
  end;

{ Sampling functions }

function SampleArgmax(const probabilities: PSingle; n: longint): longint;
function SampleMult(probabilities: PSingle; n: longint; coin: single): longint;
function SampleTopP(probabilities: PSingle; n: longint; topp: single; probindex: PProbIndex; coin: single): longint;

{ QuickSort functions for top-p sampling }
function QuickSortPartition(probindex: PProbIndex; low, high: longint): longint;
procedure QuickSort(probindex: PProbIndex; low, high: longint);

{ Softmax function }
procedure Softmax(const x: PSingle; size: longint);

implementation

{ QuickSort partition function for top-p sampling }
function QuickSortPartition(probindex: PProbIndex; low, high: longint): longint;
var
  pivot: single;
  i, j: longint;
  temp: TProbIndex;
begin
  pivot := (probindex + high)^.prob;
  i := low - 1;

  for j := low to high - 1 do
  begin
    if (probindex + j)^.prob >= pivot then
    begin
      Inc(i);
      temp := (probindex + i)^;
      (probindex + i)^ := (probindex + j)^;
      (probindex + j)^ := temp;
    end;
  end;

  temp := (probindex + i + 1)^;
  (probindex + i + 1)^ := (probindex + high)^;
  (probindex + high)^ := temp;

  Result := i + 1;
end;

{ QuickSort for top-p sampling }
procedure QuickSort(probindex: PProbIndex; low, high: longint);
var
  pi: longint;
begin
  if low < high then
  begin
    pi := QuickSortPartition(probindex, low, high);
    QuickSort(probindex, low, pi - 1);
    QuickSort(probindex, pi + 1, high);
  end;
end;


function SampleArgmax(const probabilities: PSingle; n: longint): longint;
var
  max_i, i: longint;
  max_p: single;
begin
  max_i := 0;
  max_p := probabilities^;
  for i := 1 to n - 1 do
  begin
    if (probabilities + i)^ > max_p then
    begin
      max_i := i;
      max_p := (probabilities + i)^;
    end;
  end;
  Result := max_i;
end;

function SampleMult(probabilities: PSingle; n: longint; coin: single): longint;
var
  cdf: single;
  i: longint;
begin
  cdf := 0;
  for i := 0 to n - 1 do
  begin
    cdf := cdf + (probabilities + i)^;
    if coin < cdf then
      Exit(i);
  end;
  Result := n - 1;
end;

function SampleTopP(probabilities: PSingle; n: longint; topp: single; probindex: PProbIndex; coin: single): longint;
var
  n0, i, last_idx: longint;
  cutoff, cumulative_prob, r, cdf: single;
begin
  n0 := 0;
  cutoff := (1.0 - topp) / (n - 1);

  for i := 0 to n - 1 do
  begin
    if (probabilities + i)^ >= cutoff then
    begin
      (probindex + n0)^.index := i;
      (probindex + n0)^.prob := (probabilities + i)^;
      Inc(n0);
    end;
  end;

  // Sort probindex array by probability in descending order using QuickSort
  if n0 > 1 then
    QuickSort(probindex, 0, n0 - 1);

  cumulative_prob := 0;
  last_idx := n0 - 1;

  for i := 0 to n0 - 1 do
  begin
    cumulative_prob := cumulative_prob + (probindex + i)^.prob;
    if cumulative_prob > topp then
    begin
      last_idx := i;
      Break;
    end;
  end;

  r := coin * cumulative_prob;
  cdf := 0;

  for i := 0 to last_idx do
  begin
    cdf := cdf + (probindex + i)^.prob;
    if r < cdf then
      Exit((probindex + i)^.index);
  end;

  Result := (probindex + last_idx)^.index;
end;

{ Build sampler }
constructor TSampler.Create(_vocab_size: longint; _temperature: single; _topp: single; _seed: Cardinal);
begin
  Self.vocab_size := _vocab_size;
  Self.temperature := _temperature;
  Self.topp := _topp;
  RandSeed := _seed;
  GetMem(Self.probindex, _vocab_size * SizeOf(TProbIndex));
end;

destructor TSampler.Destroy;
begin
  FreeMem(Self.probindex);
  inherited Destroy;
end;

{ Sample function }
function TSampler.Sample(logits: PSingle): longint;
var
  i: longint;
  coin: single;
begin
  if Self.temperature = 0 then
  begin
    // Greedy argmax sampling
    Result := SampleArgmax(logits, Self.vocab_size);
  end
  else
  begin
    // Apply temperature
    for i := 0 to Self.vocab_size - 1 do
      (logits + i)^ := (logits + i)^ / Self.temperature;

    // Apply softmax
    Softmax(logits, Self.vocab_size);

    // Sample
    coin := Random;

    if (Self.topp <= 0) or (Self.topp >= 1) then
      Result := SampleMult(logits, Self.vocab_size, coin)
    else
      Result := SampleTopP(logits, Self.vocab_size, Self.topp, Self.probindex, coin);
  end;
end;

{ Softmax }
procedure Softmax(const x: PSingle; size: longint);
var
  max_val, sum, inv_sum: single;
  i: longint;
  ptr: PSingle;
begin
  // Find maximum value
  ptr := x;
  max_val := ptr^;
  inc(ptr);
  for i := 1 to size - 1 do
  begin
    if ptr^ > max_val then
      max_val := ptr^;
    inc(ptr);
  end;

  // Compute exponentials and sum in single pass
  ptr := x;
  sum := 0.0;
  for i := 0 to size - 1 do
  begin
    ptr^ := Exp(ptr^ - max_val);
    sum := sum + ptr^;
    inc(ptr);
  end;

  // Normalize using multiplication instead of division
  inv_sum := 1.0 / sum;
  ptr := x;
  for i := 0 to size - 1 do
  begin
    ptr^ := ptr^ * inv_sum;
    inc(ptr);
  end;
end;

end.
