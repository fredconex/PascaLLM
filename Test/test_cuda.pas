program test_cuda;
{$mode objfpc}{$H+}{$pointermath on}
uses {$IFDEF UNIX}cthreads,{$ENDIF} SysUtils,Math,Qwen_Cuda_Backend,Quant_Unit,Threads_Unit;
begin
  CudaExpertTest;
end.
