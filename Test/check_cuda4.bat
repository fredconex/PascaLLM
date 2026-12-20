@echo off
setlocal
pushd "%~dp0.." || exit /b 1
set "QWEN_GPU_VERIFY=0"
set "QWEN_CUDA_MIX=1"
set "QWEN_CUDA_LINEAR=1"
set "QWEN_CUDA_SPARSE=1"
set "QWEN_CUDA_ADAPT=1"
set "QWEN_CUDA_MOE=1"
set "QWEN_CUDA_STALL_US=0"
set "QWEN_CUDA_TRACE=0"
for %%T in (test_cuda_sparse test_cuda_adaptive test_cuda_layers test_cuda_route) do (
  fpc -Fu. -FuCUDA -FuVulkan -FiVulkan -FUTest -FETest -B -O3 -CpCOREAVX2 -OpCOREAVX2 -dTEST_ROUTING Test\%%T.pas
  if errorlevel 1 goto failed
  Test\%%T.exe
  if errorlevel 1 goto failed
)
set "QWEN_CUDA_ADAPT=0"
Test\test_cuda_adaptive.exe
if errorlevel 1 goto failed
echo CUDA Phase 4 checks passed
popd
exit /b 0
:failed
echo CUDA Phase 4 check failed
popd
exit /b 1
