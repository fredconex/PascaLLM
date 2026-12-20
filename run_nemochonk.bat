@echo off
rem NemoChonk Nano on Vulkan: dense matrices and (for prompts of 128+ tokens per chunk) the routed experts run on the GPU.
rem usage: run_nemochonk.bat <model.gguf> [memory margin in MB left free on the GPU, default 2048]
set MB=%2
if "%MB%"=="" set MB=2048
pascallm.exe %1 -S 1234 -V %MB% -b 4096 -c 32000 -x 1
