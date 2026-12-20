@echo off
setlocal
pushd "%~dp0" || exit /b 1
echo Building from "%CD%"
set "out=build\release"
if not exist "%out%" mkdir "%out%"
if not exist "%out%" goto failed
fpc -FuCUDA -FuVulkan -FiVulkan -FU%out% -FE%out% -B -Px86_64 -Twin64 -O3 -CpCOREAVX2 -OpCOREAVX2 pascallm.pas
if errorlevel 1 goto failed
"%out%\pascallm.exe" --build-id > "%out%\revision.txt"
if errorlevel 1 goto failed
findstr /x /l /c:"5.1" "%out%\revision.txt" >nul
if errorlevel 1 goto failed
copy /b /y "%out%\pascallm.exe" ".\pascallm.exe" >nul
if errorlevel 1 goto failed
".\pascallm.exe" --build-id
if errorlevel 1 goto failed
echo Verified "%CD%\pascallm.exe"
popd
exit /b 0
:failed
echo Build or verification failed. Stop any running pascallm.exe and check the compiler output.
echo Do not use an existing executable from an earlier build.
popd
exit /b 1
