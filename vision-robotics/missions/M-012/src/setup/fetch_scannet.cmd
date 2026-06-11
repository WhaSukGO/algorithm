@echo off
REM ===================================================================
REM M-012 code_plan Step 5 - detached ScanNet-1500 data acquisition.
REM PURE ASCII ONLY (cp949 console trap, M-009): no em-dash / smart quote
REM / fancy arrow, or cmd.exe misparses and the detached job dies writing
REM nothing. Use goto, not parenthesized if-redirect blocks.
REM
REM Runs on the HOST (not in-container): the source is a plain HTTPS zip on
REM ETH CVG (curl-able, no Drive interstitial) and tools/fetch_verified lives
REM at the repo root, which is NOT mounted into the sandbox container. Host
REM python has curl + the repo tree + stdlib, which is all the numpy-free gate
REM needs. fetch_scannet.py writes runs\data\scannet\scannet_done.flag LAST as
REM the done_check sentinel, so this wrapper never needs to write it.
REM ===================================================================
setlocal
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0..\.."
if not exist runs\data\scannet mkdir runs\data\scannet
del /f /q runs\data\scannet\scannet_done.flag 2>nul
echo [fetch_scannet.cmd] start in %CD% at %DATE% %TIME% > runs\data\scannet\fetch_scannet.log
python src\setup\fetch_scannet.py >> runs\data\scannet\fetch_scannet.log 2>&1
echo [fetch_scannet.cmd] python exit %ERRORLEVEL% >> runs\data\scannet\fetch_scannet.log
endlocal
