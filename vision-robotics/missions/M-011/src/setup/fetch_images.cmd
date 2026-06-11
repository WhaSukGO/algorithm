@echo off
REM ===================================================================
REM M-011 code_plan Step 1 - detached MegaDepth-1500 image acquisition.
REM PURE ASCII ONLY (cp949 console trap, M-009): no em-dash / smart quote
REM / fancy arrow, or cmd.exe misparses and the detached job dies writing
REM nothing. Use goto, not parenthesized if-redirect blocks.
REM
REM Net-only download: runs INSIDE the mission container (pip + network are
REM there) via the proven `docker compose run` invocation (iter-3 pattern).
REM fetch_images.py writes runs\data\megadepth\images_done.flag LAST as the
REM done_check sentinel, so this wrapper never needs to write it.
REM ===================================================================
setlocal
cd /d "%~dp0..\.."
echo [fetch_images.cmd] start in %CD% at %DATE% %TIME% > runs\fetch_images.log
docker compose run --rm -T vision-robotics python src/setup/fetch_images.py >> runs\fetch_images.log 2>&1
echo [fetch_images.cmd] docker compose exit %ERRORLEVEL% >> runs\fetch_images.log
endlocal
