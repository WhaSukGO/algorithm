@echo off
rem M-012 detached env job: build the mission image, then run preflight.
rem PURE ASCII ONLY -- cmd.exe reads .cmd in the cp949 console codepage on this
rem host, so non-ASCII bytes (em-dash, arrows) break parsing (M-009 cp949 class;
rem pinned in M-011 CLAUDE.md HOST TRAPS). Keep this file ASCII, no BOM.
rem
rem Launched detached via Start-Process cmd.exe /c ... -WindowStyle Hidden so it
rem survives the claude turn (a foreground host job is killed by the 720s idle
rem watchdog). mission.ps1 parks the mission on the v3.1 blocked path; the wait
rem is charged to wait_budget, not research budget.
rem
rem Contract: env_done.flag is written LAST in EVERY terminal case (build-fail,
rem preflight-fail, success) so done_check never fires on an in-flight build and
rem never waits the full max_wait on a hard failure. Its content (build_exit /
rem preflight_exit) lets the resume turn decide GREEN vs RED without re-running.
rem
rem Guards: PYTHONUTF8=1 (cp949 crash on redirected python stdout),
rem DOCKER_BUILDKIT=1 (Dockerfile pip cache mount), compose run -T (no TTY when
rem detached / redirected).
setlocal enabledelayedexpansion
set DOCKER_BUILDKIT=1
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d D:\blueberry\algorithm\vision-robotics\missions\M-012
if not exist runs mkdir runs
del /f /q runs\env_done.flag runs\preflight.json runs\preflight.err runs\build.log 2>nul

docker compose build vision-robotics > runs\build.log 2>&1
set BUILD_EXIT=!ERRORLEVEL!
set PF_EXIT=-1
if not "!BUILD_EXIT!"=="0" goto done

docker compose run --rm -T vision-robotics python src/setup/preflight.py > runs\preflight.json 2> runs\preflight.err
set PF_EXIT=!ERRORLEVEL!

:done
> runs\env_done.flag echo build_exit=!BUILD_EXIT! preflight_exit=!PF_EXIT!
endlocal
