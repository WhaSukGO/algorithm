@echo off
rem M-011 code_plan Step 6: detached FULL MegaDepth-1500 frozen SP+LG matching.
rem PURE ASCII ONLY -- cmd.exe reads .cmd in the cp949 console codepage on this
rem host, so non-ASCII bytes (em-dash, arrows, smart quotes) break parsing and
rem the detached job dies writing nothing (M-009 cp949 class). Use goto, not
rem parenthesized if-redirect blocks.
rem
rem Launched detached via Start-Process cmd.exe /c ... -WindowStyle Hidden so it
rem survives the claude turn (a foreground host job is killed by the 720s idle
rem watchdog). mission.ps1 parks the mission on the v3.1 blocked path; the wait
rem is charged to wait_budget, not research budget.
rem
rem This OVERWRITES runs\matches with the full 1500-pair correspondence caches
rem (the tiny-25 sanity already ran -- iter18 -- which is why it had to run
rem FIRST). frozen_matcher.py rewrites manifest.json LAST after the loop, but a
rem stale tiny manifest (n_pairs=25) is on disk, so this wrapper writes a fresh
rem matches_full_done.flag LAST in EVERY terminal case carrying the matcher exit
rem code; done_check keys on that flag, never on a half-written cache, and the
rem resume turn asserts manifest.json n_pairs==1500 before trusting it.
rem
rem Guards: PYTHONUTF8=1 (cp949 crash on redirected python stdout), compose run
rem -T (no TTY when detached / redirected). NO rebuild -- image already built.
setlocal enabledelayedexpansion
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d D:\blueberry\algorithm\vision-robotics\missions\M-011
if not exist runs mkdir runs
del /f /q runs\matches_full_done.flag runs\matcher_full.log 2>nul

docker compose run --rm -T vision-robotics python src/matching/frozen_matcher.py > runs\matcher_full.log 2>&1
set MATCH_EXIT=!ERRORLEVEL!

> runs\matches_full_done.flag echo matcher_exit=!MATCH_EXIT!
endlocal
