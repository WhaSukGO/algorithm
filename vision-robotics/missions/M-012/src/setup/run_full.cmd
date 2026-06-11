@echo off
rem M-012 code_plan Step 8 - detached FULL ScanNet-1500 run (matcher + oracle).
rem PURE ASCII ONLY -- cmd.exe reads .cmd in the cp949 console codepage on this
rem host, so non-ASCII bytes (em-dash, arrows) break parsing (M-009 cp949 class;
rem pinned in M-011/M-012 HOST TRAPS). Keep this file ASCII, no BOM. Use goto,
rem not parenthesized if-redirect blocks.
rem
rem Launched detached via Start-Process cmd.exe /c ... -WindowStyle Hidden so it
rem survives the claude turn (a foreground host job is killed by the 720s idle
rem watchdog). mission.ps1 parks the mission on the v3.1 blocked path; the wait
rem is charged to wait_budget, not research budget.
rem
rem Contract: full_done.flag is written LAST in EVERY terminal case (match-fail,
rem oracle-fail, success) so done_check never fires on an in-flight run and never
rem waits the full max_wait on a hard failure. Its content (match_exit /
rem oracle_exit) lets the resume turn decide GREEN vs RED without re-running.
rem
rem Step 1: frozen matcher over ALL 1500 pairs (no -n). manifest.json is rebuilt
rem WHOLESALE, so the 10 tiny npz are overwritten and cannot contaminate the full
rem set. The matcher exits 0 ONLY if all_images_resolved AND resolved==1500 -- the
rem fixed set must be complete or the baseline-vs-ours comparison silently drops
rem pairs (apples-to-apples hard constraint). A partial resolve => match_exit!=0
rem => the oracle is NOT run and the resume turn routes to planning.
rem Step 2: ONLY on matcher OK, the oracle (the spec verification_command) with
rem --out runs/MEASURED-001/metrics.json -> ONE clean JSON via json.dump (no
rem banner, no stdout contamination -- the evaluator re-runs and re-derives).
rem NO --json flag here (that would only ALSO print to stdout; --out is the file).
rem NO hyperparameter / seed / dataset re-tuning -- identical to the tiny run and
rem to M-011; re-tuning would invalidate the generalization test.
setlocal enabledelayedexpansion
set DOCKER_BUILDKIT=1
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d D:\blueberry\algorithm\vision-robotics\missions\M-012
if not exist runs\MEASURED-001 mkdir runs\MEASURED-001
del /f /q runs\full_done.flag runs\full_match.log runs\full_oracle.log runs\full_oracle.err 2>nul

docker compose run --rm -T vision-robotics python src/matching/frozen_matcher.py --info-dir runs/data/scannet/scene_info --images-root runs/data/scannet/images > runs\full_match.log 2>&1
set MATCH_EXIT=!ERRORLEVEL!
set ORACLE_EXIT=-1
if not "!MATCH_EXIT!"=="0" goto done

docker compose run --rm -T vision-robotics python tests/eval_pose_auc.py --dataset scannet1500 --out runs/MEASURED-001/metrics.json > runs\full_oracle.log 2> runs\full_oracle.err
set ORACLE_EXIT=!ERRORLEVEL!

:done
> runs\full_done.flag echo match_exit=!MATCH_EXIT! oracle_exit=!ORACLE_EXIT!
endlocal
