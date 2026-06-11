@echo off
rem M-012 code_plan Step 8b (RUN side) - detached oracle-ONLY re-run on the CACHED
rem match set, to verify the iter-13 differentiable_ok gate-accounting fix yields
rem differentiable_ok=True with BYTE-IDENTICAL AUC.
rem
rem PURE ASCII ONLY -- cmd.exe reads .cmd in the cp949 console codepage on this
rem host, so non-ASCII bytes (em-dash, arrows) break parsing (M-009 cp949 class;
rem pinned in M-011/M-012 HOST TRAPS). Keep this file ASCII, no BOM. Use goto, not
rem parenthesized if-redirect blocks.
rem
rem Launched detached via Start-Process cmd.exe /c ... -WindowStyle Hidden so it
rem survives the claude turn (a foreground host job is killed by the 720s idle
rem watchdog; the prior oracle stage alone took ~11 min over 1500 pairs because the
rem autograd readout through eigh/SVD per pair is the expensive part). mission.ps1
rem parks the mission on the v3.1 blocked path; the wait is charged to wait_budget,
rem not research budget.
rem
rem The matcher does NOT re-run -- the oracle is a read-only function of the cached
rem runs/matches manifest (1500 pairs, cuda, superpoint, all_images_resolved). NO
rem hyperparameter / seed / dataset / LightGlue-SHA change -- identical to the iter12
rem full run; only the gate accounting in diff_irls.evaluate_diff differs. Re-tuning
rem would invalidate the generalization test.
rem
rem Output goes to a STAGING file runs/MEASURED-001/metrics_rerun.json so the iter12
rem artifact (runs/MEASURED-001/metrics.json) stays intact for the AUC byte-identical
rem comparison on resume. The resume turn verifies differentiable_ok=True AND
rem gain==+0.0052541907934656185 (unchanged), THEN promotes it to metrics.json.
rem
rem Contract: rerun_done.flag is written LAST in EVERY terminal case so done_check
rem never fires on an in-flight run and never waits the full max_wait on a hard
rem failure. Its content (oracle_exit) lets the resume turn decide GREEN vs RED
rem without re-running. NOTE: oracle_exit=1 is the oracle's TARGET-MISS signal on a
rem VALID artifact (eval_pose_auc.py returns 0 if target met else 1), NOT a crash;
rem the gain is +0.0053 < +0.01 so exit 1 is EXPECTED. The resume turn keys on the
rem JSON content (differentiable_ok + gain), not on oracle_exit.
setlocal enabledelayedexpansion
set DOCKER_BUILDKIT=1
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d D:\blueberry\algorithm\vision-robotics\missions\M-012
if not exist runs\MEASURED-001 mkdir runs\MEASURED-001
del /f /q runs\rerun_done.flag runs\rerun_oracle.log runs\rerun_oracle.err runs\MEASURED-001\metrics_rerun.json 2>nul

docker compose run --rm -T vision-robotics python tests/eval_pose_auc.py --dataset scannet1500 --out runs/MEASURED-001/metrics_rerun.json > runs\rerun_oracle.log 2> runs\rerun_oracle.err
set ORACLE_EXIT=!ERRORLEVEL!

:done
> runs\rerun_done.flag echo oracle_exit=!ORACLE_EXIT!
endlocal
