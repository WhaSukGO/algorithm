@echo off
REM Independent evaluator (Organ 1) re-run of the M-013 oracle -- fresh recomputation,
REM NOT a re-read of the generator's MEASURED-001. Same deterministic command, fresh --out.
set OUTDIR=D:\blueberry\algorithm\vision-robotics\missions\M-013\runs\VERIFY-001
docker run --rm -v D:/blueberry/algorithm/vision-robotics/missions/M-013:/workspace -w /workspace -e PYTHONUTF8=1 blueberry-m011-pose:latest python tests/eval_pose_auc.py --baseline magsac --out runs/VERIFY-001/metrics.json > "%OUTDIR%\verify_run.log" 2>&1
if %ERRORLEVEL%==0 echo done> "%OUTDIR%\DONE.flag"
