# M-013 CHANGELOG

Append one entry per turn (v3-B). Format:
```
## YYYY-MM-DD HH:MM — iter N: <from> → <to>
- <one-sentence summary>
- <file/artifact touched>
- <observation worth carrying forward>
```

---

## 2026-06-01 12:45 — iter 13: evaluating → done · outcome=FALSIFIED
- Organ-① gate passed (verdict.verifier=evaluator, verdict=confirmed). Used the VERIFIED value −0.11544 (verdict.re_derived_value), NOT a fresh artifact re-read. Compared to target ≥ +0.01: NOT MET → the hypothesis was VALIDLY TESTED and FALSIFIED (a real negative result = `done`, not `failed`). No retry: re-tuning is forbidden by the hard constraints and the oracle is deterministic, so a retry would reproduce the identical number.
- Touched: lab/missions/M-013.json (result + status=done + attempt[13]), lab/missions/M-013-postmortem.md, M-013/POSTMORTEM.md (v3-F), lab/knowledge/findings.jsonl (F-011, append-only), this CHANGELOG. budget 10→9.
- BELIEF UPDATE (BET-1): F-008's +0.0279 AUC@5 beat was largely a WEAK-baseline artifact. Against MAGSAC++ (AUC@5 0.5724, far above cv2-RANSAC's 0.4291) the byte-identical RANSAC-seeded diff-IRLS LOSES by −0.1154 (negative at all 3 thresholds; worse on 984/1500). Carry forward: the diff-IRLS inherits a RANSAC-quality init and only mildly reweights — it cannot recover MAGSAC++'s better hypothesis-sampling gains. A future mission seeding diff-IRLS from a MAGSAC++ pose (not RANSAC) is the open question. Director: run `/agenda fold M-013`.

---

## 2026-06-01 12:31 — iter 12: verifying → evaluating · verdict=confirmed
- Independent evaluator CONFIRMED the measurement (the number, not the hypothesis): reused my prior verify-turn FRESH oracle re-run (runs/VERIFY-001/, separate --out, DONE.flag exit 0) — a true independent recomputation, not a re-read of MEASURED-001.
- lab/missions/M-013.json (verdict block + attempt), this CHANGELOG.
- VERIFY-001 metrics.json is byte-identical (sha256 5c562358…) to the generator's MEASURED-001; re-derived pose_auc5_gain_vs_magsac_baseline=−0.11544417 matches the claim to 0.0 (≤1e-4 tol). scope_ok (full MD-1500, n=1500, is_full_split), oracle exit 0, differentiable_ok on all 1500. The −0.1154 is real → evaluating will read it as FALSIFIED (most of F-008 +0.0279 was a weak-RANSAC-baseline artifact). budget 11→10.

---

## 2026-06-01 — iter 0: scaffolded (queued)
- A2 mission: is M-011's pose beat (F-008) robust to a STRONG baseline (MAGSAC++)?
  Serves BET-1; builds_on A-001 + F-008. Only change vs M-011: baseline solver
  RANSAC → cv2.USAC_MAGSAC (no other tuning).
- Files: lab/missions/M-013.json, this sandbox's CLAUDE.md.
- Carry forward: copy M-011 src verbatim; oracle MUST exit 0 on clean run
  (M-012 gotcha); park long oracle runs turn-free (watchdog).

## 2026-06-01 — iter 1: queued → planning
- Elaborated the A2 code_plan into a concrete 9-step file manifest: M-013 = M-011
  with EXACTLY ONE science change (baseline cv2.RANSAC → cv2.USAC_MAGSAC); ours
  (diff-IRLS) stays byte-identical.
- Touched: lab/missions/M-013.json (code_plan + attempt[1]); this CHANGELOG.
- KEY WIN to carry forward: M-011's frozen-match cache is complete (verified
  1500/1500 resolved, ~26 MB) — REUSE it by direct file-copy into runs/matches/
  to satisfy the "identical matches + seed" constraint with ZERO image download,
  ZERO GPU matcher re-run. The whole M-013 science path (MAGSAC baseline +
  diff-IRLS + pose_auc) is CPU-only. Oracle must fix two M-011 traps: exit 0 on
  any clean run (target in JSON only) and slice stdout from first '{'.

## 2026-06-01 — iter 2: planning → executing
- Executed code_plan Step 1 (preflight scaffold, 3 files): copied M-011's
  Dockerfile + docker-compose.yml into the M-013 sandbox (image tag →
  blueberry-m013-pose, build context = this sandbox) and copied + EXTENDED
  preflight.py with a new `probe_magsac_strong_baseline` check that asserts
  cv2.USAC_MAGSAC exists and a deterministic synthetic 200-pt two-view fit
  returns a finite (R, t).
- Touched: M-013/Dockerfile, M-013/docker-compose.yml, M-013/src/setup/preflight.py.
- Carry forward: the new MAGSAC probe is the ONLY new host requirement vs M-011;
  the rest of the image/compose is byte-equivalent so reusing
  blueberry-m011-pose:latest is valid (no fresh build needed). Coding-only turn,
  no Docker run yet (per planning→executing rule). Next: Step 2 (copy M-011
  diff_irls.py, pose_auc.py, megadepth.py verbatim).

## 2026-06-01 — iter 3: executing → executing
- Executed code_plan Step 2 (partial, 3 files): copied M-011's pose/diff_irls.py,
  metrics/pose_auc.py, data/megadepth.py into the M-013 sandbox BYTE-IDENTICAL
  (sha256 verified equal to source) — satisfies the "ours stays byte-identical,
  no re-tuning" hard constraint by construction.
- Touched: M-013/src/{pose/diff_irls.py, metrics/pose_auc.py, data/megadepth.py}.
- Carry forward: Step 2 split per v3-D (≤3 files/turn) — frozen_matcher.py
  (provenance-only, NOT re-run) still to copy next turn, then Step 3 writes the
  ONE science change (baseline_magsac.py from baseline_ransac.py: RANSAC →
  cv2.USAC_MAGSAC). Identical sandbox layout means parents[] sys.path depths in
  the copied files need NO change.

## 2026-06-01 — iter 4: executing → executing
- Completed code_plan Step 2 (final file): copied M-011's matching/frozen_matcher.py
  into the M-013 sandbox BYTE-IDENTICAL (sha256 7a9c2f3d… equal on both). Provenance
  only — kept for reproducibility; NOT re-run (matches are reused from M-011's cache).
- Touched: M-013/src/matching/frozen_matcher.py.
- Carry forward: all four reused files (diff_irls, pose_auc, megadepth, frozen_matcher)
  are now in-sandbox and byte-verified. NEXT = Step 3, the ONE science change:
  write src/pose/baseline_magsac.py as a byte-copy of M-011's baseline_ransac.py with
  cv2.RANSAC → cv2.USAC_MAGSAC, SAME thresh_px/conf/seed/formulation, no other tuning.

## 2026-06-01 — iter 5: executing → executing
- Executed code_plan Step 3 (THE ONLY science change, 1 file): wrote
  src/pose/baseline_magsac.py as a faithful copy of M-011's baseline_ransac.py with
  EXACTLY ONE change on the science path — cv2.findEssentialMat(method=cv2.RANSAC) →
  method=cv2.USAC_MAGSAC (MAGSAC++). SAME normalised-identity-cam formulation,
  thresh_px=0.5, conf=0.99999, cv2.setRNGSeed(0), MIN_MATCHES=5, cheirality pick over
  stacked Es. Method label 'cv2-magsac-recoverpose'; result keys renamed ransac_*→magsac_*.
- Touched: M-013/src/pose/baseline_magsac.py (py_compile clean; USAC_MAGSAC present,
  label correct). Coding-only turn, no Docker run (per executing rule).
- Carry forward: baseline + ours now both exist in-sandbox and read the SAME caches —
  apples-to-apples is satisfied by construction (only the baseline solver family
  differs). NEXT = Step 4: copy tests/eval_pose_auc.py and add the --baseline
  {ransac,magsac} switch (default magsac), primary key → pose_auc5_gain_vs_magsac_baseline,
  plus the two M-011 oracle fixes (exit 0 on any clean run; slice stdout from first '{').

## 2026-06-01 — iter 6: executing → executing
- Executed code_plan Step 4 (THE ORACLE, 1 file): wrote tests/eval_pose_auc.py as
  M-011's oracle with EXACTLY ONE behavioural change on the science path — a
  `--baseline {ransac,magsac}` switch (default magsac) that lazily imports the
  chosen baseline solver family (so selecting magsac never needs baseline_ransac.py
  in-sandbox). Primary key is now `pose_auc5_gain_vs_<family>_baseline` (= spec
  metric for magsac); secondaries renamed to match. Reads M-011's frozen matches
  verbatim, runs MAGSAC++ baseline + byte-identical diff-IRLS on IDENTICAL caches,
  same pose_auc metric; reports AUC@5/10/20 both + signed gains + per-pair delta
  distribution + differentiable_ok.
- Touched: M-013/tests/eval_pose_auc.py (py_compile clean).
- Carry forward: PINNED the two oracle fixes — (a) the oracle now EXITS 0 on ANY
  clean run; target met/missed is carried ONLY in result.target.met (JSON), never
  the exit code (M-012 falsification-un-certifiable gotcha; non-zero exit reserved
  for genuine errors like a missing cache); (b) `--out` writes PURE JSON (dodges
  the container CUDA stdout banner) and any `--json` consumer must slice from the
  first '{'. NEXT = Step 5: turn-free copy of M-011's runs/matches/*.npz + manifest
  (1500 pairs, ~26 MB) into M-013 runs/matches/ — guarantees byte-identical frozen
  matches with ZERO re-matching / image fetch / GPU.

## 2026-06-01 — iter 7: executing → executing
- Executed code_plan Step 5 (frozen-match reuse, no GPU/download/blocked): copied
  M-011's runs/matches/ (1500 pair_*.npz + manifest.json, 26 MB) into the M-013
  sandbox verbatim. Verified integrity: manifest sha256 equal on source and copy
  (5fd34add…), and pair_00000 / pair_00750 / pair_01499 each byte-identical (sha256
  match) — spanning the full 0–1499 range.
- Touched: M-013/runs/matches/ (1500 npz + manifest.json).
- Carry forward: the "identical frozen SuperPoint+LightGlue matches + seed as M-011"
  hard constraint is now satisfied BY CONSTRUCTION (byte-identical cache), with zero
  re-matching / image fetch / GPU. All code (baseline_magsac, diff_irls, pose_auc,
  oracle) + data are now in-sandbox. NEXT = Step 6: tiny-first sanity run of the
  oracle on ~25 pairs — assert healthy MAGSAC++ AUC@5 and that ours AUC@5 reproduces
  M-011's 0.6023 exactly (identical caches + byte-identical solver must match);
  differentiable_ok true on all tiny pairs. Step 6 is the first Docker run.

## 2026-06-01 — iter 8: executing → executing
- Executed code_plan Step 6 (tiny-first sanity, FIRST Docker run) on the first 25
  pairs (runs/matches_tiny/, built stdlib-only as a sub-manifest of runs/matches/).
  First run failed: diff_irls.py imports `baseline_ransac` at top level as its
  RANSAC *initialisation* (part of "ours", NOT the compared baseline) and Step 2
  had only copied diff_irls.py, not its init dep. RESTORED baseline_ransac.py
  byte-identical from M-011 (sha256 a7a3de44… equal) — this keeps "ours" byte-
  identical to M-011 (the init is part of ours); it is NOT a science change (the
  *compared* baseline is still MAGSAC++, selected by the oracle's --baseline magsac).
- Touched: M-013/src/pose/baseline_ransac.py (restored); runs/matches_tiny/ +
  runs/tiny_sanity.json (artifacts); CLAUDE.md (pinned the init-dep constraint).
- RESULT (tiny 25 pairs, seed 0): differentiable_ok=True on all 25; ours AUC@5 =
  0.6023 — EXACTLY reproduces M-011's tiny value (byte-identity + identical caches
  confirmed by construction AND by number). MAGSAC++ AUC@5 = 0.6896 — far stronger
  than the plan's guess (~0.59); the strong baseline is genuinely strong. On the
  easy tiny bucket ours LOSES @5/@10 (gain −0.0872/−0.0569) but already flips
  positive @20 (+0.0082).
- Carry forward: tiny is 25 EASY pairs from the first scene only — do NOT conclude
  from it. The early read foreshadows a likely falsification (MAGSAC++ strong) but
  the full 1500 (harder pairs, where robust IRLS may help more) decides. NEXT =
  Step 7: full 1500-pair oracle run → runs/MEASURED-001/metrics.json → measuring.
  CPU-bound; if it exceeds one turn, park via the v3.1 blocked/pending_job path.

## 2026-06-01 — iter 9: executing → blocked
- Executed code_plan Step 7 (full 1500-pair oracle): verified the reused image
  blueberry-m011-pose:latest mounts the sandbox, has cv2 4.13 + USAC_MAGSAC, and
  sees the 1500-pair cache + oracle, then LAUNCHED the full run OS-detached
  (`Start-Process cmd.exe -WindowStyle Hidden`, PYTHONUTF8=1) → runs/full_run.log,
  writing runs/MEASURED-001/metrics.json + a DONE.flag sentinel on success.
- Touched: spec (status→blocked + pending_job, no budget decrement), CLAUDE.md
  (docker-from-PowerShell trap), this CHANGELOG. Artifact in-flight: runs/full_run.log.
- Parked turn-free per v3.1: pending_job.done_check keys on the DONE.flag sentinel
  (the COMPLETE artifact, not a .part), resume_step=measuring, max_wait_min=60.
  The watchdog now polls done_check without spending a research turn until the
  ~10-min CPU run finishes; on resume the measuring turn reads metrics.json and
  builds MEASURED-001. Carry forward: tiny foreshadowed a likely falsification
  (MAGSAC++ strong: tiny AUC@5 0.6896 vs ours 0.6023) — the full 1500 decides.

## 2026-06-01 22:55 — iter 10: measuring → verifying
- Full 1500-pair oracle run finished cleanly (DONE.flag=done, metrics.json 331 KB, pure JSON). Built runs/MEASURED-001.json (Shape-B artifact) from it; handing off to the independent evaluator — NO self-grading.
- RESULT (full MegaDepth-1500, seed 0, IDENTICAL frozen matches): MAGSAC++ AUC@5=0.5724 (a genuinely STRONG baseline, vs the cv2-RANSAC 0.4291 M-011 beat); ours diff-IRLS AUC@5=0.4570 (reproduces M-011 exactly). PRIMARY pose_auc5_gain_vs_magsac_baseline = -0.1154 (target ≥ +0.01: NOT MET), negative at all 3 thresholds (-0.1154/-0.0888/-0.0574). Per-pair: 516 better / 984 worse / 0 equal; differentiable_ok=TRUE (1500/1500).
- Touched: runs/MEASURED-001.json (new artifact), spec (status→verifying, budget 12→11), this CHANGELOG.
- Carry forward: this strongly points to FALSIFICATION — most of F-008's +0.0279 was vs a WEAK baseline; against MAGSAC++ the RANSAC-seeded diff-IRLS loses. The evaluator re-runs the oracle next and writes the verdict; only verdict==confirmed gates evaluating.

## 2026-06-01 12:22 — iter 11: verifying → blocked (evaluator parks independent re-run)
- Independent evaluator (Organ ①): no reusable prior VERIFY artifact, so re-deriving the metric by RE-RUNNING the oracle myself (fresh computation, NOT a re-read of the generator's MEASURED-001 = untrusted input).
- Launched the EXACT verification_command OS-detached (Start-Process cmd.exe -Hidden, not Bash run_in_background) via runs/VERIFY-001/run_verify.bat → docker blueberry-m011-pose:latest eval_pose_auc.py --baseline magsac --out runs/VERIFY-001/metrics.json; container confirmed Up. Parked turn-free (pending_job.done_check on VERIFY-001/DONE.flag, resume_step=verifying, max_wait_min=60); no budget decrement (launch/bookkeeping turn).
- Carry forward: on resume, extract re_derived_value from MY run, diff vs claimed −0.11544, run scope/exit/hard-constraint checks → write verdict. Reproduction expected (deterministic oracle, byte-identical caches) → likely confirmed (certifying the NUMBER, which is a falsification vs target).
