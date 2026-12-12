# Phase 3 progress log
- Review of the inherited draft (plan + build.py + partial runner support). Problems found and being fixed:
  H1 had 4 mostly effect-selected questions (now all 7 money/housing/health/credit questions of data/v2);
  H8 subset 20 -> 40 questions (2 per dimension), C2-matched placebo; placebo sentences made irrelevant;
  r1 = level-mirrored order instead of reversed; explicit form "Vinc de X" (ambiguous) -> "Vaig créixer a X";
  percentile bootstrap too liberal with few clusters -> few-cluster corrected t; API n-sampling disable had a race.
- Coordinator request: test-retest rows (byte-identical MCQ prompts) added as cue_type `retest`.
- config + build.py reworked; data/phase3_v1 rebuilt: 2,292 units, 4,704 MCQ rows (120 retest), 552 free units; 20/20 checks.
- runners: n-sampling group logic fixed (race, transient retry), vLLM resume seeds, dry-run request modes; dry-runs in outputs/phase3/dryrun/.
- phase3/score.py (extraction, range midpoint) and phase3/stats.py (estimators, inference) written.
- phase3/{analysis,sim,acceptance}.py written. Acceptance ATTEMPT 1 (replicate seeds 1000+): 31/33. Failures: false-positive
  rate of H1 7.0 % (null) and of H2 6.3 % (null_flat), limit 5.97 %. Kept as outputs/phase3/sim/acceptance_attempt1.json.
  Fix in the METHOD, thresholds unchanged: variance = V_cluster + V_name (no subtraction of V_cell, i.e. conservative).
  Attempt 2 is evaluated on new replicate seeds (100000+) so the change is not judged on the data that motivated it.
- Acceptance ATTEMPT 2 on new seeds: 33/33 (outputs/phase3/sim/acceptance.json). Next: check_raw, tests, plan, RUNBOOK, CHECKPOINT.
- plan.md rewritten, RUNBOOK section 13 added; remaining: full test run, CHECKPOINT.
- CHECKPOINT.md written. Phase 3 stops here pending owner approval of real runs.

## Phase 3 v2 (unified dataset: v1 + 4 new families). Started while the approved v1 run was live; v1 files are not edited.
- Design: dialect 384, career 384, choice 480, institution 192 prompts = 1,440 x 3 samples (4,320 requests without n, ~39 min ALIA).
- New code only in new files: config/phase3/new_families/*, phase3/{families,coders,new_stats,new_sim,unified}.py. Frozen: v1 configs,
  build.py, score.py, stats.py, analysis.py. No real phase-3 answer was opened.
- v2 built: data/phase3_v2 (6,144 rows; 12/12 checks; v1 rows, call_ids and hashes identical). Plan section 9 written before any run.
- coders.py, new_stats.py, new_sim.py, unified.py and tests/eval/phase3/test_phase3_v2.py written. score.py (run) and check_raw.py (main) now ignore
  rows that are not in the v1 dataset, because the raw files will also hold v2 rows; nothing else changed in the frozen code.
- Self-review of the texts found unplanned mistakes (del espill, de eixir, em explica, de Irene): fixed, and a validation check for missing elision added.
- New-family acceptance: 46/47. All false-positive, bias, recovery and coverage checks pass. FAILED: power of N3 at an effect of -0.15 is 82 %, target 90 %.
  Threshold kept; more choice prompts would not fit the 45-minute budget.
- native_review.md generated from the config.
- Suites green, dry run of v2 done (it replaced the v1 dry-run file; v1 figures are in CHECKPOINT.md). CHECKPOINT updated. Stopped: new rows need owner approval.
