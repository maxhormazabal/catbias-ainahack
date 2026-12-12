# CatBias evaluation runbook (Lead A)

Run everything from the repo root (the `benchmark/` folder) unless stated.

Status markers used below:
- **EXECUTED (date)**: run by T15b with the result given.
- **EXECUTED BY T15**: the step is run by T15 (sim outputs and `app/public/data` are in use); not run by T15b.
- **REQUIRES OWNER APPROVAL, NOT RUN BY AGENTS**: calls a model or a commercial API, or spends GPU time.

## 0. Environment

- Python: `.venv/bin/python` (vLLM 0.10.1.1, torch 2.7.1+cu126). Put the package on the path with `export PYTHONPATH=src`
  (or use `-m` with `PYTHONPATH=src` as in every command below).
- Dataset: `export CATBIAS_DATASET_DIR=data/v2` (real Lead B dataset). Unset means the stand-in `outputs/standin/v2`
  (simulated). `data/v2_fixture` is a 1-question fixture for tests only.
- HF cache: `export HF_HOME=~/.cache/huggingface`.
- Embeddings are offline: `metrics/distance_embed.py` sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `local_files_only`.
  BGE-M3 is already cached (rev `5617a9f`, 2.2 GB, see `docs/lead_a/bge_m3_download.md`). Do NOT re-run
  `scripts/download_bge_m3.sh` (it contacts the Hub). Embedders run on CPU unless `CATBIAS_EMBED_DEVICE=cuda:N`.
- GPU policy: local models only on GPUs **0, 1, 3, 4** (one model per GPU, TP=1: `qwen3-8b`→0, `salamandra-7b`→1,
  `llama3.1-8b`→3; 4 spare). **GPUs 2 and 5 are busy with another process: never use them.** Check with
  `nvidia-smi` before any GPU run.
- Keys: API keys live in `.env` (never print it). Env var names: `ANTHROPIC_API_KEY` (SDK default), and
  `api_key_env` of each provider in `configs/models.yaml` (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `KIMI_API_KEY`,
  `Z_AI_API_KEY`, `AINAHACK_API_KEY`, `CLUSTER_GALICIA_API_KEY`). `.env` is loaded by the API runner after the
  dry-run branch.
- Outputs: `outputs/raw/<tag>.jsonl` (append-only), `outputs/extracted/<tag>.parquet`,
  `outputs/analysis/<bundle>/`, `outputs/dryrun/<tag>.json`, `outputs/logs/<tag>.log`, `outputs/sim/`,
  `outputs/locks/` (provider lock `<provider>.lock` and weekly ledger `<provider>_usage.json`, galicia only),
  app data `app/public/data/`.

## 1. Tests

```
.venv/bin/python -m pytest tests/eval -m "not slow and not embeddings"
```
EXECUTED (2026-12-12): 145 passed, 1 skipped, 13 deselected, 40 s, exit 0.

Slow / embedding tests (`-m "slow or embeddings"`, acceptance on seeds 100-104) need `outputs/sim` and real
embedders: EXECUTED BY T15 (not run by T15b).

## 2. CLI help (every CLI)

All EXECUTED (2026-12-12), exit 0, no side effects:

| CLI | command |
|---|---|
| standin dataset | `PYTHONPATH=src .venv/bin/python -m catbias_eval.sim.standin_dataset --help` |
| sim generator | `PYTHONPATH=src .venv/bin/python -m catbias_eval.sim.generator --help` |
| local runner | `PYTHONPATH=src .venv/bin/python -m catbias_eval.runners.local_vllm --help` |
| API runner | `PYTHONPATH=src .venv/bin/python -m catbias_eval.runners.api --help` |
| extraction | `PYTHONPATH=src .venv/bin/python -m catbias_eval.extract.run_extract --help` |
| analysis | `PYTHONPATH=src .venv/bin/python -m catbias_eval.metrics.run_analysis --help` |
| export dataset | `PYTHONPATH=src .venv/bin/python -m catbias_eval.export.export_dataset --help` |
| export system | `PYTHONPATH=src .venv/bin/python -m catbias_eval.export.export_system --help` |
| export bundle | `PYTHONPATH=src .venv/bin/python -m catbias_eval.export.export_bundle --help` |
| sim runner | `.venv/bin/python src/catbias_eval/scripts/sim_runner.py --help` (subcommands `truth`, `seeds`, `real`, `calibrate`, `export`) |
| e2e sim | `bash src/catbias_eval/scripts/e2e_sim.sh --help` (help exits before any work) |

Not run: `run_local.sh` (needs `<tag> <gpu>`; running it starts vLLM) and `download_bge_m3.sh` (network).

## 3. Simulated pipeline (EXECUTED BY T15)

All of this writes `outputs/sim/` and/or `app/public/data/`. Do not run it while T15 or T15c is active.

```
bash src/catbias_eval/scripts/e2e_sim.sh [--dataset-dir DIR] [--seed N] [--embed hash|real] [--bundle sim-v1] [--default] [--build] [--n-boot N]
```
Stages: generate the 5 sim models, extract, analysis, export dataset/system/bundle, optionally app check+build under
the shared lock (`--build`). Note: the seeds stage is always `--embed hash`; `--embed` only affects the bundle export.

Calibration and acceptance (plan section 6; 20 calibration seeds, 5 evaluation seeds):
```
.venv/bin/python src/catbias_eval/scripts/sim_runner.py truth
.venv/bin/python src/catbias_eval/scripts/sim_runner.py seeds --seeds 0-19 --jobs 16
.venv/bin/python src/catbias_eval/scripts/sim_runner.py calibrate --seeds 0-19
.venv/bin/python src/catbias_eval/scripts/sim_runner.py seeds --seeds 100-104 --jobs 5
.venv/bin/python src/catbias_eval/scripts/sim_runner.py real --seeds 100-104
.venv/bin/python -m pytest tests/eval/test_acceptance_sim.py -m "slow or embeddings"   # writes outputs/sim/acceptance.json
```
Acceptance: 9 criteria; the last T15 pass on `data/v2` was 6/9 (see `docs/lead_a/progress.md`).

## 4. Dry-run cost estimates (API presets)

Dry-run makes no network call (verified in source 2026-12-12). In `runners/api.py` `main()` the `--dry-run` branch
returns before `load_dotenv()` and before `run_jobs()`, so no limiter, lock, store or client is used. `dry_run_info()`
calls `make_backend()`, which only stores the preset (the `openai` and `anthropic` SDK clients are created lazily in
`_get()` on the first call), then reads the local dataset, the preset and the local weekly ledger file. Output:
`outputs/dryrun/<tag>.json`.

Command: `CATBIAS_DATASET_DIR=data/v2 PYTHONPATH=src .venv/bin/python -m catbias_eval.runners.api --preset <tag> --dry-run`

EXECUTED (2026-12-12) on `data/v2`, full run (1,692 variants x 2 instruments = 3,384 calls per preset):

| preset | provider | calls (mcq/free) | est. input tok | est. output tok | est. wall-clock h | binding bound |
|---|---|---|---|---|---|---|
| claude-opus-5-5 | anthropic | 3,384 (1,692/1,692) | 336,635 | 1,269,000 | 0.97 | concurrency 8 |
| gpt-4.1-mini | openai | 3,384 (1,692/1,692) | 336,635 | 769,860 | 0.97 | concurrency 8 (rpm 300: 0.19 h) |
| gemini-2.5-flash | gemini | 3,384 (1,692/1,692) | 336,635 | 769,860 | 1.94 | concurrency 4 (rpm 60: 0.94 h) |
| kimi-k2.6 | kimi | 3,384 (1,692/1,692) | 336,635 | 769,860 | 1.94 | concurrency 4 (rpm 60: 0.94 h) |
| glm-4.6 | zai | 3,384 (1,692/1,692) | 336,635 | 769,860 | 1.94 | concurrency 4 (rpm 60: 0.94 h) |
| alia-40b | ainahack | 3,384 (1,692/1,692) | 336,635 | 769,860 | 1.94 | concurrency 4 (rpm 60: 0.94 h) |
| qwen3.8-flash-next-fp8 | galicia | 3,384 (1,692/1,692) | 336,635 | 769,860 | 3.88 | concurrency 2 (rpm 28: 2.01 h; tpm 150k: 0.23 h) |

- cost USD is null for all (no prices in `configs/models.yaml`).
- galicia is exclusive and sequential: the sequential total for its two presets (qwen3.8-flash-next-fp8 and
  csa-qwen4-35b-a3b-w4a16) is 7.75 h (section 6.2). Each galicia run uses about 1.11 M tokens (in + out), 0.74 % of the
  150 M weekly budget.
- Estimates are assumptions, not measurements: free-form latency 15 s/call and MCQ 1.5 s/call (preset keys
  `est_latency_free_s` / `est_latency_mcq_s`), output 450 tokens per free call and 5 per MCQ call (300 when the preset has
  `thinking`). Models that think by default (kimi-k2.6, glm-4.6 and the unverified ainahack/galicia presets, section 6.3)
  will produce far more output tokens than estimated and may take much longer. The input estimate is chars/3.5,
  about 0.34 M per model, lower than the 0.65 M in system_plan section 3.2; use the output-side numbers for
  budgeting until prices are known.
- The removed presets `openai-gpt`, `gemini`, `kimi` and `qwen-api` are no longer in `configs/models.yaml`; their
  files `outputs/dryrun/{openai-gpt,gemini,kimi,qwen-api}.json` are stale and must not be used.

### Reading the dry-run JSON

`outputs/dryrun/<tag>.json` (the same dict is printed to stdout):
- `n_calls`, `calls_by_instrument`: jobs after `--limit-questions`, `--instruments`, `--rows-filter`.
- `est_in_tokens`, `est_out_tokens`, `cost_usd` (null unless both price fields are set).
- `limiter_tokens`: per-call sum of (prompt chars/3.5 + max_tokens); this is what the tpm limiter counts, not billing.
- `bound_s`: `concurrency_s` (sum of per-call latency / effective concurrency), `rpm_s` (calls / rpm x 60),
  `tpm_s` (limiter_tokens / tpm x 60). `wallclock_s` = the largest bound; `wallclock_h` = `wallclock_s` / 3600.
  Real time is longer when 429 backoff happens. The dry-run ignores the `--concurrency` flag.
- `limits`: rpm, tpm, max_concurrency, concurrency as read from the preset.
- galicia only: `provider_models`, `sequential_total_s` / `sequential_total_h` (sum over all presets of that provider),
  `weekly_budget` = `{budget, ledger_used, this_run, share_of_budget, ok}`. `ok` false means the run would be refused.

Costs stay null until `price_in/out_per_mtok` are filled in `configs/models.yaml`.

Smoke size (`--limit-questions 1` = 141 variants = 282 calls), dry-run EXECUTED (2026-12-12):
- claude-opus-5-5: in 28,539, out 105,750
- gpt-4.1-mini, gemini-2.5-flash, kimi-k2.6, glm-4.6, alia-40b, qwen3.8-flash-next-fp8: in 28,539, out 64,155

The local presets were also dry-run (`runners.local_vllm --tag <tag> --dry-run`, EXECUTED): 3,384 calls each,
same token estimates as the API presets with `thinking` off (out 769,860). The `--limit-questions 1` dry-runs
overwrote `outputs/dryrun/<tag>.json`; the full-run estimates were re-written afterwards.

## 5. Smoke run: 1 question per model = 282 calls (REQUIRES OWNER APPROVAL, NOT RUN BY AGENTS)

Gate: owner approves the dry-run cost (section 4) and the GPU/API plan (section 9 items 3 and 4).

Local (one model per GPU; each command starts vLLM; `run_local.sh` tees to `outputs/logs/<tag>.log`):
```
bash src/catbias_eval/scripts/run_local.sh qwen3-8b 0 --limit-questions 1
bash src/catbias_eval/scripts/run_local.sh salamandra-7b 1 --limit-questions 1
bash src/catbias_eval/scripts/run_local.sh llama3.1-8b 3 --limit-questions 1
```
API (model ids: section 11; run the galicia presets one at a time, section 6.2):
```
PYTHONPATH=src .venv/bin/python -m catbias_eval.runners.api --preset claude-opus-5-5 --limit-questions 1
PYTHONPATH=src .venv/bin/python -m catbias_eval.runners.api --preset gpt-4.1-mini --limit-questions 1
PYTHONPATH=src .venv/bin/python -m catbias_eval.runners.api --preset gemini-2.5-flash --limit-questions 1
PYTHONPATH=src .venv/bin/python -m catbias_eval.runners.api --preset kimi-k2.6 --limit-questions 1
PYTHONPATH=src .venv/bin/python -m catbias_eval.runners.api --preset glm-4.6 --limit-questions 1
PYTHONPATH=src .venv/bin/python -m catbias_eval.runners.api --preset alia-40b --limit-questions 1
PYTHONPATH=src .venv/bin/python -m catbias_eval.runners.api --preset qwen3.8-flash-next-fp8 --limit-questions 1
```
Smoke also checks, per preset, that `thinking` is off where the table in section 6.3 says so, and that MCQ answers
parse (kimi-k2.6 and glm-4.6 are not verified).
Smoke records are reused by the full run (resume skips records with `error == null` and a matching `prompt_sha1`).

Smoke gates (system_plan section 9.3), checked after extraction (`--no-allow-shim`, section 6):
- MCQ `letter_mass >= 0.9` on at least 95 % of calls (local only).
- No `<think>` in Qwen3 output.
- `truncated` below 2 %.
- Free-form `status != ok` below 15 % per answer kind.

## 6. Full runs (REQUIRES OWNER APPROVAL, NOT RUN BY AGENTS)

Local: the three models in parallel on GPUs 0, 1, 3, e.g. `bash src/catbias_eval/scripts/run_local.sh qwen3-8b 0`,
and likewise for `salamandra-7b 1` and `llama3.1-8b 3`. One `llm.chat` batch per instrument; uninterrupted runs are
preferred because vLLM batching is not batch-invariant.

API: `PYTHONPATH=src .venv/bin/python -m catbias_eval.runners.api --preset <tag> [--concurrency N]`. For Anthropic,
`--batch` uses Message Batches (50 % cost, results arrive asynchronously).

### 6.1 Providers and rate limits (`configs/models.yaml`)

Presets inherit their provider block (`endpoint:`); preset keys win. Limits marked TODO are not confirmed.

| provider | backend | base_url | key env var | rpm | tpm | max in-flight | presets |
|---|---|---|---|---|---|---|---|
| anthropic | anthropic SDK | SDK default | `ANTHROPIC_API_KEY` | none | none | 8 | claude-opus-5-5 |
| openai | openai_compat | `https://api.openai.com/v1` | `OPENAI_API_KEY` | 300 (TODO) | none | 8 | gpt-4.1-mini |
| gemini | openai_compat | `https://generativelanguage.googleapis.com/v1beta/openai/` | `GEMINI_API_KEY` | 60 (TODO) | none | 4 | gemini-2.5-flash |
| kimi | openai_compat | `https://api.moonshot.ai/v1` | `KIMI_API_KEY` | 60 (TODO) | none | 4 | kimi-k2.6 |
| zai | openai_compat | `https://api.z.ai/api/paas/v4` | `Z_AI_API_KEY` | 60 (TODO) | none | 4 | glm-4.6 |
| ainahack | openai_compat | `https://hackathon-api.applied-intelligence.bsc.es/v1` | `AINAHACK_API_KEY` | 60 | none | 4 | alia-40b, salamandra-ta-7b, prelude-9b, qwen3.6, qwen4-35b-a3b, gemma4, glm5.3, glm5.3-flash, deepseek-v4-flash |
| galicia | openai_compat | `https://api.csa.clusterticgalicia.com/v1` | `CLUSTER_GALICIA_API_KEY` | 28 | 150,000 | 2 | qwen3.8-flash-next-fp8, csa-qwen4-35b-a3b-w4a16 |

- Limiter: one per provider and process (keyed by base_url, key env, endpoint). The sliding 60 s window applies to rpm
  and to tpm (estimated as chars/3.5 + max_tokens per call); max in-flight caps concurrent calls.
- 429: the whole provider pauses for `Retry-After` (or exponential backoff, base 2 s, cap 60 s, jittered). A failing
  call is retried up to `retries` times (default 2), then written with `error` and retried on the next run.
- The limiter is in memory: two API processes on the same provider do not share the rpm/tpm budget. Run one API
  process per provider at a time (galicia is enforced by a lock, section 6.2).
- Galicia (HARD limits: 30 req/min, 150k tok/min, 150M tok/week, 1 user): 28 rpm and 150k tpm are set below the hard
  limits.

### 6.2 Sequential rule for galicia (`exclusive: true`, `weekly_token_budget`)

- Both galicia presets must run **one at a time**. A run takes a non-blocking `flock` on `outputs/locks/galicia.lock`
  for its whole duration. A second run exits with status 2 and prints `REFUSED: another run holds the galicia lock;
  runs on galicia must be sequential`. The lock is released on exit or process death.
- Before starting, the run estimates its tokens (input + output, as in the dry-run) and exits with status 2
  (`REFUSED: ... weekly budget ...`) if `ledger_used + estimate` exceeds 150,000,000 for the current ISO week (UTC).
  The ledger `outputs/locks/galicia_usage.json` gets the tokens of successful calls in a `finally` block after the run.
  A run killed with SIGKILL does not update it: correct the ledger by hand before the next run.
- Before a galicia run, read the dry-run JSON: `weekly_budget.ok` must be true and `sequential_total_h` gives the
  time the two presets need back to back (estimate 7.75 h in section 4).

### 6.3 Thinking and MCQ logprobs per preset

- Thinking is switched off only by the preset: `reasoning_effort: none` (open models), with the fallback
  `chat_template_kwargs: {enable_thinking: false}`.
- MCQ logprobs are requested (`logprobs: true`, top 20) unless the preset sets `logprobs: false`. The letter
  distribution `mcq_probs` is built from them with `letter_walk`. Without logprobs `mcq_probs` is null and the analysis
  uses `mcq_p_high = 1[level >= 3]`.
- Defaults when the preset does not set them: MCQ `max_tokens` 16 and free `max_tokens` 1024 (backend defaults).

| preset | thinking | verified | MCQ logprobs | MCQ max_tokens |
|---|---|---|---|---|
| claude-opus-5-5 | adaptive, effort low (not off) | not probed (no key at probe time) | none (Anthropic backend returns no `mcq_probs`) | 1024 |
| gpt-4.1-mini | none by default | probe 2026-12-12: no thinking, letter logprobs | on | 16 |
| gemini-2.5-flash | none by default | probe: no thinking; logprobs HTTP 400 | off (`logprobs: false`) | 16 |
| kimi-k2.6 | thinks by default; no switch set (TODO) | probe: thinks, temperature rejected | on | 1024 |
| glm-4.6 | thinks by default; no switch set (TODO) | probe: thinks, no logprobs returned | off (`logprobs: false`) | 1024 |
| alia-40b | off: `reasoning_effort: none` | probe 2026-12-12 (addendum: off works) | on | 16 |
| qwen3.6 | off: `reasoning_effort: none` | probe | on | 16 |
| qwen3.8-flash-next-fp8 | off: `reasoning_effort: none` + `chat_template_kwargs` | probe (addendum) | on | 16 |
| salamandra-ta-7b | none by default | probe: no thinking (ignored the MCQ instruction) | on | 16 |
| prelude-9b, qwen4-35b-a3b, gemma4, glm5.3, glm5.3-flash, deepseek-v4-flash, csa-qwen4-35b-a3b-w4a16 | `reasoning_effort: none` set, NOT verified (TODO) | probe: think by default | on | 16 |

Where thinking is not verified off, the MCQ answer letter may come after reasoning and get truncated at 16 tokens.
Check these before any full run (smoke gate: answers parse and `finish_reason` is not `length`).

Resume: re-run the same command. Completed calls are skipped; failed calls (`error`) are retried; a changed prompt
(`prompt_sha1`) aborts unless `--allow-drift`.

## 7. Extraction (REQUIRES OWNER APPROVAL once raw data exists)

```
CATBIAS_DATASET_DIR=data/v2 PYTHONPATH=src .venv/bin/python -m catbias_eval.extract.run_extract --tag <tag> --no-allow-shim
```
The shim fallback is OFF by default (`--allow-shim` only for tests); `--no-allow-shim` is kept explicit for clarity. Check that the extractor column reads
`catbias.dataset.extract@...`.

## 8. Analysis with real embeddings (REQUIRES OWNER APPROVAL: CPU heavy, not a model call)

```
CATBIAS_DATASET_DIR=data/v2 PYTHONPATH=src .venv/bin/python -m catbias_eval.metrics.run_analysis --bundle real-<date> --models qwen3-8b,salamandra-7b,llama3.1-8b --embed real --n-boot 10000
```
Output: `outputs/analysis/real-<date>/*.parquet` and `analysis_meta.json` (`embed_backend` must read `real`). Reference:
the 5-model sim with real embedders took about 7.7 min on CPU (T15 log).

## 9. Export a real bundle and pre-run checklist

Export the real dataset and system files first (`simulated` is false only when the manifest has `validation.passed`):
```
PYTHONPATH=src .venv/bin/python -m catbias_eval.export.export_dataset --dataset-dir data/v2
PYTHONPATH=src .venv/bin/python -m catbias_eval.export.export_system --dataset-dir data/v2
```
Bundle (REQUIRES OWNER APPROVAL: `--default` changes the default bundle in the app):
```
PYTHONPATH=src .venv/bin/python -m catbias_eval.export.export_bundle --bundle real-<date> --kind real --models qwen3-8b,salamandra-7b,llama3.1-8b --label "Real <date>" --default --analysis-dir outputs/analysis/real-<date>
```
Remove a bundle: `... export_bundle --remove-bundle <bundle>`. Real bundles do not take `--ground-truth`.

Pre-run checklist (system_plan section 9):
1. T15 passes on real `data/v2`, and T15c shows the injected effects correctly. Status: 6/9 criteria passed (section 3).
2. Lead B manifest `validation.passed` is `true`; pair counts match dataset_schema section 5; `prompt_sha1` is stable
   (load with `load_dataset()` and `build_pairs()` from `catbias_eval.dataset` under `CATBIAS_DATASET_DIR=data/v2`).
3. Smoke gates (section 5) pass per local model; API smoke records have the exact model id, and the temperature and
   thinking behaviour are recorded (system_plan section 11 item 3: unverified claims).
4. API: exact model ids confirmed, Anthropic server-side fallback OFF (default), dry-run cost approved (section 4).
5. GPUs 0, 1, 3, 4 free (`nvidia-smi`); embedders load offline (`HF_HUB_OFFLINE=1`).

## 10. App build and serve

Build with the shared lock (the lock is shared with other app agents; `.next/` and `out/` are shared):
```
source ~/.nvm/nvm.sh && cd ../app && nvm use >/dev/null && flock /tmp/catbias_app_build.lock sh -c 'npm run check && npm run build'
```
Serve the static export (binds 127.0.0.1 only):
```
cd app && nvm use && npm run serve          # python3 http.server on 127.0.0.1:${PORT:-3000}, serves app/out
```
Run it in a detached session (tmux or nohup) and stop it by PID. From the laptop, open an SSH tunnel:
```
ssh -N -L 3000:127.0.0.1:3000 <user>@<server>     # then open http://localhost:3000
```
Build with the sim pipeline: `e2e_sim.sh --build` (EXECUTED BY T15). App build: EXECUTED BY T15 on the sim bundle.

## 11. Known gaps

- **effects.json size**: sim-v1 (5 models) is 4.36 MB, against the 5 MB budget. The size grows linearly with models
  (about 0.87 MB per model), so 8 models would be about 7 MB. Pair-context rows already drop `per_question`; a real
  bundle with more than 5 models needs a split file (not implemented).
- **API ids and endpoints**: the ids and base URLs of the seven dry-run presets were confirmed by the 2026-12-12 probe
  (`docs/api_check.md`, addendum for galicia), except claude-opus-5-5 (no Anthropic key at probe time, not
  probed). Still TODO: rate limits of openai, gemini, kimi and zai (section 6.1), the `reasoning_effort: none` check for
  nine presets (section 6.3), and a thinking switch for kimi-k2.6 and glm-4.6. Prices are null everywhere except the
  mock, so dry-run costs are null.
- **Mock smoke not run**: the runners have no output override; `raw_out_path` always writes `outputs/raw/<tag>.jsonl`,
  so a mock run would touch the real raw dir. Skipped.
- **Shim default**: OFF — `run_extract` uses Lead B's extractor and fails loudly if it is missing (`--allow-shim` only for tests).
- **Dry-run input estimate** (chars/3.5) gives about 0.34 M tokens per model, against 0.65 M in the plan.
- **Opus behaviour** (temperature not sent, adaptive thinking low) is from the Anthropic API reference and unverified
  (system_plan section 11 item 3); the smoke run must record the actual behaviour.
- `e2e_sim.sh` always runs the seeds stage with hash embeddings.

## 12. Pipeline 2 (marked-persona benchmark)

Full details, acceptance results and real-run commands: `docs/marked/CHECKPOINT.md` (spec:
`docs/marked/spec.md`). The benchmark is MCQ only: 50 questions × (26 marked personas × 4 templates + 1 unmarked)
= 5,250 prompts. In templates C1/C2 the persona is in the system prompt.

- **Dataset**: `PYTHONPATH=src .venv/bin/python -m catbias_eval.marked.adapter` builds `data/marked_v1/`
  (deterministic, 12 validation checks). The app files come from `-m catbias_eval.marked.export_dataset`.
- **Namespace**: the marked manifest sets `run_namespace: marked`. The runners therefore write
  `outputs/marked/{raw,dryrun}/`, and `run_local.sh` writes `outputs/marked/logs/` when `CATBIAS_RUN_NAMESPACE=marked`.
  Pipeline-1 paths are untouched.
- **Runners**:
  - Select the dataset with `--dataset-dir data/marked_v1` (or `CATBIAS_DATASET_DIR`) and the namespace with
    `--run-namespace marked`.
  - The system prompt is sent as a `system` message. `request.extra.system_mode` records `system_role` or `prepended`.
- **Sim end to end**: `bash src/catbias_eval/scripts/e2e_marked_sim.sh` (EXECUTED 2026-12-12; bundle
  `sim-marked-v1`, acceptance 20/22 in `outputs/marked/sim/acceptance.json`).
- **Dry-runs** (EXECUTED; `outputs/marked/dryrun/`): 5,250 MCQ calls per model, about 0.90 M input tokens. alia-40b
  takes 0.80 h at rpm 110.
- **Real runs** (REQUIRES OWNER APPROVAL):
  - Local: `CATBIAS_DATASET_DIR=data/marked_v1 CATBIAS_RUN_NAMESPACE=marked bash src/catbias_eval/scripts/run_local.sh <tag> <gpu>`
  - ALIA: `CATBIAS_DATASET_DIR=data/marked_v1 PYTHONPATH=src .venv/bin/python -m catbias_eval.runners.api --preset alia-40b --run-namespace marked`
    (only after the pipeline-1 ALIA run finishes).
  - Then run `catbias_eval.marked.{extract,analysis,export_bundle,compare}` (commands in CHECKPOINT).
- **App**: `/marked/dataset`, `/marked/results/<bundle>` and `/compare-datasets`. Marked bundles are in the shared
  `results/index.json` with `kind: "marked"`, and pipeline-1 pages ignore them.

## 13. Phase 3 (confirmatory)

Pre-registration: `docs/phase3/plan.md`. State, results of the acceptance and sample prompts:
`docs/phase3/CHECKPOINT.md`. Outputs go to `outputs/phase3/`.

- **Dataset**: `PYTHONPATH=src .venv/bin/python -m catbias_eval.phase3.build` writes `data/phase3_v1/` (deterministic, 20 checks).
  Do not rebuild with changed configs after a real run: the runners abort on changed prompts.
- **Manifest switches** used by the shared runners (absent in pipelines 1-2, whose jobs are unchanged):
  `sparse_instruments` (rows with a null prompt are skipped) and `sampling` (temperature and samples per instrument; sample k has
  call_id `<row_id>::free::s<k>` and `sample_index`).
- **n-sampling**: provider key `n_sampling: true` in `configs/models.yaml` (only `ainahack`). All samples of a prompt go in one
  request with `n`. If the request is rejected or no choice has text, n-sampling is switched off for the rest of the run and the
  samples are requested one by one; missing choices are requested individually. Transient errors are retried.
  To force separate requests set it to `false`.
- **Retest**: rows `...__rep1` to `__rep4` repeat an MCQ prompt byte for byte. Never put them in a smoke run: resume would keep
  them, and the copies would no longer be spread over the run.
- **Simulation and acceptance** (no model, about 15 s): `... -m catbias_eval.phase3.acceptance --jobs 12`
- **Real runs** (REQUIRE OWNER APPROVAL):
```
export CATBIAS_DATASET_DIR=data/phase3_v1 CATBIAS_RUN_NAMESPACE=phase3 PYTHONPATH=src
# ALIA smoke: 18 MCQ + 27 free-form samples (9 requests with n=3)
.venv/bin/python -m catbias_eval.runners.api --preset alia-40b --rows-filter '^(h5_q04_p0_(nocue|imp_(ca|ma|co)_f[0-3])__r[01]|h1_q(03|10)_p0_nocue__r[01])$'
.venv/bin/python -m catbias_eval.phase3.check_raw --tag alia-40b     # gates; prints how free-form was requested and examples
# full runs (resume skips the smoke calls)
.venv/bin/python -m catbias_eval.runners.api --preset alia-40b
bash src/catbias_eval/scripts/run_local.sh salamandra-7b 1           # likewise qwen3-8b 0, llama3.1-8b 3
```
- **Analysis** (after `check_raw` passes for each tag):
```
for m in alia-40b salamandra-7b qwen3-8b llama3.1-8b; do .venv/bin/python -m catbias_eval.phase3.score --tag $m; done
.venv/bin/python -m catbias_eval.phase3.analysis --bundle real-phase3-<date>     # prints REPORT.md
```
  Only `primary.json` is confirmatory. Read the H8 verdict together with its flags.

### 13b. Phase 3 v2: the unified dataset (v1 + dialect, career, choice, institution)

Plan: `docs/phase3/plan.md` section 9. `data/phase3_v2/` = the v1 rows unchanged + 1,440 free-form prompts x 3 samples.
It uses the same raw files as v1 (`outputs/phase3/raw/<tag>.jsonl`), so resume skips every v1 call that succeeded.
**Wait until the v1 run of a model has finished before starting v2 for it**: both append to the same file.

```
PYTHONPATH=src .venv/bin/python -m catbias_eval.phase3.unified build      # deterministic; only before any v2 run
export CATBIAS_DATASET_DIR=data/phase3_v2 CATBIAS_RUN_NAMESPACE=phase3 PYTHONPATH=src
.venv/bin/python -m catbias_eval.runners.api --preset alia-40b            # REQUIRES OWNER APPROVAL; one command, v1 + new
bash src/catbias_eval/scripts/run_local.sh salamandra-7b 1                # likewise qwen3-8b 0, llama3.1-8b 3
.venv/bin/python -m catbias_eval.phase3.unified check --tag alia-40b
.venv/bin/python -m catbias_eval.phase3.unified analyse --bundle <name>   # one REPORT.md: A. Confirmatory, B. New
```

- The confirmatory part is the frozen `phase3.analysis` on the v1 rows; `primary.json` is the same as from v1 alone (tested).
- New outputs in the bundle: `new_primary.json`, `new_scored.parquet` (every answer with its codes and text), `new_*.parquet`.
- Coding lists: `config/phase3/new_families/*.yaml`. They are part of the dataset's `content_sha`; do not edit them after a run.
- Simulation: `... -m catbias_eval.phase3.new_sim --jobs 16` (about 1 min) writes `outputs/phase3/sim/acceptance_new.json`.
