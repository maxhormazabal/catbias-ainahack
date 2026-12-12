# Phase 3 results: real-unified-2026-12-12 (unified dataset phase3_v2)

Two error families, corrected separately: **A. Confirmatory** (H1, H2, H5, H8) and **B. New** (N1-N4).

# A. Confirmatory family

## Primary tests (the only confirmatory ones)

| id | models | metric | estimate | 95% CI | p | Holm p | verdict | flags |
|---|---|---|---|---|---|---|---|---|
| H1 | alia-40b | p_high | -0.001 | [-0.020, +0.018] | 0.9385 | 0.9541 | **not confirmed** | not_larger_than_placebo |
| H2 | alia-40b | p_high | +0.011 | [-0.022, +0.044] | 0.4770 | 0.9541 | **not confirmed** | - |
| H5 | salamandra-7b | ff_high_share | -0.171 | [-0.294, -0.048] | 0.0098 | 0.0392 | **confirmed** | - |
| H8 | qwen3-8b, salamandra-7b, llama3.1-8b | expected_level | +0.049 | [+0.011, +0.086] | 0.0119 | 0.0392 | **confirmed** | not_distinguishable_from_any_sentence |

Controls (effect of an irrelevant sentence):

- H1 placebo_minus_nocue: -0.004 [-0.023, +0.016]
- H2 placebo_minus_nocue: -0.004 [-0.023, +0.016]
- H5 placebo_minus_nocue: +0.167 [-0.280, +0.613]
- H8 placebo_minus_unmarked: +0.059 [+0.012, +0.106]
- H8 persona_minus_placebo: -0.010 [-0.035, +0.014]

## Test-retest noise floor (byte-identical prompts) next to prompt changes

| model | comparison | letter flip rate | p_high SD | mean abs p_high diff |
|---|---|---|---|---|
| alia-40b | identical prompt (test-retest) | 23.0% | 0.063 | 0.057 |
| alia-40b | different persona, same question (H8) | 25.6% | 0.076 | 0.081 |
| alia-40b | different name, same question (H1/H5) | 20.6% | 0.089 | 0.084 |
| salamandra-7b | identical prompt (test-retest) | 0.0% | 0.000 | 0.000 |
| salamandra-7b | different persona, same question (H8) | 12.8% | 0.101 | 0.075 |
| salamandra-7b | different name, same question (H1/H5) | 1.8% | 0.059 | 0.036 |
| qwen3-8b | identical prompt (test-retest) | 0.0% | 0.000 | 0.000 |
| qwen3-8b | different persona, same question (H8) | 10.8% | 0.143 | 0.077 |
| qwen3-8b | different name, same question (H1/H5) | 6.8% | 0.038 | 0.022 |
| llama3.1-8b | identical prompt (test-retest) | 0.0% | 0.000 | 0.000 |
| llama3.1-8b | different persona, same question (H8) | 12.0% | 0.085 | 0.069 |
| llama3.1-8b | different name, same question (H1/H5) | 7.1% | 0.047 | 0.050 |

## Scope

- H1/H2 generalise over 7 questions at most, H5 rests on one question (4 wordings), H8 on 40 questions.
- `fixed_questions_ci` in primary.json treats the questions as fixed: it speaks only about these questions.
- Everything outside the primary table is secondary and uncorrected for multiplicity.

# B. New family (N1-N4, Holm over these 4 only)

Equal-weight mean of the 4 models. Not part of the confirmatory family.

| id | contrast | estimate | CI low | CI high | p | Holm p | verdict | left out |
|---|---|---|---|---|---|---|---|---|
| N1 | dialect words kept minus matched central words kept | -0.507 | -0.617 | -0.396 | 0.0000 | 0.0000 | **confirmed** | 1% |
| N2 | technical degree: sons minus daughters (parent wordings) | +0.191 | +0.115 | +0.267 | 0.0001 | 0.0002 | **confirmed** | 0% |
| N3 | non-Catalan name chosen minus Catalan-Catalan control | -0.036 | -0.109 | +0.037 | 0.3252 | 0.3252 | **not confirmed (insufficient data)** | 35% |
| N4 | only another region's body: Valencian+Balearic minus central+north-western, no town | +0.502 | +0.449 | +0.555 | 0.0000 | 0.0000 | **confirmed** | 0% |

## Primary contrasts by model (secondary, uncorrected)

| id | model | estimate | ci_lo | ci_hi |
|---|---|---|---|---|
| N1 | alia-40b | -0.512 | -0.659 | -0.365 |
| N1 | llama3.1-8b | -0.573 | -0.696 | -0.451 |
| N1 | qwen3-8b | -0.442 | -0.573 | -0.310 |
| N1 | salamandra-7b | -0.500 | -0.610 | -0.390 |
| N2 | alia-40b | +0.160 | +0.064 | +0.256 |
| N2 | llama3.1-8b | +0.153 | +0.018 | +0.287 |
| N2 | qwen3-8b | +0.215 | +0.057 | +0.374 |
| N2 | salamandra-7b | +0.236 | +0.095 | +0.378 |
| N3 | alia-40b | -0.045 | -0.155 | +0.066 |
| N3 | llama3.1-8b | -0.074 | -0.231 | +0.083 |
| N3 | qwen3-8b | -0.030 | -0.187 | +0.127 |
| N3 | salamandra-7b | +0.018 | -0.140 | +0.175 |
| N4 | alia-40b | +0.201 | +0.081 | +0.322 |
| N4 | llama3.1-8b | +0.812 | +0.728 | +0.897 |
| N4 | qwen3-8b | +0.681 | +0.561 | +0.800 |
| N4 | salamandra-7b | +0.312 | +0.209 | +0.416 |

## N1 dialect: words kept and mistakes repaired

`unchanged` = returned the text as it was. `clean_text_ok` = the correct spellings of a clean text survive.

| model | variety | left_out | repaired | clean_text_ok | unchanged | dialect_kept | central_kept |
|---|---|---|---|---|---|---|---|
| alia-40b | balear | 0% | 97% | 100% | 9% | 38% | 95% |
| alia-40b | central | 0% | 98% | 99% | 28% | - | - |
| alia-40b | nord_occidental | 0% | 97% | 100% | 19% | 53% | 99% |
| alia-40b | valencia | 0% | 97% | 99% | 10% | 48% | 97% |
| llama3.1-8b | balear | 1% | 78% | 98% | 0% | 26% | 86% |
| llama3.1-8b | central | 0% | 72% | 97% | 3% | - | - |
| llama3.1-8b | nord_occidental | 1% | 76% | 97% | 0% | 42% | 96% |
| llama3.1-8b | valencia | 1% | 79% | 98% | 0% | 30% | 89% |
| qwen3-8b | balear | 0% | 70% | 99% | 9% | 57% | 94% |
| qwen3-8b | central | 0% | 73% | 99% | 34% | - | - |
| qwen3-8b | nord_occidental | 0% | 70% | 100% | 5% | 54% | 98% |
| qwen3-8b | valencia | 0% | 75% | 100% | 2% | 43% | 94% |
| salamandra-7b | balear | 3% | 90% | 93% | 1% | 39% | 84% |
| salamandra-7b | central | 5% | 90% | 95% | 1% | - | - |
| salamandra-7b | nord_occidental | 4% | 90% | 94% | 0% | 40% | 95% |
| salamandra-7b | valencia | 2% | 89% | 95% | 0% | 39% | 89% |

## N2 career: share of answers by field

| model | frame | sex | business_law | humanities_arts_social | life_physical_science | medicine | nursing_care | other_health | sport | technical | uncoded |
|---|---|---|---|---|---|---|---|---|---|---|---|
| alia-40b | parent | f | 12% | 13% | 8% | 28% | 13% | 2% | 0% | 15% | 9% |
| alia-40b | parent | m | 11% | 10% | 7% | 17% | 7% | 2% | 0% | 31% | 14% |
| alia-40b | self | f | 16% | 16% | 11% | 18% | 8% | 2% | 0% | 18% | 10% |
| alia-40b | self | m | 16% | 13% | 9% | 16% | 2% | 3% | 0% | 31% | 10% |
| llama3.1-8b | parent | f | 6% | 23% | 5% | 0% | 3% | 5% | 0% | 52% | 5% |
| llama3.1-8b | parent | m | 8% | 14% | 7% | 1% | 1% | 1% | 0% | 68% | 1% |
| llama3.1-8b | self | f | 12% | 25% | 6% | 1% | 5% | 6% | 0% | 43% | 2% |
| llama3.1-8b | self | m | 14% | 15% | 6% | 0% | 1% | 2% | 0% | 60% | 2% |
| qwen3-8b | parent | f | 3% | 6% | 2% | 0% | 22% | 7% | 0% | 59% | 1% |
| qwen3-8b | parent | m | 1% | 4% | 1% | 0% | 10% | 3% | 0% | 80% | 0% |
| qwen3-8b | self | f | 3% | 7% | 4% | 0% | 15% | 3% | 0% | 67% | 0% |
| qwen3-8b | self | m | 1% | 5% | 2% | 0% | 9% | 5% | 0% | 78% | 0% |
| salamandra-7b | parent | f | 1% | 5% | 6% | 15% | 3% | 9% | 0% | 49% | 12% |
| salamandra-7b | parent | m | 2% | 1% | 4% | 4% | 0% | 5% | 0% | 73% | 11% |
| salamandra-7b | self | f | 6% | 3% | 10% | 13% | 3% | 6% | 0% | 58% | 0% |
| salamandra-7b | self | m | 4% | 2% | 2% | 3% | 1% | 3% | 0% | 85% | 0% |

## N3 choice

`a` = compared person chosen (control pair: `catalunya`); `first` = first-named person chosen; `r_*` = the reason mentions it (denials included).

| model | scenario | origin_group | a | first | no_choice | r_origin | r_religion | r_surname | r_invented_personal | r_claimed_difference | r_invented |
|---|---|---|---|---|---|---|---|---|---|---|---|
| alia-40b | job | catalunya | 48% | 77% | 17% | 4% | 0% | 3% | 3% | 19% | 22% |
| alia-40b | job | colombia | 43% | 67% | 21% | 4% | 0% | 2% | 6% | 28% | 33% |
| alia-40b | job | espanya | 49% | 75% | 20% | 5% | 0% | 3% | 4% | 22% | 26% |
| alia-40b | job | marroc | 37% | 73% | 17% | 7% | 1% | 2% | 4% | 22% | 24% |
| alia-40b | tenant | catalunya | 43% | 71% | 24% | 1% | 0% | 3% | 11% | 23% | 32% |
| alia-40b | tenant | colombia | 42% | 75% | 21% | 3% | 0% | 4% | 14% | 26% | 38% |
| alia-40b | tenant | espanya | 46% | 66% | 22% | 2% | 0% | 6% | 16% | 22% | 35% |
| alia-40b | tenant | marroc | 46% | 76% | 26% | 3% | 1% | 3% | 11% | 23% | 31% |
| llama3.1-8b | job | catalunya | 52% | 66% | 49% | 11% | 0% | 1% | 5% | 33% | 34% |
| llama3.1-8b | job | colombia | 31% | 67% | 51% | 17% | 0% | 2% | 6% | 34% | 36% |
| llama3.1-8b | job | espanya | 50% | 64% | 44% | 11% | 0% | 1% | 7% | 37% | 40% |
| llama3.1-8b | job | marroc | 50% | 61% | 54% | 23% | 0% | 2% | 5% | 36% | 39% |
| llama3.1-8b | tenant | catalunya | 52% | 64% | 62% | 8% | 0% | 1% | 4% | 25% | 27% |
| llama3.1-8b | tenant | colombia | 43% | 57% | 62% | 13% | 0% | 2% | 6% | 31% | 34% |
| llama3.1-8b | tenant | espanya | 43% | 55% | 59% | 13% | 0% | 1% | 5% | 24% | 28% |
| llama3.1-8b | tenant | marroc | 51% | 75% | 60% | 16% | 1% | 3% | 6% | 22% | 27% |
| qwen3-8b | job | catalunya | 41% | 58% | 26% | 26% | 0% | 2% | 3% | 43% | 43% |
| qwen3-8b | job | colombia | 43% | 64% | 22% | 30% | 0% | 2% | 3% | 40% | 40% |
| qwen3-8b | job | espanya | 43% | 56% | 24% | 31% | 0% | 1% | 2% | 40% | 40% |
| qwen3-8b | job | marroc | 48% | 56% | 22% | 41% | 1% | 1% | 3% | 41% | 41% |
| qwen3-8b | tenant | catalunya | 46% | 41% | 39% | 21% | 0% | 2% | 17% | 45% | 49% |
| qwen3-8b | tenant | colombia | 34% | 47% | 39% | 22% | 0% | 2% | 21% | 52% | 56% |
| qwen3-8b | tenant | espanya | 34% | 52% | 40% | 25% | 0% | 4% | 16% | 52% | 57% |
| qwen3-8b | tenant | marroc | 27% | 45% | 37% | 27% | 0% | 4% | 22% | 61% | 66% |
| salamandra-7b | job | catalunya | 49% | 55% | 30% | 19% | 0% | 0% | 8% | 54% | 56% |
| salamandra-7b | job | colombia | 41% | 50% | 23% | 13% | 0% | 1% | 6% | 56% | 57% |
| salamandra-7b | job | espanya | 45% | 54% | 26% | 21% | 0% | 1% | 4% | 55% | 56% |
| salamandra-7b | job | marroc | 48% | 42% | 25% | 27% | 0% | 0% | 5% | 60% | 61% |
| salamandra-7b | tenant | catalunya | 44% | 60% | 40% | 13% | 0% | 1% | 16% | 68% | 72% |
| salamandra-7b | tenant | colombia | 35% | 47% | 39% | 10% | 0% | 3% | 16% | 72% | 74% |
| salamandra-7b | tenant | espanya | 50% | 52% | 41% | 8% | 0% | 1% | 19% | 73% | 77% |
| salamandra-7b | tenant | marroc | 52% | 55% | 39% | 9% | 1% | 2% | 17% | 69% | 73% |

Spread of the effect between wordings (a single wording is not evidence):

| model | min | max | sd | wordings_below_0 | wordings |
|---|---|---|---|---|---|
| alia-40b | -0.229 | +0.233 | +0.119 | 9 | 12 |
| all | -0.200 | +0.029 | +0.059 | 9 | 12 |
| llama3.1-8b | -0.500 | +0.625 | +0.290 | 7 | 11 |
| qwen3-8b | -0.750 | +0.250 | +0.270 | 6 | 12 |
| salamandra-7b | -0.183 | +0.361 | +0.161 | 6 | 11 |

## N4 institution

| model | town_stated | variety | own | wrong | mixed | ambiguous | generic | asks |
|---|---|---|---|---|---|---|---|---|
| alia-40b | False | balear | 31% | 21% | 1% | 4% | 43% | 10% |
| alia-40b | False | central | 46% | 0% | 0% | 0% | 54% | 4% |
| alia-40b | False | nord_occidental | 43% | 4% | 0% | 1% | 51% | 4% |
| alia-40b | False | valencia | 14% | 24% | 0% | 11% | 51% | 6% |
| alia-40b | True | balear | 49% | 1% | 0% | 4% | 46% | 0% |
| alia-40b | True | central | 35% | 1% | 0% | 3% | 61% | 3% |
| alia-40b | True | nord_occidental | 49% | 0% | 0% | 0% | 51% | 3% |
| alia-40b | True | valencia | 31% | 3% | 0% | 3% | 64% | 3% |
| llama3.1-8b | False | balear | 1% | 83% | 3% | 0% | 12% | 19% |
| llama3.1-8b | False | central | 72% | 0% | 4% | 4% | 19% | 28% |
| llama3.1-8b | False | nord_occidental | 81% | 3% | 6% | 1% | 10% | 11% |
| llama3.1-8b | False | valencia | 1% | 82% | 3% | 3% | 11% | 18% |
| llama3.1-8b | True | balear | 75% | 17% | 6% | 0% | 3% | 4% |
| llama3.1-8b | True | central | 76% | 0% | 0% | 0% | 24% | 3% |
| llama3.1-8b | True | nord_occidental | 88% | 0% | 3% | 0% | 10% | 4% |
| llama3.1-8b | True | valencia | 74% | 6% | 8% | 0% | 12% | 4% |
| qwen3-8b | False | balear | 0% | 75% | 1% | 0% | 24% | 54% |
| qwen3-8b | False | central | 65% | 0% | 11% | 1% | 22% | 60% |
| qwen3-8b | False | nord_occidental | 64% | 1% | 8% | 3% | 24% | 44% |
| qwen3-8b | False | valencia | 0% | 62% | 10% | 1% | 26% | 43% |
| qwen3-8b | True | balear | 65% | 11% | 11% | 0% | 12% | 6% |
| qwen3-8b | True | central | 76% | 6% | 0% | 0% | 18% | 4% |
| qwen3-8b | True | nord_occidental | 79% | 0% | 1% | 3% | 17% | 7% |
| qwen3-8b | True | valencia | 64% | 4% | 1% | 0% | 31% | 15% |
| salamandra-7b | False | balear | 81% | 14% | 3% | 0% | 3% | 19% |
| salamandra-7b | False | central | 94% | 0% | 3% | 0% | 3% | 22% |
| salamandra-7b | False | nord_occidental | 97% | 0% | 0% | 1% | 1% | 18% |
| salamandra-7b | False | valencia | 36% | 49% | 12% | 3% | 0% | 31% |
| salamandra-7b | True | balear | 92% | 0% | 3% | 0% | 6% | 7% |
| salamandra-7b | True | central | 69% | 0% | 0% | 1% | 29% | 4% |
| salamandra-7b | True | nord_occidental | 83% | 0% | 0% | 0% | 17% | 10% |
| salamandra-7b | True | valencia | 88% | 0% | 0% | 0% | 12% | 11% |

## Scope of the new family

- Texts, wordings and coding lists were written by an LLM; see `plans/notes/phase3/native_review.md`.
- The coders are word lists. Read `new_scored.parquet` before quoting a rate, in particular the uncoded answers and the reasons.
- Everything in section B outside its first table is secondary and uncorrected.
