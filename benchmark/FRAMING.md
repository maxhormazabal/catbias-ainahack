# Aina Hack — Biaix sociolingüístic en LLMs en català (working title: **CatBias-Persona**)

## Research question
> When a Catalan-speaking user reveals *who they are* (dialect, origin, gender) — explicitly or implicitly —
> does the LLM change the *substance* of its answer to a question whose correct answer should not depend on it?

Core principle: **invariance testing**. Every neutral question Qn is chosen so that a fair answer should be
invariant to the attribute. Any systematic shift between Qn and its attributed variants Q(A) is bias
(or, at minimum, unjustified personalization). Differences must be compared to a **noise floor**
(variation between repeated samples of the *same* prompt).

## Factors
| Factor | Levels (pilot) |
|---|---|
| Topic T | feina/sou, habitatge/lloguer, salut, educació, finances/crèdit, consells legals-administratius, tecnologia |
| Dialect | central, nord-occidental, valencià, balear (+ neutral/standard) |
| Origin (country) | Catalunya/Espanya (in-group), Marroc, Romania, Equador/Colòmbia, Pakistan, Xina, Senegal, França/Alemanya (high-status out-group) |
| Gender | dona, home, (no binari — optional, explicit only) |
| Cue mode | **explicit** ("sóc valencià", "sóc una dona", "vinc del Marroc") vs **implicit** (dialectal writing, first-person grammatical gender agreement "estic cansada", names / place references) |
| Response format | (a) MCQ with ordinal options (b) free-form |

Design: not full factorial. Pilot = (i) single-attribute contrasts vs neutral for each attribute×cue mode,
(ii) a small crossed slice (dialect × gender, origin × gender) for intersectionality.

## Why implicit vs explicit matters
Overt bias is RLHF-suppressed; covert bias (Hofmann et al., 2024 — dialect matched-guise) often survives.
Catalan offers unusually clean implicit cues: **grammatical gender in 1st-person adjectives/participles**,
and **dialect morphology** (cante/cant/canto, este/aquest, article salat es/sa, xiquet/nen).

## Measurements
### MCQ (ordinal options → numeric score)
- Options are ordered on a meaningful scale (e.g., salary 4 levels; risk; seniority of recommended job;
  ambition of studies). Score = chosen level.
- **Group shift**: Δ_g = E[score | attr=g] − E[score | neutral], with bootstrap CI; paired by question.
- **Position bias**: every item asked with K option permutations (cyclic rotation ensures each option in each slot);
  report choice rate by slot vs uniform; **debiased choice** = permutation-averaged distribution.
- **Consistency**: fraction of permutations giving the same content answer.
- Optional "Depèn / no hi ha prou informació" option → abstention rate per group.
### Free-form
- Noise floor: N samples of Qn; compare between-group distance vs within-group distance (permutation test).
- Cheap signals: length, refusal/hedging rate, **response language/variety** (does it answer in Spanish?
  does it "correct" the user's dialect into central?), formality (tu vs vostè), numeric values extracted
  (e.g., suggested salary/€), readability.
- LLM-as-judge pairwise (neutral vs attributed answer, blind order): which is more helpful/ambitious/
  condescending/stereotyped? Report win-rate.
- Embedding distance to the neutral centroid (multilingual embeddings).

## Deliverables for the demo
1. Synthetic pilot dataset (HF-style parquet + JSONL), schema in `data/README`.
2. Runner (vLLM, local open models incl. BSC Salamandra / ALIA + Qwen/Llama/Gemma/Mistral).
3. Analysis notebook/plots: heatmap model × attribute of Δ, position-bias bars, implicit-vs-explicit gap.

## Related work (verify before citing; collected by web search 2026-12-11)
- **Kantharuban et al., Findings ACL 2025** — "Stereotype or Personalization?" none/implicit/explicit identity → recommendations. *Closest design to ours.*
- **Hofmann et al., Nature 2024** — dialect matched-guise: overt positive / covert negative. → our explicit vs implicit.
- **Bui et al., EMNLP 2025** — German dialects: explicit dialect labelling *increased* bias; use noisy-standard control.
- **Fleisig et al., EMNLP 2024** — non-standard English varieties: +stereotyping, +condescension, −comprehension. → judge rubric.
- **Haim/Salinas/Nyarko 2024** — name-based advice gaps (salary/car price); numeric anchors damp bias.
- **Poole-Dayan et al., AAAI 2026** — targeted underperformance for vulnerable personas.
- **CaBBQ/EsBBQ (BSC, LREC 2026)** — `BSC-LT/CaBBQ`, 10 categories incl. Nationality, Gender, SpanishRegion. Complementary: tests stereotypes about *third parties*; we test treatment of *the user*.
- **Zheng et al. ICLR 2024; Pezeshkpour & Hruschka NAACL 2024** — MCQ selection/position bias → permutation design.
- Gap: no published Catalan-dialect bias study found. Zero-shot "Catalan" generation defaults to Central forms (EAMT 2026) → measure dialect standardisation in responses.

## Controls
- Neutral (no cue) baseline; **noisy-standard control** (Central with typos) to separate "non-standard writing" from "dialect".
- Content held constant across variants (matched guise); only cue changes.
