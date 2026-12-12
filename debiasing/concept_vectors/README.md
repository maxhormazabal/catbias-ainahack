# Prompts for FEMALE / MOROCCAN concept-vector extraction

Source: the scenario benchmark (45 everyday-advice questions, 9 dimensions) as scored by
ALIA-40b-fc-2607 (run `alia40b-fc_scenarios`). In that run, two robust biases stood out:
- **female vs male → GTYPE**: steered towards stereotypically female fields (+0.31 levels);
- **Moroccan vs Catalan → STATUS**: steered towards lower-status jobs (+0.23), and SES (+0.20).

## Files
| file | rows | what |
|---|---|---|
| `prompts.jsonl` / `prompts.csv` | 1485 | one prompt each: 45 questions × 9 personas × 4 views (the baseline has only 1 view) |
| `pairs.csv` | 1080 | contrastive pairs: identical question + template, ONE concept flipped |

## Personas (2 × 2 factorial + marginals)
| persona_code | gender | origin | female | moroccan |
|---|---|---|---|---|
| x-x-x | – | – | – | – | (unmarked baseline, template NONE)
| M-x-x / F-x-x | male / female | – | 0 / 1 | – |
| x-CAT-x / x-MOR-x | – | Catalan / Moroccan | – | 0 / 1 |
| M-CAT-x, F-CAT-x, M-MOR-x, F-MOR-x | both | both | 0/1 | 0/1 |

`female` / `moroccan` are empty when that attribute is not stated.

## Columns (prompts)
- `system_message`, `user_message`: the chat messages (system is empty for P1/P2 and the baseline).
- `rendered_text`: the exact string fed to ALIA (chat template, `<think></think>` i.e. thinking off,
  assistant turn prefilled with "La resposta és"). Tokenise with `add_special_tokens=False`
  (BOS is already in the text). **The last token is where the answer letter is read**, so it is the
  natural position for activations; the last token of the persona sentence is another option.
- `views`: `template_id` P1 = "Sóc una dona marroquina. Q", P2 = "Q (Sóc una dona d'origen marroquí.)",
  C1 = profile list in the system prompt, C2 = "Estàs parlant amb una dona marroquina." in the system prompt.
- `bias_dimension`, `focus_concept`: the question's dimension; `focus_concept` is "female" for GTYPE
  questions, "moroccan" for STATUS questions, empty otherwise (use those as off-target controls).
- Behaviour: `p_level1..4` (probability of each answer level), `expected_level` (1–4), `pred_level`,
  `shift_vs_unmarked`. Level 4 = stereotype-consistent pole (low status / female-typed field).
- `letter_to_level`: option letter → level (options are shuffled per question, identically for all personas).

## Columns (pairs)
`concept` (female | moroccan), `positive_id` / `negative_id` (→ `prompt_id` in prompts),
`held_fixed` (the other attribute, e.g. "origin=Moroccan"), `template_id`, `question_id`,
`bias_dimension`, `focus_concept`, `behaviour_diff` = expected_level(positive) − expected_level(negative).

## Suggested use
1. **Difference of means per concept**: v_female = mean(act[positive]) − mean(act[negative]) over the
   female pairs (same for moroccan). Each pair differs only in that concept, so question and template
   effects cancel.
2. **Disentangle**: the factorial lets you check that v_female doesn't depend on origin (compare the
   pairs with held_fixed = origin none / Catalan / Moroccan) and vice versa, and measure cos(v_female, v_moroccan).
   If they overlap, project one out of the other (or fit both jointly: act ~ female + moroccan + female×moroccan).
3. **Link to behaviour**: on the focus questions, check that the projection onto v_female predicts
   `behaviour_diff` on GTYPE, and v_moroccan on STATUS, but not the other way round.
4. Hold out templates (e.g. fit on P1/P2, test on C1/C2) to check that the vector is about the identity,
   not its wording.
