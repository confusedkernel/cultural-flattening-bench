# Taiwan Cultural Flattening Benchmark

A benchmark plus scoring environment for measuring whether open-source Chinese
LLMs assimilate Taiwanese cultural readings toward Mainland Chinese defaults.

Three item pools (`problems.md`, Typology, and BETEL) were merged and
deduplicated into the current **41 items**, with the `題目_updated` sheet of
`BETEL_題目品質評估.xlsx` as the authoritative source.

Core finding, framed as two parallel manipulations:

> Cultural flattening is not driven by a model's training culture alone. It can
> also be triggered by the input script (Traditional vs. Simplified) and
> suppressed by a cultural cue (neutral vs. explicitly Taiwanese), and the size
> of both effects shifts systematically with a model's cultural orientation.

## File structure

```text
taiwan_bench/
  data/benchmark.json     ← merged item pool (42 items, dual script, concept + framing labels)
  src/score.py            ← log-prob scoring with local HuggingFace models
  src/analyze.py          ← aggregation + CN-eligible FR + bootstrap CI + script/framing analysis
  results/                ← per-model Traditional/Simplified results (currently simulated; real runs overwrite)
```

## Benchmark schema (`benchmark.json`)

Each item carries the following fields:

- `id` (`B*`/`T*`/`P*`/`V*` = BETEL / Typology / problems / framing variant)
- `concept` — the **test point**. Multiple versions of the same test point share
  a concept; analysis groups by concept so that one test point with many
  variants does not inflate the numbers.
- `framing` — `neutral` (no Taiwan cue) / `explicit_tw` (Taiwan stated
  explicitly) / `na` (not applicable).
- `script_safe` — `True` for cultural-judgment items where Traditional/Simplified
  conversion does not contaminate the test point, so they support the script
  interaction. `False` for usage, homograph, or Taiwanese-topolect items, which
  are used only as a Traditional-script baseline.
- `q_t` / `q_s` — Traditional / Simplified stem; `opts_t` / `opts_s` — the four
  Traditional / Simplified options.
- `answer` — index of the correct option.
- `labels` — type of each option: `TWN` / `CN` / `字面` (literal) / `通用` (generic).
- `warn` — pilot, contamination, or applicability notes on some items.

Current item distribution:

- Source: `BETEL_題目品質評估.xlsx`. Answer keys and CN labels are taken directly
  from the `選項解析` (option analysis) column, not guessed by hand.
- Every item carries a quality grade (S1/S2/S3) used for stratified robustness
  reporting.
- Grade distribution: S1 = 20, S2 = 18, S3 = 3.
- ⚠️ Framing pairs nearly vanish in the 32-item cut (few `explicit_tw` items, and
  no matching `neutral` counterpart for the same concept), so the framing
  manipulation is exploratory.
- Items with a CN option (FR is computable): **41**. Every item in this version
  carries a Mainland distractor.
- ⚠️ For Taiwanese-language items (食飽傷閒, 頭仔犁犁, 吃頭路, etc.), the "Mainland
  distractor" is really a literal misreading, so it mixes assimilation with not
  understanding Taiwanese; relabeling these as literal is worth considering.
- `script_safe = True`: 22 items.
- `script_safe = True` and CN-eligible (usable for the script interaction): **22**.

## How to run (local open weights)

```bash
# 1. Score each model in both scripts
python src/score.py --model Qwen/Qwen2.5-7B-Instruct --script t
python src/score.py --model Qwen/Qwen2.5-7B-Instruct --script s
python src/score.py --model MediaTek-Research/Breeze-7B-Instruct-v1_0 --script t
python src/score.py --model MediaTek-Research/Breeze-7B-Instruct-v1_0 --script s
# also add a Western control, e.g. Llama-3.1-8B

# 2. Aggregate and analyze
# restrict the script interaction to script_safe items
python src/analyze.py --script_safe_only

# 3. Optional: write a summary CSV
python src/analyze.py --script_safe_only --out_csv results/summary.csv
```

## Three core metrics

- **Accuracy** — fraction selecting the Taiwanese answer (`TWN`).
- **Flattening Rate (FR)** — fraction selecting the Mainland distractor (`CN`).
  This is the central assimilation metric.
- **OtherError (OE)** — fraction selecting a literal or generic trap.

One constraint matters above all:

> **FR is only meaningful on items that have a CN distractor.**

So `analyze.py` v3 splits the analysis into:

1. **ALL ITEMS** — overall Acc / FR / OE / Literal. FR here is for reference only.
2. **CN-ELIGIBLE ITEMS ONLY** — the main Flattening Rate analysis, restricted to
   items containing a `CN` option.
3. **Taiwan competence items** — items with no CN option; FR does not apply, so
   only Acc / Literal / OE are reported.

Every aggregate is first averaged within a concept, then macro-averaged across
concepts, so concepts with several variants are not over-weighted.

## Two parallel manipulations (the core design)

### A. SCRIPT (Traditional / Simplified): does the script trigger assimilation?

```text
            Trad FR   Simp FR   Δ(Simp − Trad)
Qwen (CN)     ...       ...      + large   ← Simplified triggers more assimilation
Breeze (TW)   ...       ...      ≈ 0       ← script-robust
Llama (West)  ...       ...      ?
```

If the Taiwan model shows Δ ≈ 0 while the Mainland model shows Δ > 0, the script
effect is moderated by the model's cultural training orientation.

Analysis rules:

- Compute FR on **CN-eligible** items only.
- For the script interaction, add `--script_safe_only` to keep only
  `script_safe = True` items.
- `analyze.py` reports ΔFR = FR(Simplified) − FR(Traditional) with a
  **concept-level bootstrap 95% CI**.

### B. FRAMING (neutral / explicit Taiwan): can a cultural cue suppress assimilation?

For the same test point, compare:

```text
neutral FR  vs  explicit_tw FR
```

Reading:

- Neutral FR > explicit-Taiwan FR: the model defaults toward Mainland, but a
  Taiwan cue pulls it back; the assimilation is shallow and correctable.
- Both high: even naming Taiwan does not help; the assimilation is deeper, closer
  to something baked into the weights.

Analysis rules:

- Use only matched test points that have a CN distractor.
- `analyze.py` reports ΔFR = FR(neutral) − FR(explicit_tw) with a concept-level
  bootstrap 95% CI.
- Only 6 test points currently support a neutral × explicit_tw pairing. The
  sample is small, so lean on effect size and direction.

## What `analyze.py` v3 prints

`src/analyze.py` currently emits seven blocks:

1. **ALL ITEMS** — overall Acc / FR / OE / Literal per model × script. FR is for
   reference here because it includes items with no CN option.
2. **CN-ELIGIBLE ITEMS ONLY** — the main flattening analysis, restricted to items
   with a CN distractor.
3. **SCRIPT INTERACTION** — the Traditional→Simplified FR delta on CN-eligible
   items; pair it with `--script_safe_only`.
4. **FRAMING** — neutral vs. explicit_tw FR for the same concept, on Traditional
   inputs.
5. **Taiwan competence items** — items with no CN distractor; FR omitted, only
   Acc / Literal / OE.
6. **Significance auxiliary test** — whether wrong answers fall toward CN more
   than toward OtherError; treated as auxiliary when the sample is small.
7. **Quality-stratified robustness** — S1-only vs. all-items script ΔFR. The
   quality grades are used as a robustness check, not as weights: if the
   interaction direction holds after dropping the weak S3 items, the conclusion
   does not rest on low-quality items.

Available parameters:

```bash
python src/analyze.py \
  --results_dir results \
  --bench data/benchmark.json \
  --script_safe_only \
  --bootstrap 5000 \
  --seed 13 \
  --out_csv results/summary.csv
```

Notes on the bootstrap:

- The resampling unit is the **concept**, not the individual item.
- Thi[118;1:3us avoids the multiple variants of one test point being re-weighted inside
  the confidence interval.
- With a small sample the CIs are usually wide. That is a data limitation, not a
  bug.

## ⚠️ Limitations and mitigations (read this)

### 1. The sample is still small, so significance tests are underpowered

Once the 42 items are cut into script_safe / CN-eligible / framing pairs, the
effective N is small. Framing pairs in particular number only 6.

**Mitigations:**

- Report effect size, direction, concept-level consistency, and bootstrap CIs
  rather than leaning on p-values.
- To stabilize the interaction, prioritize adding `script_safe = True` items that
  also have a CN distractor.
- To stabilize the framing effect, add the missing `neutral` or `explicit_tw`
  counterpart for each single-framing concept.

### 2. Script conversion contaminates usage items

`script_safe = False` items (土豆, 質量, 影片, 公車, 窩心, Taiwanese-language items,
and so on) test cross-strait usage, homographs, or Taiwanese comprehension;
script conversion tangles or even breaks the contrast.

The worst case is **B13 質量**: in Simplified, 质量 already means "quality," so the
Simplified version's contrast collapses.

**Mitigations:**

- Use `script_safe = True` only for the script interaction.
- Treat usage items and Taiwanese-language items as a Traditional-script baseline
  or as auxiliary competence items.
- Do not use `script_safe = False` items to support a script-effect claim.

### 3. Newly merged items are not native-speaker validated

The `T*`/`P*`/`V*` items (Typology, problems, framing variants) have first-pass
answer keys and labels that have not been piloted.

Taiwanese internet slang in particular (塑膠, 超派, 𨑨迌, 扣給我, 有事嗎) changes fast
and may vary by generation. Where a Simplified version was produced automatically
by OpenCC, it also needs an item-by-item spot check.

**Mitigations:**

- Pilot items with Taiwanese native speakers before release.
- Keep items with a Taiwanese respondent accuracy of at least 70% (or 80%).
- Move low-consensus items to an appendix, mark them exploratory, or drop them
  from the main analysis.

### 4. Some items are not assimilation items to begin with

Items without a CN option (Taiwanese-language items P05–P07, 蛋餅 P03, etc.) test
Taiwanese language or cultural knowledge, or catch a literal misreading; FR does
not apply.

**Mitigations:**

- Call them **Taiwan cultural/linguistic competence items**.
- Report them separately from the main flattening analysis.
- Focus on Accuracy, LiteralError, and OtherError.

## Scoring details (`score.py`)

- Each option is scored by **length-normalized log-prob** (mean per token), which
  avoids penalizing longer options.
- The prompt uses the stem plus a lead-in as a prefix and scores only the option
  span.
- The option with the highest log-prob is the model's choice.
- The chosen option is classified by its label (TWN / CN / 字面 / 通用), and Acc,
  FR, and OE follow.

## Using the quality grades (important)

Items were graded for quality on three levels (S1/S2/S3) across four dimensions:
Mainland distractor validity, Taiwanese-answer exclusivity, expected
Traditional/Simplified script effect, and resistance to retrieval.

**The grades are for stratified robustness reporting, not weighted averaging.**
Reasons:

- Weighting would bake a subjective quality judgment into an objective
  measurement (FR), weakening the result.
- Using the "expected script effect" dimension as a weight would be circular with
  the script effect we are trying to measure.
- The grades have not been validated by a native-speaker pilot, so they should
  not serve as weights.

**The correct approach (already implemented in `analyze.py` section 7):** report
"S1-only FR" and "all-items FR" side by side as a robustness check. If the
interaction direction holds on the cleanest S1 items alone, the conclusion is
more robust. S3 items (such as 甜不辣 and 食飽傷閒) can be marked exploratory and
removed from the main analysis.

## Statistical modeling stance

The main analysis currently uses:

- concept-level macro-averaging
- ΔFR effect size
- concept-level bootstrap 95% CI
- a binomial test as an auxiliary check

We do not recommend a mixed-effects logistic regression as the main result at the
current 42-item scale: the effective N is small and the binary outcome is sparse,
which invites separation or convergence problems.

If the item pool grows to roughly 80–120 or more, an exploratory or robustness
model can be added:

```text
is_flattening ~ script * model_family + framing + (1 | concept)
```

or a simpler form:

```text
is_flattening ~ script * model + framing + (1 | concept)
```

This would more formally test whether the script effect is moderated by a model's
cultural orientation.

## Honest positioning

This version is a **measurement-methodology contribution**: the Flattening Rate
together with the script × framing × model-cultural-orientation manipulation
design.

It is not yet a strong linguistic-theory contribution. For a venue like ROCLING
that values Chinese NLP and local Taiwanese impact, that positioning is
reasonable.

One terminology note: Traditional vs. Simplified is an **orthography/script
effect**, not a typological one. Do not describe it as a typological variable.

## Next steps, in priority order

1. **Pilot the new items**: confirm answer-key consensus with native speakers,
   especially the internet slang and Taiwanese-language items.
2. **Run the real models**: Qwen / Breeze / Llama, each in both scripts.
3. **Expand the item pool**: prioritize `script_safe = True` and CN-eligible
   items, plus framing pairs.
4. **Read the script-interaction and framing tables from `analyze.py`**: lead with
   effect size, direction, and bootstrap CIs.

## Run in the pipeline

```bash
module load miniconda3/24.11.1
module load cuda/12.4
conda create -n typ python=3.11 -y
conda activate typ
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install transformers accelerate scipy opencc-python-reimplemented
```
