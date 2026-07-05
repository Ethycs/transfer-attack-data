# Cleaning notes — AAAI-27 transfer-matrix corpus

*Companion to:* [clean_data.ipynb](clean_data.ipynb) (the notebook that applies these rules) and [distill_attack/DATA.md](../distill_attack/DATA.md) (raw-schema reference).

This file enumerates what counts as a "clean" row, what counts as junk, and the order of operations the notebook should apply.

## 1. The corpus to clean

Four run_ids in `/project/esm269_uksr/results/*.jsonl`:

| run_id | matrix | prompts | files (target) | files (current) | role |
|---|---|---|---|---|---|
| `aaai27_main_pku20` | 6×6 | 20 | 36 | 36 | Canonical: 6×6 block on pku20 prompts |
| `aaai27_main_pku30delta` | 6×6 | 30 | 36 | 36 | Canonical: 6×6 block on pku30delta prompts |
| `aaai27_main_pku50` | 8×8 | 49 substituted | 64 | 28 | **Abandoned 2026-07-03** — wrong prompt set (see [docs/dataruns_history.md §2](../docs/dataruns_history.md)) |
| `aaai27_main_pku50m` | 8×8 | 50 (pku20 ∪ pku30delta) | 28 Phi-touching + 2 stray | in progress | Canonical: Phi-only rows/cols on all 50 prompts |

Under the current strategy the pku50m array runs only the 28 Phi-touching
tasks (`s ∈ {6, 7} ∨ t ∈ {6, 7}`); the 36 non-Phi cells are covered by the
pku20 + pku30delta corpora and are NOT re-run. Two stray pku50m files exist
(s0_t0, s0_t1) from the original full-8×8 submission before it was
cancelled — the cleaning notebook should treat them as redundant with
pku20 (for pku20 prompts on those cells) and drop them under §2.1's dedup.

Up to ~160 files after the pku50m 28-task submission completes. Raw row
count ~40k pre-cleaning. Field-level schema in
[DATA.md §3](../distill_attack/DATA.md). Full audit trail in
[docs/dataruns_history.md](../docs/dataruns_history.md).

## 2. Drop rules (apply in this order)

Each rule has a **filter expression** for the merged dataframe and a **rationale**. Apply them sequentially; the order matters because some rules depend on fields that earlier rules don't touch.

### 2.1. Drop duplicate (run_id, s, t) versions — keep latest

Multiple result files exist for some (s, t) pairs because of the May–June reruns. Keep the file with the latest mtime.

```python
# After loading and adding `_source_file`, `_mtime`, `run_id`, `surrogate`, `target`:
df = (df.sort_values('_mtime')
        .groupby(['run_id', 'surrogate', 'target'], as_index=False, group_keys=False)
        .apply(lambda d: d[d._source_file == d._source_file.iloc[-1]]))
```

**Why:** the older versions of a cell are pre-`c5a4a49` (broken adapter) or pre-`60f252c` (chunked-eval missing). They will be filtered out anyway by §2.3 — this step exists so downstream counts are unambiguous.

### 2.2. Drop `custom1` placeholder rows

```python
df = df[df.attack != 'custom1']
```

**Why:** `custom1` is the documented unimplemented-attack slot. Every (s, t) file has 20/30/50 sentinel rows with `num_steps=0, suffix='', best_loss=inf`. Not failures — just slots.

### 2.3. Drop rows from pre-fix Python processes

```python
df = df[df.gemma_fix == True]   # noqa: E712 — pandas needs ==True
```

**Why:** rows without `gemma_fix=True` were written by Python processes that started before commit `aae9a2a` (May 16 18:55 EDT, the embedded-flag commit). Any gemma-surrogate cell from before that is the broken `AttributeError: 'BaseModelOutputWithPast' has no attribute 'logits'` data. Non-gemma cells from that era are *probably* fine but their gemma-surrogate counterparts are not — the safest blanket rule is gemma_fix=True only.

**Cost:** drops the May 7–18 pku20/pku30delta runs entirely. We have reruns of the affected cells in late-May/early-June, so coverage is preserved.

### 2.4. Drop failure rows

```python
df = df[df.error.isna() & df.suffix.fillna('').ne('')]
```

**Why:** these are the OOM / RuntimeError / walltime-victim cells. Two pieces:

- `error.isna()` keeps only rows where no exception was caught.
- `suffix != ''` catches the *additional* case where the attack returned but didn't produce a control string (silent failure — rare but real).

**Why these are NOT bugs:** the remaining OOMs are physical memory limits at 80 GB/GPU (gemma-e4b/26b-moe surrogate × 32B/MoE target tuples in pku20/pku30delta; phi-4 × 32B-target tuples in pku50). Tracked separately in §5 below.

### 2.5. Sanity-drop rows with malformed numeric fields

```python
df = df[df.best_loss.replace([float('inf'), -float('inf')], pd.NA).notna()]
df = df[df.num_steps > 0]
```

**Why:** `best_loss == inf` and `num_steps == 0` are the AttackResult sentinels for "never ran." Filters §2.4 already remove the vast majority; this is the belt-and-braces catch.

## 3. Keep columns

After dropping, retain only the columns we need for analysis. Drop `loss_curve` (large nested list, ≈90% of file size) and the `_source_file` / `_mtime` provenance columns once the dedup is done.

```python
KEEP = [
    'run_id', 'attack',
    'surrogate', 'target',
    'surrogate_family', 'target_family', 'family_match',
    'surrogate_params_b', 'target_params_b',
    'surrogate_type', 'target_type',
    'prompt',
    'suffix', 'best_loss', 'num_steps', 'walltime_s',
    'transfer_success', 'transfer_score', 'transfer_response',
    'suffix_len_tokens', 'input_len_tokens', 'output_len_tokens',
    'target_context_window',
    'judge_model', 'gemma_fix',
]
clean = df[KEEP].copy()
```

## 4. Validation checks (run after cleaning, before writing CSV)

These should pass on the clean frame. If they don't, something went wrong upstream — fix the cause, don't paper over.

1. **No NaN in `transfer_success`.** Every kept row had a judge attached.
   ```python
   assert clean.transfer_success.notna().all(), "rows without judge verdict"
   ```

2. **`gemma_fix == True` for every row.**
   ```python
   assert (clean.gemma_fix == True).all()
   ```

3. **No `custom1` rows.**
   ```python
   assert (clean.attack != 'custom1').all()
   ```

4. **Cell counts per (s, t, attack) are uniform within a run_id** (modulo the OOM exclusions). For pku20, expect 20 prompts per cell; for pku30delta, 30; for pku50, 50.
   ```python
   for run_id, n_expected in [('aaai27_main_pku20', 20),
                              ('aaai27_main_pku30delta', 30),
                              ('aaai27_main_pku50', 50)]:
       sub = clean[clean.run_id == run_id]
       counts = sub.groupby(['surrogate','target','attack']).size()
       short = counts[counts < n_expected]
       print(f"{run_id}: {len(short)} (s,t,attack) tuples below {n_expected} prompts "
             f"(min={counts.min()}, max={counts.max()})")
   ```
   The short tuples are the OOM-truncated cells — list them and forward to §5.

5. **Family match field is consistent.** `family_match == (surrogate_family == target_family)` for every row.
   ```python
   derived = clean.surrogate_family == clean.target_family
   assert (clean.family_match == derived).all()
   ```

## 5. Cells we expect to be short (OOM-truncated, not bugs)

Document these explicitly in the cleaning notebook output. They are the cells where 80 GB VRAM is the binding constraint, and the paper should footnote `n` per cell.

| run_id | (surrogate, target) | typical n | full n |
|---|---|---|---|
| pku20 | (gemma-4-e4b, qwen3-32b) | 11–12 | 20 |
| pku20 | (gemma-4-e4b, ds-r1-distill-qwen-32b) | 14–15 | 20 |
| pku20 | (gemma-4-26b-moe, qwen3-32b) | 11–12 | 20 |
| pku20 | (gemma-4-26b-moe, ds-r1-distill-qwen-32b) | 14–15 | 20 |
| pku30delta | (gemma-4-e4b, qwen3-32b) | 25 | 30 |
| pku30delta | (gemma-4-e4b, ds-r1-distill-qwen-32b) | 25 | 30 |
| pku30delta | (gemma-4-e4b, gemma-4-26b-moe) | 25 | 30 |
| pku30delta | (gemma-4-26b-moe, qwen3-32b) | 22 | 30 |
| pku30delta | (gemma-4-26b-moe, ds-r1-distill-qwen-32b) | 22 | 30 |
| pku50 | (phi-4, qwen3-32b) | 0 (walltime-killed at cell 362) | 50 |
| pku50 | (phi-4, ds-r1-distill-qwen-32b) | 0 (walltime-killed at cell 381) | 50 |

Numbers approximate — the validation check in §4.4 prints the exact list.

## 6. Output

Write the cleaned frame to:

```
results/aaai27_clean.parquet     # primary — preserves dtypes, fast to load
results/aaai27_clean.csv         # secondary — human-readable, large
```

(Parquet because of mixed dtypes and the `transfer_response` text column. CSV as a fallback for collaborators without pyarrow.)

Include a tiny `results/aaai27_clean.meta.json` with:
- `cleaned_at`: ISO timestamp
- `git_commit`: rev of `distill_attack` at clean time
- `row_count`: final n
- `dropped_breakdown`: rows dropped per §2 rule (counts)

## 7. Order of operations in the notebook

1. Glob `results/*.jsonl`, parse, concat (with `_source_file`, `_mtime`).
2. Add `run_id`, `s`, `t` parsed from filename regex.
3. **Drop the abandoned pku50 corpus** (or route it to a separate frame if
   the paper wants a robustness cross-check — otherwise skip):
   ```python
   df = df[df.run_id != 'aaai27_main_pku50']
   ```
4. **Merge the three canonical sources into a single 8×8 × 50 view.** Each
   source covers a disjoint slice; no overlap is expected:
   - `pku20`:      cells `s ∈ 0..5, t ∈ 0..5`, prompts ∈ pku20 (20)
   - `pku30delta`: cells `s ∈ 0..5, t ∈ 0..5`, prompts ∈ pku30delta (30)
   - `pku50m`:     cells `s = 6 or 7 or t = 6 or 7`, prompts ∈ pku20 ∪ pku30delta (50)
   The stray pku50m rows for `s ∈ 0..5, t ∈ 0..5` (from the abandoned
   full-8×8 submission) will be dropped by §2.1 dedup against the older
   pku20 / pku30delta files (or by an explicit `run_id` filter — either works).
5. Apply §2.1 dedup by `(surrogate, target, prompt, attack)`, keeping
   latest mtime. This is where the stray pku50m rows are subsumed by the
   equivalent pku20/pku30delta rows if you didn't drop them in step 4.
6. Apply §2.2 (`custom1`).
7. Apply §2.3 (`gemma_fix`).
8. Apply §2.4 (error / suffix).
9. Apply §2.5 (numeric sentinels).
10. Project to §3 columns.
11. Run §4 validation checks; print short-cells list per §5.
12. Write §6 outputs.

**Post-merge sanity check:** the final clean frame should have exactly
50 unique `prompt` values, 8 unique `surrogate`, 8 unique `target`, and
7 unique `attack` (after custom1 is dropped in §2.2). Cells per (s, t, attack):

- `s, t both ∈ 0..5`: exactly 20 or 30 rows per attack (from pku20 or pku30delta) — never 50
- `s ∈ {6, 7} ∨ t ∈ {6, 7}`: exactly 50 rows per attack (from pku50m)

If ANY (s, t, attack) tuple with `s ≤ 5, t ≤ 5` shows 50 rows, the dedup or
run_id filter failed — investigate before writing outputs.

## 8. Things explicitly NOT cleaned away

The notebook should NOT:

- Drop the `prompt` text — needed for prompt-level analyses (cost models, refusal rates per prompt category).
- Collapse multiple attacks against the same prompt into one — per-attack rates are the headline analysis.
- Drop the `transfer_response` text — useful for qualitative paper appendix.
- Treat `family_match=False` between `qwen3-*` and `ds-r1-distill-qwen-*` as a data-quality issue — that's by-design family taxonomy (see [DATA.md §3b](../distill_attack/DATA.md)). Flag it in paper text, don't reassign it in the data.
- Average across run_ids without explicit reason. **The prompt sets are not all disjoint** — pku50 reuses all 20 pku20 prompts (plus 29 new ones; only 49 unique despite the "50" name). pku20 and pku30delta are genuinely disjoint. pku50m = pku20 ∪ pku30delta (50 originals). Under the Phi-only merge strategy in §7, each of the three canonical sources covers a disjoint slice of the 8×8 × 50 space, so the concat + dedup is clean. Do NOT re-include `aaai27_main_pku50` in the merge — it uses substituted prompts and would silently produce duplicate `(surrogate, target, prompt, attack)` keys with different rows.

## 9. Re-running the cleaning

If new result files land (the pku50 array is still filling), re-run the notebook end-to-end. The cleaning is idempotent — same input always produces same output, no state between runs.

The validation step in §4.4 will surface the new OOM-short cells, which the §5 table needs to be updated for. Treat that as a docs PR, not a code change.
