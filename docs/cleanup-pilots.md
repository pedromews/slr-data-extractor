# Cleanup pilots on saved Qwen outputs

These experiments reuse the final Qwen A1/A8 extractions (184 consolidated values). They do not repeat extraction and do not resume the held extraction-prompt/batching matrix. The original output, schema and review workbook are preserved.

Five branches are compared with the original baseline: reviewer only; consolidation with target group sizes 10 and 25; reviewer followed by each consolidation size. The reviewer verdicts are shared across branches. Identical model requests are cached by their complete request hash, including model and decoding settings. Every response, token check, failure, source mapping and elapsed time is retained. There are no automatic retries, JSON repair or silent truncation. Qwen's existing thinking configuration and generation limits remain unchanged.

## Reviewer

Each request receives the field definition, exactly one saved value, its evidence, and the complete original chunks cited by that value. Original reasoning and review labels are not supplied. Clear scope violations, contradictions, and prohibited study attribution can be flagged for removal. Weak evidence, missing context and partial correctness require uncertainty and keep the item. Removal needs a valid source passage identifier. Invalid responses and context overflows retain the original item and remain visible in the audit. Three consecutive failed model responses stop the run for inspection.

## Consolidation

Initial packets use lexical similarity to place likely matches together; similarity never determines a merge. The LLM sees short candidate aliases (I01, I02), values and their original evidence. Returned item IDs are checked against the exact candidate set; evidence identifiers are never accepted as item identifiers. Grouping requires complete input coverage and preserves additional components when a grouped item overlaps another. A singleton cannot receive an unsolicited rewrite.

Two further rounds select likely previously unexamined cross-packet matches (three nearest candidates per node). They retain all original source IDs and evidence rather than trusting canonical labels alone. Overlapping information never triggers an automatic transitive union. Target packet sizes are 10 or 25, but oversized requests are split before generation, with the actual packet size recorded. A two-item comparison that still exceeds the context budget is not sent; its items remain separate. This is bounded candidate exploration, not exhaustive comparison or a guarantee that every duplicate is found.

## Assessment

Recorded workbook judgments are aligned with every original article/field/value before preparation. They are used only after generation. The comparison records removals by original correctness label, retained reference-source IDs, reviewed overlap links co-grouped or unresolved, suspected combinations of distinct correct reference values, and request/token costs. Source-ID retention and co-grouping are audit proxies: they do not establish preservation of every component, valid canonical wording, or final precision/recall. Changed groups are exported for semantic inspection in `groups-for-inspection.json`.

The review workbook and raw papers stay local and untracked. Pilot inputs live in the ignored `runs/` directory. The reviewed source workbook's filename and SHA-256 are retained in `review-labels.json`.

## Execution

Use an input directory containing `A1-result.json`, `A8-result.json`, `A1-chunks.json`, `A8-chunks.json`, the frozen `schema.json`, and aligned `review-labels.json`.

```sh
PYTHONPATH=src "$SCRATCH/slr-client-venv/bin/python" scripts/run_cleanup_pilots.py \
  --inputs runs/cleanup-pilot-inputs --run-dir runs/cleanup-qwen-001 --prepare-only
```

After the retained Qwen profile is served, run an initial six-call check:

```sh
PYTHONPATH=src "$SCRATCH/slr-client-venv/bin/python" scripts/run_cleanup_pilots.py \
  --run-dir runs/cleanup-qwen-001 --resume \
  --server-log-dir runs/server-cleanup-qwen-001 --max-new-calls 6
```

Inspect the saved responses, then resume with the same command without the call limit. The request cache prevents regenerating completed or failed calls. Use a new run for changed code, prompts or inputs. A request interrupted before delivery can be verified is recorded as interrupted and is never resent silently.

If generation stops before all branches finish, export completed branches without further model requests:

```sh
PYTHONPATH=src "$SCRATCH/slr-client-venv/bin/python" scripts/summarize_cleanup_pilots.py \
  --run-dir runs/cleanup-qwen-001
```

This writes `comparison.json` and standard `result.json` files for complete article branches only. It marks partial branches as incomplete and preserves the original failure records.

## Reviewer prompt comparison

`scripts/run_reviewer_prompt_pilots.py` compares the supplied short reviewer prompt with a stricter eligibility-and-support prompt. Both receive the same frozen values, field definitions, cited evidence, full cited chunks, response schema, and retained Qwen inference settings. Only the system prompt differs. The original reviewer and extraction prompts remain unchanged.

The runner reviews all A1/A8 values, prioritizing the software engineering tasks from both articles. It performs neither extraction nor consolidation. Recorded workbook judgments never enter model requests. `uncertain`, failed, and unavailable reviews preserve the original value. Only validated `remove` decisions filter separate derived copies. Raw responses, reasoning, requests, and decisions remain available for inspection.

```sh
PYTHONPATH=src /scratch/pomews/slr-client-venv/bin/python scripts/run_reviewer_prompt_pilots.py \
  --inputs runs/cleanup-pilot-inputs-001 \
  --previous-ledger runs/cleanup-qwen-001/review-ledger.json \
  --run-dir runs/reviewer-prompts-qwen-001 --prepare-only

PYTHONPATH=src /scratch/pomews/slr-client-venv/bin/python scripts/run_reviewer_prompt_pilots.py \
  --run-dir runs/reviewer-prompts-qwen-001 --resume \
  --server-log-dir runs/server-reviewer-prompts-qwen-001 --max-new-calls 6
```

After inspecting the bounded check, resume without the call limit. Reusing saved calls does not regenerate them. `comparison.md` shows every SE-task decision and justification, and `comparison.json` counts decisions against recorded value and evidence judgments. These are pilot diagnostics, not final extraction precision/recall. A removal for missing grounding can be appropriate even if a value was judged correct elsewhere in the article. `prompts.json` preserves both exact prompts, including the supplied prompt's tension between removing unsupported values and marking weak evidence uncertain.

## Ten-article combined execution

`run_combined_corpus.py` applies the adopted distinct-concept extraction prompt, consecutive two-chunk batches, strict single-value review, and semantic grouping (up to ten candidates and two cross-group rounds) to A1--A10. It uses the frozen corpus and retained Qwen profile, preserves all stage requests and responses, and exports each article as soon as all of its fields finish. Failed/uncertain reviews and failed grouping calls retain their inputs with failure flags. There are no automatic retries or response repairs.

Prepare with `--run-dir runs/final-qwen-combined-v1 --prepare-only`; the defaults select all ten studies. Preparation checks every article's frozen chunk coverage and makes no model requests. `--studies` selects a smaller fresh experiment. On resume, the saved study order and frozen inputs determine the run.

Before starting the fresh corpus run, `check_combined_pilot.py --pilot runs/combined-qwen-001 --prepared-run runs/final-qwen-combined-v1` checks complete A1/A8 exports, every extraction/review/grouping stage, and agreement of source articles, schema, prompts, and model settings. It rejects incomplete stages and recorded failures. This is an execution gate, not evidence of semantic correctness or improved precision/recall.

A launcher may sequence the saved pilot, the read-only gate, and the fresh ten-article run in one tmux session. Gate failure must leave the fresh run prepared without starting generation. Final A1/A8 requests are fresh; development-pilot outputs are not substituted for final corpus results.

## Output-budget validation after the first combined pilot

The original combined A1/A8 pilot preserved two failures at the 4,096-token output cap: A8 bias_sources extraction batch 2 and one bias_sources cross-group merge. Separate diagnostics replayed those exact requests with only max_tokens changed to 5,120. Both returned validated responses, but consumed fewer than 4,096 tokens, so the reruns do not establish that the cap alone caused the difference.

A tokenizer-only check across all 1,328 extraction requests found 36 requests exceeding the original 8,192-token context with 4,096 output tokens reserved, or 75 with 5,120 reserved. The largest input was 5,067 tokens. `qwen3-14b-awq-combined-12k.json` therefore uses a 12,288-token context and 5,120-token output allowance while preserving the checkpoint, revision, prompts, chunking, two-chunk batches, thinking mode, seed, and other decoding settings. This leaves every checked extraction request within budget. Review and grouping requests remain checked when constructed.

The larger-budget profile requires a fresh A1/A8 end-to-end validation and a fresh final corpus directory. Do not rewrite the original failed responses or mark the earlier pilot as clean. The read-only pilot gate must compare the new pilot and final run under the same recorded profile before corpus generation starts. Revalidate budgets against the live 12,288-token server. Update the monograph configuration table to match the selected profile when reporting the revised experiments.

## Generic checklist reviewer pilot

`run_checklist_reviewer_pilot.py` compares the existing strict reviewer with a generic four-check reviewer: field fit, scope, attribution, and source support. The model supplies separate judgments; Python derives removal for an established disqualification or contradiction, uncertainty for unresolved/partial cases, and retention when all applicable checks pass. Not-applicable results are allowed only for scope and attribution. Invalid or unavailable reviews preserve the candidate. No extraction or deduplication is performed.

The default diagnostic sample selects 24 saved A1/A8 candidates, balanced across the three recorded correctness classes and spread across fields and articles. Both variants receive identical context, definitions, and model settings. The default selected-context mode packs up to five relevant/diverse evidence spans into a shared context that fits both complete requests; use `--context-mode full` for a fresh control run with the original full evidence/chunk payload. Labels are used for sampling and evaluation only. The current sample has eight correct, eight partially correct, and eight incorrect candidates, giving 48 planned review requests. Selection is generic and uses no extra researcher-defined schema attributes. Its audit records selected/omitted evidence indices, literal source offsets, context reductions, and tokenizer checks. The original evidence pool and paused corpus runner remain unchanged.

```sh
PYTHONPATH=src /scratch/pomews/slr-client-venv/bin/python scripts/run_checklist_reviewer_pilot.py \
  --inputs runs/reviewer-prompts-qwen-001/inputs \
  --config config/models/qwen3-14b-awq-combined-12k.json \
  --run-dir runs/checklist-reviewer-selected-001 --sample-size 24 --context-mode selected --prepare-only

PYTHONPATH=src /scratch/pomews/slr-client-venv/bin/python scripts/run_checklist_reviewer_pilot.py \
  --run-dir runs/checklist-reviewer-selected-001 --resume \
  --server-log-dir runs/server-qwen-combined-12k-NEW --max-new-calls 8
```

Use the actual directory of a healthy server launched with the matching profile. Preparation makes no model requests. After inspecting the bounded smoke check, resume without the call limit to complete the paired comparison. Requests, responses, check-level reasons, derived decisions, and token usage are saved separately from the original extractions. `comparison.json` reports decisions against recorded value/evidence judgments, removals of correct values with complete evidence, and disagreements between variants; these are pilot diagnostics rather than final extraction metrics. Failed requests are not retried or repaired.

## Budget-aware review context

`scripts/review_context.py` ranks the accumulated evidence for one candidate using weighted lexical relevance to the existing value, field definition, and keywords, then selects complementary source spans using a redundancy penalty. Changes in negation or numeric qualifiers are not penalized as redundant. This is relevance selection, not a semantic support judgment; section labels do not receive a quality preference. Repeated records for the same source span retain their original evidence indices.

The selector sends at most five source spans and never modifies the original node or its saved evidence. Selected quotes are located in their original chunks with whitespace-only matching and page checks. If an older record matches multiple compatible occurrences, their covering span is preserved. Overlapping context windows in a chunk are merged; quotations are not copied again beside the source text.

Every proposed complete request is checked with the server tokenizer, including the actual message formatting, schema, and reserved output allowance. Context packing first tries full cited chunks, then windows of 256 or 64 characters around the source span, and finally the complete span alone. It retains fewer passages if adding another cannot fit. If even the first span cannot fit, no generation is attempted and the candidate remains uncertain/unreviewed. Paired pilot variants use exactly the same selected context, and both requests must fit. The ordinary pre-generation token check remains in place as well.

Protocol v2 freezes the selected sample and context policy in `pilot-settings.json`. Prepare a fresh directory rather than rewriting an earlier v1 pilot. Earlier snapshots remain available for reproduction.

## Fresh corpus runs with selected review context

`run_selected_review_corpus.py` is the fresh Qwen combined-workflow entry point for this feature. It retains the existing extraction batches and deduplication, uses the generic checklist reviewer with selected context, and saves a context-selection audit for each candidate. Its separate protocol prevents accidentally resuming an older experiment with changed review behavior.

```sh
PYTHONPATH=src /scratch/pomews/slr-client-venv/bin/python scripts/run_selected_review_corpus.py \
  --corpus data/final-corpus-v3 \
  --config config/models/qwen3-14b-awq-combined-12k.json \
  --run-dir runs/qwen-selected-review-corpus-001 \
  --server-log-dir runs/server-qwen-combined-12k-NEW \
  --studies A1 A8 --prepare-only
```

Replace the server directory with the actual matching server record before generation. Omitting `--studies` selects all ten articles. The original `run_combined_corpus.py` and its frozen helpers are unchanged: use that runner to resume `final-qwen-combined-v2` with its recorded method. The new entry point requires a fresh run directory.

## Frozen deduplication prompt (2026-12-04)

The user froze the current grouping system message as `deduplication-v1`. Its exact UTF-8 text is in `config/prompts/deduplication-v1.txt`; the adjacent JSON records its SHA-256. Before new final runs, confirm that the runtime `GROUP_PROMPT` matches this snapshot. Prompt edits require an explicit new version. The group-based hierarchy and compound-value decomposition remain active; the experimental pairwise-verification integration was rolled back.

Eight executed candidate-reviewer prompt variants are archived in `docs/reviewer-prompts/`, with hashes and experiment identifiers in `index.json`. The user subsequently selected and froze variant 02 (the concise generic reviewer) as `reviewer-v1`, archived in `config/prompts/reviewer-v1.txt`. Variant 06 remains part of the historical experiments.
