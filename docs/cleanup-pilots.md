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
