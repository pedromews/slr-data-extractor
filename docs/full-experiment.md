# Ten-article, three-model experiment

Prepare the article corpus once, then run each model separately over that same corpus. Human references are not model inputs. The model server must be running on the allocated node; this launcher does not start, stop, or switch GPU servers.

## Frozen article inputs

The prepared `final-corpus-v2` contains all ten articles, 329 chunks, and 2,632 planned generation calls per model (7,896 for three models). The first preparation is preserved as `final-corpus-v1`; it was blocked by missing fontTools. Version 2 was re-extracted with pypdf 6.19.0 and fontTools 4.69.1, with no parser review flags. All models must use the transferred version 2 JSONs; PCAD does not need to reparse the PDFs. Zero review flags do not certify perfect PDF reading order or scientific completeness.

```bash
PYTHONPATH=src .venv/bin/python scripts/prepare_corpus.py \
  --input-dir '/path/to/the/ten/papers' \
  --output-dir data/final-corpus-v2
```

The directory must contain one source for every A1--A10 or P1--P10 identifier. When both a JSON and PDF are present for an article, the JSON is preferred; duplicate JSON sources are rejected. PDF sources are parsed with the existing pipeline parser. JSON identities are normalized to A1--A10 without changing the article text. Original source files are archived, and the corpus stores the parsed article JSONs, source/JSON/chunk hashes, frozen schema, and expected call counts. Review flags are preserved. A corpus requiring review cannot be used for execution. Preparation never overwrites an existing corpus directory.

Use `manifest.json` to inspect preparation outcomes. Resolve document problems through an explicit revision and a new corpus version; do not clear review flags without investigating them. Article inputs and runs are ignored by Git and must be transferred separately to PCAD. Extract the entire corpus directory, including its sources and manifest.

## Model profiles

- Qwen: `config/models/qwen3-14b-awq-final.json`
- Llama: `config/models/llama-3.1-8b-awq.json`
- Mistral: `config/models/mistral-nemo-12b-awq-constrained.json`

Run the short Llama compatibility check before committing its full corpus execution. Use the appropriate profile with `scripts/serve_pilot.py` and a new server log directory. Keep the server alive in tmux or a job allocation. The experiment checks its declared checkpoint revision, dtype, vLLM version, and context against `launch.json`, and checks the live model and API version. The API alone does not independently attest to the weights revision or dtype; retain the launch and engine logs.

## One model across all ten articles

Example with Mistral and the tupi5 server:

```bash
PYTHONPATH=src "$SCRATCH/slr-client-venv/bin/python" scripts/run_experiment.py \
  --corpus data/final-corpus-v2 \
  --config config/models/mistral-nemo-12b-awq-constrained.json \
  --server-log-dir runs/server-mistral-nemo-bfloat16-tupi5-001 \
  --run-dir runs/final-mistral-v1
```

Use a new run directory per model. No field or batch filters are applied. Every article is handled by `scripts/run_article.py`, which checks all request token budgets before generating that article's extractions. Corpus hashes, chunk settings, prepared chunks, schema, code, and model profile are checked. Model-specific configurations may change token counts but must preserve the frozen chunks. A field's failed calls remain failures, and other articles can continue.

For token checks only, add `--prepare-only` and choose a separate directory such as `runs/preflight-mistral-v1`. This performs no generation. A token-only experiment cannot be resumed as a generation experiment.

## Outputs, failures, and interruptions

- `manifest.json`: experiment identity and per-article status.
- `A1.log` through `A10.log`: article runner output and errors.
- `articles/A1/` through `articles/A10/`: original production audit artifacts.
- `outputs/A1-pipeline-output.json` through `outputs/A10-pipeline-output.json`: only successful complete article results, suitable for the review exporter.
- `server-evidence/`: saved launch, installed package inventory, and GPU information when available.

No result is exported for a failed or interrupted article. Failed articles must be included in the evaluation's failure accounting; a missing result is not a successful empty extraction. The spreadsheet exporter currently consumes complete outputs, so the experiment manifest remains necessary to account for failures.

After an interruption, use the same command with `--resume`. The launcher checks the frozen identity, prevents concurrent execution with a lock, and skips **every previously attempted article**, including failed or interrupted articles. It proceeds only with never-attempted articles. A partially processed article is never restarted automatically. Preserved incomplete article outputs remain available for inspection. Changes to code, the corpus, configuration, or preparation mode prevent resume.

Stop the current server before loading the next model, then repeat with that model's profile, server log directory, and new experiment directory. The intended final protocol is ten articles per model, not repeated runs selected for favorable outputs.

## Whitespace-loop diagnostic (after final-mistral-v1)

Preserve `runs/final-mistral-v1`. Its operator-reported summary contains 19 failed calls: 15 output-limit failures, three unknown evidence IDs, and one status/value inconsistency. Two inspected A1 output-limit responses contained an opening brace followed by repetitive formatting whitespace. Repeating them unchanged produced a valid empty result for bias_types and another whitespace loop for manifestations. This does not establish that every output-limit failure has the same cause.

The separate development profile `config/models/mistral-nemo-12b-awq-compact-json.json` preserves weights, dtype, token budgets, sampling settings, prompts, and response schema. It adds an explicit XGrammar backend with `disable_any_whitespace=true` at server launch to restrict JSON formatting whitespace. It does not ban spaces in extracted value strings, repair responses, or add retries. Restart the server with this profile and a new log directory before diagnostics. Test only A1's affected requests initially. The profile is experimental; successful local tests do not establish live compatibility or solve unknown evidence IDs or semantic errors. Do not overwrite or selectively repair the first full experiment.

## Schema update after extraction started (2026-11-27)

The repository schema is now `4.8-mvp`, adding only `implication` to the reported_impacts keywords. It does not change the field definition. The existing `final-corpus-v2` and its manifests remain unchanged and contain `4.7-mvp` without this keyword. The launcher reads the corpus schema snapshot, not the current repository schema, so pulling this update does not change the prompts for an existing or new run using that corpus.

Keep existing experiment metadata and outputs intact. To use the added keyword in model requests, create an explicitly versioned corpus with the new schema and use it consistently across models. Do not edit corpus hashes or overwrite a frozen schema to retrofit the change. The human-reference revisions and specialist approvals are recorded separately in `docs/evaluation/human-reference-review-decisions.md`; reference data are not model inputs.

## Constraint-compiler fix after v2 diagnostics

The follow-up change removes `pattern` and `minLength` only from the decoding schema's extracted-value string. The prompt and post-generation validation remain unchanged. Offline evidence and limitations are recorded in `docs/final-execution.md`. Do not change or resume the existing v1/v2 runs under the new code, and do not treat this fix as having passed model generation. The next generation diagnostic requires separate authorization and a new run directory.

## Accepted generic reviewer for new combined runs (2026-12-03)

Before the 2026-12-04 reviewer freeze, `run_selected_review_corpus.py` used protocol `selected-review-corpus-v2`: the accepted generic strict reviewer in `scripts/strict_reviewer.py`, including the measurement/intervention example. It returns `decision`, `reason`, and `passage_ids`; the checklist is no longer the reviewer for this runner. Selection of up to five source spans, exact tokenizer checks, preservation of uncertain or failed candidates, and the deduplication procedure are unchanged. Each run freezes the prompt and helper hashes.

Use a new run directory. Existing checklist and combined runs retain their original prompts and must use their matching frozen runners for continuation. The comparison pilots and `run_combined_corpus.py` were not changed.

The accepted prompt was tested on 48 recorded A1/A8 values (24 earlier diagnostic cases and 24 additional class-balanced cases), using 72 new requests and 24 saved baseline responses. Incorrect values removed changed from 7/16 to 8/16; correct values removed remained 2/16; partially correct values removed remained 4/16. The additional 24 cases showed no increase in incorrect values caught. These are prompt diagnostics against recorded value judgments, not final extraction metrics. Raw requests and responses are preserved in PCAD run `runs/reviewer-generic-example-tupi3-001` and its downloaded backup.

For an article-first inspection, pass all ten study IDs in the intended order (for example, `--studies A3 A1 A2 A4 A5 A6 A7 A8 A9 A10`) and `--stop-after-article A3` to `run_selected_review_corpus.py`. The runner saves the article and stops with `awaiting_article_check` after its fields have finished, before starting the next article. After inspecting failures and output quality, resume the same run without `--stop-after-article`. Already finished fields are skipped. New runs record extraction, review, and deduplication prompts in `prompts.json`.

## Frozen reviewer and deduplication (2026-12-04)

New `run_selected_review_corpus.py` runs use protocol `selected-review-corpus-v3`, the concise generic reviewer selected as option 2 (`reviewer-v1`), and the unchanged group-based deduplication prompt (`deduplication-v1`). Exact messages and SHA-256 hashes are archived under `config/prompts/`. The reviewer returns `retain`, `remove`, or `uncertain`; uncertain and unavailable reviews preserve candidates. Context selection, extraction, grouping, and compound-value decomposition are unchanged. There is no pairwise-verification stage.

Use a new run directory. Existing v2 experiments, including the stopped A3 run, keep their original reviewer and results. Do not resume them under the new reviewer or reuse their earlier review decisions as reviewer-v1 outputs. The new runner freezes its messages and helper hashes and records both prompt IDs. Historical strict-review experiments retain their original helper.


## Full Llama run with frozen prompts (2026-12-05)

The combined runner also accepts `config/models/llama-3.1-8b-awq.json`: the pinned Hugging Quants Llama 3.1-8B AWQ checkpoint, bfloat16, 8,192 context tokens, 2,048 generated tokens, temperature zero, seed 42, unconstrained direct generation. Qwen still requires thinking enabled; Llama does not use thinking mode. The extraction instructions, two-chunk batching, reviewer-v1, evidence selection, deduplication-v1, and failure/retention policies are unchanged. Each new run records its own configuration, code snapshot, and helper hashes. Older Qwen runs retain their frozen runner hashes and must use their matching source snapshots for any continuation.

Use a new directory and pass the Llama configuration to both the server launcher and `run_selected_review_corpus.py`. Check all extraction request token budgets with Llama's tokenizer before generation. Run all ten articles without an article-inspection gate; preserve failures without automatic retries or response repair.


## Full-corpus failure retention and Mistral support (2026-12-06)

New combined runs use `selected-review-corpus-v4`. The diagnostic helper retains its default stop after three consecutive validation failures. Full-corpus execution disables this pilot circuit breaker, records failures, and applies the existing candidate-retention fallback so malformed reviewer responses do not stop later articles. Requests, validators, frozen prompts, model settings, context selection, and deduplication are unchanged. No automatic call retries or response repair are introduced.

The runner accepts the pinned bfloat16 Mistral NeMo compact-JSON profile as well as the existing Qwen and Llama profiles. Extraction uses its existing corrected constrained-decoding schema; reviewer and grouping requests retain their frozen unconstrained builders. Earlier experiments remain unchanged. User-authorized full-article reruns use separate directories with parent-attempt records, and persistent errors are reported rather than silently repaired or retried indefinitely.


### Parser and partial exports (selected-review-corpus-v5)

New runs retain the frozen extraction, reviewer and deduplication prompts and model
profiles. Extraction response parsing uses `single-json-object-v1`: one complete
JSON object may appear inside prose or a single JSON code fence. Its exact substring
is saved as `json-object.txt`; the raw response and `final.txt` remain unchanged.
Multiple/malformed containers, non-stop responses and ambiguous fences are rejected.
Field, status, evidence identifier and source checks still apply. Review and grouping
responses keep their existing strict JSON parsing. This is parsing, not response repair.

After all fields of an article finish processing, valid available values are exported
even when some extraction batches failed. `<AX>-processing-status.json` records
extraction completeness, failed batches, and review/deduplication failures. The
manifest remains `completed_with_errors` when failures occurred. An empty partial
field does not establish that the source contains no expected values.

`review-inputs/` contains the corresponding `AX-pipeline-output.json` files and
processing-status sidecars for `scripts/export_review.py`. The workbook marks
partial extraction and displays stage failure counts while retaining the human
reference and its coverage table. Failure details remain in the original call and
field records. No specialist judgments are filled automatically.

Version 5 cannot resume earlier frozen runs under changed source or parsing rules.
Existing runs and their declared protocols remain unchanged; no reprocessing of an
older run is implied by this implementation. Use a separate run directory for a
fresh execution. No automatic extraction retries or generation repair are added.
