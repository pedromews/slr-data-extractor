# Official extraction procedure

The official full-article entry point is `scripts/run_article.py`. The older `execution.cli` remains a pilot entry point and is used by the official runner only with `--prepare-only` to parse and snapshot the source. Do not use its direct generation mode for final experiments.

## Shared workflow and Qwen configuration

- Prompt 7.4, instruction template, keywords included in the prompt.
- Schema 4.7 (specialist revisions must receive a new version before final evaluation).
- Qwen/Qwen3-14B-AWQ, revision 31c69efc29464b6bb0aee1398b5a7b50a99340c3.
- vLLM 0.11.0; server environment used during comparison: transformers 4.57.6, tokenizers 0.22.2. The live client/server package snapshots and launch command are archived in `config/environments/tupi1-2026-11-07/`.
- Thinking enabled, unconstrained generation, 4,096 output tokens including reasoning, 8,192 context tokens.
- One chunk per field per call, all chunks in document order after excluding annotated bibliography sections.
- No automatic retry, output repair, semantic deduplication, or LLM reviewer.

The model revision is a declared server launch parameter; `/models` alone cannot prove the loaded weights revision. Preserve the server launch log and dependency inventory.

## Execution

Start the local server with the model profile you want to run. The command below uses Qwen by default. For Llama, pass --config config/models/llama-3.1-8b-awq.json to both the server launcher and article runner, and choose a new run directory.

```bash
PYTHONPATH=src "$SCRATCH/slr-client-venv/bin/python" scripts/run_article.py \
  --input data/papers/A1-bias-free-and-auto-evolving-generative-ai-design-principles-architectures-and-reinforcement-integration.json \
  --run-dir runs/pilot-p1-official-thinking-001
```

PDF input is also accepted; add `--study-id A1`. The default schema and config are `config/gender_and_beyond_schema.json` and `config/models/qwen3-14b-awq-final.json`.

The runner first prepares every request and checks the whole matrix with the server tokenizer. Any context overflow stops generation. It does not silently truncate or change chunk grouping. `--prepare-only` stops after token approval.

Schema 4.7 renames the prompt hints to keywords. Use a new run directory and repeat token approval for prompt 7.4. Chunking version 3 excludes annotated bibliography sections. Reprepare source chunks before applying a batch plan.

## Short PCAD confirmation before freezing

Run the A1 command above with `--field bias_types --batch 2` and a new run directory, e.g. `runs/smoke-p1-official-thinking-bias2-001`. This tests the production path while generating one request. The result is explicitly partial and never creates an article-wide `result.json`.

Check `manifest.json`, `fields/bias_types/batch-02/field-01.raw.txt`, `.reasoning.txt`, `.final.txt`, `.usage.json`, `.validated.json`, and `fields/bias_types/consolidated-review.json`. Sampling need not reproduce the earlier wording exactly; the check concerns correct requests, reasoning separation, source validation, audit files and consolidation.

## Response handling

The original HTTP response is saved before interpretation. The shared decoder accepts server reasoning fields or the existing Qwen closing `</think>` boundary; it rejects missing/unfinished thinking and ambiguous boundaries. Only the final text is parsed as SelectedField. Markdown fences are not removed. A truncated/refused response is a failure, not absence. Evidence IDs resolve only against the supplied chunks; field name, source quote/page and section are validated.

## Consolidation

Within each field, `run_batch_field.consolidate` combines values whose text is identical and adds their distinct evidence in first-seen order. Differences in case or wording keep values separate. The consolidated field records the contributing batches. Notes retain their batch labels. Empty batches do not erase findings from other batches.

A field result is emitted only when every selected article batch succeeded and the run covers all batches. Partial/failed runs retain `consolidated-review.json` with errors and provenance. The article `result.json` is emitted only when all fields succeed and no field/batch filter was used. Absence means not found in the supplied article context, not proof of real-world absence.

The top-level runner deliberately requires a new directory and has no automatic resume. The existing field runner can resume only never-attempted calls under its identity checks; it never silently resends failed/interrupted calls.

## Audit findings and local verification

Batch preparation and execution build requests from the same model profile. Qwen uses thinking and 4,096 output tokens. Llama uses direct generation and 2,048 output tokens. Both profiles request JSON in the prompt and validate it after generation.

Local replay of the saved P1 schema-4.6 bias_types batch 2 thinking-on response: newly constructed request exactly matches the diagnostic request; final result exactly matches the saved diagnostic result; full source validation succeeds; reasoning/final/usage artifacts are written. Missing or unfinished reasoning is rejected. Existing pilot and batch-execution checks passed (14 checks); no new experiment or interruption campaign was added.

## Implementation freeze

Tag: `implementation-freeze-v1.0`. This freezes the technical implementation and selected configuration, not specialist approval of the schema, human references or evaluation criteria. Any later approved change must receive a new version and new run directories. Do not tune using held-out papers.

The live confirmation `runs/smoke-p1-official-thinking-bias2-001` completed on tupi1 with code 6bd6f08. All 208 prepared requests passed token verification (minimum spare context: 522 tokens). Exactly one generation completed in 5.88 seconds. Raw response, reasoning, final JSON, resolved evidence and batch provenance were saved. No article-wide result was emitted for the partial run.

The new request was exactly equal to the previous schema-4.6 diagnostic request. The model nevertheless grouped gender, ethnicity, age and disability into one value. Thinking does not guarantee atomic concepts or identical results across executions/environments. The cause of this variation was not isolated; no retry was used to select a preferred response.

### Recreating the recorded environment

The snapshots are inventories of installed package versions, not wheel archives or hash-locked installers. They do not guarantee bitwise reproduction or compatibility with every node. Use Python 3.11.2 and retain server launch logs for each execution.

```bash
python3.11 -m venv "$SCRATCH/slr-client-venv"
"$SCRATCH/slr-client-venv/bin/python" -m pip install -r config/environments/tupi1-2026-11-07/client-requirements.txt
python3.11 -m venv "$SCRATCH/slr-vllm-venv"
"$SCRATCH/slr-vllm-venv/bin/python" -m pip install -r config/environments/tupi1-2026-11-07/server-requirements.txt
export HF_HOME="$SCRATCH/huggingface"
"$SCRATCH/slr-vllm-venv/bin/python" scripts/serve_pilot.py \
  --config config/models/qwen3-14b-awq-final.json \
  --log-dir runs/server-frozen-001
```

`server-command.txt` records the resolved API-server command used in the successful tupi1 check. `environment.json` records hardware, driver, Python and configuration/package-snapshot SHA-256 hashes. Model weights are pinned by Hugging Face revision in the model config. The server and client are separate environments; their OpenAI SDK versions differ intentionally in this captured inventory.

## Mistral NeMo compatibility diagnostics

The pinned candidate checkpoint is Ichigo2899/mistralai-Mistral-Nemo-Instruct-2407-AWQ at revision 332962f72b9295b693f3245e1e2607e2396f61df. Both diagnostic profiles now use bfloat16, an 8,192-token context, a 2,048-token output budget, temperature zero, and seed 42. The initial tupi6 checks used float16; those records do not validate the new computation dtype. The unconstrained profile is `config/models/mistral-nemo-12b-awq.json`; the constrained diagnostic profile is `config/models/mistral-nemo-12b-awq-constrained.json`.

On tupi6, the checkpoint loaded with vLLM 0.11.0 and the AWQ Marlin kernel. All 192 A1 requests and 144 A8 requests passed token checks. Four unconstrained generation calls returned prose around JSON and failed parsing. Four constrained calls passed structural validation but returned single-character values. An offline check in the installed XGrammar environment confirmed that it interpreted the JSON Schema pattern `\S` as a whole-string match, rejecting multiword values.

The first workaround expanded this pattern to `[\s\S]*\S[\s\S]*` only in the schema sent to constrained decoding. Prompt messages and post-generation validation retain their original schemas. Local regression tests cover multiword values, blank rejection, schema isolation, and unchanged messages. Generate new prepared requests after applying this fix; previously approved constrained requests describe the faulty grammar and must remain preserved. After the grammar fix, all four float16 diagnostic calls passed structural and evidence-reference validation and returned multiword values. Semantic errors remained in the A8 outputs. The bfloat16 configuration requires a server restart and fresh compatibility checks before adopting it for final execution. These diagnostics are development runs, not final evaluation results.

### Shared computation dtype trial (2026-11-26)

Qwen and Llama retain their existing bfloat16 settings. Only Mistral changes computation dtype, from float16 to bfloat16, to test a common dtype across the three models. Keep the pinned weights, prompt messages, AWQ quantization, token limits, and decoding settings unchanged. Start a new server log directory and new article run directories; do not reuse earlier token approvals or overwrite float16 results. A successful backend startup is required before repeating the four generation diagnostics.

### Decoding-schema simplification (2026-11-27)

Offline checks on tupi5 with XGrammar 0.1.25 showed that the expanded value pattern allowed malformed JSON continuations as valid grammar prefixes. Removing only the pattern rejected those continuations but also exposed a string-length handling problem for escaped quotes, backslashes, and line breaks. Removing both `pattern` and `minLength` from the decoding schema's extracted-value string allowed the valid escaped strings. Of 368 saved token-limit failures from final-mistral-v2, 367 were rejected as prefixes by the simplified grammar; all 100 sampled validated responses remained accepted. The remaining truncated response repeated text inside a valid unfinished notes string. This is offline evidence, not proof that fresh generation succeeds.

The request builder now omits these two constraints only from the value property in the separate decoding schema. The prompt schema, Python nonempty/nonblank validation, evidence checks, model profiles, and token budgets remain unchanged. Qwen and Llama are unconstrained and receive no decoding schema. Fresh constrained requests need new preparation and token approval; do not resume old experiments across this code change. No model requests were authorized or made for this implementation update.

The optional XGrammar regression test can be run without inference in the PCAD server environment with `PYTHONPATH=src "$SCRATCH/profolaf_venv/bin/python" -m unittest discover -s tests -p test_constrained_schema.py -v`. It runs actual grammar checks rather than loading a model.
