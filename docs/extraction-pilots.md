# Extraction pilots

These opt-in pilots leave the production system prompt and model profiles unchanged. Run Qwen on A1 and A8 with the latest frozen corpus and its schema. All eight fields are included.

| Output | Extraction prompt | Input batch | Semantic consolidation |
| --- | --- | --- | --- |
| baseline | Current | One chunk | No |
| 1-new-prompt | Revised distinct-concept paragraphs | One chunk | No |
| 2-merge | Current | One chunk | Yes |
| 3-larger-batches | Current | Two consecutive chunks | No |
| 4-new-prompt-merge | Revised | One chunk | Yes |
| 5-new-prompt-larger | Revised | Two consecutive chunks | No |
| 6-all | Revised | Two consecutive chunks | Yes |

Four extraction setups provide these seven outputs. A merge variant reuses exactly the raw extraction occurrences from its corresponding unmerged variant, rather than generating another extraction. Existing final runs are not changed. A fresh baseline controls for the latest schema.

Larger batches retain the same 2,500-character chunks, overlap, evidence IDs and document order, grouping two chunks per request. An odd final chunk runs alone. All model settings, including Qwen thinking mode and its 4,096-token output reservation within the 8,192-token context, remain unchanged. All extraction requests must pass the server tokenizer check before any generation. Requests are never truncated. If two chunks exceed the budget, preparation fails before generation; revise the common plan explicitly rather than silently changing one variant.

After a complete field extraction, the semantic step receives every original value occurrence with its evidence and a stable source ID, before identical text is merged. This protects cases where identical labels refer to different models or conditions. It proposes canonical values, source-ID groups, and reasons. The application rejects unknown IDs, omitted IDs, repeated IDs inside a group, blank values and repeated identical groups. Original quotations and metadata are copied from the saved records, never generated. An item containing multiple concepts may map to several groups so an additional concept is not dropped. The complete field must fit the context budget; otherwise the merge is recorded as failed without generation. There is no hidden truncation or hierarchical fallback.

Source-ID coverage and structural validation cannot establish that a merge is semantically justified or that all components were preserved. Review proposed groups, their reasons and source evidence. Compare incorrect merges, missed duplicates, reference coverage and distinct valid findings, not only output counts. Unmerged results, reasoning, raw responses, source mappings and token checks remain available.

The runner records failures without retries and supports resuming only pending calls. A failed or interrupted attempt is preserved. Failed variants have a null total value count, so missing outputs cannot appear as successful reductions.

The A1/A8 matrix plans 1,008 extraction calls and at most 48 semantic consolidation calls. These are full-field article pilots, not six individual requests. The paired variants avoid repeating extraction just to add consolidation.

Offline preparation makes no server calls:

```sh
PYTHONPATH=src "$SCRATCH/slr-client-venv/bin/python" scripts/run_pilot_matrix.py \
  --corpus data/final-corpus-v3 --run-dir runs/pilot-matrix-qwen-001 --offline-plan
```

After Qwen is served, verify all token budgets without generation:

```sh
PYTHONPATH=src "$SCRATCH/slr-client-venv/bin/python" scripts/run_pilot_matrix.py \
  --run-dir runs/pilot-matrix-qwen-001 --resume \
  --server-log-dir runs/SERVER-LOG-DIRECTORY --prepare-only
```

Run the frozen suite with the same command without `--prepare-only`. Save console output in a separate log. Resume uses the configuration and inputs saved in the run directory and verifies their hashes and code identity. Summary: `comparison.json`; individual outputs: `variants/`; merge decisions: `merges/`; extraction audits: `extractions/`.

Inside an allocated Slurm job, `bash scripts/launch_pilot_matrix.sh` can start a dedicated Qwen server and execute the frozen suite. It requires an idle GPU and port 8000, preserves any existing compute process, and uses the existing scratch environments. It does not submit, cancel or change an allocation. It stops only the server process it started when the runner exits.
