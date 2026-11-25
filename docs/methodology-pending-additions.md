# Methodology additions to write later

## Models and Experimental Setup

Place this section between Extraction Pipeline and Evaluation Framework.

### Model Selection

Explain the selection criteria and identify the three checkpoints, model families, parameter counts, weight quantization, and pinned revisions. Record local execution on the available PCAD GPU as a selection constraint. The third model remains a candidate until it passes a live extraction check.

### Inference Configuration

Document the shared settings and the settings specific to each model. Preserve Qwen3-14B-AWQ's selected configuration, with thinking enabled, a 4,096-token output budget including reasoning, and an 8,192-token context window. Record Llama's selected direct-generation profile and its output budget. Describe the comparison as an evaluation of the configured extraction models. Use the actual finalized profiles for the final text.

### Execution Setup

Document PCAD hardware, vLLM and dependency versions, and the saved server launch configuration. Describe the token check before generation and one request per field and chunk.

The agreed execution plan is one complete pipeline run for each of ten articles with each of three models, for 30 article-level executions. Each run covers all eight fields with the same article text, schema, chunking settings, prompts, validation, and consolidation. Each article run contains multiple model calls. Model-specific inference settings come from the selected profile. Failures are recorded without automatic retries.

The eventual thesis text should describe completed executions in past tense after checking these details against the run records.

## Raw Overleaf paragraph to integrate

~~~latex
Each of the three models processed all ten articles once, resulting in 30 article-level executions. Every execution covered the eight extraction fields using the same article texts, extraction schema, chunking settings, and prompts. The pipeline sent one request for each combination of a field and a chunk, so a single article-level execution involved multiple model calls. Each model used its specified inference configuration, and failed calls were recorded without automatic retries.
~~~
