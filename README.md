# Thesis mini-benchmark for information extraction

The benchmark uses AOE as its primary task for structured extraction from long and multi-document contexts. DocRED provides a complementary test of document-level relation extraction. The AOE subset is English-language, length-bounded, and stratified across two Academic tasks and one Medical task. Ten test instances per task make individual error inspection practical and give each task the same representation. The sample supports descriptive comparisons within this subset of the original benchmark. [AOE paper](https://aclanthology.org/2026.aacl-long.160/)

The dataset builder uses Python 3.11 or later and the standard library. Dataset construction and validation require zero paid API calls.

## Build and validate

Run these commands from the repository root.

~~~sh
python build_dataset.py --dataset all --seed 42
python build_dataset.py --dataset all --validate-only
~~~

Use `--dataset docred` or `--dataset aoe` to build one dataset. Run `python build_dataset.py --help` for the sample-size flags and `--aoe-max-tokens` (default 100,000). The initial build downloads missing pinned sources. Subsequent builds reuse verified files in `data/raw/`. Validation reads the sampling settings saved in each manifest, rebuilds the expected outputs in memory, and compares every artifact byte for byte. It uses only the local cache and exits with status 1 on error. A failed build for one dataset preserves its previously valid output.

To rebuild AOE alone with the explicit compact settings, use `python build_dataset.py --dataset aoe --aoe-pilot-size 6 --aoe-test-size 30 --aoe-max-tokens 100000 --seed 42`. `--validate-only` also recognizes the historical AOE manifest without a strategy field and reproduces it with its saved v1 settings. New builds use `stratified-aoe-compact-v2`. The processed dataset paths disable Git newline conversion to preserve the verified bytes across checkouts.

## Source releases

- **DocRED** uses the human-annotated development split, with 998 documents and 96 relation types. The compressed files at Hugging Face revision `7985b4e0371e6c61a756feb41b7b27becf71c666` decompress to the same bytes as the files linked from the authors' repository. [Official DocRED repository](https://github.com/thunlp/DocRED/tree/master/data) · [Pinned development data](https://huggingface.co/datasets/thunlp/docred/tree/7985b4e0371e6c61a756feb41b7b27becf71c666/data)
- **AOE** uses the root `all_AOE_tables.jsonl` at revision `9ff4acb5478180b5edd5397c9209af8c81389333`. The root file contains 447 records across four domains. The dataset card points to a separate 373-record file that omits Medical. The release's `documents.tar` is a ZIP with Academic and Financial Markdown. Medical Markdown is provided under `medical/`. The pinned release contains document references and gold tables, with no dedicated evidence annotations. The evaluator's alignment columns are taken from revision `28a4d6b0937dbfc55a425392b6bb5c7f5789a8b4`. [Pinned AOE data](https://huggingface.co/datasets/tianyumyum/AOE/tree/9ff4acb5478180b5edd5397c9209af8c81389333) · [Pinned evaluator configuration](https://github.com/tianyumyum/AOE/blob/28a4d6b0937dbfc55a425392b6bb5c7f5789a8b4/config/task_config.yaml)

## Sampling and token estimates

Both datasets rank seeded candidates using the SHA-256 digest of `seed:group:id`, followed by the original ID to break ties. The default seed is 42.

- **DocRED.** First select 10 test documents with at least 24 entity clusters or 32 mentions. These cutoffs are the nearest-rank 75th percentiles of the full split. From the remaining documents select 10 with more single-sentence than multi-sentence evidence annotations, followed by 10 with the reverse distribution. The dominance calculation uses relations with evidence. All original evidence lists, including empty lists, stay in the gold. Sample 5 pilot documents from the remainder. Evidence sentence count serves as a sampling proxy for the distribution of supporting evidence.
- **AOE.** Use the original English Citation Context (`academic_0`), Methodology Performance (`academic_1`) and Medical (`medical_0`) records only. Eligible records have complete ordered Markdown references, consistent schemas and gold rows, and a source estimate within the cap. Each task contributes two pilots and ten tests. Keep `academic_PMD_1_en` and `medical_fmed-12-1607970_table_5_en` as pilots. Split isolation by record ID, source path, document content and identifiable source group is mandatory.

AOE task-specific length boundaries are the full eligible pool's observed values at ranks `ceil(n/3)` and `ceil(2n/3)`. Lengths equal to a boundary go in the lower stratum. The test targets three short, four medium and three long records per task. The first feasible pilot assignment meets that allocation for all three tasks. Pilot pairs favor lower reuse and source lengths near P20 and P60. A bounded search checks their test capacity and records any necessary reallocation. Test selection prioritizes source diversity, structural variation in document counts, rows, schema widths and informative cells, then retention of baseline tests and seeded ranking. Failure diagnostics distinguish bounded-search exhaustion from proven insufficiency. Length categories are relative to each task.

Medical groups use the record prefix before the final offset and language when it agrees with `benchmark_name`. Methodology uses the original `benchmark_name`. Citation has no reliable group and uses document identities. The default sample has ten distinct Medical test table groups, yet different tables can come from the same article. Custom pilot sizes reserve the two mandatory seats and allocate additional seats to the least represented task in canonical order. Custom test sizes allocate cyclically to the three tasks and use largest remainder with weights `3:4:3` for the length preference. Hard constraints remain in force. Infeasible builds exit with a diagnostic and preserve the previous output.

The token estimate is `ceil(UTF-8 bytes / 4)` per source document, summed across all referenced documents for each instance. This is a model-independent approximation and can differ from the count produced by an LLM tokenizer. AOE uses the original Markdown bytes. For DocRED, the byte count uses the source token sequence, with a space between tokens and a newline between sentences. The original DocRED token count is recorded separately. The estimates cover source text and exclude prompt overhead.

## Dataset files and prompt allowlist

~~~text
data/
  raw/
    docred/                     # Pinned development split and vocabulary
    aoe/                        # Pinned tables, document ZIP, Medical index and selected Medical files
  relation_extraction/
    pilot.jsonl
    test.jsonl
    relations.json
    manifest.json
  table_extraction/
    pilot.jsonl
    test.jsonl
    manifest.json
    documents/                  # Original Markdown bytes keyed by SHA-256
~~~

DocRED JSONL records retain the original `title`, `sents`, `vertexSet`, and `labels`, plus an ID derived from the zero-based source index. AOE records retain their upstream IDs, task, query, table schema, original gold rows, and ordered Markdown references. Remaining upstream fields are kept under `source_metadata`. Any primary keys explicitly declared by the source remain in the record. The evaluator's alignment column names are stored separately as `key_columns`. AOE reference paths are relative to `data/table_extraction/`. Distinct source paths can refer to the same stored Markdown when their contents are identical.

Future extraction methods must construct prompts from the following allowlist. Dataset records contain evaluation fields, so prompts must use the allowlist instead of serializing an entire record.

| Dataset | Allowed in extraction prompts | Evaluation and audit only |
| --- | --- | --- |
| DocRED | `title`, `sents`, entity clusters and mentions in `vertexSet` including entity types, and the complete vocabulary in `relations.json` | `labels` including relation triples and gold evidence, and source IDs, split, strata, lengths, hashes, and other sampling metadata |
| AOE | `query`, ordered source Markdown and original source names, and the `name` and `about` of the original schema columns | `answers`, any upstream gold evidence, evaluator alignment metadata such as `key_columns` and `valid_type`, and record IDs, domain and task labels, split, source groups, `source_metadata`, lengths, hashes, and other sampling metadata |

Manifests record pinned revisions, verified source hashes, selected IDs, group or task membership, exclusions, overlap, and length statistics by split and task or sampling group. AOE counts JSON nulls and blank or whitespace-only strings as missing cells. It counts literal `N/A` separately and leaves every gold value intact.

## Default build results

The seed-42 build covers **71 instances** and **1,472,032 estimated source tokens**. The 60 test instances yield 360 extraction runs across the six configurations per backbone, or 720 runs for two backbones. Agent trajectories determine the number of underlying API calls. Length statistics below use estimated tokens per instance.

| Dataset | Split | Instances | Min | Mean | Median | Max | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DocRED | Pilot | 5 | 188 | 249.600 | 259 | 286 | 1,248 |
| DocRED | Test | 30 | 173 | 297.533 | 288 | 491 | 8,926 |
| AOE | Pilot | 6 | 10,441 | 33,001.167 | 30,505.5 | 60,411 | 198,007 |
| AOE | Test | 30 | 14,189 | 42,128.367 | 40,098.5 | 99,740 | 1,263,851 |

| DocRED group | Instances | Entities | Relations | Distinct types | Estimated tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pilot | 5 | 105 | 48 | 17 | 1,248 |
| High complexity | 10 | 256 | 86 | 29 | 3,612 |
| Single-sentence majority | 10 | 196 | 87 | 29 | 2,593 |
| Multi-sentence majority | 10 | 196 | 152 | 44 | 2,721 |

The DocRED sample contains 753 entity clusters, 1,056 mentions, 373 relations, and 67 distinct relation types. The vocabulary retains all 96 types. Across the sample, 6 relations have zero evidence sentences, 197 have one, 130 have two, 26 have three, 11 have four, and 3 have five.

| AOE split and task | Instances | Source paths | Rows | Cells | Missing | Estimated tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pilot · Citation Context | 2 | 6 | 4 | 16 | 0 | 97,932 |
| Pilot · Methodology Performance | 2 | 5 | 5 | 20 | 4 | 66,144 |
| Pilot · Medical | 2 | 8 | 8 | 87 | 0 | 33,931 |
| Test · Citation Context | 10 | 41 | 59 | 236 | 0 | 616,384 |
| Test · Methodology Performance | 10 | 27 | 27 | 108 | 17 | 433,576 |
| Test · Medical | 10 | 46 | 46 | 550 | 11 | 213,891 |

The pinned pool contains 36 eligible Citation, 30 Methodology and 73 Medical instances at the default cap. The tertile boundaries are 45,032 and 64,500 for Citation, 35,555 and 49,153 for Methodology, and 17,606 and 25,006 for Medical. The compact selection has 133 distinct source paths and 133 distinct Markdown contents. Its pilot and test share zero record IDs, paths, source contents or identifiable groups. Compared with the previous test, it keeps nine cases, adds 21 and removes three. Two of the removed tests become pilots. The third is a Medical record that shares a table family with a retained test and contains different filenames with the same Markdown bytes.

AOE has 149 gold rows and 1,017 cells across both splits. The 32 blanks, zero nulls and one literal `N/A` retain their upstream values. Test tables contain 676 non-key cells. Four Citation test records have 11 repeated key occurrences beyond their first appearances. The official Methodology configuration treats `result` as numeric and omits the schema's `models_and_settings` column. The Medical configuration lists `source_doc` as a key and leaves the target list empty. Schema `valid_type` declarations, including explicit exact and fuzzy types, stay separate from the official evaluator settings. These cases are documented for evaluation design. Gold cell counts describe table structure. Analyses should use instances as the comparison unit and account for related sources.

Validated cached rebuilds reproduce all 136 AOE files byte for byte. The four DocRED artifacts match the baseline exactly. To reproduce the full 139-record structural audit, selected-versus-baseline comparison and 71-record method feasibility matrix, prepare the local vocabulary as described in the DeepRead section and run `python audit_aoe.py`. It validates the AOE artifacts and writes the reports under `results/dataset_audit/`. The matrix uses inference-only inputs and performs zero provider calls.

## Milestone 2 — VCL FullDocument extraction

The FullDocument baseline calls VCL's original `estrai_semantico(context, query, llm, language)` from the `parallelization` submodule at commit `6b8539edaf55e621f6e551c58e32a065a28da4cf`. The adapter loads the operator, its converters, and the file handler. The benchmark supplies the extraction target and the complete source context directly to the operator. Planning, retrieval, Executor orchestration, per-document calls, and Integra are outside the experimental boundary. A multi-document AOE instance uses one call for all its documents in their original order. [Pinned VCL source](https://github.com/unimib-datAI/VCL/tree/6b8539edaf55e621f6e551c58e32a065a28da4cf)

The shared interface is `extract(task, documents, llm)`. The runner projects dataset records into the inputs listed above. `prompts.py` defines the English task instructions and JSON output contracts for use by later methods. The VCL adapter wraps the source text in VCL-style document blocks and passes the result through the operator's preformatted-string interface. This preserves original casing, scientific notation, and Markdown, which the original list formatter lowercases. The English templates preserve the original prompt's emphasis on complete, objective, source-grounded extraction and request JSON suited to the two datasets. They use the original operator's target and context state.

### Install and run offline

Use Python 3.11 and Git with the pinned submodules initialized. The requirements pin the OpenAI SDK for live requests, python-dotenv for local configuration, spaCy for the original file handler's import, and pytest for the offline suite. The extraction path leaves the Italian spaCy model unloaded.

~~~powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -m pytest tests/ -q
& .\.venv\Scripts\python.exe .\benchmark.py --method vcl --dataset docred --instance docred-dev-0244 --dry-run
& .\.venv\Scripts\python.exe .\benchmark.py --method vcl --dataset aoe --instance academic_PMD_1_en --dry-run
~~~

Use `--split pilot` in place of `--instance` to simulate a whole pilot split. Dry runs invoke the actual VCL operator with a simulated LLM, use zero API requests, and read no credentials. Each run writes a JSONL file under the ignored `results/` directory. The `calls[].messages` field contains the complete rendered system and user messages. The result also stores the instance and split, prompt version and VCL commit, requested and reported model, raw output, structural validation status, errors, VCL invocation and API attempt counts, timing, and provider usage when available. The empty predictions in dry runs are simulator fixtures. Incomplete responses retain their available raw text, and failed predictions are recorded explicitly.

### Manual Gemini smoke test

Set `GEMINI_KEY` in the local `.env` or process environment. The runner uses `gemini-3.1-flash-lite` by default and sends the request to Google's Gemini Developer API. Google lists both Flash-Lite models below on the Free Tier. Use an API key from a Free Tier project. Each `--live` command allows one explicit pilot instance and one provider attempt. [Gemini pricing](https://aistudio.google.com/docs/pricing) · [Gemini compatibility API](https://aistudio.google.com/docs/openai)

~~~powershell
Set-Location -LiteralPath 'C:\Users\tomma\Desktop\magistrale\Secondo Anno\MiniBench_Relation_Extraction'
& .\.venv\Scripts\python.exe .\benchmark.py --method vcl --dataset docred --instance docred-dev-0244 --live --max-input-tokens 120000 --max-output-tokens 4096
~~~

If 3.1 is unavailable for your project, rerun the command with `--model gemini-3.5-flash-lite`. You can also set `GEMINI_MODEL` in `.env`. To opt back into OpenAI, pass `--provider openai` and set `OPENAI_MODEL` plus either `OPENAI_API_KEY` or `OPEN_AI_KEY`.

The default limits are 120,000 estimated input tokens and 4,096 output tokens. Before sending a live request, the runner prints the model, rendered UTF-8 size, input estimate, and output limit. It estimates input tokens using `ceil(UTF-8 bytes / 4)` over the roles and content of every rendered message. The estimate includes instructions, schema, and documents, and can differ from the provider's tokenizer count. Oversized prompts are preserved in the local trace and rejected before an API attempt. The client sends the complete prompt with SDK retries disabled. Actual usage and the local estimate appear in separate fields. Gemini uses the provider's sampling defaults. The OpenAI Responses path sends temperature zero for the supported configurations listed in the client. [Responses API](https://developers.openai.com/api/reference/python/resources/responses/methods/create)

## Milestones 3–3.1 — DeepRead

The adapter calls the original `run_agent()`, system prompt builder, Markdown parser, search tools and `read_section()` at DeepRead commit `25360c9f109cdcd29785bbef7e6a36963b50b374`. The agent starts with a directory of source nodes. DocRED has one node with one numbered sentence per paragraph. AOE keeps the parser's section hierarchy, table text and paragraph order. The adapter preserves Markdown lines with recognized images as text, including captions and links. All modes use the `structured-extraction-en-v2` task instructions, inference allowlist and structural output checks. [Pinned DeepRead source](https://github.com/Zhanli-Li/DeepRead/tree/25360c9f109cdcd29785bbef7e6a36963b50b374)

| Configuration | Agent tools | Retrieval |
|---|---|---|
| DeepRead-BM25 (default) | `bm25_search`, `read_section` | Original lexical search |
| DeepRead-Vector | `vector_search`, `read_section` | Original cosine search over OpenAI paragraph embeddings |
| DeepRead-Hybrid | `hybrid_search`, `read_section` | Original score normalization and fusion, 30 candidates per branch with weights 0.5 and 0.5 |

Set `--retrieval bm25|vector|hybrid` and `--retrieval-top-k` (default 2). ReadSection takes one document ID and one node ID per call. An invalid ID returns the valid IDs for that lookup. These are variants of the same DeepRead architecture. The paper's semantic retrieval pipeline includes a reranker that is outside this milestone. Use the same generation model across methods in final comparisons and record the retrieval and embedding settings. [DeepRead paper](https://arxiv.org/abs/2602.05014)

### Providers and accounting

Gemini remains the default generation provider, with `GEMINI_KEY` and optional `GEMINI_MODEL`. The Chat Completions path preserves tool IDs, parallel call order and thought signatures. The OpenAI path uses Responses with `store=False`, truncation disabled, and explicit chronological replay of output items and tool results. It preserves encrypted reasoning items and the original function call IDs. Set `OPENAI_MODEL` or pass `--model gpt-6-luna` for OpenAI generation. Vector and Hybrid use OpenAI embeddings with either generation provider. OpenAI credentials come from `OPENAI_API_KEY` or `OPEN_AI_KEY`, with environment variables searched before `.env`. BM25 uses zero embedding requests. [Gemini compatibility](https://aistudio.google.com/docs/openai#function-calling) · [OpenAI function calling](https://developers.openai.com/api/docs/guides/function-calling) · [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna)

The generation limits are 120,000 estimated input tokens per request, 250,000 cumulative estimated input tokens, 4,096 output tokens per request and 10 rounds. DeepRead estimates request input as `ceil(serialized UTF-8 bytes / 4)`. The estimate includes schemas, history, and any replayed encrypted reasoning. The JSONL fields `llm_calls`, `api_attempts` and `usage` cover generation. `embedding_api_attempts`, `embedding_usage` and `method_trace.embeddings` report indexing and query embedding counts, latency, cache events and errors. Provider usage stays unknown when a contribution is missing. Results include request snapshots, retrieval settings, tool search scores and paragraph coordinates. Live execution requires one explicit pilot ID. Automatic retries are disabled. Configure and enforce a spending limit before final experiments.

### Prepare the local embedding tokenizer

Vector and Hybrid use `tiktoken==0.14.0` and the same `cl100k_base` encoding for `text-embedding-3-small` (default, 1,536 dimensions) and `text-embedding-3-large` (3,072 dimensions). MemAgent uses the same vocabulary for chunking and memory capacity. Run this preparation once from the project root. Subsequent tokenizer loads read only the verified local file. BM25 does not need this file. [Embedding tokenizer and dimensions](https://developers.openai.com/api/docs/guides/embeddings) · [Official vocabulary checksum](https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py)

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
$tokenizerDir = Join-Path (Get-Location) 'cache\tokenizers'
New-Item -ItemType Directory -Path $tokenizerDir -Force | Out-Null
$vocabulary = Join-Path $tokenizerDir 'cl100k_base.tiktoken'
if (-not (Test-Path -LiteralPath $vocabulary)) {
    Invoke-WebRequest -UseBasicParsing -Uri 'https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken' -OutFile $vocabulary
}
$expectedSha = '223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7'
if ((Get-FileHash -LiteralPath $vocabulary -Algorithm SHA256).Hash -ne $expectedSha) {
    throw 'The local vocabulary failed the SHA-256 check.'
}
```

The client counts each embedding input with `encode_ordinary()` before sending it. It checks 8,192 tokens per text, 2,048 inputs and 300,000 tokens per request. The default `--embedding-batch-size` is 32. `--max-embedding-input-tokens` defaults to 100,000 counted tokens and `--max-embedding-api-attempts` to 24 requests. Both budgets cover indexing and query requests together. Oversized input and provider failures stop the selected variant. [Embeddings request limits](https://developers.openai.com/api/reference/resources/embeddings/methods/create)

Live document vectors are cached in `cache/embeddings/` as atomically written NumPy files. Each key includes a hash of the exact embedding texts, local coordinates, model, dimensions, tokenizer, preprocessing version and DeepRead revision. The cache restores current document IDs when assembling the index. Compatible Vector and Hybrid runs and different generation providers share document vectors. Query embeddings are generated on demand. Dry runs use synthetic vectors and keep the live cache untouched.

### Corpus token inspection

The counts use the original `extract_embedding_inputs()` text, including DocRED sentence numbering. Indexing totals include repeated document references.

| Dataset | Split | Paragraphs | Indexing tokens | Largest paragraph | Over 8,192 tokens |
|---|---|---:|---:|---:|---:|
| DocRED | Pilot | 32 | 1,214 | 92 | 0 |
| DocRED | Test | 253 | 8,728 | 104 | 0 |
| AOE | Pilot | 1,865 | 181,563 | 2,202 | 0 |
| AOE | Test | 13,584 | 1,193,397 | 8,510 | 1 |

The eleven pilots project 182,777 cold-cache indexing tokens. For AOE alone, cold indexing projects 66 pilot batches and 474 test batches before applying rejection rules. That workload covers document indexing. Query usage depends on the run.

A single cold indexing pass on the six AOE pilots projects about USD 0.0036 with `text-embedding-3-small` or USD 0.0236 with `text-embedding-3-large`, using 181,563 reference tokens at USD 0.02 and 0.13 per million tokens respectively. Query embeddings, repeated indexing and generation usage are outside this estimate. [Small embedding model](https://developers.openai.com/api/docs/models/text-embedding-3-small) · [Large embedding model](https://developers.openai.com/api/docs/models/text-embedding-3-large)

The oversized paragraph is in `medical_antibiotics-14-00365_table1_0_en`, at `(doc_id=5, node_id=8, paragraph_index=0)`. The paragraph stays intact and Vector and Hybrid reject the instance. Five Academic tests exceed 24 indexing requests with a cold cache. `academic_13_0_en` and `academic_41_0_en` require 29 each, `academic_5_0_en` requires 37, `academic_22_0_en` requires 36, and `academic_CIFAR-10_1_en` requires 26. `academic_4_0_en` requires 24, exhausting the current default before a fresh query. All six AOE pilots fit the static indexing constraints. BM25 is compatible with all selected Markdown. VCL's largest complete AOE prompt is 100,225 estimated input tokens under its 120,000 limit. The benchmark keeps these cases and records method feasibility for the experimental budget decision.

### Offline verification

The pytest suite uses local tokenizer fixtures and mocked SDK transports. Pilot dry runs use the verified local vocabulary for Vector and Hybrid. They run the original search and ReadSection tools and record simulated final JSON.

```powershell
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -m pytest tests/ -q
foreach ($dataset in 'docred','aoe') {
    foreach ($retrieval in 'bm25','vector','hybrid') {
        & .\.venv\Scripts\python.exe .\benchmark.py --method deepread --dataset $dataset --split pilot --retrieval $retrieval --dry-run
        if ($LASTEXITCODE -ne 0) { throw "Dry run failed for $dataset / $retrieval" }
    }
}
```

In the Vector trace for `docred-dev-0244`, 212 document tokens and 9 query tokens precede the ReadSection call for paragraph 5 of node 1. In the Hybrid trace for `academic_PMD_1_en`, the index covers 21,035 tokens, and ReadSection reads node 1, paragraph 0 in each of the two documents. The scores and outputs in these traces use synthetic vectors or scripted responses.

### Manual OpenAI smoke tests

Run from the project root after setting an OpenAI API key. Vector and Hybrid also need the prepared local vocabulary.

```powershell
& .\.venv\Scripts\python.exe .\benchmark.py --method deepread --dataset docred --instance docred-dev-0244 --retrieval bm25 --provider openai --model gpt-6-luna --live
& .\.venv\Scripts\python.exe .\benchmark.py --method deepread --dataset docred --instance docred-dev-0244 --retrieval vector --provider openai --model gpt-6-luna --embedding-model text-embedding-3-small --live
& .\.venv\Scripts\python.exe .\benchmark.py --method deepread --dataset aoe --instance academic_PMD_1_en --retrieval hybrid --provider openai --model gpt-6-luna --embedding-model text-embedding-3-small --live
```

## Milestone 4 — MemAgent w/o RL

MemAgent processes the documents in order, updates a bounded free-form memory after each chunk, and uses the last memory to answer the task. Each successful update overwrites the previous memory. Memory persists across documents in one instance and resets for every new instance. A one-chunk instance still requires an update and a final call. Forgetting is a possible outcome of the model's update choices. [MemAgent workflow, ablations and prompts](https://arxiv.org/html/2507.02259v2)

The adapter verifies the pinned quickstart at commit `ef4219b23499a069cb00e5daff4c426d4c600851` and reads `TEMPLATE`, `TEMPLATE_FINAL`, `NO_MEMORY`, `RECURRENT_CHUNK_SIZE` and `RECURRENT_MAX_NEW` as Python literals. It adapts the short recurrent loop to the shared synchronous API client in place of the quickstart's `async_query_llm()` transport. The benchmark uses external generative APIs without method-specific reinforcement learning or original RL checkpoints. Its results characterize this prompt-only variant. [Pinned quickstart](https://github.com/BytedTsinghua-SIA/MemAgent/blob/ef4219b23499a069cb00e5daff4c426d4c600851/quickstart.py)

### Input and prompts

The adapter uses the shared inference inputs and source wrappers from VCL. DocRED sentence indices and entity metadata stay available to the update prompt. AOE Markdown text, filenames, tables and document order are preserved. The complete serialized context is split sequentially without overlap or the quickstart's initial context cutoff. A chunk ends at a valid UTF-8 boundary and fits its token limit when encoded independently. Each update includes the source references that intersect the chunk.

Prepare the [local vocabulary](#prepare-the-local-embedding-tokenizer) once. The shared `cl100k_base` reference tokenizer determines chunk boundaries and visible memory length for both generation providers. Request estimates use `ceil(serialized UTF-8 bytes / 4)`. Provider usage is recorded separately.

The update template retains its original framing and introductory instructions. The added system instructions ask for free-form grounded memory, including useful partial evidence, identifiers and source references. The task retains the shared query and metadata. The final template replaces the boxed-answer clause with the shared JSON contract. The final request receives only the task and last accepted memory along with the system instructions. The prompt version is `memagent-prompt-only-v1/structured-extraction-en-v2`.

### Limits and traces

| CLI option | Default for MemAgent |
|---|---:|
| `--chunk-size` | 5,000 reference tokens |
| `--memory-size` | 1,024 visible reference tokens |
| `--max-memory-output-tokens` | 4,096 provider tokens per update |
| `--max-output-tokens` | 4,096 provider tokens for final generation |
| `--max-input-tokens` | 120,000 estimated input tokens per request |
| `--max-total-input-tokens` | 250,000 estimated input tokens per instance |
| `--max-rounds` | 32 calls including final generation |

MemAgent plans one update per chunk and one final call. Preflight rejects known violations. It also logs a conservative upper bound for each unknown memory contribution using 128 JSON bytes per reference token. An upper bound above budget is a warning in the trace. The runner checks the actual serialized prompt estimate again before every request. OpenAI uses independent Responses calls with `store=False` and truncation disabled. Gemini uses independent Chat Completions calls and is the CLI default. Each request is attempted at most once.

The model's output allowance may include reasoning tokens. The adapter checks the visible memory against `--memory-size` and records the full response and token count before stopping on oversize or empty memory. Refusals, incomplete generations, unexpected tools and provider errors also stop the run. The final JSON uses its own output allowance.

The local JSONL records `variant=without_rl` and the planned and processed chunks. Chunk offsets are zero-based half-open ranges in the serialized context. They include byte positions and the token span in the complete context before independent chunk encoding. Calls are tagged `memory_update` or `final_generation`. Each update records the prior, raw and accepted memory, its reference token count and its zero-based call index. Call records include request snapshots, input estimates, status and provider usage. The final phase has its own trace and is the only phase that can supply a prediction. Simulated usage and unreported usage stay unknown.

### Offline verification and corpus coverage

```powershell
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -m pytest tests/ -q
foreach ($provider in 'gemini','openai') {
    foreach ($dataset in 'docred','aoe') {
        & .\.venv\Scripts\python.exe .\benchmark.py --method memagent --dataset $dataset --split pilot --provider $provider --dry-run
        if ($LASTEXITCODE -ne 0) { throw "Dry run failed for $dataset / $provider" }
    }
}
```

Dry runs load the real tokenizer and execute the full loop using distinct scripted memories and an empty JSON prediction. In the DocRED pilot `docred-dev-0244`, the only update receives `No previous memory` and the final call receives `Synthetic memory for chunk 1.` In AOE pilot `academic_PMD_1_en`, five updates pass the latest memory between chunks and the final call receives only `Synthetic memory for chunk 5.`. These responses are fixtures for checking request flow.

| Dataset | Split | Instances | Serialized context tokens | Final task tokens | Largest chunk | Calls per instance |
|---|---|---:|---:|---:|---:|---:|
| DocRED | Pilot | 5 | 236–287 | 1,783–2,458 | 287 | 2 |
| DocRED | Test | 30 | 185–509 | 1,580–2,640 | 509 | 2 |
| AOE | Pilot | 6 | 9,805–49,005 | 147–545 | 5,000 | 3–11 |
| AOE | Test | 30 | 12,942–93,781 | 145–541 | 5,000 | 4–20 |

The eleven pilots plan 56 calls per provider. All 71 instances fit the default round and known input limits for both providers. Three AOE pilots and 19 AOE tests have a theoretical upper bound above the cumulative input limit. The per-instance audit records known overhead, round sufficiency and these warnings separately for both providers.

### Manual smoke tests

Live execution requires one explicit pilot ID, the verified local vocabulary and the selected provider's credentials. Use `OPENAI_API_KEY` or `OPEN_AI_KEY` for OpenAI and `GEMINI_KEY` for Gemini. Each update and the final generation use a separate request, so provider rate limits can interrupt a run.

```powershell
& .\.venv\Scripts\python.exe .\benchmark.py --method memagent --dataset docred --instance docred-dev-0244 --provider openai --model gpt-6-luna --live
& .\.venv\Scripts\python.exe .\benchmark.py --method memagent --dataset aoe --instance academic_PMD_1_en --provider openai --model gpt-6-luna --chunk-size 5000 --memory-size 1024 --live
& .\.venv\Scripts\python.exe .\benchmark.py --method memagent --dataset aoe --instance academic_PMD_1_en --provider openai --model gpt-6-luna --chunk-size 5000 --memory-size 4096 --live
& .\.venv\Scripts\python.exe .\benchmark.py --method memagent --dataset docred --instance docred-dev-0244 --provider gemini --model gemini-3.1-flash-lite --live
```

## Milestone 5 — Recursive Language Models depth 1

The root model explores the serialized documents in a persistent Python REPL and chooses how to decompose the task. It may send selected evidence to independent leaf LLM requests and aggregate their results in Python. A successful cell submits a JSON string through `answer["content"]` and `answer["ready"] = True`. The complete numbered DocRED sentences or AOE Markdown enter the REPL as `context`. The initial root request includes the shared extraction task and context counts. Final predictions are checked by the shared output validator. [RLM paper](https://arxiv.org/html/2512.24601v3)

The adapter verifies the source blobs at upstream commit `e11f1a8f8ee4490686e16dd6463233abe08a07eb` and runs the original `RLM.completion()`. It keeps the upstream loop, code-block and iteration formatting, and in-memory logger. A subclass replaces the environment and model dispatch, adds actual context metadata, and stops on exhaustion. The benchmark uses a networkless Docker REPL, sequential leaf requests, explicit JSON submission, and shared input and call limits. The compact root prompt, including generic protocol examples and exhaustive coverage instructions, and the general-purpose leaf prompt are in [the adapter](methods/rlm_adapter.py). The shared `structured-extraction-en-v2` task contract is used only for the final prediction. [Pinned RLM source](https://github.com/alexzhang13/rlm/tree/e11f1a8f8ee4490686e16dd6463233abe08a07eb)

### Prepare the isolated worker

Initialize the pinned submodules, install the existing project requirements, and use a local Docker Linux/amd64 engine. On Windows this was verified on Docker Desktop with WSL2. Prepare the image explicitly once. RLM checks the local engine and image before any provider call. Execution uses `--pull=never`. If Docker cannot be reached or the image is missing, the CLI reports `sandbox_unavailable`.

```powershell
git submodule update --init --recursive
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
docker info --format '{{.OSType}}/{{.Architecture}}'
$rlmImage = 'docker.io/library/python@sha256:0f6686ddd2ccdb042d2b5b15f1cc6f015b2fdf5dc159fcccd9d4ad9d70904898'
docker pull --platform linux/amd64 $rlmImage
```

Each instance gets a fresh unprivileged container with a read-only root, no network, no host mounts or environment forwarding, 1 CPU, 1 GiB RAM, 64 processes and a 64 MiB writable tmpfs. Docker attaches the host controller to binary stdio without a TTY. A 4-byte length prefix is checked before reading the UTF-8 JSON frame, with a 1 MiB body limit. The controller checks framing, message state, model routing, deadlines and budgets independently of the worker. Cell feedback is capped at 8,000 characters and final submissions at 256 KiB. Failed cells restore the previous answer. The host skips every remaining block of a turn after a successful submission. A subsequent terminal failure invalidates the run.

### Models, limits and traces

OpenAI accepts `gpt-6-luna` and `gpt-6.2-sol`. Gemini accepts `gemini-3.1-flash-lite` and `gemini-3.5-flash-lite`. The selected provider applies to the whole instance. The leaf inherits the root by default, or accepts an explicit `--rlm-sub-model` from the same provider. Results identify homogeneous and heterogeneous runs. Requests preserve the project's sampling policy. Root history is explicit visible text and leaf requests are independent. OpenAI uses stateless Responses and Gemini uses Chat Completions. This text-only variant omits opaque reasoning and signatures from its replay.

| Option | Default |
|---|---:|
| `--rlm-max-iterations` / `--rlm-max-subcalls` | 10 root / 20 leaf |
| `--max-rounds` | 30 root and leaf calls combined |
| `--max-input-tokens` / `--max-total-input-tokens` | 120,000 per request / 250,000 per instance |
| `--max-output-tokens` / `--rlm-max-subcall-output-tokens` | 4,096 each |
| `--rlm-request-timeout` / `--rlm-cell-timeout` / `--rlm-timeout` | 60 s / 120 s / 600 s |

Budgets use `ceil(serialized UTF-8 bytes / 4)` for input estimates. Every leaf batch is checked before any of its requests is sent. Its elements count separately and run sequentially. The request deadline observes the remaining cell and instance time. A trusted host subprocess supervises the shared SDK request and the controller can stop it independently of the SDK timeout. Provider requests have zero automatic retries. If a timeout occurs after dispatch, reported usage may be unknown.

Local JSONL records `variant=depth_1`, effective limits, prompt hashes, root and leaf request payloads, parent call IDs, REPL feedback and truncation, explicit submission and termination. Estimated input and provider usage are separate. Usage summaries are available by phase and model. Dry-run tokens are estimates only.

### Offline verification

Run the integration tests with the Docker prerequisite required and execute the eleven pilot records with both providers. This runs the actual upstream loop and the real worker, with scripted responses at the shared client boundary. In each pilot the root probes the context, issues two leaf requests from a Python loop, then uses persistent findings to submit a simulated JSON result. The verified traces contain 66 root and 44 leaf generations across 22 RLM pilot records, with zero API attempts. The largest initial frame measured 403,332 bytes including the prefix, across all 71 instances. Actual trajectory lengths depend on the run.

```powershell
& .\.venv\Scripts\python.exe -m pip check
$env:MINIBENCH_REQUIRE_RLM_DOCKER = '1'
& .\.venv\Scripts\python.exe -m pytest tests/ -q
foreach ($provider in 'gemini','openai') {
    foreach ($dataset in 'docred','aoe') {
        & .\.venv\Scripts\python.exe .\benchmark.py --method rlm --dataset $dataset --split pilot --provider $provider --dry-run
        if ($LASTEXITCODE -ne 0) { throw "RLM dry run failed for $dataset / $provider" }
    }
}
```

### Manual smoke tests

Live RLM requires one explicit pilot ID and the selected provider key, using the existing environment or local `.env`. A model may stop early, miss evidence or exceed a budget. A run succeeds only with an explicit valid submission. Use homogeneous backbones in the main comparison and report any heterogeneous settings separately.

```powershell
& .\.venv\Scripts\python.exe .\benchmark.py --method rlm --dataset aoe --instance academic_PMD_1_en --provider openai --model gpt-6-luna --live
& .\.venv\Scripts\python.exe .\benchmark.py --method rlm --dataset docred --instance docred-dev-0244 --provider gemini --model gemini-3.1-flash-lite --live
& .\.venv\Scripts\python.exe .\benchmark.py --method rlm --dataset aoe --instance academic_PMD_1_en --provider openai --model gpt-6.2-sol --rlm-sub-model gpt-6-luna --live
```

## Milestone 7 — Offline evaluation

Evaluate previously saved predictions without running extraction. Use `--synthetic` for dry-run or synthetic fixture records. This flag marks the entire evaluation as synthetic. The evaluator reads datasets and input logs without modifying them.

```powershell
& .\.venv\Scripts\python.exe .\evaluate.py --predictions .\results\saved.jsonl --dataset-root .\data
& .\.venv\Scripts\python.exe .\evaluate.py --experiment .\results\experiment --dataset-root .\data --protocol full-schema-deterministic-v1
```

Both forms support `--method`, `--instance-id`, `--run-id`, `--config` and `--output`. The default output is `results/evaluations/<evaluation-id>/`. An identical build can reuse a directory. Publishing refuses to replace different artifacts at an existing path. The default policies are in `configs/evaluation_v1.json`.

The legacy JSONL importer records the input SHA-256 and line and binds each run to the explicitly supplied dataset snapshot. For the future runner, `experiment_manifest.json` uses `schema_version: experiment-v1`, `dataset_snapshots` mapping dataset names to processed-tree SHA-256 identities, `predictions` containing relative `path` and `sha256` pairs, and `planned_runs` containing run identities. Each `run-v1` prediction wrapper carries `run_id`, `attempt_id`, integer `attempt` and the existing extraction `result`. Only attempt 1 contributes to this evaluation. Planned runs missing that attempt stay pending. The manifest hashes are checked before scoring.

### DocRED scores

Relations are directional sets of `(h, r, t)` per document. A duplicate prediction counts once in the metric, with its first evidence list used for scoring. The detail file retains all occurrences. Evidence is the set of `(h, r, t, sentence_index)` items, evaluated across all relations end to end and separately on correctly matched relations. A relation score uses `precision = TP / predicted`, `recall = TP / gold` and `F1 = 2 * TP / (predicted + gold)`. Evidence uses the same formula on evidence sets. Micro scores sum counts before dividing. Macro scores average non-null instance scores. Two empty sides produce null metrics. A single populated side with zero credit gets F1 zero and both precision and recall zero. Ign F1 is outside this evaluation protocol. [Official DocRED scorer](https://github.com/thunlp/DocRED/blob/master/code/evaluation.py)

### AOE protocols and row alignment

| Protocol | Targets and credit |
|---|---|
| `full-schema-deterministic-v1` | All original non-key columns, with deterministic credit 0 or 1. This is the current primary protocol. |
| `full-schema-calibrated-v1` | Same columns, with semantic credit available for eligible text. The implementation uses synthetic judge fixtures. A live primary requires successful pilot calibration. |
| `aoe-compatible-exact-v1` | Restricted exact profile for Academic, with official configured target columns and fixed-slot denominators. |

The restricted profile covers well-formed unique keys and supported scalar values. It follows the official exact key and text rules and numeric comparison with the upstream 1e-6 absolute and 1e-5 relative tolerances. It returns `not_applicable` for empty Medical targets, duplicate or incomplete keys and unsupported numeric fields. The upstream exact merge can produce multiple pairings for duplicate keys. Column remapping and the original LLM matcher are outside this parity profile. [Pinned AOE configuration](https://github.com/tianyumyum/AOE/blob/28a4d6b0937dbfc55a425392b6bb5c7f5789a8b4/config/task_config.yaml) · [Pinned AOE evaluator](https://github.com/tianyumyum/AOE/blob/28a4d6b0937dbfc55a425392b6bb5c7f5789a8b4/src/eval/eval_parallel.py)

Full-Schema row recovery first uses unique exact keys and then normalized keys. Normalization uses NFC, collapses whitespace in text keys and casefolds titles. Filename stem aliases are resolved only against a unique original `.md` filename. Fuzzy matching for remaining Academic title keys requires a Levenshtein similarity of at least 0.95, titles of eight or more characters, matching numbers and other key fields, and a reciprocal best candidate separated from its next alternative by at least 0.03. Complete-key collisions retain all admissible pairs. Identical raw prediction rows contribute at most one candidate and every copy remains in the denominators.

If the maximum cardinality of the key-only matching is `M`, then Row Precision is `M / predicted_rows`, Row Recall is `M / gold_rows`, and Row F1 is `2 * M / (predicted_rows + gold_rows)`. Key recovery can succeed with uncertain identity between individual occurrences. Rows without an admissible key are recorded as unmatched.

### AOE cell scores and ambiguity

Let `G` and `P` be the numbers of informative target cells in all gold and predicted rows, including unaligned and duplicate rows. Let `S` be the sum of credit on informative pairs in an assignment. The informative metrics are `S/P`, `S/G` and `2*S/(P+G)`. Fixed-slot scores use `gold_rows * target_width` and `predicted_rows * target_width` as denominators. A same-category missing pair can get fixed-slot credit, while a missing row contributes no credit. The semantics for empty denominators are the same as for DocRED.

For each ambiguous group, integer min-cost flow finds the exact minimum and maximum credit at maximum cardinality. The primary instance score uses the actual minimum. Each objective stores both witnesses, with separate informative and fixed-slot results. `alignment_sensitivity` is upper minus lower F1. The hybrid protocol needs eligible credits on alternative edges too. Missing fixture decisions keep the hybrid limit pending. Judge errors leave it unavailable. Alternative witnesses record possible pairings and retain the original row indices.

The missing-value policy is column over task over default. Defaults distinguish blank, null, literal `N/A`, `not reported` and `not applicable`. Matching uses the whole marker after whitespace and case normalization. Explicit negative values such as `None` and `No improvement`, zero and `false` remain informative by default. Numeric columns compare finite scalars using `|a-b| <= max(atol, rtol * max(|a|, |b|))` with both tolerances defaulting to `1e-6`. Configured integer columns require exact integer equality. Unit conversion requires explicit scales for both units. Matching compound numeric text can get literal credit, with no numerical interpretation. Raw values stay in the detail records.

### Semantic fixture contract

To exercise the hybrid protocol offline, use `--synthetic --protocol full-schema-calibrated-v1 --judge-fixture <jsonl>` and optionally `--judge-cache <directory>`. Each fixture row has a `context` with `task`, `query`, `column`, `description`, `gold` and `prediction`, and a `response` with `verdict`, `score` and `explanation`. Scores are 1 for `equivalent`, 0.5 for `partial` and 0 for `contradictory` or `unrelated`. The normalized judge trace records requests, results and errors. The context excludes method, extraction model and trajectory. Successful responses are cached by context, rubric, settings, protocol and synthetic fixture identity. A missing or invalid response receives no substituted score.

Pilot calibration will deduplicate repeated gold/prediction pairs and verify representation of partial credit. Record Cohen's kappa `(observed_agreement - expected_agreement) / (1 - expected_agreement)`, mean absolute error on credits, a four-class confusion matrix, agreement by class, false equivalence among non-equivalent human labels, and per-class counts. The gate requires two available independent reviewers, at least 30 distinct pairs with at least 10 equivalent and 10 non-equivalent, coverage of partial credit, at least 80% exact four-class agreement and at most 10% false equivalence. Incomplete calibration or a failed gate keeps the deterministic protocol primary. The thresholds are frozen before test evaluation.

### Evaluation artifacts and verified examples

`evaluation_manifest.json` records the input and implementation hashes and the output digests. `instance_scores.jsonl` anchors the `assessment_id` to run, attempt, input line and original gold record. `relation_scores.jsonl`, `row_alignment.jsonl`, `cell_scores.jsonl` and `judge_calls.jsonl` hold the underlying decisions and links. Source paths and original row or sentence indices can be resolved without copying source documents into the evaluation. `summary.json` reports coverage, end-to-end results, conditional valid results and task breakdowns. Terminal extraction failures are scored end to end as empty predictions. Missing runs and unresolved evaluations retain explicit statuses.

| Fixture | Expected result |
|---|---|
| Two DocRED gold and two predicted relations, with one correct | Relation F1 `0.50`, end-to-end Evidence F1 `0.40`, conditional Evidence F1 `2/3` in the fixture. |
| AOE perfect with unique keys, reordered | Row F1 and both Cell F1 bounds `1.00`. |
| Two AOE rows with one key, one common and one distinct value per row | `G = P = 4`, cell credit between 2 and 4, Cell F1 `0.50–1.00`, Row F1 `1.00`. |
| Same AOE group with a repeated predicted row | `G = 4`, `P = 6`, Cell F1 `0.40–0.80`, Row F1 `0.80`. |
| Hybrid ambiguity with exact pairs and partial cross-pairs | Exact hybrid Cell F1 bounds `0.50–1.00`. A missing simulated verdict makes the bounds pending. |

Run the evaluation fixtures with `python -m pytest tests/evaluation/ -q`. The assignment test checks optimal credit and cardinality against exhaustive enumeration on small sparse graphs.

## Milestone 8 — Experiment runner

Plan and execute the existing six extraction configurations with `run_experiments.py`. The `experiment-config-v1` files in `configs/` define the split, datasets, explicit provider/model backbones, method variants, seed, repetitions, cache policy and regime. Optional `instance_ids` and `method_ids` filter the selected matrix. `native_workflow` uses the ordinary benchmark defaults, a homogeneous RLM, one repetition and `cold_per_attempt`. The `ablation` regime can declare effective overrides or `shared_per_experiment`. Both execute sequentially. The seed fixes plan ordering only.

The planner reads the processed manifests and runs offline preflight checks with the resolved options. A preflight warning is advisory. Each adapter applies its own limits during execution. Known static incompatibilities remain in the plan. Required local tokenizer and Docker prerequisites are checked without staging dependencies or pulling images. Plan output includes the full plan and preflight with `--json`.

```powershell
& .\.venv\Scripts\python.exe .\run_experiments.py --config .\configs\pilot_v1.json --plan
& .\.venv\Scripts\python.exe .\run_experiments.py --config .\configs\pilot_v1.json --dry-run
& .\.venv\Scripts\python.exe .\run_experiments.py --status .\results\pilot_v1 --json
& .\.venv\Scripts\python.exe .\run_experiments.py --resume .\results\pilot_v1
& .\.venv\Scripts\python.exe .\evaluate.py --experiment .\results\pilot_v1 --dataset-root .\data --synthetic
```

The default pilot expands to 66 runs. Simulations execute the real adapters, including the isolated Docker worker for RLM and scripted embedding vectors for DeepRead Vector and Hybrid. They make zero provider attempts. Structural success and extraction quality have separate artifacts. Evaluation still runs separately.

### Frozen identity, authorization and retries

The plan records hashes of the processed dataset trees, source and submodule revisions, code identity, dependency versions, prompt versions, and all effective method and campaign settings. Run IDs hash the experiment, immutable inputs, condition and repetition. Each run has sequential attempt IDs `a0001`, `a0002`, and so on. The evaluator selects attempt 1. The frozen plan enforces one configuration per comparison group.

Live requires a clean checkout, a verified pricing file, explicit `limits` and approval of the exact plan hash. Prepare a distinct experiment ID for live. `limits` includes positive `max_generation_attempts`, `max_embedding_attempts`, `campaign_timeout_seconds` and decimal-string `max_cost_usd`. `request_timeout_seconds` defaults to 60 and `instance_timeout_seconds` is optional. The ordinary `benchmark.py` live command retains the explicit pilot-instance safeguard. The runner resolves credentials after authorization and saves neither keys nor authorization headers.

```powershell
& .\.venv\Scripts\python.exe .\run_experiments.py --config .\configs\my_live_pilot.json --pricing .\configs\my_verified_prices.json --plan
& .\.venv\Scripts\python.exe .\run_experiments.py --config .\configs\my_live_pilot.json --pricing .\configs\my_verified_prices.json --live --approve-plan $planSha256
```

A future live test also requires `--allow-test` and a `pilot-freeze-v1` artifact via `--pilot-freeze`. Plan with the freeze present so the approval includes its contents. The freeze identifies the completed matching live pilot by `pilot_experiment_id` and `pilot_manifest_sha256`, the `dataset_snapshots`, `conditions_sha256`, `pricing_sha256`, frozen `test_limits`, and the `evaluation_protocol`, `evaluation_config_sha256` and `analysis_config_sha256`. The current live-test gate requires provenance-bound review artifacts and deterministic evaluation. Live semantic calibration verification is unavailable. Availability and prices for real accounts are prerequisites for a later pilot.

Resume preserves the frozen mode and date of first start. It continues runs that have never started, in their original order. Completed attempts, terminal failures and uncertain requests remain available as recorded. Live resume requires `--approve-plan` again and a saved test campaign also requires `--allow-test`. To restart a failed or uncertain run from fresh method state, add `--retry <run-id> --ack-previous-attempt <attempt-id>`. An interrupted model trajectory has no continuation from its old memory or REPL session.

### Journal, resources and evaluation

Under `results/<experiment-id>/`, `configuration.json` and `execution_plan.json` are frozen. Each attempt has `attempt.json` and a chained `events.jsonl`. Events refer to SHA-256 payloads in `payloads/sha256/`. `event-v1` includes run, attempt, sequence, time, type, status, phase, call and parent IDs, source references and payload identity. The journal captures completed retrieval, document reads, accepted and rejected memories, REPL cells and leaf calls during execution. Generation receipts and embedding usage are separated from logical requests. The checksummed `run-v1` records in `predictions/` retain the original result, with execution state recorded alongside it. `experiment_manifest.json` is directly usable by `evaluate.py` and is a projection of the durable attempt records.

The single-writer OS lock survives as a file and is released on process exit. Recovery verifies hash chains, retains incomplete final bytes under the attempt's `recovery/` directory, and rebuilds state and prediction indexes from sealed artifacts. Unsealed started attempts become `interrupted` or `delivery_unknown` depending on their dispatch records. An observed provider invocation is local evidence. A crash or transport loss can still leave delivery and billing unresolved. Recovery never replays those requests automatically. The filesystem protocol is designed for process interruption. Windows directory metadata durability after sudden power loss still depends on the filesystem.

The versioned `pricing-v1` input uses `currency: USD`, `pricing_date`, `mode: verified` and `profiles`. Each profile has provider, model, `kind`, official source link, input token cap, input rate per million and allowed reported model aliases. Generation adds an output cap, `request_caps_billed_output`, cached input, cache-write and output rates, and `reasoning_in_output`. Embedding adds `use_reference_tokens`, enabled only when the verified tokenizer is the billing basis. The supplied test profiles contain synthetic pricing. Prepare verified profiles from official model and billing documentation before a future live run.

The runner reserves the documented upper billing envelope before dispatch and reconciles each response once. Incomplete usage or uncertain delivery retains its reservation. Further independent runs may proceed within the remaining covered budget. An out-of-envelope outcome pauses the campaign. `execution_summary.json` and `accounting/resource_summary.json` report coverage, known subtotals, reserved exposure and breakdowns by attempt and phase. A dry run records logical calls with zero real attempts and zero cost. Local document cache isolation is separate from provider-side prompt caching. The monetary guard estimates local exposure and provider billing can differ. The duration limit includes downtime. Ordinary SDK timeouts are best-effort transport limits. RLM also uses its existing supervised deadlines.

## Method repositories inspected

DeepRead publishes an official Markdown entry point and BM25 retrieval. MemAgent publishes a quickstart and its original RL checkpoints. Using a shared LLM later will reproduce the MemAgent workflow with that backbone. Reproducing the original RL experiment requires the original checkpoints. [DeepRead](https://github.com/Zhanli-Li/DeepRead) · [MemAgent](https://github.com/BytedTsinghua-SIA/MemAgent)
## Milestone 9 — Offline analysis and observatory

The observatory links aggregate metrics to individual assessments, original sources, and the requests and intermediate outputs recorded for each extraction attempt. Analysis and reporting run offline on saved data. They work with the existing Python requirements and use Python, NumPy, HTML, CSS, JavaScript and SVG.

### Build a report

Commands below use the locally generated Milestone 8 pilot. These result directories are Git-ignored. Pass equivalent experiment and evaluation directories when working on another machine.

```powershell
& .\.venv\Scripts\python.exe .\analyze_results.py --experiment .\results\m8_pilot_verified --evaluation .\results\evaluations\2bcec43d1f2ed2895bda --dataset-root .\data --output .\results\m9-pilot-analysis
& .\.venv\Scripts\python.exe .\generate_report.py --analysis .\results\m9-pilot-analysis --output .\results\m9-pilot-report --format auto
Start-Process .\results\m9-pilot-report\report.html
```

The analyzer checks the exact experiment snapshot cited by each evaluation, the dataset snapshot, prediction seals, evaluator records, journal chains, and addresses of raw payloads. Supply a separate `--evaluation` path for each optional AOE protocol. A filtered evaluation or unfinished campaign requires `--allow-partial`. A stale evaluation from a different snapshot is rejected. Run the analyzer after the experiment writer has released its lock. An identical build can reuse a destination. Choose a new output directory when the inputs, code, or configuration change.

`--format standalone` places the observatory in a single HTML file. `--format bundle` keeps `report.html` as the entry point and adds local `instances/`, `traces/`, and `payloads/` pages. Keep the whole directory together. `auto` switches to a bundle when the standalone report would exceed 32 MiB. `--summary-only` omits source text, instance details, predictions and execution payloads. It retains structured metrics and identifiers. In full mode the export shows recorded redaction markers and redacts recognizable credential strings. Review full exports before sharing them outside the project. If the analysis inputs move, pass `--input-root experiment=PATH`, `--input-root dataset=PATH`, or `--input-root evaluation0=PATH` as appropriate.

### Interpret the figures

The AOE primary metric is conservative macro informative full-schema Cell F1 under the deterministic evaluation protocol. DocRED uses relation micro F1. The primary leaderboard uses attempt 1 within each backbone, split, regime and repetition. Later attempts are visible in Query Explorer and Trace Explorer. AOE bound controls select the appropriate evaluator witness and keep alternative edges out of main error counts.

The report recomputes point estimates from evaluator counts. It distinguishes structural completion, evaluation coverage and the number of comparable observations. The default leaderboard compares methods on common scorable instances. Terminal failures scored as empty predictions contribute to end-to-end quality. Pending evaluations remain visible in coverage. Resource summaries distinguish provider attempts from logical calls and known cost from retained exposure.

The Python analyzer uses 2,000 percentile-bootstrap replicates at seed 42 and reports 95% intervals when there are at least eight independent source components. AOE components join explicit source-table groups and documents by content hash before filtering. The dashboard shows an interval only for the exact cohort precomputed in Python. Use `--statistics-filter FIELD=VALUE` for additional cohorts, repeating the option to combine filters. Supported fields include `task`, `sampling_group`, `configuration_id`, `model`, `minimum_length`, and `maximum_length`. DocRED official evidence appears separately from candidate lexical matches. Elapsed campaign time includes downtime. Active and paused time are unavailable.

### Validate the offline demonstrations

Demo A uses the real adapters' saved simulation described above. Demo B is independent fictional data with hand-authored predictions and traces, including uncertain delivery and incomplete coverage. Create it in a fresh directory.

```powershell
& .\.venv\Scripts\python.exe .\tests\analysis\demo_corpus.py --output .\results\fictional-reporting-demo
& .\.venv\Scripts\python.exe .\analyze_results.py --experiment .\results\fictional-reporting-demo\fictional_reporting_cases --evaluation .\results\fictional-reporting-demo\deterministic --evaluation .\results\fictional-reporting-demo\hybrid --dataset-root .\results\fictional-reporting-demo\data --output .\results\fictional-reporting-demo\analysis --allow-partial
& .\.venv\Scripts\python.exe .\generate_report.py --analysis .\results\fictional-reporting-demo\analysis --output .\results\fictional-reporting-demo\report --format bundle
& .\.venv\Scripts\python.exe -m pytest tests/analysis -q
& .\.venv\Scripts\python.exe .\tests\analysis\browser_check.py --report .\results\fictional-reporting-demo\report\report.html --screenshots .\results\observatory-screenshots
```

The browser check requires an installed Microsoft Edge binary and uses a temporary browser profile. It tests local navigation with HTTP networking disabled. Use `--edge PATH` for a different installation location. Use `demo_corpus.py --scale` to create a 360-run-equivalent fictional workload with large repeated source material. The resulting evaluation is deterministic and still uses zero provider requests.

## Unified experimental pipeline

Use `main.py` to coordinate existing MiniBench commands with the current Python interpreter. The versioned master configuration references the two experiment configurations, pricing, evaluation, and analysis. File paths are relative to the master configuration. Simulation uses a separate experiment ID and the pilot's existing method settings.

### Checks and the offline pilot

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python .\main.py --config .\configs\pipeline_v1.json --check --dry-run --evaluate --analyze --report
& $python .\main.py --config .\configs\pipeline_v1.json --status
```

`--check` validates the current Python environment, the cached dataset, and the regression suite. Set `MINIBENCH_REQUIRE_RLM_DOCKER=1` to require Docker-backed regression tests. The runner's dry-run preflight also requires the local RLM worker image and tokenizer for the full matrix. It uses the existing adapters with scripted responses and zero provider dispatches.

### Live approvals

The repository ships `configs/pipeline_v1.json` for offline stages and `configs/my_pipeline.json` for an OpenAI GPT-6 Luna live campaign. The live profile proposes local spending limits of USD 2 for the pilot and USD 6 for the test. Its accounting uses conservative Standard long-context generation rates across requests and the published `text-embedding-3-small` rate. Review these settings before approving either plan. Editing a referenced configuration requires a fresh pipeline ID. Start planning from a clean checkout so the same plan can be authorized. [GPT-6 Luna pricing](https://developers.openai.com/api/docs/models/gpt-6-luna) · [Embedding pricing](https://developers.openai.com/api/docs/models/text-embedding-3-small).

```powershell
& $python .\main.py --config .\configs\my_pipeline.json --all
& $python .\main.py --config .\configs\my_pipeline.json --resume --target pilot --approve-plan $pilotHash
& $python .\main.py --config .\configs\my_pipeline.json --resume --target test --approve-plan $testHash --allow-test
```

Read each hash from the corresponding approval stop. The second command proceeds to deterministic pilot evaluation, analysis, and freeze creation only when the pilot matrix is complete. It waits for the separate test hash. The third command runs the approved test and generates `report.html` after evaluation and analysis. The `--plan --target pilot` and `--plan --target test` commands can show plans separately. The test plan requires a completed `--freeze` stage. `--pilot` and `--test` select those execution lanes directly.

The strengthened `pilot-freeze-v1` format uses sealed primary attempts, the complete deterministic pilot evaluation and analysis, and immutable snapshots of the approved evaluation and analysis configuration files. It binds that evidence to the code, dependencies, datasets, conditions, pricing and test limits. Live semantic calibration remains unavailable and deterministic evaluation stays primary. The runner applies the same freeze checks to direct live test commands.

### Status, recovery, and derived outputs

`results/pipelines/<pipeline_id>/` contains the pipeline manifest, atomic progress, and per-attempt stdout and stderr logs. The runner writes its usual campaign artifacts under `results/<experiment_id>/`. The stage receipts and linked output manifests are checked when the pipeline reuses work. Each report stage prints its exact `report.html` path.

`--resume` continues the saved sequence, delegating unfinished extraction to the runner. A live resume requires the approved plan hash again. A test resume also requires `--allow-test`. If a runner reports an interrupted primary attempt or uncertain delivery, inspect its journal and use the runner's acknowledgement workflow for any deliberate retry. Later attempts remain diagnostic and do not replace attempt 1 in the analysis.

Evaluate, analyze, and render independently by naming the lane with `--target simulation`, `--target pilot`, or `--target test`. Derived stages use the verified artifacts from their predecessors. Use `--regenerate` to publish a new output version.

```powershell
& $python .\main.py --target simulation --evaluate --analyze --report --regenerate
```

## Resource sensitivity study

The post-hoc study preserves the original GPT-6 Luna campaigns as the resource-constrained baseline. Its [audit, screening configurations, selection rules and PowerShell commands](RESOURCE_SENSITIVITY.md) cover the separate relaxed-resource regime.


## Milestone 10 — AOE evaluation validity

The study reuses the AOE predictions and sealed primary attempts from the baseline and relaxed pilot and test campaigns. The archived regime identifiers are `native_workflow` for the baseline and `ablation` for the relaxed campaign. The relaxed continuation contains only DocRED runs, so AOE uses the archived deterministic evaluation bound to the paused campaign manifest. The Query Explorer links to the complete native dashboard when available. New, content-addressed artifacts are under `results/aoe_evaluation_validity_v1/`.

### Paper, pinned code, and study protocols

| Component | AOE paper | AOE code at `28a4d6b` | MiniBench study |
| --- | --- | --- | --- |
| Columns | LLM column remapping and an independent holistic score | LLM CSV remapping and task-configured target columns | All non-key columns in the archived schema-validated prediction |
| Row identity | Algorithm 1 handles exact keys first, then semantically matches to available gold rows | The assisted path interleaves exact and LLM attempts in prediction order and maps each gold key to its first occurrence. The exact-merge path can multiply pairs when keys repeat. | Retains the v1 graph and judges only residual complete keys in the full semantic profile |
| Cells | Fractional credit for paraphrases, partial text and list overlap. Section 3.1 identifies GPT-4o as the cell judge. | Numeric cleaning and tolerance, with LLM credit for non-numeric mismatches. The main entry point substitutes zero for invalid judge replies. | Explicit deterministic rules, independently versioned semantic credit and unresolved states |
| Missing values and aggregation | Appendix J charges extra and missing rows. Appendix O.2 allows equivalent empty-like values. Appendix K reports macro case scores across repeated runs. | Counts configured target slots across both tables. Both numeric missing values or both empty strings can earn credit. | Reports informative and fixed-slot F1 with v1 missing categories and original primary attempts |

[Paper](https://aclanthology.org/2026.aacl-long.160.pdf) · [Pinned evaluator](https://github.com/tianyumyum/AOE/blob/28a4d6b0937dbfc55a425392b6bb5c7f5789a8b4/src/eval/eval_parallel.py) · [Task configuration](https://github.com/tianyumyum/AOE/blob/28a4d6b0937dbfc55a425392b6bb5c7f5789a8b4/config/task_config.yaml) · [Pinned rubrics](https://github.com/tianyumyum/AOE/blob/28a4d6b0937dbfc55a425392b6bb5c7f5789a8b4/config/prompt_templates_eval.yaml)

| MiniBench protocol | Row alignment | Cell comparison |
| --- | --- | --- |
| `full-schema-deterministic-v1` | Original | Archived scores, checked against exact replay |
| `full-schema-normalized-v1` | Original | Typography on semantic columns and unambiguous labeled rates on Methodology Performance |
| `full-schema-cell-judge-v1` | Original | Normalization plus a blind judge for unresolved semantic cells |
| `full-schema-row-cell-judge-v1` | Original plus semantic one-to-one matches among residual rows | Same rubric as cell-only |

A row verdict is `same`, `different` or `abstain`. The judge sees key fields and task context only. Each graph component is matched at maximum cardinality before minimizing and maximizing cell credit. Row credit equals cardinality. Cell F1 is `2 × credit / (gold + predicted)`. The informative denominator counts informative cells across all rows. The fixed-slot denominator counts all target slots. Both sides empty yields undefined F1. Duplicate predictions remain in the denominators. Uncertain delivery and unresolved semantic decisions remain pending.

The `cell-equivalence-v2` rubric uses 1 for equivalence, 0 for material contradiction or irrelevance, and 0.25, 0.50 or 0.75 for partial text credit. Partial structured lists use `0.8 × matched distinct items / gold distinct items`, rounded half up to two decimals. An unsupported addition cannot earn credit or qualify as full equivalence. Numeric judgments require agreement on metric, scale and task conditions and exact numerical spans checked with Decimal. Exact labels and v1 missing categories remain deterministic. Explicit negatives such as `None` and `No improvement` can be informative.

The offline dashboard reports F1, coverage, rankings on shared instances and per-task and per-column paired deltas. Column-level values use the global alignment witnesses. The Query Explorer includes gold, predictions, source documents, alignment and decision records, and links to archived execution traces. DocRED retains its original evaluation. The original test scores were already seen, so this is a post-hoc methodological study. Score increases alone provide no evidence of improved validity.

### Final report for the extended-resource test

The report command can join an archived analysis with a verified exploratory AOE judge export. It uses the original deterministic results as the primary scores and adds the Luna protocols, paired deltas, coverage, request receipts, and judge costs as separate views. Its scope is the 360 planned test runs in the complete extended-resource analysis. The active Query and Trace Explorers include all 60 AOE and DocRED queries. The report bundle uses local files and opens from `report.html`.

```powershell
$analysis = '.\results\relaxed_resource_limits_combined_test_v1\analysis\study-v1-complete'
$judge = '.\results\aoe_evaluation_validity_luna56_v1\reports\1f605d8f03803bee9d9c7da290f944ecae5503ce620d056b72d1614f79635364'
python .\generate_report.py --analysis $analysis --aoe-judge-report $judge --output .\results\final_report_relaxed_v1 --format bundle
```

The source paths refer to the archived experiment and the existing exploratory judge bundle. An output directory with different contents requires a new output path. Keep the report folder together when moving or sharing it. Report generation uses the saved records and incurs no model calls.

### Guided workflow

From the repository directory, with the project virtual environment active, run:

```powershell
python .\evaluate_aoe.py
```

The launcher uses the current study configuration and prepares the plans. It shows the exact plan hash and estimate before asking for a spending cap in USD and an explicit confirmation for each live phase. It skips validated calibration already in the ledger and resumes a previously approved plan using the existing runner. When the held-out decisions are ready, enter the paths to the independent annotations and adjudication. A passing calibration requires separate confirmation before the launcher freezes the judge.

Press Enter at a spending prompt to pause and build the HTML from saved results. The launcher prints the HTML path after a completed or paused workflow. To generate only the HTML, use `python .\evaluate_aoe.py --report-only`. If the study has an approved freeze, the report uses its saved reevaluation decisions. Otherwise, it shows the deterministic results.

### Exploratory evaluation without reviewers

Run from the repository directory with the virtual environment active.

```powershell
python .\evaluate_aoe.py --exploratory
```

This mode prepares a distinct exploratory plan for the archived AOE predictions and asks you to approve its hash and spending cap. It uses the same judge rubric and cost controls. It skips human calibration and keeps exploratory judge decisions in their own ledger namespace. The original deterministic protocol remains the primary result. The HTML and JSON exports explicitly identify the exploratory mode. It includes both resource regimes, the pilot and test splits, and all AOE queries. The launcher writes the HTML after execution or a budget pause.

To regenerate the HTML from saved exploratory judgments, use `python .\evaluate_aoe.py --exploratory --report-only`. Use the launcher without `--exploratory` to return to the human-reviewed workflow. Completed calibration requests from before exploratory mode can be reused after verifying their inputs and saved receipts.

### Offline workflow

```powershell
$py = '.\.venv\Scripts\python.exe'
$config = '.\configs\aoe_study_v1.json'
& $py -m evaluation.aoe_study --config $config audit
& $py -m evaluation.aoe_study --config $config calibration-export
& $py -m evaluation.aoe_study --config $config plan --phase calibration --partition development
& $py -m evaluation.aoe_study --config $config plan --phase calibration --partition heldout
& $py -m evaluation.aoe_study --config $config evaluate-offline
& $py -m evaluation.aoe_study --config $config report
& $py -m pytest -q tests
```

The commands print the output paths. The audit estimates unique judge generations and token-count requests at potential coverage, including conditional cells from every admissible semantic row candidate. Actual dispatch only judges cells on accepted edges. The local input forecast uses rendered UTF-8 bytes divided by four, rounded up. Provider usage is accounted separately.

### Independent calibration and paid phases

The blind review pack has 240 cases separated by pilot source or controlled fixture partition. It has 60 cases per kind in each partition and 48 intentional held-out repeats. Keep the partition index and fixture expectations coordinator-only. Two independent reviewers fill the public pack without model answers or extraction identities. Each JSON annotation file uses the pack digest, a distinct reviewer identifier and case IDs. Adjudication uses the same format and includes exactly the disagreements for the partition being reported.

```json
{
  "pack_sha256": "<digest printed in the review pack>",
  "reviewer": "reviewer-a",
  "labels": {
    "<case_id>": {"verdict": "partial", "score": 0.5}
  }
}
```

The gate requires class coverage, at least 80% determinate exact agreement and at most 10% false equivalence for each kind on the held-out cases. Missing provider responses block the gate. The report measures Cohen's κ, score MAE, confusion matrices, per-class precision and recall, coverage, abstentions, and repeat stability. Fixture variants provide controlled coverage and are limited evidence about real AOE cases.

The candidate is OpenAI `gpt-6.1-terra` via Responses with strict JSON schemas. GPT-4o is the historical comparison point. OpenAI documents that the Responses input-token counting endpoint is free. The configuration records a zero USD ceiling for that endpoint and the source of the billing terms. Responses generation is billed and requires separate plan approval and a budget cap. [Token-count billing terms](https://help.openai.com/en/articles/4936856-understanding-and-counting-tokens) Account availability is checked only after live authorization. [GPT‑6.1 Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra) · [Deprecations](https://developers.openai.com/api/docs/deprecations) · [Input token counting](https://developers.openai.com/api/docs/guides/token-counting)

These separately authorized commands require actual plan hashes, approved USD caps and completed review files. Generate both calibration plans using the final verified settings first.

```powershell
& $py -m evaluation.aoe_study --config $config run --approve-plan $developmentHash --max-cost-usd $developmentCap
& $py -m evaluation.aoe_study --config $config run --approve-plan $heldoutHash --development-plan $developmentHash --max-cost-usd $heldoutCap
& $py -m evaluation.aoe_study --config $config calibration-report --plan $heldoutHash --development-plan $developmentHash --review-a $reviewA --review-b $reviewB --adjudication $adjudication
& $py -m evaluation.aoe_study --config $config freeze --approve-review $passingReviewHash
& $py -m evaluation.aoe_study --config $config plan --phase reevaluation --freeze $freezeHash
& $py -m evaluation.aoe_study --config $config run --approve-plan $reevaluationHash --max-cost-usd $reevaluationCap
& $py -m evaluation.aoe_study --config $config status --plan $reevaluationHash
& $py -m evaluation.aoe_study --config $config report --plan $reevaluationHash
```

Use `--resume` with the same plan and an explicit budget at least as large as the previous approval to continue. The evaluation ledger reserves before dispatch, verifies the untruncated provider token count, reconciles conservatively with usage, and retains reservations for uncertain deliveries. Identical full-context requests share validated decisions across methods and regimes. An attempt with a recorded intention and no valid receipt is never resent automatically. Use the same `--fixture` file at planning and execution to exercise the workflow without credentials. Fixture approvals, ledger and reports are isolated from live evaluation.

## Standalone scientific presentation

Generate the English thesis presentation from the local archived campaigns and the sealed exploratory AOE evaluation.

```powershell
& .\.venv\Scripts\python.exe .\generate_presentation.py --config .\configs\presentation_v1.json --output .\results\presentation\minibench_presentation.html
Start-Process -FilePath '.\results\presentation\minibench_presentation.html'
```

The generated HTML can be copied by itself and opened directly in a modern browser. It includes the slide route, presenter notes, filtered AOE and DocRED dashboards, query summaries for the full experiment, and complete replays for the 18 curated runs. Use Slides to open the overview or print the slide deck. The cover identity fields and the case selection are set in `configs/presentation_v1.json`. Generation verifies the pinned archives and writes the presentation with no provider requests.

The AOE dashboard presents the archived exploratory judge alongside the original deterministic reference. Use Evaluation sensitivity to switch among available scores, the same recorded predictions across protocols, and the cohort shared by all six methods. Missing scores and unknown request deliveries have explicit states. The provenance appendix records the source revisions, campaign plans, historical resource estimates, and packaging redactions.

The six-view visual prototype uses the same embedded catalog and payloads and writes a separate review artifact.

```powershell
& .\.venv\Scripts\python.exe .\generate_presentation.py --prototype
Start-Process -FilePath '.\results\presentation\minibench_visual_prototype.html'
```

Generate and open the complete 26-slide editorial edition with its archived task query pinned above the replay workspace.

```powershell
& .\.venv\Scripts\python.exe .\generate_presentation.py --editorial
Start-Process -FilePath '.\results\presentation\minibench_presentation_v2.html'
```
