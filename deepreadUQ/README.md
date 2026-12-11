# DeepRead UQ on MiniBench AOE

Run from the root of MiniBench using the existing Python environment.

```powershell
python -m deepreadUQ.main_UQ smoke --experiment-id aoe-smoke-local
python -m deepreadUQ.main_UQ preflight --config deepreadUQ/configs/pilot.json --output results/phase2_aoe/pilot-preflight.json
python -m deepreadUQ.main_UQ run --config deepreadUQ/configs/pilot.json --condition DR-ASYNC --instance academic_PMD_1_en
python -m deepreadUQ.main_UQ reanalyze --experiment-id aoe-smoke-local --trajectories 2 --generations 2 --diagnostic-replicates 100
python -m pytest tests/deepread_uq
```

The smoke test uses BM25, a scripted provider, and an independent 2 × 2 sample grid on the existing PMD instance. The scripted rows are test fixtures. `run` is simulated unless explicitly launched with `--live --max-cost-usd` and an approved decimal USD budget. Live embedding runs also require the existing local tokenizer and provider credentials. Use the same command and `--experiment-id` to resume a run with the same configuration, code, dataset and budget. On recovery, pending paid dispatches retain their reservations and get a delivery-unknown status. Requests already sent are not automatically repeated. An explicit new experiment ID starts a fresh grid.

## Repository audit

- `benchmark.py` projects the AOE query, column descriptions and Markdown into the inference input and validates the JSON response. AOE's pinned snapshot has six pilot and 30 test records across Citation Context, Methodology Performance and Medical.
- `methods/deepread_adapter.py` loads the pinned upstream Markdown parser, document index, BM25, Vector, Hybrid and ReadSection. The original loop in `external/DeepRead/agent/runner.py` accepts native tool calls and finalizes within that loop. `DR-BASE` exercises that adapter. Phase II adds a JSON action policy with a standalone STOP and a bounded text-only finalization over accepted observations.
- `llm.py`, `embeddings.py`, and `experiments/accounting.py` provide provider transports, embedding token constraints, document caching, durable dispatch receipts and billing estimates. `evaluation/aoe.py` supplies deterministic full-schema scoring. Benchmark evaluation keys and gold answers are read only for assessment. The optional official-compatible and semantic protocols in MiniBench retain their own scoring contracts.
- The archived `relaxed_resource_limits_combined_test_v1` runs for TimeQuestions used all three retrievers. Search results and section reads referenced only the first document. Each prediction recovered Exaqt and omitted the Quasar row associated with the second document. The observed failure is a document discovery and coverage gap. Attribution to an individual retriever or prompt requires a controlled comparison.

## Experiment controls

Use `DR-BASE` and `DR-REPLAY` to measure the effect of a separate final call. `DR-UQ` adds nested sampling. `DR-ASYNC` runs trajectories concurrently with independent requests. `BMS-2`, `BMS-3`, `BMS-5` and `BMS-ADAPTIVE` vary the maximum number of independently executable actions per policy call. The original baseline can use an optional matched elementary-action cap with `"base_match_action_budget": true`. The unmodified baseline remains the default. Concurrent requests can reduce latency. Multi-step blocks can reduce policy decisions and change the exploration distribution.

The ablations `DR-COVERAGE`, `DR-DIVERSE`, `DR-DISCOVERY` and `DR-STOP` enable individual exploration changes. `DR-KG` adds intermediate candidate facts and checks cited quotes against observed paragraph text. `DR-KG-PROXY` also exposes evidence-risk signals. `DR-KG-UQ` exposes local finalize-now entropies when checkpoint triggers fire. `DR-KG-UQ-BLIND` pays for the same checkpoint protocol with its entropy feedback hidden. `DR-FULL` combines the features for an exploratory comparison. Live measurements are required to validate these conditions.

`compare --baseline RUN_ID --trial RUN_ID` pairs equal instances, retrieval settings and evaluator. It reports macro F1 deltas, the five-point review threshold, observed resources and whether cost and action caps match. Use `freeze --output PATH` before live test execution. Supply any extra development cases via `--development-instance`. The freeze excludes TimeQuestions, the pilot and known overlaps by document path, content and source group. It covers the chosen condition and the original baseline. The test snapshot may contain instances assessed during Phase I, so the freeze represents a development holdout for Phase II.

## Artifacts and interpretation

Each run stores its manifest, pinned pricing, preflight, summary, request journals, resource report and instance directories under `results/phase2_aoe/`. Each trajectory has an ordered trace, its frozen state where available, raw final samples and canonical graphs. Each instance publishes `prediction.json`, `uncertainty.json`, `annotated_table.csv` and `evaluation.json`. The selected prediction is trajectory 1, generation 1. `reanalyze` selects deterministic T and N prefixes of the archived grid and writes a new derived analysis without contacting providers.

Record keys come from visible columns. The graph records same-key row variants and multiplicities, preserves original values and units, and uses conservative deterministic normalization. Blank cells, explicit JSON nulls, invalid values and omitted rows occupy distinct categories. Final answer provenance remains in the trajectory trace unless the model provides evidence references through the intermediate graph. A verified quote establishes that text was observed at the cited coordinate.

The Shannon and mean-KL computations use equal weights per trajectory with usable samples. Valid empty tables remain samples. Schema-valid partial tables contribute with a separate status, and provider or parsing failures appear in the completion counts. Jaccard and variance have their own units and support counts. Full graphs often have singleton classes with small sample grids. The optional reanalysis diagnostics provide hierarchical bootstrap and shuffled-label distributions at graph and cell level. Frequencies measure appearance in the samples. Risk-ranking metrics use full deterministic cell credit as the correctness threshold and report coverage separately for produced cells, missing cells and omitted rows. The inference-side candidate union cannot diagnose an entity omitted by every sample. Provider decoding defaults are recorded. The current transport does not pass individual seeds.

## Pilot preflight

The six-instance Vector pilot at T = 5 and N = 2 allows up to 390 generation calls and 300 query embeddings before run-specific failures or early stops. Its cold index projects 181,563 reference tokens in 66 embedding batches. The repository's pinned pricing profile gives a conservative upper reservation of about USD 103.63 including embeddings. This estimate uses provider billing caps, so it can exceed expected reconciled cost. The preflight also reports the final-generation headroom per instance. Launch requires a separate authorized spending cap and the live ledger enforces it at dispatch.
