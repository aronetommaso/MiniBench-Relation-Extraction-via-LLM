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

`DR-COVERAGE` exposes document counts and observed coordinates to the policy and records STOP in observation mode. `DR-STOP` also reviews each STOP independently. It considers every nonempty supplied document potentially relevant until a tool returns nonempty text. An eligible unseen document gets one targeted request when the action, policy, input, time and spending budgets allow it. A repeated STOP or off-target decision is replaced by one scoped SEARCH using the original query. The follow-up counts against the same budgets, and the ledger protects finalization reserves. The indicator in `trajectory_report.json` reports the fraction of supplied candidate documents that remain unseen. Evidence coordinates, STOP reasons, costs and within-trajectory entropy have their own fields.

`DR-KG-FINAL` adds citation-checked memory to the frozen state and to the finalizer's provider payload. `DR-KG` exposes memory during exploration. The separate PMD paired replay compares finalization on identical archived observations with and without a graph built from a retrieved table passage. It measures the use of supplied memory at finalization under controlled inputs. The paired replay evaluates neither autonomous fact extraction nor new exploration.

`compare --baseline RUN_ID --trial RUN_ID` pairs equal instances, retrieval settings and evaluator. It reports macro F1 deltas, the five-point review threshold, observed resources and whether cost and action caps match. Use `freeze --output PATH` before live test execution. Supply any extra development cases via `--development-instance`. The freeze excludes TimeQuestions, the pilot and known overlaps by document path, content and source group. It covers the chosen condition and the original baseline. The test snapshot may contain instances assessed during Phase I, so the freeze represents a development holdout for Phase II.

## Artifacts and interpretation

Each run stores its manifest, pinned pricing, preflight, summary, request journals, resource report and instance directories under `results/phase2_aoe/`. Each trajectory has an ordered trace, its frozen state where available, raw final samples and canonical graphs. Each instance publishes `prediction.json`, `uncertainty.json`, `annotated_table.csv` and `evaluation.json`. The selected prediction is trajectory 1, generation 1. `reanalyze` selects deterministic T and N prefixes of the archived grid and writes a new derived analysis without contacting providers.

Each accepted sample has separate `.raw.graph.json` and `.normalized.graph.json` files. Instance-level `.normalized` outputs add a parallel prediction, annotation, uncertainty report and evaluation. Both evaluations use the same deterministic AOE protocol and gold. The original prediction and score keep their existing filenames. Row-key normalization follows the AOE title and identifier rules. Numeric normalization applies to configured numeric columns, removes a recognized metric label only when the query supports it, and preserves units. Archive reanalysis can build both representations from existing samples.

## PMD micro-pilot regression

The original PMD run had five concatenated decisions in trajectory 1 and four in trajectory 2. Regression fixtures preserve those nine raw outputs and the four final samples. The policy requests a strict JSON schema from supported models through their existing provider transport. The local parser validates the first complete proposal and logs discarded suffixes. Later objects cannot add actions to the block. The validator still enforces the remaining action budget, known coordinates, duplicate-action rejection and a standalone STOP.

In the original trajectory 2, the round 5 search returned document 2, section 6, paragraph 2. Its table contains the SAM2-UNet PMD result of `0.728`. The observation is present in the frozen transcript. Later accepted actions focused on document 1, and neither final sample included SAM2-UNet. The trace establishes that the omission occurred after the evidence reached the finalizer. It cannot identify the model's internal reason for selecting one row.

Use `compare --baseline aoe-pmd-2usd --trial aoe-pmd-2usd-structured-v2 --output PATH` to archive a paired comparison. `run --cold-embedding-cache` uses a fresh experiment-local cache for a new ID and reuses it on resume, which matches the original pilot's cold index without changing the shared cache. The follow-up response fixture also covers `PMD IoU↑`, where the arrow indicates the direction of the metric. Reanalysis rebuilds earlier normalized graphs when their normalization version differs and preserves the original archived files.

Record keys come from visible columns. The graph records same-key row variants and multiplicities, preserves original values and units, and uses conservative deterministic normalization. Blank cells, explicit JSON nulls, invalid values and omitted rows occupy distinct categories. Final answer provenance remains in the trajectory trace unless the model provides evidence references through the intermediate graph. A verified quote establishes that text was observed at the cited coordinate.

The Shannon and mean-KL computations use equal weights per trajectory with usable samples. Valid empty tables remain samples. Schema-valid partial tables contribute with a separate status, and provider or parsing failures appear in the completion counts. Jaccard and variance have their own units and support counts. Full graphs often have singleton classes with small sample grids. The optional reanalysis diagnostics provide hierarchical bootstrap and shuffled-label distributions at graph and cell level. Frequencies measure appearance in the samples. Risk-ranking metrics use full deterministic cell credit as the correctness threshold and report coverage separately for produced cells, missing cells and omitted rows. The inference-side candidate union cannot diagnose an entity omitted by every sample. Provider decoding defaults are recorded. The current transport does not pass individual seeds.

## Pilot preflight

The six-instance Vector pilot at T = 5 and N = 2 allows up to 390 generation calls and 300 query embeddings before run-specific failures or early stops. Its cold index projects 181,563 reference tokens in 66 embedding batches. The repository's pinned pricing profile gives a conservative upper reservation of about USD 103.63 including embeddings. This estimate uses provider billing caps, so it can exceed expected reconciled cost. The preflight also reports the final-generation headroom per instance. Launch requires a separate authorized spending cap and the live ledger enforces it at dispatch.

## Six-instance scientific pilot

The versioned profile is `deepreadUQ/configs/scientific_pilot.json`. It gives all arms 20 elementary actions, 21 policy requests, and the same token and time caps. DR-BASE and DR-REPLAY use one trajectory and one final table. DR-UQ and DR-STOP use five trajectories and five samples per trajectory. The BMS presets are prepared comparisons.

```powershell
python -m deepreadUQ.pilot --output results/phase2_aoe/scientific-pilot-preparation-new
python -m deepreadUQ.main_UQ run --config deepreadUQ/configs/scientific_pilot.json --condition DR-UQ --cold-embedding-cache --experiment-id aoe-scientific-offline
python -m deepreadUQ.main_UQ reanalyze --experiment-id aoe-scientific-offline --trajectories 5 --generations 5 --all-samples --diagnostic-replicates 1000
```

Preparation hashes the archived PMD artifacts and writes an independent key-alignment audit and per-arm cost scenarios. Historical traces must be present in the local results directory. Each live condition should begin with a fresh experiment ID and isolated cold embedding cache. The existing live CLI requires an explicit spending cap.

The all-sample report includes raw and normalized results under the existing deterministic AOE protocol. Instance-level means feed macro averages, and the selected sample, failed attempts, and scores conditional on validity are kept separate. The failure audit uses source and received evidence only at posthoc evaluation time. Literal evidence and possible aliases are reviewer hints. Indeterminate cases remain explicit. Pairwise comparison accepts the two reanalysis directories via the baseline and trial analysis options and reports both all-six and non-PMD summaries.

Statistical reports record graph saturation with the actual valid group sizes. The full grid uses trajectory-then-generation bootstrap and shuffled trajectory labels on graph, row, edge and cell projections. Nested 3x3 and 5x3 prefixes reuse archived samples to report sensitivity. Interpret singleton rates and bootstrap intervals as diagnostics for sampling support.

### Offline follow-up and isolated finalization recovery

Sample artifacts now expose `exploration_termination`, `final_validity` and
`final_provider_status` alongside the legacy `status`. A usable table from a
budget-limited trajectory keeps its legacy `partial` status. The provider can
also report an incomplete generation, with format validity determined by
parsing the actual output. Existing samples can be classified from their
trajectory trace, archived prediction and final-call record.

Use `max_policy_output_tokens` and `max_final_output_tokens` to configure the
two stages. Both inherit `max_output_tokens` when their override is absent.
DR-BASE has one native tool-call loop and uses the policy limit for every
request, including the final response. Its native embedding counter covers
both indexing and lookup per instance. DR-REPLAY builds a shared document
index for the instance, tracks query embeddings separately per trajectory,
and reserves budget for the separate final call. In the native loop a block
must fit the available elementary-action budget as a unit.

```powershell
python -m deepreadUQ.pilot_followup --destination results/phase2_aoe/scientific-pilot-followup-new
python -m deepreadUQ.main_UQ recover-finals --experiment-id aoe-scientific-live-dr-uq --destination results/phase2_aoe/recovery-plan-new --max-final-output-tokens 8192
```

The first command reads the archived pilot and emits strata, historical
failure diagnostics and matched preflight estimates. The second writes a
recovery plan using frozen state hashes and original sample identifiers.
Use a new directory and `--simulate` to exercise recovery with fixture
generations. Live recovery requires both `--live` and `--max-cost-usd`.
The original runs remain the primary experimental record. Keep recovery
predictions in a separate analysis, especially if their final output cap
differs from the original one.

BMS-3 and BMS-3-STOP use five concurrent trajectory workers and allow up to
three independent actions per policy response. Within a trajectory the
executor keeps actions ordered. Under the scientific profile, the four arms
share T=5, N=5, the Vector retriever and the same model and resource limits.
BMS-3-STOP additionally enables the documentary STOP controller.

### Evidence candidates and conditional online feedback

Keep three candidate universes explicit in analysis. Reference keys are
available only to the evaluator. Sampled-graph keys are generated outputs
and should be drawn from the training portion of a held-out analysis.
Observed-evidence candidates are built from complete pipe tables in acquired
paragraphs, schema key headings and the observed source name. Each candidate
keeps its document, section and paragraph coordinates. This conservative
mechanism can miss narrative and citation records and can surface table entries
outside the query's scope. It receives neither reference answers nor outputs
from the checkpoint generator. The acquired context stays the same across
feedback arms.

Use `scientific_online_feedback.json` with `DR-KG-UQ`, `DR-KG-UQ-BLIND` or
`DR-KG-RARITY`. The three conditions share the STOP controller, KG and proxy
features, checkpoint trigger and sampling limits, model, input and output
limits, and final-generation messages. They all expose the observed candidates
and usable sample count. UQ supplies normalized Shannon entropy, RARITY
supplies one minus modal frequency, and BLIND supplies null scores. Both
scores are archived for offline comparison. A checkpoint with fewer than two
usable samples supplies null scores in every arm. Checkpoint schedules can
diverge after feedback changes the policy's choices.

If `s` is the current evidence state, repeated immediate finalizations estimate
the distribution of `Y_now | S=s`. Their entropy describes conditional
generative variability. The full continuation distribution instead samples a
future trajectory `T` from the state before generating `Y`.
The decomposition is
`H(Y | S=s) = E[H(Y | T,S=s) | S=s] + I(Y;T | S=s)`.
Repeated generations from one frozen state provide neither the future-state
mixture nor its between-trajectory term. Candidate absence is an explicit
cell outcome within the checkpoint distribution.

The original `scientific_pilot.json` stays at T=N=5. The separate
`scientific_pilot_economy.json` keeps T=5 and uses N=3. The BMS presets and
the document STOP controller can be applied to either profile.

### Cumulative campaign spending

Use a single JSON plan with a `campaign_id`, a decimal string
`max_cost_usd` and an `arms` array of unique experiment IDs. Future approved
members use the same output root and plan with `--campaign-plan`, alongside
their individual spending limits. Finalization recovery can join as a separate
member by using a named sibling destination under the same output root.

The campaign lease serializes member arms. Prior members' journaled paid usage
and reservations reduce the remaining ceiling, including outcomes with unknown
usage and intentions lacking a completed outcome. The current run's own ledger
then enforces the lower of its requested cap and the campaign remainder,
including its own obligations and protected final slots. The plan is immutable
after first use, and an arm already bound to another billing scope is rejected.
An out-of-envelope peer exposure blocks later members. Independent experiment
roots outside this plan have their own billing scopes.

### Archived uncertainty-guided finalization

The archived DR-UQ finalization workflow is separate from the exploration and
checkpoint workflows. Prepare packets with `python -m deepreadUQ.refinement
prepare --destination <new-directory>`. The preparation uses archived terminal
states, observed passages, sampled graphs and uncertainty files. Use the
`simulate` subcommand with the prepared directory and a separate output root
to exercise the four fixed-signal conditions with a fixture. The explicit
`live` subcommand requires a cumulative approved USD budget and binds the four
arms to that same spending ledger. Review outputs include deterministic AOE
scores, row and cell edits, verified evidence references and resource usage.

### Phase II AOE semantic judge

The separate posthoc module reads the sealed expanded-refinement artifacts
once both arms have finished. It uses GPT-6.1 Terra, the Phase I AOE rubrics
and sparse one-to-one assignment, and the original fixed schema. The additional
endpoint is fixed-slot semantic Cell F1 (lower credit bound) on the new
instances, summarized by paired instance with three refinement slots per
arm. Development instances and deterministic raw and normalized results
remain separate. Exact and normalized key matches are handled first. Fuzzy
title candidates require a semantic verdict. A gold row can contribute credit
to at most one prediction, and duplicate predictions stay in the denominator.

Each judge request contains only neutral task context, schema keys and values.
The forced rubric always chooses an admissible row or cell grade, including
partial credit where supported. No reviewer annotations or adjudication files
are used. Transport uncertainty is a billing and reporting state separate
from semantic verdicts. A received invalid response can be retried once;
unknown delivery retains its reservation with no automatic resend. The
repeatability audit reruns up to 72 identical requests under separate ledger
keys and uses 24 known controlled cases. It measures internal consistency and
controlled-case agreement.

Prepare locally after the expanded pilot finishes. The plan prints its digest
and lists exact deduplicated potential requests, conditional requests, two
attempts at most per context, and envelopes by stage and across shared cases.
Provider token counts run only inside an explicitly approved live plan.

```powershell
$py = '.\.venv\Scripts\python.exe'
$source = 'results/phase2_aoe/expanded-refinement-live-v1'
$judge = 'results/phase2_aoe/expanded-refinement-semantic-v1'
& $py -B -m evaluation.aoe_semantic_posthoc prepare --source $source --workspace $judge
$hash = (Get-Content (Join-Path $judge 'preflight.json') -Raw | ConvertFrom-Json).plan_sha256
```

After explicit approval of the judge budget:

```powershell
$budget = Read-Host 'Approved semantic judge budget (decimal USD)'
& $py -B -m evaluation.aoe_semantic_posthoc run --workspace $judge --approve-plan $hash --max-cost-usd $budget
```

Subsequent executions of the same plan use `--resume` and an equal or
higher explicitly authorized budget. During or after execution use `status`
to see the durable ledger totals, and `report` to regenerate the analysis
from cached verdicts without any provider calls. The structured report includes
paired semantic scores, same-support leave-one-trajectory-out rankings,
partial-credit sensitivity, disagreements and semantic edit audits.


## Runtime reliability protocol

`runtime_protocol: "reliability-v1"` enables observed-state snapshots, validated recovery of a complete first policy proposal from output-limited raw text, explicit paragraph/range READ actions, and at most two finalization attempts per slot. The default remains the legacy protocol. Original experiment directories are read-only references for the reliability study.

The corrected configuration uses T=N=5, trajectory concurrency 5, 20 elementary actions, 21 policy requests, 4,096 policy output tokens and 8,192 final output tokens. Retries consume the declared request and financial budgets. Unknown deliveries retain reservations and are never automatically resent. Explicit provider blocks are excluded from recovery.

Prepare and inspect entirely offline from the repository root.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m deepreadUQ.main_UQ reliability prepare
& $py -B -m deepreadUQ.main_UQ reliability preflight
```

Preparation publishes a signed `plan.json`, `runtime.json`, `preflight.json`, `report.md` and `commands.ps1` under `results/phase2_aoe/runtime-reliability-preparation-v2`. The PowerShell script asks for explicit phase and cumulative campaign ceilings before dispatching live calls. Invoke `run` once and `resume` for an existing execution. Use `status`, `analyze` and `semantic-preflight` for offline monitoring, separate recovery/fallback comparisons and an exact-payload semantic-cache inventory after outputs exist.

The initial recovery admits 25 slots with up to 45 new finalization attempts. Seven provider-blocked prefixes remain excluded. The corrected micro-pilot uses the archived six-instance reference and allows up to 930 generation requests including final retries. Historical cost estimates and contractual reservation bounds are separate fields in the preflight.

The original `(1,1)` prediction remains the primary archived-selection view. `fallback.raw.json` and `fallback.normalized.json` report the first usable sample in trajectory-generation order, including valid empty tables. Integrity checks only report anomalies and preserve every value and row. Original UQ estimators and raw/normalized metrics remain available. No gold or judge verdict is passed to the runtime or selection rule.

## Hard SeSE and final-answer-only evaluation

`python -B -m deepreadUQ.main_UQ sese prepare` freezes a separate 24-query campaign under
`results/phase2_aoe/hard-sese-preparation-v4`. Its `commands.ps1`, `methodology.md`,
`instances.json` and `preflight.json` describe the exact execution protocol. Preparation
and the `offline`, `alignment`, `packets`, `preflight`, `judge-preflight`,
`association-preflight`, `status` and `report` commands make no API calls.

Hard semantic classes use generated graphs, query and schema only. Complete-link
clustering rejects unresolved comparisons and concrete conflicts. The original
Shannon estimator and raw/normalized artifacts remain unchanged. Semantic
verification and final-answer correctness use separate prompts, caches and ledgers.
Only selected DR-UQ answers and the three replicas of each refinement arm are
correctness targets; the 600 nested graph slots are not sent to the correctness judge.

The live phases are `nested`, `verification`, `refinement`, `association`, `judge`.
Each requires `run --phase ... --live --approve-plan ... --max-cost-usd ...
--campaign-max-cost-usd ...`. Use `resume` with the same workspace and output root.
Higher cumulative limits append grants without resetting charges or held reservations.
No live phase is launched by preparing or sourcing the generated command reference.

## Decisions API and corrected BMS-3 pilot

The separate `decisions` driver prepares the approved Decisions backend, Terra
reference annotation, preliminary human validation, six-query BMS-1/BMS-3 control,
24-query BMS-3 acquisition, Responses Batch finalization/refinement, and the
independent native DeepRead benchmark. It preserves the original estimators and
earlier campaign artifacts. Standard STOP remains available; `adaptive_stop` is off.

```powershell
$py = '.\.venv\Scripts\python.exe'
$prep = 'results/phase2_aoe/decisions-bms3-preparation-v5'
& $py -B -m deepreadUQ.main_UQ decisions prepare --workspace $prep
& $py -B -m deepreadUQ.main_UQ decisions preflight --workspace $prep
& $py -B -m deepreadUQ.main_UQ decisions simulate-all --workspace $prep --output-root results/phase2_aoe/decisions-bms3-simulation-v5
```

Read `methodology.md`, `report.md`, `preflight.json`, `instances.json` and
`commands.ps1` in the preparation folder. All live commands are commented out in
the command reference and require explicit phase and cumulative campaign ceilings.
Each asynchronous Batch phase uses `resume` to collect outputs and submit only
missing work. Unknown deliveries retain reservations and are never silently resent.

The 270 Terra equivalence annotations use Responses Batch, reasoning low and compact
structured output. Unreviewed labels remain synthetic/provisional. The initial human
audit has 48 cases; extended templates and stricter definitive freeze gates are
separate. Use `decisions audit --reviews <path>` offline to update validation after
human review. A simulation cannot authorize the live pilot.

`evaluation.decisions.backends.make_backend` selects `decisions`, `responses` or
`offline_fixture` for separate ablations. Primary-backend changes require a new
frozen plan. Decisions probabilities authorize conservative merges or select fixed
semantic grades; they do not replace nested empirical frequencies or official F1.

The v4 preparation adds a separately authorized `provider-smoke` before bulk annotation.
It reuses three planned non-audit inferences, validates raw SDK/provider receipts and
reconciles usage; the 48-case blind audit is frozen before all Luna outputs. Packing
gates also compare .95 merge authorization, and full-table gates cover both semantic
Row F1 and Cell F1. Provider refusals are persisted without automatic retry.
