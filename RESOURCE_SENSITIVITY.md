# MiniBench resource sensitivity study

The original GPT-6 Luna pilot and test are the **resource_constrained_baseline**. The second regime is **relaxed_resource_limits**. The baseline test has already been observed, so this is a post-hoc resource sensitivity study. Both regimes use the same backbone, prompts, sampling settings, source documents, evaluator v1 and method implementations. The runner gives each condition a separate experiment ID and effective configuration hash. The baseline filenames and manifests retain their original identities.

## Reproduce the offline audit

```powershell
$py = '.\.venv\Scripts\python.exe'
$study = '.\results\resource_sensitivity_v1'
& $py .\build_dataset.py --dataset all --validate-only
& $py .\resource_study.py inventory
& $py .\resource_study.py audit
& $py .\resource_study.py screening-reference
& $py .\resource_study.py prepare
& $py .\resource_study.py methodology --experiment .\results\pilot_openai_luna_v2 --output "$study\methodology_pilot_v1"
& $py .\resource_study.py inventory --verify
& $py -m pytest tests/ -q -rs
```

Audit outputs include the cold index batches, reference tokens and source coordinates for all 71 instances, the document and query usage actually observed, every accepted or rejected memory update, RLM cell diagnostics, available provider usage, and the original Methodology Performance v1 scores and error counts. The audit recalculates the index using inference-only inputs and the cached `cl100k_base` vocabulary. Generation records preserve actual reported output and reasoning tokens independently of the local input estimate. Visible response bytes count the retained text. The difference between reported output and reasoning is a derived token count and can include other non-reasoning tokens. The inventory reads every archived pilot, test and corresponding pipeline file and records its SHA-256. Pass an unused output path for a different audit revision.

| Static indexing feasibility | Pilot AOE | Test AOE | Pilot DocRED | Test DocRED |
|---|---:|---:|---:|---:|
| Instances | 6 | 30 | 5 | 30 |
| Invalid source indexes | 0 | 1 | 0 | 0 |
| Eligible indexing tokens, one variant | 181,563 | 1,155,114 | 1,214 | 8,728 |
| Minimum request headroom at 64 | 43 | 27 | 63 | 63 |
| Minimum token headroom at 100,000 | 51,843 | 8,026 | 99,739 | 99,516 |
| Minimum token headroom at 150,000 | 101,843 | 58,026 | 149,739 | 149,516 |
| Largest observed query token total per run | 118 | 248 | 42 | 53 |

Five AOE test instances exhausted the 24-request allowance before indexing in each retrieval variant, with six further failures at query time. Only one paragraph is larger than the provider's 8,192-token per-input maximum. Its 8,510 tokens remain in the original document. The study keeps batch size 32, top-k 2 and cold caches per attempt. A separate indexing configuration would be needed to study segmentation.

The 19 test RLM iteration-limit failures include 18 with duplicate executed code and zero with any leaf call or accepted submission. The audit records repeated code, repeated print-and-context cells, answer variable mentions and actual submission separately. A variable mention is a clue. A completed cell with an accepted submission is an observed outcome. The 24 incomplete generations exhausted 4,096 output tokens, and the 21 RLM generations had median reasoning use of 3,935 tokens. No new retry, prompting strategy, fallback or sandbox change is part of this study. MemAgent's 29 rejected updates and their remaining context are preserved. A larger capacity can alter all later updates, so the static size of each rejected update cannot predict final completion.

## Optional individual campaigns

The 64-request embedding pilot is complete. Its four runs finished with 95 embedding attempts and USD 0.03083991 in reconciled estimated cost. OpenBookQA Vector went from a stop at 24 requests to a structurally valid result at 29 requests. The remaining individual campaigns are optional. The combined pilot below has no dependencies on them.

The original individual configurations retain their planned envelopes. Their monetary ceilings are below the conservative generation reservation. A future individual campaign needs a distinct, reviewed budget and plan before authorization.

| Condition suffix | Pilot coverage | Change |
|---|---|---|
| `embed64` | Vector and Hybrid on OpenBookQA and `academic_21_0_en` | 64 embedding attempts, 100,000 tokens |
| `embed128` | Same four cases | 128 embedding attempts, 100,000 tokens. Optional after 64 |
| `embed100k_control`, `embed150k` | Vector and Hybrid on OpenBookQA and `academic_31_0_en` | Separate matched 64-request trial. Only the cumulative token cap differs |
| `output8192_bm25`, `output16384_bm25` | `medical_eb-12-139_table4_5_en` | 8,192 or 16,384 output tokens |
| `output8192_rlm`, `output16384_rlm` | `docred-dev-0489` | Same output limit for root and leaf |
| `output8192_vcl`, `output16384_vcl` | `academic_31_0_en` | Same output limits on an archived successful control |
| `memory2048`, `memory4096` | `academic_31_0_en`, `medical_fmed-12-1607970_table_5_en`, PMD | Capacity only. 5,000-token chunks and 4,096 update output tokens |
| `rlm_iter16`, `rlm_iter20` | `academic_21_0_en` and OpenBookQA | Root iterations only. 20 leaf and 30 total calls |
| `rlm_input400k` | PMD | Cumulative estimated input only |

The archived OpenBookQA Vector run hit 24 attempts after 21 index batches and three query calls. Hybrid reached 24 and finished. The second embedding pilot provides a lower-load control, with 18 and 21 total requests in the archive. The RLM iteration cases both hit 10, and PMD hit the cumulative input limit. BM25 and RLM output targets were incomplete. The two MemAgent target cases overflowed, while PMD is the successful control. The screening reference records incident types per case.

The historical individual design started with 21 runs and made the four 128-request runs conditional on a stop at 64 or 80% utilization. The optional 150,000-token trial has a matched 100,000-token control and a separate eight-run budget. The combined experiment uses 150,000 as an explicit candidate setting. None of the archived pilot query trajectories came close to consuming the available cumulative token margin. Archival trajectories may have ended early, and the result does not bound future query usage.

Select the smallest condition that recovers the targeted pilot failures, retains structurally valid archived controls and avoids new resource or provider failure categories. For pairs valid in both regimes, use a descriptive maximum acceptable F1 decrease of **0.05** with the primary dataset metric. An empty paired subset leaves that criterion untested. If criteria disagree or there is no informative matched control, report the uncertainty and seek approval for the combined decision. The threshold is a screening rule and does not establish statistical non-inferiority.

The 25-run envelope is **352 generation attempts, 768 embedding attempts and USD 2.00** summed across independently capped campaigns. The 21-run first pass has ceilings of 312 generation and 256 embedding attempts and USD 1.78. Each condition has a two-hour campaign deadline. The initial estimate for the 25-run screen was 140–240 generations, 175–235 embedding requests and USD 0.40–1.30. The optional matched 100k/150k trial adds ceilings of 80 generation attempts, 512 embedding attempts and USD 0.44. These are local estimates and reservations, with any unresolved delivery shown separately.

## Plan an optional individual condition

Run from the repository root. The following commands plan each baseline-sensitive condition without dispatching anything.

```powershell
$py = '.\.venv\Scripts\python.exe'
$study = '.\results\resource_sensitivity_v1'
$pricing = '.\configs\pricing_openai_luna_v1.json'
& $py .\resource_study.py prepare
$conditions = @(
  'embed64', 'output8192_bm25', 'output16384_bm25',
  'output8192_rlm', 'output16384_rlm', 'output8192_vcl', 'output16384_vcl',
  'memory2048', 'memory4096', 'rlm_iter16', 'rlm_iter20', 'rlm_input400k'
)
foreach ($condition in $conditions) {
  & $py .\run_experiments.py --config "$study\configs\pilot_$condition.json" --pricing $pricing --plan
  if ($LASTEXITCODE -ne 0) { throw "Planning failed for $condition" }
}
```

The optional suffixes are `embed128`, `embed100k_control` and `embed150k`. Plan them with the same command after separately reviewing the trigger and budget. Live execution requires a clean Git checkout, verified pricing and the current exact plan hash. After the corresponding pilot authorization, run one condition at a time.

```powershell
$condition = 'embed64'
$config = "$study\configs\pilot_$condition.json"
& $py .\run_experiments.py --config $config --pricing $pricing --plan
$hash = Read-Host 'Enter the approved plan hash for this condition'
& $py .\run_experiments.py --config $config --pricing $pricing --live --approve-plan $hash
```

Use the runner's stored plan and the same approval for interruptions. A nonzero runner exit can also mean the matrix is terminal with extraction failures. Inspect status before deciding whether to resume. Unknown delivery must be reconciled in the runner.

```powershell
$campaign = ".\results\sensitivity_v1_$condition"
& $py .\run_experiments.py --status $campaign
# Run only for an interrupted campaign with unresolved work and the same confirmed plan.
& $py .\run_experiments.py --resume $campaign --approve-plan $hash
```

Evaluate and compare a terminal campaign with the archived pilot.

```powershell
$base = '.\results\pilot_openai_luna_v2'
$baseEval = "$base\evaluations\minibench_openai_luna_v2\a0001"
& $py .\evaluate.py --experiment $campaign --dataset-root .\data --output "$campaign\evaluations\study-v1"
& $py .\resource_study.py compare --baseline $base --baseline-evaluation $baseEval --relaxed $campaign --relaxed-evaluation "$campaign\evaluations\study-v1" --output "$study\comparison_$condition"
Start-Process "$study\comparison_$condition\report.html"
```

For the optional 100k/150k comparison, set `--baseline` and `--baseline-evaluation` to the evaluated `sensitivity_v1_embed100k_control` campaign and add `--embedding-control`. Use `--baseline-report` and `--relaxed-report` to link existing per-experiment Query Explorer reports. Each offline comparison page includes completion, terminal end-to-end F1, valid-only F1, paired valid-only F1 differences, costs, unresolved reservations, latency and named failure counts. The JSON includes per-instance rows and provider usage. AOE uses macro informative Full-Schema lower-bound F1. DocRED uses micro relation F1. Both F1 aggregations are recalculated on the joint valid subset for the paired difference.

## Combined relaxed-resource pilot

The candidate tests the joint effect of relaxed limits on 5 DocRED and 6 AOE pilot instances. Each of the six configurations uses GPT-6 Luna. The 66 primary runs execute sequentially with one repetition and isolated cold embedding caches. The runner encodes custom resource settings as `ablation`. The scientific design is a post-hoc combined resource sensitivity study.

| Scope | Effective configuration |
|---|---|
| All generation | `max_input_tokens=120000` and `max_output_tokens=16384`. The input guard estimates usage from rendered UTF-8 bytes. The OpenAI output limit includes reasoning and visible tokens. |
| DeepRead | All variants keep `max_rounds=10`, `max_total_input_tokens=250000` and `retrieval_top_k=2`. Vector and Hybrid keep `embedding_model=text-embedding-3-small` and `embedding_batch_size=32`, with `max_embedding_api_attempts=64` and `max_embedding_input_tokens=150000` shared by indexing and queries. |
| MemAgent | `memory_size=4096`, `max_memory_output_tokens=16384`, `chunk_size=5000`, `max_rounds=32` and `max_total_input_tokens=250000`. The provider generation limit and the visible memory cap measured with `cl100k_base` are independent. Excessive visible memory remains a failure. |
| RLM | `rlm_max_iterations=20`, `rlm_max_subcalls=20`, `max_rounds=40`, `max_total_input_tokens=400000` and `rlm_max_subcall_output_tokens=16384`. The overall gate counts root and leaf together. `rlm_timeout=600`, `rlm_request_timeout=60` and `rlm_cell_timeout=120`. Leaf inherits the root backbone, and depth remains one. |

### Offline feasibility and budget

The preflight resolves all method options. The six AOE pilot indexes require at most 21 batches and 48,157 counted tokens. Every DocRED pilot index uses one batch. The full pilot needs 142 cold indexing batches and 365,554 counted tokens across the two embedding variants. Each AOE pilot instance has at least 43 query-attempt slots and 101,843 query tokens left after indexing. Across the stored test corpus the largest eligible index has 37 batches and 91,974 tokens. The single 8,510-token test paragraph stays intact and remains incompatible with the 8,192-token provider limit.

The largest VCL pilot prompt is 60,839 estimated input tokens. RLM initial messages reach 2,702 estimated tokens, and its largest pilot initialization frame is 244,298 bytes. RLM can use at most 20 root plus 20 leaf calls. Any of its cumulative input budget, per-request limit or deadlines can stop it earlier. The MemAgent pilot needs 2–11 calls per instance including final generation. No static minimum exceeds a limit. Its pessimistic JSON expansion bound flags all 11 request trajectories, with cumulative risk on the six AOE cases. The higher provider output cap permits more reasoning and visible text. The 4,096-token visible memory guard still rejects oversized updates. BM25 follow-up request lengths depend on retrieval at runtime.

The campaign ceilings are **837 generation attempts**, **1,408 embedding attempts**, **four hours**, and a proposed **USD 2.00**. The attempt ceilings are the sum of method bounds, including 56 planned MemAgent calls and up to 440 RLM calls. The same verified billing profile used for the baseline conservatively prices generation at USD 0.20 for standard input, 0.02 for cached reads, 0.25 for cache writes, and 0.75 for output per million tokens. Embeddings use USD 0.02 per million input tokens. The runner reserves USD 0.274788 for one generation at 16,384 output tokens. It uses the 1,050,000-token input envelope at USD 0.25 per million plus the requested output at USD 0.75 per million. The 120,000-token local estimate is separate from billing. The embedding reservation uses actual reference tokens and can reach USD 0.003 within the configured cumulative cap.

With USD 2.00 available, generation dispatch can continue while reconciled spend plus unresolved holds is at most USD 1.725212. The archived 66-run pilot cost an estimated USD 0.38359054. A planning scenario of 350 generations averaging 10,000 input and 2,000 output tokens costs USD 1.466 at the highest configured input rate and including USD 0.066 for embedding. This scenario leaves enough room for a generation reservation. A longer or more intensive run can pause before completing the matrix. Billing estimates and holds remain separately visible in the journal. [GPT-6 Luna limits](https://developers.openai.com/api/docs/models/gpt-6-luna) · [Responses output accounting](https://developers.openai.com/api/reference/resources/responses/methods/create) · [OpenAI pricing](https://developers.openai.com/api/docs/pricing) · [Embedding pricing](https://developers.openai.com/api/docs/models/text-embedding-3-small)

### Plan and authorize the pilot

Run these commands from the repository root. Generate the final approved hash from the same clean Git revision used for live execution. Confirm that the planner reports both tokenizer and Docker ready.

```powershell
$py = '.\.venv\Scripts\python.exe'
$study = '.\results\resource_sensitivity_v1'
$pricing = '.\configs\pricing_openai_luna_v1.json'
$selected = @(
  '--output-tokens', '16384', '--embedding-attempts', '64',
  '--embedding-tokens', '150000', '--memory-size', '4096',
  '--memory-update-output-tokens', '16384', '--rlm-iterations', '20',
  '--rlm-total-generation-calls', '40', '--rlm-input-tokens', '400000'
)
$pilotId = 'relaxed_resource_limits_combined_pilot_v1'
$pilotConfig = "$study\$pilotId.json"
& $py .\resource_study.py combined-config --split pilot --experiment-id $pilotId --output $pilotConfig @selected --max-generation-attempts 837 --max-embedding-attempts 1408 --max-cost-usd 2.00 --deadline 14400
& $py .\run_experiments.py --config $pilotConfig --pricing $pricing --plan
```

Use the next block only after approving the exact pilot plan and its monetary ceiling.

```powershell
$hash = Read-Host 'Enter the approved combined pilot plan hash'
& $py .\run_experiments.py --config $pilotConfig --pricing $pricing --live --approve-plan $hash
& $py .\run_experiments.py --status ".\results\$pilotId"
```

### Evaluate and compare the completed pilot

Once all 66 primary attempts are terminal, evaluate with the original protocol and generate the explanatory and comparative reports. Generation and embedding attempts, reported input/output/reasoning tokens, latency, costs and unresolved reservations are reconstructed from the journals. Use the per-instance trace links to inspect RLM repeated cells, final submissions and leaf calls, MemAgent memory updates, and DeepRead retrieval. Review remaining stops or unknown exposures before proposing the freeze.

```powershell
$pilot = ".\results\$pilotId"
$pilotEval = "$pilot\evaluations\study-v1"
$pilotAnalysis = "$pilot\analysis\study-v1"
$pilotReport = "$pilot\reports\study-v1"
$base = '.\results\pilot_openai_luna_v2'
$baseEval = "$base\evaluations\minibench_openai_luna_v2\a0001"
$baseAnalysis = "$base\analysis\minibench_openai_luna_v2\a0001"
$baseReport = "$study\archived_pilot_report"
$comparison = "$study\comparison_combined_pilot_v1"
& $py .\evaluate.py --experiment $pilot --dataset-root .\data --output $pilotEval
& $py .\analyze_results.py --experiment $pilot --evaluation $pilotEval --dataset-root .\data --output $pilotAnalysis
& $py .\generate_report.py --analysis $pilotAnalysis --output $pilotReport
& $py .\generate_report.py --analysis $baseAnalysis --output $baseReport
& $py .\resource_study.py compare --combined --baseline $base --baseline-evaluation $baseEval --baseline-report "$baseReport\report.html" --relaxed $pilot --relaxed-evaluation $pilotEval --relaxed-report "$pilotReport\report.html" --output $comparison
& $py .\resource_study.py audit --experiment $base --experiment $pilot --output "$study\combined_pilot_trajectories"
& $py .\resource_study.py methodology --experiment $base --counterpart $pilot --output "$study\methodology_combined_pilot_v1"
Start-Process "$comparison\report.html"
```

### Freeze and plan the test after review

After explicit approval of the completed pilot and the final experimental conditions, prepare a separate test configuration at the same code revision with identical method options. The test ceiling below reflects the 360-run matrix. The test budget requires separate review using the pilot resource results.

```powershell
$testId = 'relaxed_resource_limits_combined_test_v1'
$testConfig = "$study\$testId.json"
$freeze = "$study\pilot-freeze-v1.json"
$testBudget = Read-Host 'Enter the reviewed test campaign budget in USD'
& $py .\resource_study.py combined-config --split test --experiment-id $testId --output $testConfig @selected --max-generation-attempts 4608 --max-embedding-attempts 7680 --max-cost-usd $testBudget --deadline 86400
& $py .\resource_study.py freeze --pilot $pilot --test-config $testConfig --pricing $pricing --evaluation $pilotEval --analysis $pilotAnalysis --output $freeze
& $py .\run_experiments.py --config $testConfig --pricing $pricing --pilot-freeze $freeze --plan
```

The original verified freeze checks bind the pilot and test plans, dataset snapshots, code, price profile, reviewed evaluation/analysis and exact test limits. The relaxed test requires separate explicit authorization and the usual `--allow-test` safeguard. The comparison can be regenerated with `compare --combined` using the archived and relaxed test evaluations and reports. The joint intervention and single repetition limit causal attribution. It measures extraction quality and operational outcomes for the bundle of limits.

## Secondary Methodology Performance evidence audit

All 60 archived v1 observations in this task score zero, including 45 structurally valid predictions. V1 recovers 34 row occurrences. Both regimes retain that primary scoring for a direct comparison. The separate `aoe-methodology-contextual-audit-v1` uses pilot observations on OpenBookQA and PMD and synthetic fixtures to define deliberately narrow rules:

- Match conservatively using normalized paper title and full method name. Strip a terminal `.md` only for an exact filename in the instance sources. Preserve suffixes and variants in method names, and expose every ambiguous row occurrence.
- Compare two plain scalars on their reported scale when their unit marker agrees. Interpret a contextual string only when it fits an anchored form and a review binds the correct metric, dataset, split and scale to the cell. Pilot forms include `IoU: 0.690 on PMD` and `PMD IoU: 0.690`. The same number embedded elsewhere carries no numeric credit. Only explicitly verified percentage-point and proportion scales permit conversion.
- Preserve raw values. Blank, null, N/A, not reported and not applicable use the v1 column policies. Exact normalized text and human-reviewed equivalence have separate labels. A populated prediction against blank gold is an unresolved addition unless its source review supports a different conclusion. Source-grounded support and contradiction have separate labels from incorrect values.
- Optional reviews are keyed by the emitted `cell_id` in a JSON object with `schema_version` and `cells`. Each includes a rationale, exact excerpt and source path. Numeric context specifies `metric`, `dataset`, `split`, `gold_scale` and `predicted_scale`. Set `allow_implicit_split` only when the source review establishes an omitted split from the experiment described. The audit checks the excerpt and document digest. Reviewers establish the substantive interpretation. This is independent of semantic judge calibration.

The pilot audit writes granular decisions and counts rather than a replacement leaderboard. Applying the secondary test audit requires both terminal regimes in one invocation. Run `python resource_study.py methodology --experiment results/benchmark_openai_luna_v2 --counterpart results/relaxed_resource_limits_combined_test_v1 --output results/resource_sensitivity_v1/methodology_test_both`. The same rules and optional review file apply to both. Unresolved cells remain visible.

Single-run provider outputs vary even with fixed sampling. An archived failure can disappear on rerun for reasons other than the changed cap. The case selection is targeted, larger budgets can reveal other bottlenecks, and jointly valid subsets can favor easier instances. The one AOE case completed by all six baseline methods is inadequate for a general architecture ranking. Report sample sizes and observed operational evidence alongside any explanation.
