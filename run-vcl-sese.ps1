param([Parameter(Mandatory=$true)][string]$MaxCostUsd)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    & '.\.venv\Scripts\python.exe' -B -m vclUQ.run live --max-cost-usd $MaxCostUsd
    if ($LASTEXITCODE -ne 0) { throw 'VCL stopped. Inspect status.json and the ledger before resuming.' }
} finally { Pop-Location }
