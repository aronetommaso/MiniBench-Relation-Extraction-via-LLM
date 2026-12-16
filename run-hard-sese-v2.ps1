param(
    [Parameter(Mandatory=$true)][ValidateRange(0.01,20)][decimal]$MaxCostUsd,
    [ValidateRange(10,3600)][int]$PollSeconds=60
)
$ErrorActionPreference='Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $expected='1f95fe56b8da1d5d391581f40c28cfd2ac301619b3dd0082a8878d7393216ff3'
    $cap=$MaxCostUsd.ToString([Globalization.CultureInfo]::InvariantCulture)
    & '.\.venv\Scripts\python.exe' -B -m deepreadUQ.hard_v2.windows_resume $expected $cap $PollSeconds
    if ($LASTEXITCODE -ne 0) { throw 'Hard SeSE V2 stopped. Inspect the error and the saved status before resuming.' }
}
finally { Pop-Location }
