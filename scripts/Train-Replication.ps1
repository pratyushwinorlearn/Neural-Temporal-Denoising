param([string]$Benchmarks = 'benchmarks')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $root
try {
    $lock = Get-Content -LiteralPath (Join-Path $Benchmarks 'locked_selection.json') -Raw | ConvertFrom-Json
    $config = Get-Content -LiteralPath 'configs/replication.json' -Raw | ConvertFrom-Json
    foreach ($arm in @('spatial', $lock.selected_temporal)) {
        & '.\.venv\Scripts\python.exe' -m ntd.train --arm $arm --seed $config.seed --steps $config.updates --out artifacts/models-replication
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    & '.\.venv\Scripts\python.exe' -m ntd.replication freeze --benchmarks $Benchmarks
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
