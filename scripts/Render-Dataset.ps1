param(
    [string]$Blender = 'C:\Program Files\Blender Foundation\Blender 5.1\blender.exe',
    [ValidateSet('all','train','validation','test')][string]$Split = 'all',
    [string]$Sequence,
    [string]$Output = 'artifacts/dataset',
    [string]$Pilot = 'pilot',
    [switch]$Convergence
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $root
try {
    if (!(Test-Path -LiteralPath $Blender -PathType Leaf)) { throw 'Supply the Blender 5.1 executable with -Blender.' }
    $options = @('--split', $Split)
    if ($Sequence) { $options += @('--sequence', $Sequence) }
    if ($Convergence) { $options += '--convergence' }
    & $Blender -b --factory-startup -t 6 --python-exit-code 1 --python ntd/render_dataset.py -- $Output $Pilot @options
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
