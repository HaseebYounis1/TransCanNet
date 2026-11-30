param(
    [string]$Notebook = 'TransCanNet_BarraCurda_Advanced.ipynb',
    [string]$Output = 'TransCanNet_BarraCurda_Advanced_executed.ipynb',
    [int]$Timeout = 0,
    [ValidateSet('direct', 'nbconvert')]
    [string]$Engine = 'direct',
    [switch]$Full,
    [switch]$Tune,
    [switch]$ReportsOnly
)

$PythonExe = 'python'

if (-not (Test-Path $PythonExe)) {
    throw "torch_gpu interpreter not found at $PythonExe"
}

$Args = @('run_barracurda_advanced.py', '--notebook', $Notebook, '--output', $Output, '--timeout', $Timeout, '--engine', $Engine)
if ($Full) { $Args += '--full' }
if ($Tune) { $Args += '--tune' }
if ($ReportsOnly) { $Args += '--reports-only' }

& $PythonExe @Args
