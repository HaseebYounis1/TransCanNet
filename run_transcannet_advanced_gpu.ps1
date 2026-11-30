param(
    [string]$Notebook = 'TransCanNet_Pipeline_Advanced.ipynb',
    [string]$Output = 'TransCanNet_Pipeline_Advanced_executed.ipynb',
    [int]$Timeout = 0,
    [ValidateSet('direct', 'nbconvert')]
    [string]$Engine = 'direct'
)

$PythonExe = 'python'

if (-not (Test-Path $PythonExe)) {
    throw "torch_gpu interpreter not found at $PythonExe"
}

& $PythonExe run_transcannet_advanced.py --notebook $Notebook --output $Output --timeout $Timeout --engine $Engine
