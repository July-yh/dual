param(
    [int]$Port = 8517
)

$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$venvPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (Test-Path -LiteralPath $venvPython) {
    $pythonCommand = $venvPython
} else {
    $pythonCommand = 'python'
}

Push-Location -LiteralPath $projectRoot
try {
    & $pythonCommand -m streamlit run app.py --server.address 127.0.0.1 --server.port $Port
} finally {
    Pop-Location
}
