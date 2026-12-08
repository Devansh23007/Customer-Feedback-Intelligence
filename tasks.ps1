param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet('setup', 'lint', 'test', 'data', 'train-baseline', 'serve')]
    [string]$Target
)

$ErrorActionPreference = 'Stop'
$Python = 'python'
$VenvPython = Join-Path '.venv' 'Scripts/python.exe'
$VenvTool = {
    param([string]$Name)
    Join-Path '.venv' "Scripts/$Name.exe"
}

switch ($Target) {
    'setup' {
        & $Python -m venv .venv
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $VenvPython -m pip install --upgrade pip
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $VenvPython -m pip install -e '.[dev]'
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & (& $VenvTool 'pre-commit') install
        exit $LASTEXITCODE
    }
    'lint' {
        & (& $VenvTool 'ruff') check .
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & (& $VenvTool 'ruff') format --check .
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & (& $VenvTool 'mypy') src/
        exit $LASTEXITCODE
    }
    'test' {
        & (& $VenvTool 'pytest')
        exit $LASTEXITCODE
    }
    'data' {
        & $VenvPython -m cfip.data.ingest --config configs/data.yaml
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $VenvPython -m cfip.data.clean --config configs/data.yaml
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $VenvPython -m cfip.data.split --config configs/data.yaml
        exit $LASTEXITCODE
    }
    'train-baseline' {
        & $VenvPython -m cfip.models.baseline --config configs/sentiment_baseline.yaml
        exit $LASTEXITCODE
    }
    'serve' {
        Write-Output 'Not implemented until Phase 3'
        exit 0
    }
}
