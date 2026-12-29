param(
    [int]$Port = 8765,
    [switch]$Reindex
)
$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    & python -m venv (Join-Path $PSScriptRoot ".venv")
    if ($LASTEXITCODE -ne 0) { throw "Failed to create Python environment." }
    & $python -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "Failed to install dependencies." }
}
$arguments = @((Join-Path $PSScriptRoot "app.py"), "--port", $Port)
if ($Reindex) { $arguments += "--reindex" }
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "Web server stopped with an error." }
