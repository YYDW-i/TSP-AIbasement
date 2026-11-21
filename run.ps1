param([ValidateSet('quick','full','report','test')][string]$Mode='quick')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONPATH=(Join-Path $PSScriptRoot '.venv\packages')+[IO.Path]::PathSeparator+$PSScriptRoot
$env:MPLCONFIGDIR=Join-Path $PSScriptRoot '.venv\mplconfig'
$runtimePython='C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1119-907-0_26.1119.907.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe'
if (Test-Path -LiteralPath '.venv\Scripts\python.exe') { $runtimePython=Join-Path $PSScriptRoot '.venv\Scripts\python.exe' }
elseif (!(Test-Path -LiteralPath $runtimePython)) { $runtimePython='python' }
if ($Mode -eq 'test') { & $runtimePython -m pytest -q } else { & $runtimePython -m experiments.run $Mode }
exit $LASTEXITCODE
