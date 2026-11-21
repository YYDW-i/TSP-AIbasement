param([string]$Python='', [switch]$SkipInstall)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
if (!$Python) {
    $bundled='C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1119-907-0_26.1119.907.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe'
    $Python=if (Test-Path -LiteralPath $bundled) { $bundled } else { 'python' }
}
$version=& $Python -c 'import sys; print("%d.%d" % sys.version_info[:2])'
if ($version -ne '3.12') { throw '请用 -Python 指向Python3.12；本次兼容推理环境以3.12锁定。' }
$envPython=Join-Path $projectRoot '.venv-frontier\Scripts\python.exe'
if (!(Test-Path -LiteralPath $envPython)) {
    & $Python -m venv (Join-Path $projectRoot '.venv-frontier')
    if ($LASTEXITCODE) { throw '创建独立前沿环境失败' }
}
if (!$SkipInstall) {
    & $envPython -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
    if ($LASTEXITCODE) { throw 'CUDA版PyTorch安装失败' }
    & $envPython -m pip install -r frontier/requirements-inference-lock.txt --extra-index-url https://download.pytorch.org/whl/cu121
    if ($LASTEXITCODE) { throw '推理依赖安装失败' }
}
$repo=Join-Path $PSScriptRoot 'vendor\DEITSP'
if (!(Test-Path -LiteralPath (Join-Path $repo '.git'))) {
    & git -c core.autocrlf=false clone https://github.com/DEITSP/DEITSP.git $repo
    if ($LASTEXITCODE) { throw '官方源码下载失败' }
}
& git -C $repo config core.autocrlf false
& git -C $repo checkout d6f128b6d94835f6da8eec2a4d55a540af32aeb2
if ($LASTEXITCODE) { throw '无法切到核验提交；保留现有改动，请检查vendor目录' }
$checkpoint=Join-Path $PSScriptRoot 'checkpoints\tsp20.ckpt'
[void](New-Item -ItemType Directory -Force (Split-Path -Parent $checkpoint))
if (!(Test-Path -LiteralPath $checkpoint)) {
    & $envPython -m gdown 'https://drive.google.com/uc?id=1--WS-QuU9N5Sv7DS2slPXmwGFvthiHAq' -O $checkpoint --no-cookies
    if ($LASTEXITCODE) { throw '官方TSP20权重下载失败' }
}
$expected='77a65b3a38f18c42aa2bf25b3607cd48aa0cff0808ab2f2d2742ca075a2a03fe'
if ((Get-FileHash -LiteralPath $checkpoint -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) { throw '权重哈希与实测版本不一致，未覆盖该文件' }
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
& $envPython -c "import torch; assert torch.cuda.is_available(), 'CUDA device unavailable'; x=torch.eye(4,device='cuda'); assert float((x@x).sum())==4; print(torch.__version__,torch.cuda.get_device_name(0))"
if ($LASTEXITCODE) { throw 'CUDA实际运算未通过，不能声称已验证GPU环境' }
& $envPython -m pytest tests/test_deitsp_adapter.py -q
if ($LASTEXITCODE) { throw '官方源码/解码/严格权重加载/CUDA推理验证未通过' }
Write-Output '前沿推理环境通过。运行：.venv-frontier\Scripts\python.exe -m experiments.frontier_compare --repo frontier/vendor/DEITSP --checkpoint frontier/checkpoints/tsp20.ckpt --out results/frontier_compare-new --device cuda --steps 4 16'
