$ErrorActionPreference = "Stop"

$repoPath = Split-Path -Parent $MyInvocation.MyCommand.Path
$dockerBin = Join-Path $env:LOCALAPPDATA "Programs\DockerDesktop\resources\bin"
$dockerPath = Join-Path $dockerBin "docker.exe"
$logPath = Join-Path $repoPath "Agents\prototype_RLA\docker-training-launch.log"

if (-not (Test-Path -LiteralPath $dockerPath)) {
    throw "Docker CLI was not found at $dockerPath"
}

# Per-user版Docker DesktopはCLIと認証ヘルパーを同じディレクトリへ置くが、
# インストール直後のPowerShellにはPATH変更が反映されていないことがある。
$credentialHelper = Join-Path $dockerBin "docker-credential-desktop.exe"
if (-not (Test-Path -LiteralPath $credentialHelper)) {
    throw "Docker credential helper was not found at $credentialHelper"
}
$env:PATH = "$dockerBin;$env:PATH"

Set-Location -LiteralPath $repoPath

& $dockerPath compose up -d --build
if ($LASTEXITCODE -ne 0) {
    throw "docker compose up failed with exit code $LASTEXITCODE"
}

& $dockerPath exec atla5 bash -lc "nvidia-smi && python -c 'import torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available(), \"device\", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)'"
if ($LASTEXITCODE -ne 0) {
    throw "GPU verification failed with exit code $LASTEXITCODE"
}

$trainingCommand = @"
set -o pipefail
cd /workspace/Agents/prototype_RLA
python setup_workspace.py
cd workspace
python main.py training_config.yaml --train 2>&1 | tee /workspace/Agents/prototype_RLA/training.log
"@

& $dockerPath exec atla5 bash -lc $trainingCommand 2>&1 | Tee-Object -FilePath $logPath
if ($LASTEXITCODE -ne 0) {
    throw "Training failed with exit code $LASTEXITCODE. See $logPath"
}
