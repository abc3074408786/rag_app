#Requires -Version 5.1

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$DgxHost,

    [string]$RemoteDir = '$HOME/rag_app',

    [int]$Port = 22,

    [string]$IdentityFile = "",

    [switch]$FullWorkspace,

    [switch]$SkipData,

    [switch]$SkipKbData,

    [switch]$IncludeModels,

    [switch]$IncludeStorage,

    [switch]$IncludeHfCache,

    [switch]$KeepArchive,

    [switch]$IncludeTests,

    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

function Assert-Command {
    param([string]$Name)
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "Required command not found: $Name"
    }
}

function Invoke-Checked {
    param(
        [string]$FilePath,
        [string[]]$Arguments
    )

    $rendered = @($FilePath) + $Arguments
    Write-Host ("+ " + ($rendered -join " "))
    if ($DryRun) {
        return
    }

    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $FilePath"
    }
}

Assert-Command "tar"
Assert-Command "scp"
Assert-Command "ssh"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$archiveName = "rag_app_scp_bundle.tar.gz"
$archivePath = Join-Path $repoRoot $archiveName
$remoteArchive = "~/$archiveName"

$changedFiles = @(
    "docker-compose.dgx-spark.train.yml",
    "scripts/generate_sft_dataset.py",
    "scripts/train_lora.py",
    "scripts/merge_lora.py",
    "scripts/quantize_nvfp4.py",
    "scripts/container_lora_entrypoint.sh",
    "scripts/run_lora_container.sh",
    "scripts/_envfile.py",
    "scripts/switch_dgx_model.py",
    "scripts/check_offline_ready.py",
    "scripts/migrate_dgx_spark_scp.ps1",
    "requirements-train.txt",
    "requirements-quantize.txt",
    "docs/DGX_SPARK_LORA.md",
    "docs/DGX_SPARK_NVFP4.md",
    "docs/MIGRATE_DGX_SPARK_SCP.md",
    "docs/README.md",
    "scripts/README.md"
)

$changedTestFiles = @(
    "tests/test_generate_sft_dataset.py",
    "tests/test_train_lora.py",
    "tests/test_dgx_offline_tools.py"
)

$removedFiles = @(
    "scripts/distill.py",
    "tests/test_distill.py",
    "scripts/__pycache__/distill*.pyc",
    "tests/__pycache__/test_distill*.pyc"
)

$excludePatterns = @(
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    "build",
    ".next",
    ".turbo",
    ".cache",
    $archiveName,
    "rag_app_scp_bundle*.tar.gz",
    "tmpclaude-*"
)

if ($SkipData) {
    $excludePatterns += "data"
}
if ($SkipKbData) {
    $excludePatterns += "kb_data"
}
if (-not $IncludeModels) {
    $excludePatterns += "models"
}
if (-not $IncludeStorage) {
    $excludePatterns += "storage"
}
if (-not $IncludeHfCache) {
    $excludePatterns += "hf_cache"
}

$scpArgs = @()
if ($Port -ne 22) {
    $scpArgs += @("-P", [string]$Port)
}
if ($IdentityFile) {
    $scpArgs += @("-i", $IdentityFile)
}
$scpArgs += @($archivePath, "${DgxHost}:$remoteArchive")

$sshArgs = @()
if ($Port -ne 22) {
    $sshArgs += @("-p", [string]$Port)
}
if ($IdentityFile) {
    $sshArgs += @("-i", $IdentityFile)
}

$remoteCommands = @(
    "mkdir -p $RemoteDir",
    "tar -xzf $remoteArchive -C $RemoteDir",
    "rm -f $remoteArchive"
)

if ($FullWorkspace) {
    $remoteCommands += "mkdir -p $RemoteDir/data $RemoteDir/kb_data $RemoteDir/models $RemoteDir/hf_cache $RemoteDir/storage/chroma $RemoteDir/storage/bm25 $RemoteDir/storage/postgres $RemoteDir/storage/redis $RemoteDir/storage/audit"
}
else {
    $remoteRemoveTargets = $removedFiles | ForEach-Object { "$RemoteDir/$_" }
    $remoteCommands += "(rm -f $($remoteRemoveTargets -join ' ') 2>/dev/null || true)"
}

$remoteCommands += @(
    "(chmod +x $RemoteDir/scripts/*.sh 2>/dev/null || true)",
    "cd $RemoteDir && pwd && ls -la | head"
)

$remoteCommand = $remoteCommands -join " && "

Write-Host "Repo: $repoRoot"
Write-Host "Remote: ${DgxHost}:$RemoteDir"
Write-Host "Mode: $(if ($FullWorkspace) { 'full workspace' } else { 'changed files only' })"
if ($FullWorkspace) {
    Write-Host "Include data: $(-not $SkipData)"
    Write-Host "Include kb_data: $(-not $SkipKbData)"
    Write-Host "Include models: $IncludeModels"
    Write-Host "Include storage: $IncludeStorage"
    Write-Host "Include hf_cache: $IncludeHfCache"
}
else {
    Write-Host "Include tests: $IncludeTests"
}

Push-Location $repoRoot
try {
    if ((Test-Path $archivePath) -and -not $DryRun) {
        Remove-Item -LiteralPath $archivePath -Force
    }

    if ($FullWorkspace) {
        $tarArgs = @("-czf", $archiveName)
        foreach ($pattern in $excludePatterns) {
            $tarArgs += "--exclude=$pattern"
        }
        $tarArgs += "."
    }
    else {
        $selectedFiles = @($changedFiles)
        if ($IncludeTests) {
            $selectedFiles += $changedTestFiles
        }

        foreach ($relativePath in $selectedFiles) {
            if (-not (Test-Path -LiteralPath (Join-Path $repoRoot $relativePath))) {
                throw "Changed file not found: $relativePath"
            }
        }

        $tarArgs = @("-czf", $archiveName) + $selectedFiles
    }

    Invoke-Checked "tar" $tarArgs
    Invoke-Checked "scp" $scpArgs
    Invoke-Checked "ssh" ($sshArgs + @($DgxHost, $remoteCommand))
}
finally {
    Pop-Location
    if ((Test-Path $archivePath) -and -not $KeepArchive -and -not $DryRun) {
        Remove-Item -LiteralPath $archivePath -Force
    }
}

Write-Host "Migration finished. Next: ssh $DgxHost, then cd $RemoteDir"
