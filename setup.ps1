param(
    [switch]$OpenVSCode,
    [switch]$SkipPyTorch
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $ProjectRoot

# Stage package downloads on a non-system drive when one has room. This avoids
# keeping a multi-gigabyte CUDA wheel cache on C: while its installed files are
# written into the project venv there.
$StagingDrive = Get-PSDrive -PSProvider FileSystem |
    Where-Object { $_.Name -ne 'C' -and $_.Free -gt 12GB } |
    Sort-Object Free -Descending |
    Select-Object -First 1
if (-not $StagingDrive) {
    $cDrive = Get-PSDrive -Name C
    if ($cDrive.Free -lt 12GB) {
        throw 'The CUDA environment needs about 12 GB free on C:, or a second drive with at least 12 GB free for package staging.'
    }
    $StagingRoot = Join-Path $env:TEMP 'TimeSeriesProjectSetup'
} else {
    $StagingRoot = Join-Path $StagingDrive.Root 'TimeSeriesProjectSetup'
}
$StagingTemp = Join-Path $StagingRoot 'temp'
$StagingCache = Join-Path $StagingRoot 'pip-cache'
$OriginalTemp = $env:TEMP
$OriginalTmp = $env:TMP
$OriginalPipCache = $env:PIP_CACHE_DIR
New-Item -ItemType Directory -Path $StagingTemp,$StagingCache -Force | Out-Null
$env:TEMP = $StagingTemp
$env:TMP = $StagingTemp
$env:PIP_CACHE_DIR = $StagingCache

if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    $pythonLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pythonLauncher) {
        & py -3.13 -m venv .venv
    } else {
        & python -m venv .venv
    }
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the project virtual environment.' }
}
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
& $Python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'Could not update pip inside the project environment.' }
if (-not $SkipPyTorch) {
    $wheelName = 'torch-2.7.1+cu128-cp313-cp313-win_amd64.whl'
    $localWheel = Join-Path $StagingRoot (Join-Path 'wheelhouse' $wheelName)
    if (Test-Path -LiteralPath $localWheel) {
        & $Python -m pip install $localWheel
    } else {
        & $Python -m pip install 'torch==2.7.1' --index-url https://download.pytorch.org/whl/cu128
    }
    if ($LASTEXITCODE -ne 0) { throw 'CUDA-enabled PyTorch could not be installed. Check the free space on C: and retry setup.ps1.' }
}
& $Python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Package installation failed. Review the error above and retry setup.ps1.' }
& $Python gpu_check.py
if ($LASTEXITCODE -ne 0) { throw 'GPU verification failed. Tuning/training will not run on CPU.' }

# Remove only the staged CUDA wheel and temporary files created by this setup.
$wheelPath = Join-Path $StagingRoot (Join-Path 'wheelhouse' 'torch-2.7.1+cu128-cp313-cp313-win_amd64.whl')
if (Test-Path -LiteralPath $wheelPath) { Remove-Item -LiteralPath $wheelPath -Force }
if ((Test-Path -LiteralPath $StagingTemp) -and ((Resolve-Path -LiteralPath $StagingTemp).Path -eq $StagingTemp)) {
    Remove-Item -LiteralPath $StagingTemp -Recurse -Force
}
$env:TEMP = $OriginalTemp
$env:TMP = $OriginalTmp
$env:PIP_CACHE_DIR = $OriginalPipCache
Write-Host "Environment ready: $Python"
if ($OpenVSCode) {
    $codeCommand = Get-Command code -ErrorAction SilentlyContinue
    if ($codeCommand) {
        $codeExe = Join-Path (Split-Path (Split-Path $codeCommand.Source -Parent) -Parent) 'Code.exe'
        if (Test-Path -LiteralPath $codeExe) {
            Start-Process -FilePath $codeExe -ArgumentList ('--new-window "{0}"' -f $ProjectRoot)
        } else {
            & code --new-window $ProjectRoot
        }
    } else {
        Write-Warning 'VS Code command was not found. Open this folder manually in VS Code.'
    }
}
