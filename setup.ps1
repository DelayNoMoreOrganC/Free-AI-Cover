$ErrorActionPreference = 'Stop'
function Get-StudioDigest([string]$file) {
    $stream = [IO.File]::OpenRead((Resolve-Path -LiteralPath $file).Path)
    $hasher = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($hasher.ComputeHash($stream)).Replace('-','').ToLowerInvariant() }
    finally { $stream.Dispose(); $hasher.Dispose() }
}
$mode = if ($args.Count -eq 0) { '--run' } else { $args[0] }
if ($mode -notin '--check','--install','--run') { throw 'Usage: setup.cmd [--check|--install]' }
Set-Location -LiteralPath $PSScriptRoot
$root = Join-Path $PSScriptRoot 'runtime'
$cache = Join-Path $PSScriptRoot '.cache'
$app = Join-Path $root 'Applio'
$marker = Join-Path $root '.installed'
if ($PSScriptRoot -match '[^\x21-\x7E]|OneDrive') { throw 'Extract the package to a short ASCII directory without spaces, e.g. D:\VoiceStudio.' }
if (-not [Environment]::Is64BitOperatingSystem) { throw 'Windows x64 required.' }
$null = Get-Command curl.exe,tar.exe -ErrorAction Stop
$freeGB = [Math]::Floor([IO.DriveInfo]::new([IO.Path]::GetPathRoot($PSScriptRoot)).AvailableFreeSpace / 1GB)
Write-Host "Free disk space: $freeGB GB"
if (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue) {
    & nvidia-smi.exe --query-gpu=name,driver_version,memory.total --format=csv
} else { Write-Warning 'No NVIDIA driver detected. GPU training may be unavailable.' }
$plan = Get-Content -LiteralPath 'manifest.json' -Encoding UTF8 -Raw | ConvertFrom-Json
foreach ($f in $plan.overlay) {
    $from = Join-Path 'overlay' $f.name
    if ((Get-StudioDigest $from) -ne $f.sha256) { throw "Modified source: $from" }
}
if ($mode -eq '--check') { Write-Host "Package verified. Installed: $(Test-Path -LiteralPath $marker)"; exit 0 }
if ($freeGB -lt 28 -and -not (Test-Path -LiteralPath $marker)) { throw 'Please free at least 28 GB before the first install.' }
if ((Test-Path -LiteralPath $root) -and -not (Test-Path -LiteralPath "$root\.studio")) { throw 'Unrelated runtime directory found. Use a fresh folder.' }
function Get-VerifiedStudioAsset($asset) {
    $file = Join-Path $cache $asset.name
    if ((Test-Path -LiteralPath $file) -and (Get-StudioDigest $file) -eq $asset.sha256) { return $file }
    Write-Host "Downloading $($asset.name)"
    & curl.exe -fL --proto '=https' --proto-redir '=https' --retry 3 --connect-timeout 25 -C - -o "$file.part" $asset.url
    if ($LASTEXITCODE -ne 0) { throw "Could not fetch $($asset.name). Retry setup to resume." }
    if ((Get-FileHash -LiteralPath "$file.part" -Algorithm SHA256).Hash -ne $asset.sha256) {
        Rename-Item -LiteralPath "$file.part" -NewName ($asset.name + '.rejected-' + [guid]::NewGuid().ToString('N'))
        throw "Checksum mismatch: $($asset.name). Installation stopped."
    }
    Move-Item -LiteralPath "$file.part" -Destination $file -Force
    return $file
}
$null = New-Item -ItemType Directory -Force -Path $cache,$root
if (-not (Test-Path -LiteralPath "$root\.studio")) { Set-Content -LiteralPath "$root\.studio" -Value 'voice-studio-v1' }
if (-not (Test-Path -LiteralPath "$root\.base")) {
    $archive = Get-VerifiedStudioAsset $plan.archive
    $null = New-Item -ItemType Directory -Force -Path $app
    Write-Host 'Extracting Applio 3.7.2...'
    & tar.exe -xf $archive -C $app
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath "$app\env\python.exe")) { throw 'Failed to extract runtime.' }
    Set-Content -LiteralPath "$root\.base" -Value $plan.archive.sha256
}
$env:PYTHONUTF8 = '1'
$python = Join-Path $app 'env\python.exe'
if (-not (Test-Path -LiteralPath $marker)) {
    $wheels = @($plan.wheels | ForEach-Object { Get-VerifiedStudioAsset $_ })
    & $python -m pip install --disable-pip-version-check --no-index --no-deps --no-input --no-warn-script-location @wheels
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
}
$uvr = Join-Path $app 'rvc\models\uvr'
$null = New-Item -ItemType Directory -Force -Path $uvr
foreach ($asset in $plan.separation) {
    $dest = Join-Path $uvr $asset.name
    if ((Test-Path -LiteralPath $dest) -and (Get-StudioDigest $dest) -eq $asset.sha256) { continue }
    try {
        $source = Get-VerifiedStudioAsset $asset
        Copy-Item -LiteralPath $source -Destination $dest
    } catch {
        if ($asset.optional) { Write-Warning 'Optional harmony model unavailable. Leave keep-harmonies off.' }
        else { throw }
    }
}
foreach ($f in $plan.overlay) {
    $to = Join-Path $root $f.name
    $null = New-Item -ItemType Directory -Force -Path (Split-Path -Parent $to)
    Copy-Item -LiteralPath (Join-Path 'overlay' $f.name) -Destination $to -Force
}
if (-not (Test-Path -LiteralPath "$app\assets\config.json")) {
    $config = Get-Content -LiteralPath "$app\assets\config_template.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    $config.discord_presence = $false
    $config.lang.override = $true
    $config.lang.selected_lang = 'zh_CN'
    [IO.File]::WriteAllText("$app\assets\config.json", ($config | ConvertTo-Json -Depth 20), [Text.UTF8Encoding]::new($false))
}
Push-Location -LiteralPath $root
try {
    & $python -c "import sys;sys.path.insert(0,'tools');import gradio,faiss,torch,voice_cards;from audio_separator.separator import Separator;from cover_workflow import _local_assets;_local_assets();print('Voice Studio core ready')"
    if ($LASTEXITCODE -ne 0) { throw 'Runtime validation failed.' }
} finally { Pop-Location }
Set-Content -LiteralPath $marker -Value $plan.version
if ($mode -eq '--run') { & "$root\Start-Applio.cmd" }
