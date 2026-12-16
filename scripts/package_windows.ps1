param(
    [ValidateSet("cpu", "cuda", "vulkan")]
    [string]$Gpu = "cpu",
    [string]$Version = "0.1.0"
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
$Preset = "windows-x64-$Gpu-release"
$BuildDir = Join-Path $RootDir "build\$Preset"
$DistDir = Join-Path $RootDir "dist"
$StageName = "llminfer-$Version-windows-x64-$Gpu"
$StageDir = Join-Path $DistDir $StageName

if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
New-Item -ItemType Directory -Path "$StageDir\bin", "$StageDir\configs" -Force | Out-Null

$Exe = Join-Path $BuildDir "llminfer.exe"
if (-not (Test-Path $Exe)) {
    throw "Executable not found at $Exe. Run 'cmake --build --preset $Preset' first."
}
Copy-Item $Exe "$StageDir\bin\llminfer.exe"

# Copy any required runtime DLLs built alongside llminfer.exe (and OpenSSL 3 DLLs if present)
Get-ChildItem -Path $BuildDir -Filter "*.dll" -ErrorAction SilentlyContinue | ForEach-Object {
    Copy-Item $_.FullName "$StageDir\bin\"
}
if ($env:OPENSSL_ROOT_DIR -and (Test-Path "$env:OPENSSL_ROOT_DIR\bin")) {
    Get-ChildItem -Path "$env:OPENSSL_ROOT_DIR\bin" -Filter "lib*.dll" -ErrorAction SilentlyContinue | ForEach-Object {
        Copy-Item $_.FullName "$StageDir\bin\"
    }
}

Copy-Item (Join-Path $RootDir "LICENSE") $StageDir
Copy-Item (Join-Path $RootDir "THIRD_PARTY_NOTICES.md") $StageDir
Copy-Item (Join-Path $RootDir "README.md") $StageDir
Copy-Item (Join-Path $RootDir "configs\*.toml") "$StageDir\configs\"

$ZipPath = Join-Path $DistDir "$StageName.zip"
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
Compress-Archive -Path $StageDir -DestinationPath $ZipPath

# Generate CycloneDX SBOM if python3/python is available
$Py = Get-Command python -ErrorAction SilentlyContinue
if ($Py) {
    & $Py.Source (Join-Path $RootDir "scripts\generate_sbom.py") --output (Join-Path $DistDir "llminfer-$Version-sbom.cdx.json")
}

# Write SHA-256 checksums
$Hash = (Get-FileHash -Algorithm SHA256 $ZipPath).Hash.ToLower()
"$Hash  $StageName.zip" | Out-File -Encoding ascii (Join-Path $DistDir "SHA256SUMS-windows.txt")

Write-Host "Packaged Windows release: $ZipPath"
Write-Host "SHA-256: $Hash"
