# Windows PowerShell 5.1. All files stay inside this installation.
param([string]$Cache, [switch]$Force)
$ErrorActionPreference = 'Stop'
$bin = Join-Path $PSScriptRoot 'bin'
$lock = Join-Path $PSScriptRoot 'runtime.lock.json'
$stamp = Join-Path $bin '.runtime-ready'
$version = (Get-FileHash -LiteralPath $lock).Hash
$system = Join-Path $env:SystemRoot 'System32'
$gcc = 'libgcc_s_seh-1.dll','libstdc++-6.dll','libgomp-1.dll','libwinpthread-1.dll'
$required = $gcc + @('cublas64_13.dll','cublasLt64_13.dll','cudart64_13.dll',
    'runtime/python314.dll','runtime/python314.zip','runtime/python314._pth',
    'audio/numpy/__init__.py','audio/soundfile.py','audio/soxr/__init__.py')

function MissingFiles {
    $required | Where-Object { !(Test-Path -LiteralPath (Join-Path $bin $_) -PathType Leaf) }
}

function Unpack($archive, $destination, $strip, $members) {
    [IO.Directory]::CreateDirectory($destination) | Out-Null
    & "$system\tar.exe" -xf $archive -C $destination --strip-components $strip @members
    if ($LASTEXITCODE) { throw "Extraction failed for $archive" }
}

if (!$Force -and (Test-Path -LiteralPath $stamp) -and
    (Get-Content -LiteralPath $stamp) -eq $version -and !(MissingFiles)) { return }

Write-Host 'Setting up private runtimes from MinGW-Builds, NVIDIA, Python.org and PyPI.'
Write-Host 'See NOTICES.txt and runtime.lock.json for terms and sources.'
$guard = [IO.File]::Open("$bin\.setup.lock",'OpenOrCreate','ReadWrite','None')
try {
    if (Test-Path -LiteralPath $stamp) { Remove-Item -LiteralPath $stamp }
    foreach ($item in (Get-Content -LiteralPath $lock -Raw | ConvertFrom-Json)) {
        $url = [uri]$item.url
        $name = $url.Segments[-1]
        Write-Host "Checking $name"
        if ($Cache) {
            $archive = Join-Path $Cache $name
        } else {
            $archive = Join-Path $bin "$name.part"
            & "$system\curl.exe" -q -fSL --proto '=https' --proto-redir '=https' --retry 2 --connect-timeout 20 --max-time 1800 -o $archive $url.AbsoluteUri
            if ($LASTEXITCODE) { throw "Download failed. Retry Setup.cmd or supply -Cache. $name" }
        }
        if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $item.sha256) {
            throw "SHA256 mismatch for $name. Stopping before extraction."
        }
        switch ($item.kind) {
            gcc { Unpack $archive $bin 2 ($gcc | ForEach-Object { "mingw64/bin/$_" }) }
            cuda { Unpack $archive $bin 4 @('nvidia/cu13/bin/x86_64/cudart64_13.dll') }
            cublas { Unpack $archive $bin 4 @('nvidia/cu13/bin/x86_64/cublas64_13.dll','nvidia/cu13/bin/x86_64/cublasLt64_13.dll') }
            python {
                Unpack $archive "$bin\runtime" 0 @('*.dll','*.pyd','python314.zip','LICENSE.txt')
                Set-Content -LiteralPath "$bin\runtime\python314._pth" -Encoding ascii -Value @('python314.zip','.','../audio')
            }
            audio { Unpack $archive "$bin\audio" 0 @() }
            default { throw "Unknown runtime $name" }
        }
        if (!$Cache) { Remove-Item -LiteralPath $archive }
    }
    if (MissingFiles) { throw "Incomplete runtime: $(MissingFiles)" }
    & "$bin\faster-drama3.exe" --help *> $null
    if ($LASTEXITCODE) { throw 'Native CLI check failed' }
    & "$bin\fd3-server.exe" --help *> $null
    if ($LASTEXITCODE) { throw 'Server check failed' }
    Set-Content -LiteralPath $stamp -Encoding ascii -Value $version
    Write-Host 'Ready. Drag your GGUF onto bin\fd3-first-run.cmd.'
} finally {
    $guard.Dispose()
}
