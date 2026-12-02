# Builds the launcher into launcher\dist (needs the .NET 8 SDK; the WebView2 runtime comes with
# Windows 11). -Shortcut puts "VIctory NVIDIA" on the desktop. -Package also makes the release zip
# (launcher\dist\VIctoryLauncher-<version>.zip) with target\release\victory.exe and a version.json
# naming the VIctory-NVIDIA release that victory.exe is built on (-VictoryTag, else the newest tag).
param([switch]$Shortcut, [switch]$Package, [string]$VictoryTag)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    dotnet publish VictoryLauncher.csproj -c Release -o dist --nologo
    if ($LASTEXITCODE -ne 0) { throw "dotnet publish failed ($LASTEXITCODE)" }
    $exe = Join-Path $PSScriptRoot 'dist\VIctoryLauncher.exe'
    Write-Host "Launcher: $exe"
    if ($Shortcut) {
        $desk = [Environment]::GetFolderPath('Desktop')
        $s = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $desk 'VIctory NVIDIA.lnk'))
        $s.TargetPath = $exe; $s.WorkingDirectory = Split-Path $exe; $s.IconLocation = "$exe,0"
        $s.Save()
        Write-Host 'Shortcut "VIctory NVIDIA" on the desktop.'
    }
    if ($Package) {
        $version = ([xml](Get-Content VictoryLauncher.csproj)).Project.PropertyGroup.Version | Where-Object { $_ } | Select-Object -First 1
        $victory = Join-Path $PSScriptRoot '..\target\release\victory.exe'
        if (-not (Test-Path $victory)) { throw "No target\release\victory.exe: build VIctory-NVIDIA first." }
        if (-not $VictoryTag) { $VictoryTag = (git -C .. describe --tags --abbrev=0 2>$null) }
        $stage = Join-Path $PSScriptRoot "dist\package\VIctoryLauncher-$version"
        if (Test-Path (Split-Path $stage)) { Remove-Item -Recurse -Force (Split-Path $stage) }
        New-Item -ItemType Directory -Force $stage | Out-Null
        Copy-Item dist\VIctoryLauncher.exe, dist\app.ico, README.md $stage
        Copy-Item -Recurse dist\ui (Join-Path $stage 'ui')
        Copy-Item $victory $stage
        Copy-Item ..\LICENSE $stage
        @{ launcher = $version; victory = "$VictoryTag" } | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $stage 'version.json')
        $zip = Join-Path $PSScriptRoot "dist\VIctoryLauncher-$version.zip"
        if (Test-Path $zip) { Remove-Item $zip }
        Compress-Archive -Path "$stage\*" -DestinationPath $zip
        $hash = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
        Write-Host "Package: $zip"
        Write-Host "SHA-256: $hash"
    }
}
finally { Pop-Location }
