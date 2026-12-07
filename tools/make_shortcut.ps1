param(
    [Parameter(Mandatory = $true)][string]$AppDir,
    [string]$OutDir = ""
)

# Создаёт ярлык на рабочем столе (или в -OutDir, если указан) на start.cmd.
# Ничего не требует от администратора и не меняет системные настройки.
$ErrorActionPreference = "Stop"

$AppDir = (Resolve-Path -LiteralPath $AppDir).Path.TrimEnd('\')
$target = Join-Path $AppDir 'start.cmd'
if (-not (Test-Path -LiteralPath $target)) {
    Write-Error "не найден $target"
    exit 1
}

if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $folder = [Environment]::GetFolderPath('Desktop')
} else {
    $folder = $OutDir
    if (-not (Test-Path -LiteralPath $folder)) {
        New-Item -ItemType Directory -Path $folder | Out-Null
    }
}

$lnk = Join-Path $folder 'Голосовой ввод.lnk'
if (Test-Path -LiteralPath $lnk) {
    throw "Ярлык уже существует, не перезаписываю: $lnk"
}
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($lnk)
$shortcut.TargetPath = $target
$shortcut.WorkingDirectory = $AppDir
$shortcut.Description = 'Голосовой ввод (локальное распознавание речи)'
$shortcut.WindowStyle = 7
$icon = Join-Path $AppDir 'voice-icon.ico'
if (Test-Path -LiteralPath $icon) {
    $shortcut.IconLocation = $icon
}
$shortcut.Save()
Write-Host "Ярлык создан: $lnk"
exit 0
