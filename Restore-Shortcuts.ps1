$ErrorActionPreference = "Stop"
$desktop = [Environment]::GetFolderPath("Desktop")
$launcher = Join-Path $PSScriptRoot "classic-launcher\Hyper Decks.exe"
if (!(Test-Path -LiteralPath $launcher)) { throw "Run Restore-Hyper.py first." }
$shell = New-Object -ComObject WScript.Shell
foreach ($device in 0..3) {
    $path = Join-Path $desktop "Hyper - MuMu $device.lnk"
    if (Test-Path -LiteralPath $path) { continue }
    $shortcut = $shell.CreateShortcut($path)
    $shortcut.TargetPath = $launcher
    $shortcut.WorkingDirectory = Split-Path $launcher
    $shortcut.Arguments = "--device $device"
    $shortcut.Save()
}
