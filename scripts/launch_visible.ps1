Stop-Process -Name Zeepkist -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2
$trackFile = "m:\Code\ZeepkistAi\scripts\next_track.txt"
$track = "ea22"
if (Test-Path $trackFile) {
    $raw = (Get-Content -Path $trackFile -Raw).Trim()
    if ($raw) { $track = $raw }
}
& "m:\Code\ZeepkistAi\scripts\launch_instances.ps1" -Instances 1 -Track $track -RebuildMod:$false
