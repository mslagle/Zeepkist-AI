Set WshShell = CreateObject("WScript.Shell")
WshShell.Run "powershell.exe -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File ""m:\Code\ZeepkistAi\scripts\capture_screenshots.ps1""", 0, False
