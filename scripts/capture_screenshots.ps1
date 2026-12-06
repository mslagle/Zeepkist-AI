Add-Type -AssemblyName System.Windows.Forms,System.Drawing
$outDir = "C:\Users\mslag\.gemini\antigravity\brain\8d955f37-72e6-4652-b478-04ca1e1c9f55\scratch"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$bounds = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
for ($i = 1; $i -le 3; $i++) {
    $bmp = New-Object System.Drawing.Bitmap($bounds.Width, $bounds.Height)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.CopyFromScreen($bounds.Location, [System.Drawing.Point]::Empty, $bounds.Size)
    $path = Join-Path $outDir "checkin_$i.png"
    $bmp.Save($path, [System.Drawing.Imaging.ImageFormat]::Png)
    $g.Dispose()
    $bmp.Dispose()
    if ($i -lt 3) { Start-Sleep -Seconds 2 }
}
