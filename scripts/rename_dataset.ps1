# Renames the raw photos so every source shares the scene id:
#   real\  and real.2\  ->  sNNN_real.jpg
#   gemini\ (first 10 UUID files) -> sNNN_gemini.webp
#   gpt\ and stable\ are already sNNN_gpt.png / sNNN_sdxl.png
# Uses data\rename_map.csv (old -> new). Run from the repo root.
#   Preview (changes nothing):  powershell -ExecutionPolicy Bypass -File scripts\rename_dataset.ps1
#   Apply:                       powershell -ExecutionPolicy Bypass -File scripts\rename_dataset.ps1 -Apply
#   Undo:                        powershell -ExecutionPolicy Bypass -File scripts\rename_dataset.ps1 -Apply -Undo
param(
  [string]$Root = (Join-Path $env:USERPROFILE "Documents\İtü Deep Learning\Proje"),
  [switch]$Apply,
  [switch]$Undo
)
$map = Import-Csv -Path "data\rename_map.csv" -Encoding UTF8
$ok = 0; $skip = 0; $bad = 0
foreach ($r in $map) {
  $dir = Join-Path $Root $r.folder
  if ($Undo) { $from = $r.new; $to = $r.old } else { $from = $r.old; $to = $r.new }
  $src = Join-Path $dir $from
  $dst = Join-Path $dir $to
  if (Test-Path -LiteralPath $dst) {
    if (-not (Test-Path -LiteralPath $src)) { $skip++; continue }   # already done
    Write-Host "CONFLICT: $dst already exists" -ForegroundColor Red; $bad++; continue
  }
  if (-not (Test-Path -LiteralPath $src)) {
    Write-Host "MISSING: $src" -ForegroundColor Red; $bad++; continue
  }
  if ($Apply) { Rename-Item -LiteralPath $src -NewName $to }
  else { Write-Host "$($r.folder)\$from  ->  $to" }
  $ok++
}
$verb = if ($Apply) { "renamed" } else { "would rename" }
Write-Host "`n$verb $ok, already done $skip, problems $bad" -ForegroundColor Cyan
if (-not $Apply) { Write-Host "Preview only. Add -Apply to rename." -ForegroundColor Yellow }
