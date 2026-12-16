# Tek tıkla GitHub senkronu: değişiklikleri commit'ler ve mevcut branch'e push'lar.
# Repo kökündeki github_sync.bat dosyasına çift tıklayarak çalıştırılır.
param([string]$Message = "")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

# PR şablonundaki eski "splits/" satırını bir kez düzelt (zaten düzeltilmişse bir şey yapmaz)
$tpl = ".github\pull_request_template.md"
if (Test-Path $tpl) {
  $lines = Get-Content $tpl -Encoding UTF8
  $new = $lines | ForEach-Object {
    if ($_ -like '*`splits/`*') { "- [ ] Split'ler ``data/pairs.csv``'deki dondurulmuş ``split`` sütunundan geldi (yeni random_split yok)" } else { $_ }
  }
  if (($new -join "`n") -ne ($lines -join "`n")) {
    [IO.File]::WriteAllLines((Resolve-Path $tpl), $new, (New-Object Text.UTF8Encoding $false))
    Write-Host "PR şablonu düzeltildi." -ForegroundColor Green
  }
}

$branch = (git rev-parse --abbrev-ref HEAD).Trim()
if ($branch -eq "main") { Write-Host "main branch'indesin; main'e doğrudan push yapılmaz. Durduruldu." -ForegroundColor Red; exit 1 }

git add -A
$staged = git diff --cached --name-only
if (-not $staged) { Write-Host "Commit'lenecek değişiklik yok." -ForegroundColor Yellow }
else {
  # güvenlik: görsel, model ağırlığı ya da 20 MB üstü dosya commit'lenmesin
  $bad = @()
  foreach ($f in $staged) {
    if (($f -match '\.(pt|pth|ckpt|png|jpg|jpeg|webp|heic|zip)$' -and $f -notmatch '^results/figures/') -or $f -match '^data/(processed|intervention|folds)') { $bad += $f }
    elseif ((Test-Path $f) -and ((Get-Item $f).Length -gt 20MB)) { $bad += $f }
  }
  if ($bad) {
    git reset -q
    Write-Host "Şu dosyalar commit'lenmemeli, hiçbir şey yapılmadı:" -ForegroundColor Red; $bad | ForEach-Object { "  $_" }
    exit 1
  }
  Write-Host "Commit'lenecek dosyalar:"; $staged | ForEach-Object { "  $_" }
  if (-not $Message) { $Message = "guncelleme " + (Get-Date -Format "yyyy-MM-dd HH:mm") }
  git commit -q -m $Message
}
git push -u origin $branch
Write-Host "`nBitti: $branch GitHub'a gönderildi." -ForegroundColor Green
git log -1 --oneline
