# SDXL kurulum + uretim. Cift tikla: scripts\run_sdxl.bat
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
$out  = Join-Path $env:USERPROFILE "Documents\İtü Deep Learning\Proje\stable"
New-Item -ItemType Directory -Force -Path $out | Out-Null
Start-Transcript -Path (Join-Path $out "run_log.txt") -Append | Out-Null
Set-Location $repo

Write-Host "== 1) GPU ==" -ForegroundColor Cyan
nvidia-smi
python --version

Write-Host "== 2) torch + CUDA ==" -ForegroundColor Cyan
$ok = python -c "import torch; print(torch.cuda.is_available())" 2>$null
if ($ok -ne "True") {
    Write-Host "CUDA'li torch kuruluyor (birkac dakika surer)..." -ForegroundColor Yellow
    python -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu124
}
python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"

Write-Host "== 3) diffusers ==" -ForegroundColor Cyan
python -m pip install --upgrade diffusers transformers accelerate safetensors

Write-Host "== 4) Uretim (ilk seferde ~7 GB model iner) ==" -ForegroundColor Cyan
python -u scripts\gen_sdxl.py --out "$out" --limit 200 --lowvram

Stop-Transcript | Out-Null
Write-Host "Bitti. Pencereyi kapatabilirsin." -ForegroundColor Green
Read-Host "Enter'a bas"
