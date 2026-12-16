# All main experiments. Default data = s512 (every image downscaled to short side 512
# + one JPEG q90 round), the protocol chosen after the leakage audit.
# Run from the repo root:
#   powershell -ExecutionPolicy Bypass -File scripts\run_experiments.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_experiments.ps1 -Tag j90   (older protocol)
#   ... -Manifest data\manifest_s512_team.csv -Name grid-team   (ablation: same images, team scenes only)
# ~24 runs x 2-3 min. Each run appends to results/results.csv and results/runs/.
param([string]$Tag = "s512", [int]$Epochs = 30, [string]$Name = "grid-v3", [string]$Manifest = "")
$m = if ($Manifest) { $Manifest } else { "data\manifest_$Tag.csv" }; $i = "data\processed_$Tag"
$failed = @()
$settings = @(
  @{train="gemini";         test="gemini chatgpt sdxl"},
  @{train="gemini sdxl";    test="chatgpt"},
  @{train="gemini chatgpt"; test="sdxl"},
  @{train="chatgpt sdxl";   test="gemini"}
)
foreach ($seed in 0,1,2) {
  foreach ($model in "resnet18","deit_tiny") {
    foreach ($s in $settings) {
      $tr = $s.train.Split(" "); $te = $s.test.Split(" ")
      Write-Host "== $model seed=$seed train=$($s.train) test=$($s.test) ==" -ForegroundColor Cyan
      python -m src.train --model $model --seed $seed --train-gens @tr --test-gens @te `
        --epochs $Epochs --manifest $m --images $i --notes "$Tag $Name"
      if ($LASTEXITCODE -ne 0) { $failed += "$model seed=$seed train=$($s.train)" }
    }
  }
}
python scripts\summarize.py --notes "$Tag $Name" --by-collector --matched
if ($failed.Count) { Write-Host "FAILED RUNS:" -ForegroundColor Red; $failed | ForEach-Object { Write-Host "  $_" } }
