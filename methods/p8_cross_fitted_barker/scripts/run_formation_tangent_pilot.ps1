param(
  [int]$TestPerGenerator = 8,
  [int]$TestRealCount = 8,
  [int]$Epochs = 4,
  [string]$Device = "cuda"
)

$ErrorActionPreference = "Stop"
$Repository = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
Set-Location $Repository

conda run -n EIT python -u -m `
  methods.p8_cross_fitted_barker.scripts.run_formation_tangent_pilot `
  --test-per-generator $TestPerGenerator `
  --test-real-count $TestRealCount `
  --epochs $Epochs `
  --device $Device

if ($LASTEXITCODE -ne 0) {
  throw "Formation-tangent pilot exited with code $LASTEXITCODE."
}
