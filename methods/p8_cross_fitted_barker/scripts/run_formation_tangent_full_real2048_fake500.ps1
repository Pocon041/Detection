param(
  [string]$Device = "cuda",
  [string]$Output = "D:\OOD\Nyquist_Conditional_Envelope_E2E\outputs\p8_formation_tangent_real2048_fake500"
)

$ErrorActionPreference = "Stop"
$Repository = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
Set-Location $Repository

# --no-capture-output is required so tqdm updates are visible immediately.
conda run --no-capture-output -n EIT python -u -m `
  methods.p8_cross_fitted_barker.scripts.run_formation_tangent_full `
  --source-root "D:\OOD\Nyquist_Conditional_Envelope_E2E\outputs\minimax_neural_barker_frame_p7_real2048_fake500" `
  --test-manifest "D:\OOD\Nyquist_Conditional_Envelope_E2E\outputs\minimax_neural_barker_frame_p7_real2048_fake500\test_manifest.csv" `
  --output $Output `
  --contexts-per-source 4096 `
  --audit-contexts-per-source 1024 `
  --epochs 8 `
  --per-source-group-batch 2 `
  --test-per-generator 500 `
  --test-real-count 500 `
  --macroblock-size 16 `
  --guard-width 2 `
  --context-batch 1024 `
  --seed 2026090401 `
  --device $Device

if ($LASTEXITCODE -ne 0) {
  throw "Formation P8 full experiment exited with code $LASTEXITCODE. Rerun the same command to resume."
}
