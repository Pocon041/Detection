param(
  [Parameter(Mandatory = $true)]
  [string]$RealPool,

  [Parameter(Mandatory = $true)]
  [string]$GenImageRoot,

  [string]$Output = "runs\p7_real2048_fake500",
  [string]$CondaEnvironment = "EIT"
)

$ErrorActionPreference = "Stop"
$repository = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
Set-Location -LiteralPath $repository
$env:PYTHONUNBUFFERED = "1"

conda run --no-capture-output -n $CondaEnvironment python -u -m `
  methods.minimax_neural_barker_frame.scripts.run_expanded `
  --real-pool $RealPool `
  --genimage-root $GenImageRoot `
  --output $Output `
  --fit-per-source 512 `
  --tail-per-source 128 `
  --calibration-per-source 96 `
  --heldout-per-source 64 `
  --landmark-per-source 8 `
  --positions-per-group 2 `
  --train-contexts-per-source 4096 `
  --audit-contexts-per-source 1024 `
  --epochs 8 `
  --per-source-batch 16 `
  --context-batch 1024 `
  --test-per-generator 500 `
  --test-real-count 500 `
  --device cuda

if ($LASTEXITCODE -ne 0) {
  throw "P7 exited with code $LASTEXITCODE. Run the same command to resume."
}
