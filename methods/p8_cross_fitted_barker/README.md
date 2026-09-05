# P8 formation-aligned conditional Barker score

_A strict real-only generalized-score detector over a learned conditional Barker response frame._

---

## 📋 What is released

This directory releases the current **Formation-Tangent P8** statistic. It replaces the original 6D midpoint-PIT Fourier tangent with SReC-aligned conditional allocation-mean and detail-energy directions. It intentionally excludes query-adaptive and direct-neural-witness branches because their measured results did not improve the promoted method.

P8 uses a frozen real-trained SReC conditional probability model, a 37,076-parameter Neural Barker Witness Frame trained on 2,048 real images, exact finite-state Barker dynamics, real-only group whitening, and two guarded spatial folds. No generated image is used to train the probability model, witness frame, or whitening.

The detailed derivation is in [docs/METHOD.md](docs/METHOD.md). The Fourier-to-formation update and full results are documented in [docs/FORMATION_TANGENT_CN.md](docs/FORMATION_TANGENT_CN.md). Rejected extensions and their measured outcomes are documented in [docs/NEGATIVE_RESULTS.md](docs/NEGATIVE_RESULTS.md).

## 🔄 Method flow

```mermaid
flowchart LR
    accTitle: P8 Conditional Barker Pipeline
    accDescr: A canonical image is converted into nine SReC conditional probability maps. A real-trained witness is transformed by exact Barker dynamics, whitened using real data, split into guarded folds, and accumulated as a generalized score.

    image["🖼️ Canonical image"] --> pmf["⚙️ Nine conditional PMFs"]
    pmf --> tangent["📐 3 stages × mean/energy"]
    pmf --> witness["🧠 14D neural witness frame"]
    tangent -. minimax formation power .-> witness
    witness --> barker["🔄 Exact Barker responses"]
    barker --> whitening["📐 Real-only whitening"]
    whitening --> folds["🔒 Two guarded folds"]
    folds --> statistic["📊 Debiased mean score"]
    statistic --> output(["🎯 P8 anomaly score"])

    classDef input_style fill:#f3f4f6,stroke:#6b7280,stroke-width:2px,color:#1f2937
    classDef model_style fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#3b0764
    classDef process_style fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef output_style fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d

    class image input_style
    class witness model_style
    class pmf,tangent,barker,whitening,folds,statistic process_style
    class output output_style
```

## 🧮 Core statistic

For conditional site (i), the frozen model predicts a feasible categorical PMF (p_i). The Neural Barker Frame produces a vector response (g_i(y)) satisfying:

$$
\mathbb E_{Y\sim p_i}[g_i(Y)]=0.
$$

After real-only group whitening (W_c), the observed response is:

$$
z_i=W_cg_i(y_i).
$$

For each guarded fold, P8 computes the diagonal-removed squared mean:

$$
U_f=
\sum_c
\frac{
\left\|\sum_{i\in f,c}z_i\right\|^2
-
\sum_{i\in f,c}\|z_i\|^2
}{
n_{f,c}(n_{f,c}-1)
}.
$$

The image score is:

$$
T_{\mathrm{P8}}=\frac12(U_0+U_1).
$$

Under a whitened local mean-shift model, this approximates the unknown-direction generalized score:

$$
T_{\mathrm{P8}}
\approx
\sup_{a\ne0}
\frac{(a^\top\widehat\mu)^2}{a^\top\Sigma_0a}
=
\widehat\mu^\top\Sigma_0^{-1}\widehat\mu.
$$

The test image therefore selects its strongest linear departure direction inside the frozen Barker frame; no fake-derived direction is supplied.

## 📈 Full Formation-Tangent results

On the completed 4,000-image GenImage-Tiny evaluation:

- AUROC: `0.872073`
- AP: `0.975455`
- Real images: `500`
- Fake images: `3,500`, with `500` from each of seven generators

Per-generator AUROC:

- ADM: `0.882572`
- BigGAN: `0.997636`
- GLIDE: `0.967152`
- Midjourney: `0.879492`
- SD-v1.5: `0.739840`
- VQDM: `0.887984`
- Wukong: `0.749832`

The weakest audited formation power increased from `4.212731` to `5.741060`; all 4,000 rows completed with maximum Stein stationarity error `6.13e-17`.

In the controlled 16-real/7×16-fake tangent-only pilot, Fourier-6D P8 scored `0.916295` AUROC and Formation P8 scored `0.917969`; the paired bootstrap interval crossed zero. The supported claim is therefore a cleaner, formation-grounded alternative family without detected performance loss, not a statistically established tangent-only AUROC gain.

Machine-readable results are in [results/formation_tangent_full.json](results/formation_tangent_full.json).

## 🚀 Minimal usage

```python
from pathlib import Path
import torch

from methods.p8_cross_fitted_barker import load_formation_detector

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
detector = load_formation_detector(
    artifact_path=Path(r"D:\path\to\formation_frame_frozen.pt"),
    device=device,
)

result = detector.score_path(r"D:\path\to\image.png", device)
print(result.score)
```

The fitted artifact is not committed because it is generated from local real-image roles and contains model weights. The loader verifies format, fake-free status, pre-freeze manifest isolation, frame configuration, and whitening shape before deployment. A threshold must be supplied only after an independent real-only calibration protocol.

## ✅ Verification

Run the focused tests in the `EIT` environment:

```powershell
Set-Location D:\Detection
conda run -n EIT python -m pytest methods\p8_cross_fitted_barker\tests -q
```

Run the complete mathematical dependency tests:

```powershell
conda run -n EIT python -m pytest `
  methods\minimax_neural_barker_frame\tests\test_math.py `
  methods\conditional_barker_moments\tests\test_moments.py `
  methods\p8_cross_fitted_barker\tests -q
```

## ⚠️ Scope

P8 is an exploratory real-only conditional goodness-of-fit detector, not a proof of AI origin.

- The current GenImage-Tiny pilot mixes fake PNG and real JPEG files.
- Canonical Lanczos preprocessing is not formation-invariant.
- Chameleon results belong to the earlier Fourier-trained P8 artifact and are not claimed for the formation update.
- A finite 32-dimensional response frame cannot cover arbitrary conditional departures.
- The mean/energy family does not cover all higher-order, cross-stage, cross-channel, or spatial alternatives.
- Rejection means inconsistency with the calibrated real conditional response family, not uniquely AI generation.

## 📁 Directory layout

- `detector.py`: deployable P8 base wrapper and mathematical reference function
- `formation_detector.py`: gated loader for the frozen formation artifact
- `formation_tangent.py`: exact mean/energy tangent, minimax training, and real-only whitening
- `configs/pilot50.json`: frozen pilot configuration
- `configs/formation_tangent_full.json`: completed full-run configuration
- `results/pilot50.json`: principal exploratory results
- `results/formation_tangent_full.json`: completed 2,048-real/500-per-generator results
- `results/negative_results.json`: measured rejected extensions
- `scripts/run_formation_tangent_full.py`: resumable formation-only full evaluator
- `scripts/run_formation_tangent_full_real2048_fake500.ps1`: full-run entry point
- `scripts/export_actual_formation_tangent_component.py`: actual-data, annotation-free figure exporter
- `scripts/evaluate_manifest.py`: resumable manifest evaluator
- `tests/`: focused numerical tests
- `docs/METHOD.md`: full derivation and protocol
- `docs/NEGATIVE_RESULTS.md`: failure audit and research boundary

## 🔗 Technical lineage

P8 builds on SReC lossless image compression,[^1] Stein goodness-of-fit testing,[^2] finite-state Barker dynamics, and real-only conditional moment testing. Its project-specific contribution is a formation-aligned local alternative tied to SReC's exact 2×2 allocation fibre, a minimax Neural Barker Frame, and a guarded diagonal-debiased image score.

[^1]: Cao, S., Wu, C.-Y., and Krähenbühl, P. (2020). "Lossless Image Compression through Super-Resolution." _ICLR_. https://arxiv.org/abs/2004.02872

[^2]: Liu, Q., Lee, J., and Jordan, M. (2016). "A Kernelized Stein Discrepancy for Goodness-of-fit Tests." _ICML_. https://proceedings.mlr.press/v48/liub16.html
