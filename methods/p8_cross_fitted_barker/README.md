# P8 cross-fitted conditional Barker score

_A strict real-only generalized-score detector over a learned conditional Barker response frame._

---

## 📋 What is released

This directory is the clean release of the successful **P8 base** statistic. It intentionally excludes query-adaptive witness optimization from the default API because that branch reduced AUROC on both GenImage-Tiny and Chameleon.

P8 uses a frozen real-trained SReC conditional probability model, a 37,076-parameter Neural Barker Witness Frame trained on 2,048 real images, exact finite-state Barker dynamics, real-only group whitening, and two guarded spatial folds. No generated image is used to train the probability model, witness frame, whitening, or threshold.

The detailed derivation is in [docs/METHOD.md](docs/METHOD.md). Rejected extensions and their measured outcomes are documented in [docs/NEGATIVE_RESULTS.md](docs/NEGATIVE_RESULTS.md).

## 🔄 Method flow

```mermaid
flowchart LR
    accTitle: P8 Conditional Barker Pipeline
    accDescr: A canonical image is converted into nine SReC conditional probability maps. A real-trained witness is transformed by exact Barker dynamics, whitened using real data, split into guarded folds, and accumulated as a generalized score.

    image["🖼️ Canonical image"] --> pmf["⚙️ Nine conditional PMFs"]
    pmf --> witness["🧠 Real-trained witness frame"]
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
    class pmf,barker,whitening,folds,statistic process_style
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

## 📈 Main exploratory results

On the fixed 400-image GenImage-Tiny pilot:

- AUROC: `0.891257`
- AP: `0.981586`
- Real images: `50`
- Fake images: `350`, with `50` from each of seven generators

Per-generator AUROC:

- ADM: `0.9108`
- BigGAN: `1.0000`
- GLIDE: `0.9868`
- Midjourney: `0.9092`
- SD-v1.5: `0.7608`
- VQDM: `0.9088`
- Wukong: `0.7624`

On the frozen 50-real/50-fake Chameleon cohort:

- AUROC: `0.6868`
- AP: `0.7185`

The query-adaptive extension reduced GenImage AUROC to `0.8829` and Chameleon AUROC to `0.6392`; it is retained only as a negative ablation.

## 🚀 Minimal usage

```python
from pathlib import Path
import torch

from methods.p8_cross_fitted_barker import load_detector

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
detector = load_detector(
    artifact_path=Path(r"D:\path\to\aligned_p7_v2.pt"),
    device=device,
    threshold=1.3865924711792077,
)

result = detector.score_path(r"D:\path\to\image.png", device)
print(result.score)
print(detector.is_anomalous(result))
```

The aligned artifact is not committed because it is generated from local real-image roles and contains model weights. The loader verifies its embedded protocol digest, fake-free status, real-only gate, frame configuration, and whitening shape before deployment.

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
- Chameleon first-order transfer is weak.
- The full expanded P8 null/calibration/test run is incomplete.
- A finite 32-dimensional response frame cannot cover arbitrary conditional departures.
- Rejection means inconsistency with the calibrated real conditional response family, not uniquely AI generation.

## 📁 Directory layout

- `detector.py`: deployable P8 base wrapper and mathematical reference function
- `configs/pilot50.json`: frozen pilot configuration
- `results/pilot50.json`: principal exploratory results
- `results/negative_results.json`: measured rejected extensions
- `scripts/evaluate_manifest.py`: resumable manifest evaluator
- `tests/`: focused numerical tests
- `docs/METHOD.md`: full derivation and protocol
- `docs/NEGATIVE_RESULTS.md`: failure audit and research boundary

## 🔗 Technical lineage

P8 builds on SReC lossless image compression,[^1] Stein goodness-of-fit testing,[^2] finite-state Barker dynamics, and real-only conditional moment testing. Its project-specific contribution is the aligned Neural Barker Frame plus a guarded, diagonal-debiased unknown-direction image score.

[^1]: Cao, S., Wu, C.-Y., and Krähenbühl, P. (2020). "Lossless Image Compression through Super-Resolution." _ICLR_. https://arxiv.org/abs/2004.02872

[^2]: Liu, Q., Lee, J., and Jordan, M. (2016). "A Kernelized Stein Discrepancy for Goodness-of-fit Tests." _ICML_. https://proceedings.mlr.press/v48/liub16.html
