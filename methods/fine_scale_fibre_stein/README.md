# Fine-Scale Feasible-Fibre Characteristic Stein

_A real-only, model-centered conditional goodness-of-fit detector for AI-generated images._

![FS-FCS method overview](figures/method_overview.png)

## 📋 What this release contains

This directory is the self-contained release of **Fine-Scale Feasible-Fibre Characteristic Stein (FS-FCS)**. The detector fixes SReC's 128×128 coarse context, restricts every 128→256 sequential pixel conditional to its exact 2×2 feasible fibre, and measures violations of the real-trained conditional PMF with a characteristic discrete Stein witness.

The released detector has no fake-trained classifier or fusion head. Its SReC weights, Nyström landmarks, kernel bandwidths, and decision threshold are all fitted using real images only. Fake labels are used only in the bundled development evaluation.

> **Development-status disclosure:** the 7,000-image GenImage-Tiny cohort was used to compare scales and select the fine-scale readout. These results are development evidence, not an untouched confirmation. In addition, all evaluated real files were JPEG and all fake files were PNG, so the reported AUROC cannot yet be interpreted as pure generation-mechanism evidence.

## 🎯 Core idea

For a fine-resolution 2×2 RGB block with coarse average `c`, SReC predicts three phases sequentially and determines the fourth by conservation:

$$
y_3=4c-y_0-y_1-y_2.
$$

At phase `t`, the current symbol is restricted to the values that admit at least one valid completion of the block:

$$
L_t
=
\max\left(0,R_t-(3-t)255\right),
\qquad
U_t
=
\min(255,R_t),
$$

where:

$$
R_t=4c-\sum_{j<t}y_j.
$$

The nominal SReC PMF is truncated and renormalized on `[L_t,U_t]`. A nearest-neighbour Barker birth–death chain is then reversible under this feasible PMF, giving the model-centered Stein identity:

$$
\mathbb E_{Y\sim p_\theta(\cdot\mid C)}
\left[
\mathcal L_{p_\theta}f(Y)
\right]
=0.
$$

State RBF kernels and complete-PMF Hellinger-context kernels form a joint witness. Real-only Nyström landmarks approximate its RKHS, and a debiased U-statistic accumulates coherent cross-position probability flow:

$$
T_{\mathrm{FSFCS}}(x)
=
\sum_{t=0}^{2}
\sum_{c\in\{R,G,B\}}
\frac{1}{n(n-1)}
\sum_{i\ne j}
\boldsymbol\psi_i^\top\boldsymbol\psi_j.
$$

## 📁 Directory layout

```text
fine_scale_fibre_stein/
├── README.md
├── __init__.py
├── cli.py                         # Score one image
├── preprocessing.py               # EXIF/RGB/Lanczos/center-crop protocol
├── srec_backend.py                # Bundled real-trained SReC loader
├── stein.py                       # Fibre, Barker, kernels, Nyström, U-statistic
├── operator.py                    # Frozen detector and image score
├── configs/
│   └── fine_scale_config.json     # Frozen threshold and artifact paths
├── artifacts/
│   └── fine_scale_landmarks.pt    # Tensor-only, weights_only-safe landmarks
├── scripts/
│   ├── fit_landmarks.py           # Real-only landmark fitting
│   ├── score_manifest.py          # Resumable manifest scoring
│   ├── calibrate_real.py          # Real-only threshold and heldout gate
│   ├── export_visualization.py    # Recreate the paired data-flow PNGs
│   └── smoke_test.py               # End-to-end release regression
├── results/
│   ├── genimage_tiny_development.json
│   └── scale_ablation.json
├── docs/
│   └── METHOD_TUTORIAL.md         # Detailed derivation and experiment story
├── figures/
│   ├── method_overview.png
│   └── METHOD_OVERVIEW_CAPTION.md
└── visualizations/
    ├── DATAFLOW_VISUALIZATION.md
    ├── metadata.json
    ├── STEPS.md
    ├── real/                      # 39 annotation-free PNGs
    └── fake/                      # 39 annotation-free PNGs
```

The method reuses the repository-level files:

```text
third_party/srec/
weights/srec_openimages.pth
weights/p4_adapted_state.pt
```

Both checkpoints were trained or adapted with real images only.

## 🔧 Installation

From the repository root:

```powershell
Set-Location D:\Detection
python -m pip install -r requirements.txt
```

CUDA is recommended. Scoring is batch-size one because each 256×256 image enumerates complete 256-symbol PMFs at 147,456 RGB conditionals.

## 🚀 Score one image

```powershell
Set-Location D:\Detection

python -m methods.fine_scale_fibre_stein.cli `
  D:\path\to\image.png `
  --device auto
```

The JSON output includes:

- the fine-scale score
- three phase U-statistics
- the frozen real-only threshold
- the binary threshold decision
- PMF normalization and Stein stationarity errors
- invalid fibre mass and feasible-width audits

Python usage:

```python
import torch
from methods.fine_scale_fibre_stein import load_detector

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
detector = load_detector(device)
result = detector.score_path("image.png", device)

print(result.score)
print(detector.is_anomalous(result))
```

## 📊 Score a manifest

The CSV must contain a `path` column. Optional `label`, `generator`, `source`, and `role` columns are retained in the output.

```powershell
python -m methods.fine_scale_fibre_stein.scripts.score_manifest `
  --manifest D:\data\test_manifest.csv `
  --output D:\runs\fs_fcs_test `
  --device cuda
```

The scorer appends one JSONL row per image and skips successful paths when rerun. It writes:

```text
scores.jsonl
scores.csv
metrics.json    # when both labels are available
```

## 🛡️ Refit the real-only detector

### 1. Fit Nyström landmarks

The real manifest must contain `path`, `source`, and `role`; optional `label` values must all be `real`. By default, the script deterministically selects 16 `fit` or `predictor_fit` images per source.

```powershell
python -m methods.fine_scale_fibre_stein.scripts.fit_landmarks `
  --manifest D:\data\real_manifest.csv `
  --per-source 16 `
  --positions-per-image 1 `
  --output D:\runs\fs_fcs_refit\fine_scale_landmarks.pt `
  --device cuda
```

### 2. Score fit/calibration/heldout real

Use `--threshold inf` because the threshold has not yet been fitted:

```powershell
python -m methods.fine_scale_fibre_stein.scripts.score_manifest `
  --manifest D:\data\real_manifest.csv `
  --landmarks D:\runs\fs_fcs_refit\fine_scale_landmarks.pt `
  --threshold inf `
  --output D:\runs\fs_fcs_refit\real_scores `
  --device cuda
```

### 3. Freeze and audit the real threshold

The scored manifest must contain mutually exclusive `fit`, `calibration`, and `heldout` roles plus a `source` column:

```powershell
python -m methods.fine_scale_fibre_stein.scripts.calibrate_real `
  --scores D:\runs\fs_fcs_refit\real_scores\scores.csv `
  --output D:\runs\fs_fcs_refit\real_gate.json
```

The released threshold takes the maximum 95th-percentile `higher` quantile across COCO, ImageNet, DIV2K, and Flickr2K calibration real. It was accepted only after the independent heldout-real gates passed.

## 📈 Frozen development results

Reference and test counts:

- landmark real: 64, with 16 from each of four sources
- real fit/calibration/heldout: 1,280/320/320
- GenImage-Tiny test: 3,500 real + 3,500 fake
- generators: ADM, BigGAN, GLIDE, Midjourney, SD-v1.5, VQDM, Wukong
- per generator: 500 real + 500 fake

Fine-scale results:

| Metric | Value |
| --- | ---: |
| Pooled AUROC | **0.8217** |
| Macro AUROC | **0.8227** |
| Pooled AP | **0.8015** |
| Minimum-generator AUROC | 0.6855 |
| Real-threshold bACC | 0.5843 |
| Test real FPR | 2.20% |
| Fake TPR | 19.06% |
| Stratified-bootstrap AUROC 95% CI | [0.8122, 0.8316] |

Per-generator AUROC:

| Generator | AUROC |
| --- | ---: |
| BigGAN | 0.9394 |
| GLIDE | 0.9182 |
| SD-v1.5 | 0.8182 |
| VQDM | 0.8153 |
| Midjourney | 0.8048 |
| Wukong | 0.7775 |
| ADM | 0.6855 |

Real-only gate:

- overall heldout FPR: 3.125%
- COCO/Div2K/Flickr2K/ImageNet FPR: 1.25%/6.25%/3.75%/1.25%
- fit-source median spread: 0.555 MAD
- landmark artifact SHA-256: `d883050fde36ad42886d295d624b09910ee35eba208cac93166696d4ee74b20a`

See [the complete result JSON](results/genimage_tiny_development.json) and [scale ablation](results/scale_ablation.json).

## ⚠️ What may and may not be claimed

Supported by the bundled development evidence:

- the detector fitting and threshold calibration read no fake images
- the exact finite-state PMFs normalize numerically and the Barker generator passes stationarity audits
- fine-scale Stein flow retains positive ranking signal across all seven evaluated generators
- the fine-scale readout consistently outperformed the uncalibrated multiscale direct sum on this development cohort

Not supported yet:

- untouched confirmation of the fine-scale choice
- a format-free or resize-free generation-mechanism claim
- deployment-ready fixed-threshold detection
- universal detection of arbitrary future generators
- a strict no-LSUN claim, because the released SReC adapted checkpoint historically used real LSUN images

The development cohort has complete format separation: all 3,500 real files are JPEG and all 3,500 fake files are PNG. The original-size supports also do not overlap exactly. A publication-grade confirmation must use format-matched data and a pre-frozen fine-scale protocol.

## 📚 Documentation and figures

- [Detailed method tutorial](docs/METHOD_TUTORIAL.md)
- [Complete paired data-flow visualization](visualizations/DATAFLOW_VISUALIZATION.md)
- [Annotation-free visualization index](visualizations/STEPS.md)
- [Paper overview caption and vectorization notes](figures/METHOD_OVERVIEW_CAPTION.md)

Recreate the full annotation-free paired visualization with any two images:

```powershell
python -m methods.fine_scale_fibre_stein.scripts.export_visualization `
  --fake D:\path\to\fake.png `
  --real D:\path\to\real.jpg `
  --output D:\runs\fs_fcs_visualization `
  --device cuda
```

## ✅ Verification

Fast mathematical tests:

```powershell
python -m pytest methods\fine_scale_fibre_stein\tests\test_math.py -q
```

End-to-end regression against the two released visualization samples:

```powershell
python -m methods.fine_scale_fibre_stein.scripts.smoke_test
```

The smoke test loads the bundled SReC weights and tensor-only landmarks, recomputes both scores, and requires agreement with `visualizations/metadata.json` within a fixed numerical tolerance.

## 🔗 Technical lineage

The method combines established ingredients rather than claiming to invent each one:

- SReC's real-trained scale-space conditional image model
- exact fibres induced by the 2×2 average-downsampling constraint
- reversible Barker local dynamics on a finite state line
- kernelized Stein goodness-of-fit testing
- real-only Nyström approximation
- image-level debiased U-statistics and source-balanced real calibration

The project-specific contribution is their integration into a fine-scale, fibre-restricted, direction-free conditional formation-consistency test for real-only AI-image detection.
