# Paired-Scale Conditional Surprise (p4)

Real-only, zero-shot AI-generated image detection through the response of one
conditional probability model to two deterministic views of the same image.

The repository is a clean release of the promoted **p4** detector from the
Nyquist Conditional Envelope study. It contains frozen inference, real-only
adaptation, resumable GenImage-Tiny evaluation, weights, calibration constants,
and a reproducible result summary.

## Motivation

Our earlier reconstruction experiments asked whether low-frequency context can
predict high-frequency detail. Correct context helped, but it helped both real
and generated images. Reconstruction quality alone was therefore not a strong
authenticity signal.

p4 changes the question. Instead of using a single reconstruction error, it
applies one real-image conditional probability model to two views:

1. **Canonical view:** shortest-side Lanczos resize and center crop to
   256×256. This makes global conditional surprise comparable across images.
2. **Native view:** a centered 256×256 crop with no resampling. This preserves
   native pixel relations that canonical resizing may suppress.

The useful object is the model's paired response, not a handcrafted frequency
feature or a fake-trained classification boundary.

## Method

Let the SReC probability model provide the conditional code-length surplus
`gap = NLL - entropy` at its internal scales. The canonical branch uses a
two-sided calibration score:

```text
canonical_score = |z(gap0)| + |z(gap0 - gap1)|
```

The native branch retains the signed fine-to-coarse response:

```text
native_score = z(gap0 - gap1)
```

All centers and scales are median/MAD estimates from real calibration images.
The final score has no learned fusion parameter:

```text
p4 = 0.5 * (canonical_response + native_response)
```

Higher scores indicate greater anomaly. The frozen real-only threshold is
`3.069492238861661`.

## Real-only status

- The public SReC base checkpoint was pretrained on real Open Images.
- Our p4 adaptation used no fake image or fake label.
- Adaptation used 192 real images: 64 each from COCO, ImageNet, and LSUN.
- Validation used a disjoint 48 real images: 16 per source.
- Score normalization and threshold calibration used another disjoint 192 real
  images: 64 per source.
- Fake images are evaluation-only.

The released checkpoint therefore follows a real-only protocol, but it has
historical exposure to **real LSUN** and must not be described as no-LSUN.

## Repository layout

```text
p4_detector/
  preprocessing.py       canonical/native deterministic views
  srec_backend.py        SReC loading and exact NLL/entropy statistics
  operator.py            integrated frozen p4 score
  cli.py                 single-image command line interface
scripts/
  train_real_only.py     two-stage real-only probability adaptation
  score_manifest.py      resumable scoring for an arbitrary path CSV
  evaluate_genimage_tiny_fake.py
                         resumable all-fake GenImage-Tiny scoring
  summarize_auroc.py     AUROC against a separately scored real reference
configs/
  p4_calibration.json    frozen real-only normalizers and threshold
weights/
  srec_openimages.pth    public real-only SReC base weights
  p4_adapted_state.pt    sanitized p4 model state_dict
results/
  p4_genimage_tiny_summary.json
third_party/srec/
  src/                    vendored SReC source
  LICENSE                 upstream MIT license
```

## Installation

Python 3.10+ and a CUDA-capable PyTorch installation are recommended. The
reported experiments used an RTX 4060 Laptop GPU with 8 GB VRAM.

```powershell
git clone https://github.com/Pocon041/Detection.git
Set-Location Detection

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PyTorch must match a particular CUDA version, install it from the official
PyTorch index before installing the remaining requirements.

## Score an image

```powershell
python -m p4_detector.cli D:\path\image.png
```

Example Python API:

```python
import torch
from p4_detector import load_p4_detector

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
detector = load_p4_detector(device)
score = detector.score_path(r"D:\path\image.png", device)
print(score, detector.is_anomalous(score))
```

The native branch requires both image dimensions to be at least 256 pixels.
The method deliberately does not resize this branch.

## Evaluate every GenImage-Tiny fake

```powershell
python scripts\evaluate_genimage_tiny_fake.py `
  --root D:\Genimage-Tiny `
  --output outputs\p4_genimage_tiny_all_fake `
  --batch-size 1
```

The script:

- discovers all seven generator directories;
- appends every result immediately to `scores.jsonl`;
- resumes by skipping successfully scored paths;
- retries prior errors;
- writes `scores.csv`, `errors.csv`, `metrics.json`, and `audit.json`;
- reports fake TPR at the frozen threshold without pretending fake-only data
  can produce AUROC.

Run the same command after interruption to continue. Use batch size 1 for
protocol fidelity. An automatic audit found that SReC batch size 2 changes p4
scores by about 0.013 on the audited pair, so this release does not trade
reproducibility for batched speed.

### BigGAN limitation

All 2,500 BigGAN images in the local GenImage-Tiny copy are 128×128. They
cannot supply the required native 256×256 crop and are marked protocol
incompatible. Upsampling them would change the p4 definition. A separately
real-calibrated p4-128 method would be a new variant, not the frozen p4 result.

## Compute AUROC

AUROC needs both real and fake scores. After preparing a real CSV with a
`path` column, score it first:

```powershell
python scripts\score_manifest.py `
  --manifest D:\path\real_manifest.csv `
  --output outputs\real_scores
```

Then compute the AUROC:

```powershell
python scripts\summarize_auroc.py `
  --fake-scores outputs\p4_genimage_tiny_all_fake\scores.csv `
  --real-scores outputs\real_scores\scores.csv `
  --output outputs\p4_genimage_tiny_all_fake\auroc.json
```

The checked-in result uses the original frozen set of 48 GenImage real images
as the common reference. It is not a 17,500-real versus 17,500-fake result.

## Current results

With all 15,000 p4-compatible fake images—2,500 from each of six generators—
and the frozen 48-real reference:

- Macro / pooled AUROC: **0.8499**
- ADM: **0.9012**
- GLIDE: **0.9822**
- Midjourney: **0.8804**
- SD-v1.5: **0.7628**
- VQDM: **0.8453**
- Wukong: **0.7274**
- Train fake split: **0.8498**
- Validation fake split: **0.8500**

The frozen threshold detects only **1.59%** of these fake images. This is an
important limitation rather than a hidden result: p4 has useful ranking but
its pooled real threshold does not transfer well across sources.

The earlier fixed 48-per-group cross-domain protocol produced:

- GenImage AUROC: **0.8273**
- Chameleon-A AUROC: **0.9310**
- Chameleon-B AUROC: **0.9141**

Chameleon was repeatedly used during development and is exploratory, not an
untouched final confirmation set.

## Reproduce the two-stage real-only adaptation

Prepare a CSV with at least these columns:

```text
path,source,label
D:\COCO\train2017\000000000001.jpg,coco_train,real
...
```

Stage 1:

```powershell
python scripts\train_real_only.py `
  --real-manifest D:\path\real_manifest.csv `
  --output outputs\p4_stage1 `
  --train-per-source 64 --val-per-source 16 `
  --field-size 256 --view-size 128 `
  --batch-size 3 --epochs 1 --max-steps 40 `
  --spatial-samples 32 --learning-rate 1e-6 `
  --calibration-weight 5 --pair-weight 2
```

Stage 2, the promoted continual group-DRO update:

```powershell
python scripts\train_real_only.py `
  --real-manifest D:\path\real_manifest.csv `
  --checkpoint outputs\p4_stage1\srec_paired_adapt.pt `
  --output outputs\p4_stage2 `
  --train-per-source 64 --val-per-source 16 `
  --field-size 320 --view-size 256 `
  --batch-size 3 --epochs 1 --max-steps 40 `
  --spatial-samples 32 --learning-rate 2e-7 `
  --calibration-weight 5 --pair-weight 5 `
  --source-balanced --calibration-reduction max
```

Training exports its selected real paths and evaluates a real-only likelihood,
source-gap, and paired-view gate before promotion. The checked-in calibration
constants remain those of the frozen published artifact; recalibrating them on
a new real corpus creates a new deployment protocol.

## Limitations

1. Strong AUROC does not currently translate to a useful frozen operating
   threshold.
2. The canonical/native equal-weight readout is deliberately simple but lacks
   a complete theorem connecting scale response to AI generation.
3. Native 256×256 support excludes smaller images such as the BigGAN subset.
4. Dataset format, resolution, and post-processing confounds require matched
   controls before claiming universal natural-versus-AI separation.
5. The base probability model is derived from SReC; this repository's
   contribution is the real-only paired-scale response and adaptation, not the
   SReC architecture.

## Third-party attribution

`third_party/srec` and `weights/srec_openimages.pth` originate from the public
SReC implementation by Cao et al. The source is redistributed under its MIT
License, preserved at `third_party/srec/LICENSE`.

Please cite the original SReC and ZED works when using this release in
academic work, in addition to citing this repository once a formal paper
citation becomes available.
