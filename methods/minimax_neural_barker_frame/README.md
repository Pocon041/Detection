# Minimax Neural Barker Frame

_A theory-constrained, real-only neural extension of Fine-Scale Feasible-Fibre Characteristic Stein._

## What changes from Fine-Scale Fibre Stein

Fine-Scale Feasible-Fibre Characteristic Stein uses fixed state-RBF and
PMF-Hellinger kernels as its witness family.  P7 keeps that analytic route but
adds a 37,076-parameter network that generates 16 context-conditioned witness
functions on the complete 256-state feasible fibre.

The network never predicts `real` or `fake`.  Every learned witness first passes
through the non-trainable Barker transition:

$$
g_{\theta,k}^{(m)}(p,y)
=
(P_p^m-I)f_{\theta,k}(p,y),
\qquad m\in\{1,4\}.
$$

Because $$p$$ is stationary under $$P_p$$, the learned response retains the
exact conditional identity:

$$
\mathbb E_{Y\sim p}
[g_{\theta,k}^{(m)}(p,Y)]
=0.
$$

The observed symbol is gathered only after the network has generated witness
values for all candidate states.  There is no observed-value bypass.

## Training objective

For every real conditional PMF, the method constructs a numerically verified,
$$p$$-orthonormal tangent frame $$h_1,\ldots,h_6$$ on midpoint-PIT
coordinates.  For neural Barker response $$g_\theta$$, define:

$$
C_\theta
=
\mathbb E_p[g_\theta g_\theta^\top],
$$

$$
M_{\theta,jk}
=
\mathbb E_p[h_jg_{\theta,k}],
$$

and:

$$
A_\theta
=
M_\theta(C_\theta+\lambda I)^{-1}M_\theta^\top.
$$

The loss maximizes both the log-volume and the smallest eigenvalue of
$$A_\theta$$ across COCO, DIV2K, Flickr2K, and ImageNet.  It therefore protects
the weakest prescribed conditional-deviation direction instead of learning one
real-vs-model scalar direction.

The runner explicitly does not optimize:

- real/fake binary cross-entropy;
- real-image NLL;
- signed Barker-flow reconstruction;
- a single real-vs-SReC Fisher direction;
- per-image test-time adaptation.

## Image score

All 147,456 fine-resolution RGB conditionals are retained.  Neural responses
are accumulated with an off-diagonal U-statistic:

$$
U_{\mathrm N}(x)
=
\frac{
\left\|\sum_i g_{\theta,i}\right\|^2
-\sum_i\|g_{\theta,i}\|^2
}{n(n-1)}.
$$

The release computes three paths in one frozen SReC forward pass:

- original Fine-Scale Feasible-Fibre Characteristic Stein;
- a six-branch analytic Barker bank with two horizons and three bandwidths;
- Minimax Neural Barker Frame.

Analytic and neural groups are converted to worst-source empirical real-tail
evidence.  The worst-source tail is the maximum tail probability over the four
real sources, so a test image supplies strong evidence only when it is extreme
relative to every observed real source.  The final score is a two-group Fisher
sum.  Its threshold is fitted on disjoint calibration-real images, so no
chi-square independence assumption is used.

## Expanded real-only protocol

The default runner deterministically divides a four-source real pool into:

- 2,048 network-fit images, 512 per source;
- 512 branch-tail images, 128 per source;
- 384 calibration images, 96 per source;
- 256 heldout-gate images, 64 per source.

The four roles must be path-disjoint.  Test images are not enumerated until the
training objective, numerical audits, and heldout-real gates pass.

After the gate, the default GenImage-Tiny evaluation scores:

- one shared cohort of 500 real images;
- 500 fake images from each of ADM, BigGAN, GLIDE, Midjourney, SD-v1.5, VQDM,
  and Wukong.

Each generator AUROC compares its 500 fake images with the same 500 shared real
images.  Only 4,000 unique test files are scored.

## Installation

From the repository root:

```powershell
python -m pip install -r requirements.txt
```

The method reuses:

- `third_party/srec/`;
- `weights/srec_openimages.pth`;
- `weights/p4_adapted_state.pt`;
- the bundled Fine-Scale landmark artifact.

## Run the expanded experiment

The real CSV requires `path` and `source`.  Optional labels must all be `real`.
The pool must supply at least 800 distinct images for each of:

- `coco_train`;
- `div2k_train_hr`;
- `flickr2k_hr`;
- `imagenet`.

Run:

```powershell
Set-Location D:\Detection

powershell.exe -ExecutionPolicy Bypass -File `
  .\methods\minimax_neural_barker_frame\scripts\run_expanded.ps1 `
  -RealPool D:\data\real_manifest.csv `
  -GenImageRoot D:\Genimage-Tiny `
  -Output D:\runs\p7_real2048_fake500
```

The command displays live progress for:

1. role construction;
2. sparse conditional extraction and neural training;
3. branch-tail real scoring;
4. calibration-real scoring;
5. heldout-real gating;
6. post-gate test construction;
7. the 4,000-image GenImage-Tiny evaluation.

Training shows epoch loss and weakest-direction power.  Extraction and scoring
show image-level progress bars.  `conda --no-capture-output` and unbuffered
Python are used so PowerShell does not swallow `tqdm` refreshes.

## Resume behavior

Rerun the identical command after interruption.  The workflow preserves:

- sparse context caches every four images;
- the trained neural frame and analytic bank;
- one successful JSONL row per full-map image score.

Failed image rows are retried.  A real-only gate failure stops before fake
enumeration and is never bypassed automatically.

## Development evidence

The 37k-parameter pilot was trained on 32 real images and evaluated on the
same 56-image development cohort used by the preceding Barker experiments.
It produced:

- analytic plus neural Fisher AUROC/AP: `0.91518 / 0.92252`;
- neural U-statistic AUROC/AP: `0.86480 / 0.90757`;
- analytic P6 Fisher AUROC/AP: `0.87245 / 0.87654`;
- heldout-real FPR after composite-null calibration: `9.375%`;
- maximum Barker stationarity error: `2.78e-16`.

The audit weakest-direction eigenvalue increased from `0.01158` to `0.07865`
on unseen real PMFs.  Neural and analytic evidence correlation was `0.610`,
consistent with complementary rather than duplicate information.

These are development results.  The 56-image cohort has only four real and
four fake images per generator, has been repeatedly inspected, and completely
separates JPEG real files from PNG fake files.  The expanded 2,048-real / 500-
fake-per-generator run is provided as a larger experiment, but a publication
claim still requires an untouched, format-matched, geometry-matched cohort.

## Directory layout

```text
minimax_neural_barker_frame/
├── README.md
├── __init__.py
├── frame.py                 # neural witnesses, Barker layer, minimax loss
├── analytic_bank.py         # fixed six-branch analytic Barker fallback
├── operator.py              # full-map Fine-Scale + analytic + neural score
├── training.py              # source-balanced real-only optimization
├── calibration.py           # composite-real tails and Fisher aggregation
├── scripts/
│   ├── run_expanded.py      # resumable 2,048-real / 500-fake workflow
│   └── run_expanded.ps1     # unbuffered launcher with visible progress
├── tests/
│   └── test_math.py
└── results/
    └── p7_development.json
```

## Verification

```powershell
python -m pytest `
  methods\minimax_neural_barker_frame\tests\test_math.py -q

python -m methods.minimax_neural_barker_frame.scripts.run_expanded --help
```
