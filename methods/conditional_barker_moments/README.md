# Conditional Barker moments

_Real-only AI-image detection through separate first- and second-order violations of a learned natural-image conditional law._

---

## 📋 What this directory contains

This directory is the clean release of the two conditional Barker signals that
survived the project-wide audit. They share one frozen real-only conditional
model, but they answer different questions:

- **First order:** Is the average standardized Barker innovation non-zero?
- **Second order:** Is the observed Barker energy different from the energy
  predicted by the same conditional PMF?

The two scores are intentionally returned separately. The rejected joint and
adaptive fusion pilots are recorded in the result file, but they are not part
of the promoted method.

The complete Chinese tutorial is available at
[docs/METHOD_TUTORIAL.md](docs/METHOD_TUTORIAL.md).

## 🎯 Motivation

A conditional likelihood gives only one preselected notion of abnormality:
surprise. A generated image may be harder than a real-image model expects, but
it may also be smoother, more regular, or unusually easy to predict. A signed
likelihood direction cannot cover both possibilities reliably.

SReC learns these conditional PMFs through a real-image lossless-compression
objective.[^1] The Barker construction then turns each PMF into exact
zero-mean moment equations. It asks whether the observed fine pixel obeys the
conditional law, without requiring fake images to define a discriminative
direction.

This emphasis on repeated pixel-level formation evidence is consistent with
forensic self-description work, while our descriptor is derived from exact
conditional Barker moments rather than per-image autoregressive filters.[^2]

The experiments then reveal a second issue: unknown generators do not violate
the real conditional model at the same statistical order. GenImage is often
well separated by the first moment, while the harder Chameleon cohort retains a
strong second-order conditional-dispersion violation.

## 🔄 Data flow

```mermaid
flowchart LR
    accTitle: Separate conditional Barker moment scores
    accDescr: A shared real-only conditional model and Barker response feed two separate image-level tests, one for the first moment and one for conditional dispersion.

    input_image["🖼️ Input image"]
    canonical_view["⚙️ Common 256 view"]
    srec_pmf["🧠 Nine SReC conditional PMF maps"]
    feasible_fibre["🔒 Feasible-fibre normalization"]
    neural_witness["🧩 Real-trained witness frame"]
    barker_response["🔄 Exact Barker response"]
    whitening["📐 Real-only group whitening"]
    first_order["1️⃣ First-order U-statistic"]
    energy_residual["2️⃣ Conditional energy residual"]
    second_order["📊 Second-order U-statistic"]
    separate_scores["📤 Two separate scores"]

    input_image --> canonical_view --> srec_pmf --> feasible_fibre
    feasible_fibre --> neural_witness --> barker_response --> whitening
    whitening --> first_order --> separate_scores
    whitening --> energy_residual --> second_order --> separate_scores

    classDef input_style fill:#f3f4f6,stroke:#6b7280,stroke-width:2px,color:#1f2937
    classDef model_style fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#4c1d95
    classDef process_style fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef output_style fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d

    class input_image input_style
    class srec_pmf,neural_witness model_style
    class canonical_view,feasible_fibre,barker_response,whitening,first_order,energy_residual,second_order process_style
    class separate_scores output_style
```

## 🧮 Core quantities

For conditional PMF (p_i), the frozen witness frame produces a state function
(f_i(y)). The nearest-neighbour Barker generator produces
(g_i(y)=\mathcal L_{p_i}f_i(y)). Detailed balance gives the exact identity:

$$
\mathbb E_{Y\sim p_i}[g_i(Y)]=0.
$$

After frozen real-only whitening (W_c), the first-order observation is:

$$
z_i=W_c g_i(y_i).
$$

The first-order image score is a diagonal-debiased squared mean, following the
classical U-statistic principle of removing self-pair contributions.[^3]

$$
T_1
=
\frac{
\left\|\sum_i z_i\right\|_2^2-
\sum_i\|z_i\|_2^2
}{n(n-1)}.
$$

The second-order state residual is:

$$
d_i(y)
=
\|W_cg_i(y)\|_2^2
-
\mathbb E_{Y\sim p_i}
\left[
\|W_cg_i(Y)\|_2^2
\right].
$$

It is also exactly centered:

$$
\mathbb E_{Y\sim p_i}[d_i(Y)]=0.
$$

The second-order image score is:

$$
T_2
=
\frac{
\left(\sum_i d_i(y_i)\right)^2-
\sum_i d_i(y_i)^2
}{n(n-1)}.
$$

Both are squared conditional-moment discrepancies, so larger values provide
stronger evidence against the frozen real-image conditional model. Finite-sample
U-statistics may be negative after diagonal debiasing; this is expected and is
not clipped.

## 🗂️ Directory layout

```text
conditional_barker_moments/
  __init__.py
  extraction.py             SReC PMFs and guarded checkerboard positions
  moments.py                pure first- and second-order equations
  operator.py               one-pass image scorer returning both scores
  configs/
    pilot50.json            frozen pilot geometry
  docs/
    METHOD_TUTORIAL.md      complete Chinese teaching document
  results/
    pilot50.json            real-only roles, metrics, and disclosures
  tests/
    test_moments.py         centering, U-statistic, and geometry tests
```

The real-trained neural witness definition and strict artifact loader remain in
`methods/minimax_neural_barker_frame/`. The SReC backend and exact feasible-fibre
PMF construction remain in `methods/fine_scale_fibre_stein/`.

## 💻 Python API

The scorer receives already loaded frozen models, so it cannot silently choose
or refit an artifact during target evaluation:

```python
import torch

from methods.conditional_barker_moments import (
    score_conditional_barker_moments,
)
from methods.fine_scale_fibre_stein.preprocessing import evaluation_tensor
from methods.fine_scale_fibre_stein.srec_backend import load_srec
from methods.minimax_neural_barker_frame.artifact import (
    load_aligned_p7_artifact,
)

device = torch.device("cuda")
frame, artifact, protocol = load_aligned_p7_artifact(
    r"D:\path\aligned_p7_v2.pt",
    device,
)
probability_model = load_srec(device)
image = evaluation_tensor(r"D:\path\image.png", 256).unsqueeze(0).to(device)

scores = score_conditional_barker_moments(
    probability_model,
    frame,
    artifact["group_whitening"].to(device),
    image,
    device,
)

print("first order:", scores.first_order)
print("second order:", scores.second_order)
```

The API does not fuse the values. A caller must select the declared first- or
second-order protocol and its matching real-only calibration threshold.

## ✅ Verification

Run the focused tests in the `EIT` Conda environment:

```powershell
conda run -n EIT python -m pytest `
  methods\conditional_barker_moments\tests -q
```

The numerical audits require:

- normalized feasible PMFs;
- exact Barker stationarity up to floating-point precision;
- exact second-order conditional centering up to floating-point precision;
- disjoint guarded checkerboard folds;
- diagonal removal in both U-statistics.

## 📈 Pilot results

The checked-in exploratory pilot uses 50 shared GenImage-Tiny real images, 50
fake images from each of seven generators, and 50 real plus 50 fake Chameleon
images.

First order:

- GenImage AUROC: **0.8913**
- GenImage AP: **0.9816**
- Chameleon AUROC: **0.6868**
- real-only threshold: `1.3865924711792077`
- thresholded GenImage FPR / TPR: 2.0% / 27.14%

Second order:

- GenImage AUROC: **0.7942**
- GenImage AP: **0.9622**
- Chameleon AUROC: **0.8684**
- real-only threshold: `170.66181712731645`
- thresholded GenImage FPR / TPR: 4.0% / 23.43%

The Chameleon second-order improvement over the first-order score is 0.1816
AUROC. A paired bootstrap gave a 95% interval of approximately
`[0.0992, 0.2680]` on this fixed cohort.

## ⚠️ Scope and limitations

This release deliberately makes weaker claims than a final benchmark paper:

- GenImage and Chameleon were repeatedly inspected during development, so both
  are exploratory rather than untouched confirmation sets.
- The current view performs shortest-side Lanczos resize followed by a center
  crop. It does not establish resize-invariant forensics.
- JPEG and PNG provenance is not matched in the current pilot.
- The second-order threshold is conservative on Chameleon despite good AUROC.
- No fusion is promoted because the tested joint and adaptive variants reduced
  the strongest single-order ranking.

These limitations do not invalidate the observed conditional-moment signals,
but they restrict the strength and scope of the conclusion.

## 🔗 References

[^1]: Cao, S., Wu, C.-Y., and Krähenbühl, P. (2020). "Lossless Image Compression through Super-Resolution." *International Conference on Learning Representations*. https://arxiv.org/abs/2004.02872

[^2]: Nguyen, T. D., Azizpour, A., and Stamm, M. C. (2025). "Forensic Self-Descriptions Are All You Need for Zero-Shot Detection, Open-Set Source Attribution, and Clustering of AI-generated Images." *CVPR 2025*. https://arxiv.org/abs/2503.21003

[^3]: Hoeffding, W. (1948). "A Class of Statistics with Asymptotically Normal Distribution." *The Annals of Mathematical Statistics*. https://doi.org/10.1214/aoms/1177730196
