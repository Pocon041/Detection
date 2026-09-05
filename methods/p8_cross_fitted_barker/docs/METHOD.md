# P8 from first principles

_A detailed derivation of the cross-fitted conditional Barker generalized score._

---

## 🎯 Problem statement

P8 is a strict real-only test of a frozen conditional image law. It does not train a real/fake classifier and does not assume that negative log-likelihood must increase on generated images.

For each fine-scale SReC conditional, the null model supplies:

$$
p_i(y)=p_\theta(Y_i=y\mid C_i),
$$

where (C_i) contains the already decoded scale, spatial, and color context. P8 asks whether repeated observations from one image exhibit a stable non-zero mean in a rich, null-centered Barker response frame.

The mathematical claim is conditional goodness-of-fit. AI images are evaluated alternatives, not part of the null fit.

## 🧩 Module overview

```mermaid
flowchart TB
    accTitle: P8 Module Overview
    accDescr: The diagram separates the real-only establishment phase from frozen image scoring. Real data train the witness and whitening, while each test image contributes only its observed conditional Barker responses.

    subgraph establish ["🔒 Real-only establishment"]
        real_images["🖼️ Four-source real images"] --> srec_model["⚙️ Frozen SReC law"]
        srec_model --> tangent_frame["📐 Formation tangent family"]
        tangent_frame --> neural_frame["🧠 Minimax witness frame"]
        neural_frame --> real_whitening["📦 Group whitening"]
    end

    subgraph score ["📊 Frozen image scoring"]
        test_image["🖼️ Test image"] --> conditional_maps["🔗 Conditional PMF maps"]
        conditional_maps --> barker_response["🔄 Barker responses"]
        barker_response --> standardize["📐 Frozen whitening"]
        standardize --> guarded_folds["🔒 Guarded folds"]
        guarded_folds --> u_statistic["📊 Debiased score"]
    end

    real_whitening --> standardize
    u_statistic --> result(["🎯 P8 score"])

    classDef real_style fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#3b0764
    classDef process_style fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef output_style fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d

    class real_images,srec_model,tangent_frame,neural_frame,real_whitening real_style
    class test_image,conditional_maps,barker_response,standardize,guarded_folds,u_statistic process_style
    class result output_style
```

## ⚙️ SReC conditional law

The implementation uses the finest SReC reconstruction level. The 2-by-2 scale transition produces three sequential target stages, and every target contains three color channels. P8 therefore obtains nine registered conditional groups:

$$
c\in\{0,\ldots,8\}.
$$

Each categorical PMF is truncated and renormalized to the exact feasible integer fibre imposed by the coarser average. This prevents the test from assigning probability or Barker transitions to states that violate the known scale constraint.

## 📐 Formation tangent family

The original P8 pilot used three sine/cosine pairs on midpoint-PIT coordinates. The released formation update replaces that arbitrary frequency cutoff with two directions tied to each SReC allocation step.

Let (u(y)) be the normalized coordinate on the exact feasible interval. The raw functions are (u) and (u^2). Conditional centring and weighted Gram--Schmidt produce (h):

$$
\mathbb E_p[h(Y)]=0,
$$

$$
\mathbb E_p[h(Y)h(Y)^\top]=I.
$$

The first direction represents conditional allocation-mean change. The second represents conditional detail-energy change after removing its linear component. Each PMF has two directions; the three sequential SReC stages give six formation meanings per channel. Rank-zero and rank-one feasible supports retain only their valid local directions during scoring.

The corresponding support-preserving local alternative is:

$$
q_{\varepsilon,a}(y\mid c)
=
\frac{p(y\mid c)\exp[\varepsilon a^\top h(y,c)]}
{Z_{\varepsilon,a}(c)}.
$$

This is a distributional perturbation used to define power. It is not an image augmentation and it does not enter the construction of the witness function.

## 🔄 Barker dynamics

For adjacent feasible states, the Barker rates are:

$$
r_+(y)=\frac{p(y+1)}{p(y)+p(y+1)},
$$

$$
r_-(y)=\frac{p(y-1)}{p(y)+p(y-1)}.
$$

The finite-state generator is:

$$
\mathcal L_pf(y)
=
r_+(y)[f(y+1)-f(y)]
+
r_-(y)[f(y-1)-f(y)].
$$

Detailed balance gives:

$$
p(y)r_+(y)=p(y+1)r_-(y+1),
$$

and therefore:

$$
\mathbb E_p[\mathcal L_pf(Y)]=0.
$$

P8 evaluates one-step and four-step Barker semigroup responses. Sixteen neural witnesses at two horizons produce a 32-dimensional response for every conditional site.

## 🧠 Real-trained minimax frame

The witness network sees the full PMF, feasible support, SReC stage, and color channel, but it does not see the current observed value before generating the candidate-state witness.

For the declared two-direction conditional formation family (h), let (g_\phi) denote the Barker response. The 14D state dictionary still constructs the witness functions; (h) enters only the training objective. The training audit estimates:

$$
C_\phi=\mathbb E_p[g_\phi g_\phi^\top],
$$

$$
M_\phi=\mathbb E_p[h g_\phi^\top].
$$

The local-power matrix is:

$$
A_\phi
=
M_\phi(C_\phi+\lambda I)^{-1}M_\phi^\top.
$$

Training increases both the log-volume and minimum eigenvalue of this matrix across COCO, DIV2K, Flickr2K, and ImageNet real sources. It does not optimize fake separation.

The completed formation run uses 2,048 network-fit images and 512 independent audit images. The weakest audited formation power increased from `4.2127` to `5.7411`. These values are not directly comparable to the old 6D minimum eigenvalue because the tangent dimensions differ.

## 📐 Group whitening

For each of the nine groups, real contexts estimate a response covariance (C_c). P8 freezes a regularized inverse root:

$$
W_c(C_c+\lambda_cI)W_c^\top\approx I.
$$

The observed response becomes:

$$
z_i=W_cg_i(y_i).
$$

Whitening makes the squared mean interpretable as a generalized score rather than a raw coordinate-scale measurement.

## 🔒 Guarded cross-fitting geometry

The 128-by-128 fine-scale conditional lattice is partitioned into 16-by-16 macroblocks. A two-pixel guard removes macroblock boundaries, and macroblocks are assigned to two checkerboard folds.

The folds are disjoint and spatially separated. P8 base does not fit a query-specific parameter on either fold; the split provides a reproducible stability geometry and enables later matched cross-fold audits.

## 📊 Debiased image statistic

For one group and fold with observations (z_1,\ldots,z_n), the squared sample mean contains a positive self-product bias. P8 removes it exactly:

$$
U
=
\frac{
\left\|\sum_i z_i\right\|^2
-
\sum_i\|z_i\|^2
}{n(n-1)}.
$$

Equivalently:

$$
U
=
\frac1{n(n-1)}
\sum_{i\ne j}z_i^\top z_j.
$$

Scores are summed over nine groups and averaged over the two folds.

## 🧮 Unknown-direction interpretation

Assume the image-level whitened mean follows a local approximation:

$$
\sqrt n\,\widehat\mu\sim\mathcal N(\delta,I).
$$

For a known direction (a), the squared score is proportional to:

$$
\frac{(a^\top\widehat\mu)^2}{a^\top a}.
$$

When the direction is unknown, maximizing over (a) yields:

$$
\sup_{a\ne0}
\frac{(a^\top\widehat\mu)^2}{a^\top a}
=
\|\widehat\mu\|^2.
$$

Thus P8 base is an omnibus generalized score inside the frozen response frame. It is naturally suited to dense unknown mean departures. It is not direction-complete outside that frame.

## 🧪 Real-only protocol

The completed formation experiment uses disjoint real roles:

- Network fit: 2,048 images
- Training audit and group whitening: 512 images
- GenImage test real: 500 images
- GenImage fake evaluation: seven generators with 500 images each

The model and whitening freeze before the fake-containing test manifest is opened. The formation artifact loader refuses fake-fitted or pre-freeze-fake artifacts and validates the frame and whitening shapes.

## 📉 Why query adaptation is not promoted

The adaptive branch learned a per-image coefficient offset on one fold and scored the other. It passed numerical and real-only gates but reduced AUROC on both evaluated domains.

This shows that maximizing a support-fold Rayleigh objective inside a bounded parameter family does not guarantee alignment with the unknown generator direction. Stable implementation is not sufficient evidence for a useful objective.

## ⚠️ Valid interpretation

P8 establishes whether an image violates the calibrated SReC-Barker response family. It does not prove historical AI origin.

The method may react to unseen real processing pipelines, compression, resizing, or SReC misspecification. Conversely, a generator that reproduces the relevant conditional response distribution can evade the test. These limitations are part of the method definition rather than implementation defects.
