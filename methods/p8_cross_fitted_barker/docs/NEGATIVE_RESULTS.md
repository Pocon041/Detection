# P8 negative-results audit

_Failures that constrain the promoted method and prevent post-hoc feature accumulation._

---

## 🧭 Decision rule

Only the fixed-frame P8 base is promoted. An extension is rejected when it changes the intended objective but does not improve the matched frozen evaluation, or when its apparent gain depends on fake-selected directions.

## ❌ Query-adaptive witness

The query-adaptive branch optimized a bounded 224-dimensional coefficient offset on one fold and evaluated the resulting witness on the other fold.

- GenImage adaptive AUROC: `0.8829`
- GenImage base AUROC: `0.8913`
- Chameleon adaptive AUROC: `0.6392`
- Chameleon base AUROC: `0.6868`

The branch was numerically stable and passed its real-only gate, but the adaptation objective did not align with unknown generator departures. It is not part of the default detector.

## ❌ Spatial lag descriptor

After removing the foldwise P8 mean, a 72-dimensional fixed-lag descriptor reached `0.7659` AUROC. Its matched marginal-preserving spatial shuffle reached `0.6907`, showing that spatial organization exists, but it remained materially weaker than the P8 mean signal.

The result justifies studying spatial structure but does not justify appending the descriptor to P8.

## ❌ Per-image scalar formation system

A cross-fitted local model estimated a shared scalar spatial operator, residual scale, predictive gain, and residual covariance for every image.

- Full system AUROC: `0.8143`
- Mean-only AUROC: `0.8943`
- Matched shuffled system AUROC: `0.8514`

The shared operator was too restrictive and diluted the stronger image-level mean. Naive FSD-style system identification is therefore not presented as an improvement.

## ❌ Sparse and query-selected directions

On a fixed lightweight cohort, P8 and the dense cross-fold score both reached `0.9330`. Higher Criticism reached `0.9152`, Berk–Jones `0.9241`, and Top-1 `0.8348`.

The visible departure is predominantly dense and fold-stable. P8 already approximates the corresponding generalized score; sparse scans offer no supported gain.

## ❌ Enlarging the null-valid function bank

The fixed analytic bank increased the direction count from 288 to 1,728 using state kernels, PMF-context kernels, two Barker horizons, and three bandwidths.

- Same-path P8 AUROC: `0.9330`
- Analytic self-energy AUROC: `0.8929`
- Analytic dense cross AUROC: `0.8795`
- Higher Criticism/Berk–Jones: approximately `0.833`

More null-valid directions reduced finite-sample power because many were irrelevant to the evaluated alternatives. This is direct project evidence for the irrelevant-feature pathology discussed in objective-misaligned OOD detection.[^1]

## 🔬 Research boundary

The negative results imply that a future extension must change the scientifically justified alternative geometry or add genuinely new information. It must not merely:

- tune another Top-(k) value;
- add another statistical order without a power argument;
- concatenate analytic and neural features;
- learn a free query critic on the same observations it scores;
- select a Barker bandwidth using fake AUROC;
- append a local-system descriptor to improve one benchmark.

[^1]: Li, Y. L. et al. (2025). "Position: Supervised Classifiers Answer the Wrong Questions for OOD Detection." _ICML_. https://proceedings.mlr.press/v267/li25ec.html
