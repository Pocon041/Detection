# Actual Formation-Tangent components

These figures contain no annotations. They are generated deterministically from the audited Flickr2K harbour example at `D:\Flickr2K\Flickr2K_HR\002220.png`, SReC 128-grid position `(54,55)`, red channel.

- `P8_ACTUAL_FORMATION_TANGENTS_NO_TEXT.*`: combined source/block/function component.
- `blocks/`: three individual 2×2 allocation-stage components.
- `functions/`: stage-wise mean and energy tangent components.
- `metadata.json`: exact source, RGB block, conditional PMFs, observed values, feasible intervals, post-orthogonalization tangents, and display scaling.

Versioned PNG files use a genuine alpha channel and PDF files provide publication-ready vector output. The exporter also produces SVG files locally. All function panels of the same type share one vertical scale.

Regenerate from the repository root:

```powershell
conda run -n EIT python -u `
  methods\p8_cross_fitted_barker\scripts\export_actual_formation_tangent_component.py
```
