# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This codebase analyzes **cylinder fidelity** in GALAMOST particle simulation data. It computes two metrics:
- **A1 (circularity)**: Isoperimetric ratio 4πA/P² — how circular each cross-section is
- **B1 (straightness)**: Centroid MSD — how straight the cylinder axis is

Two independent analysis pipelines (`particle` and `density`) produce identical `slice_data` output format so downstream circularity / straightness / visualization modules are shared.

## Workflow conventions

This is a research scratchpad, not a CLI tool. Every entry-point script (`main.py`, `rank_cylinders.py`, `algorithm_illustration.py`, `draw.py`, `diag_slices.py`) follows the same pattern:

1. Edit constants at the top of the file (`MODE`, `XML_PATH`, `EPS`, `MIN_SAMPLES`, `N_SLICES`, etc.).
2. Run `python <script>.py` from this directory.
3. Outputs (PNGs, prints) land in the **input XML's directory** — not cwd.

There is no argparse, no batch driver implemented (the `batch.py` module described in `readme.md` is planned but not present), and no test harness wired up beyond `test_slice_geometry.py`.

## Pipeline modules (shared by all entry points)

```
io_xml.py           Module 0:  read particles.*.xml + particles→density-field
labeling.py         Module 1:  DBSCAN clustering (particle mode)
slice_geometry.py   Module 2:  per-slice geometry — convex hull or alpha shape (particle mode)
density_field.py    Module 0b: density-based labeling + contour-based slice geometry (density mode)
circularity.py      Module 3:  A1 isoperimetric ratio (shared)
straightness.py     Module 4:  B1 centroid MSD + R0 normalization (shared)
visualize.py        Module 5:  diagnostic plots (shared)
```

Both modes return the same `slice_data` shape: `{cyl_id: {areas, perimeters, centroids, valid}}`. This is the contract that lets the downstream three modules stay mode-agnostic — preserve it when modifying either pipeline.

## Entry-point scripts

| Script | Purpose |
|--------|---------|
| `main.py` | Single-frame analysis. Toggles `mode = 'particle' | 'density'`. Saves `cluster_check_{mode}.png` and `diagnostics_{mode}.png` next to the input XML. |
| `rank_cylinders.py` | Ranks all cylinders in one frame by Q (least-circular first) and MSD (most-tortuous first). Prints a table; no plots. |
| `algorithm_illustration.py` | Builds a single-cylinder 3D figure (particles + centroid polyline + transparent envelope) for paper figures. Set `TARGET_CYL_ID` to pick the cylinder; set `LOOKUP_XY = (x, y)` to instead print the IDs of cylinders nearest a query point and exit. |
| `draw.py` | Two-panel close-up: cross-section with hull + centroid-trajectory zoom. Reuses `visualize._panel_cross_section`. |
| `diag_slices.py` | Diagnostic for "why are so many slices invalid?" — prints z-ranges, slice bin counts, and suggests using `pos_A.z.min()` as the slice origin instead of 0. |

## Mode differences

| Mode | Labeling | Slice Geometry | Typical ⟨Q⟩ | Typical R₀ |
|------|----------|---------------|-------------|-------------|
| `particle` | DBSCAN on A-bead xy coords | ConvexHull or AlphaShape | ~0.86 | ~2.3 |
| `density` | Threshold on density field | Contour-based (skimage.measure.find_contours) | ~0.94 | ~1.4 |

Density mode's contours are "half-height" iso-surfaces by construction, so they sit *inside* the particle envelope — its R₀ is not directly comparable to particle-mode R₀ across modes (but is consistent within a mode). Lowering `threshold` makes density R₀ approach particle R₀.

## Key parameters

- **particle mode**: `eps` (DBSCAN radius, ~1.0–1.2), `min_samples` (~70), `method` ('convex' | 'alpha'), `alpha` (alpha-shape parameter, ~0.3–0.5)
- **density mode**: `dx` (grid spacing, 0.5), `sigma` (Gaussian width, 1.0), `threshold` (density cutoff on rho/rho.max, 0.3–0.5)
- **n_slices**: z-axis divisions (~5 for quick diagnostics)
- **min_points**: minimum beads per slice to be valid (~20–25)

Neither pipeline does periodic wrapping — cylinders that cross the xy box boundary are split.

## Data layout

Input: GALAMOST `particles.XXXXX.xml` files with A/B bead types and (x, y, z) coordinates, cylinders extending roughly along z. Sample subdirectories under `samples/`: `lowtemp/`, `highT/`, `lowT/`, `testl/`, `testh/`. Different scripts hard-code different sample paths — check the `XML_PATH` constant before running.

Output: diagnostic PNGs saved alongside the input XML (not in cwd).

## Cross-script consistency

When `rank_cylinders.py`, `draw.py`, and `algorithm_illustration.py` operate on the same frame, keep their `EPS / MIN_SAMPLES / METHOD / ALPHA / MIN_POINTS / N_SLICES` constants in sync — otherwise cylinder IDs and metrics won't agree across scripts. The "cylinder center" used for ID lookup is the mean of valid-slice centroids (see `algorithm_illustration.lookup_cylinder_by_xy`).

## Dependencies

`numpy`, `scipy`, `scikit-learn` (DBSCAN), `scikit-image` (find_contours, density mode only), `matplotlib`. Optional: `alphashape` (non-convex cross-sections in particle mode).
