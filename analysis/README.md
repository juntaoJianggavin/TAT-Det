# TAT-Det Statistical Analysis

Dataset-level statistical tests and architecture-level model complexity supporting
the Technical Validation section of the Data Note. **None of these analyses requires
trained model weights**: the tests operate on the released annotations and metadata,
and complexity is a property of the model architectures alone.

## Scripts

| Script | Purpose | Data dependency |
|--------|---------|-----------------|
| `stats_tests.py` | split-balance tests: chi-square (machine composition, negative proportion, small-lesion proportion; 10,000-permutation p for sparse cells), Kruskal–Wallis (age / bbox / mask area ratios), pairwise Kolmogorov–Smirnov with Holm correction, bootstrap 95% CI of mean area ratios, effect sizes (Cramér's V, epsilon-squared) | released TAT-Det dataset + `../figures/data/patient_summary.csv` |
| `inter_rater_ci.py` | inter-rater agreement summary (mean / median / std / IoU<0.5 count) and percentile bootstrap 95% CI of the mean, for bbox and mask IoU | bundled `data/inter_rater_iou.csv` |
| `complexity.py` | parameter count and GFLOPs at 640×640 for all 33 detection architectures, built from the pinned Ultralytics 8.4.30 YAML definitions; writes the values back into the benchmark CSV and prints LaTeX rows | bundled `data/benchmark_results.csv` (+ Ultralytics) |
| `seg_complexity.py` | parameter count and GFLOPs at each model's training input size (256×256; 224×224 for Swin-Unet) for the 9 segmentation architectures, built from the bundled APRIL-MedSeg YAML configurations at the pinned commit with pretrained loading disabled; writes the values back into the segmentation CSV and prints LaTeX rows | bundled `data/segmentation_results.csv` + APRIL-MedSeg checkout @ `47d3e67` |

All resampling uses a fixed seed (default `--seed 0`) and 10,000 resamples
(`--boot`), so every reported interval and permutation p-value is reproducible.

## Bundled data files

- `data/inter_rater_iou.csv` — per-image IoU between the two independent annotators
  for the 1,725 positive images (`md5`, `bbox_iou`, `mask_iou`). Image hashes are
  used only as anonymous pairing keys; no patient identifiers are included.
  Bbox IoU follows the paper's pixel-integer coordinate convention.
- `data/benchmark_results.csv` — the published test metrics of the 33 detection
  benchmarks (`model`, `display`, `gen`, `map50`, `map50_95`) plus the
  architecture-level complexity columns (`params_m`, `gflops`) added by
  `complexity.py`. Consumed by `../figures/plot_pareto.py`.
- `data/segmentation_results.csv` — the published test metrics of the 9
  segmentation benchmarks (`model`, `display`, `dice`, `iou`, `hd95`) plus the
  architecture-level complexity columns (`params_m`, `gflops`, `img_size`) added
  by `seg_complexity.py`.

## Installation

```bash
pip install numpy scipy Pillow          # stats_tests.py, inter_rater_ci.py
pip install -r ../requirements.txt      # complexity.py (Ultralytics pinned 8.4.30)
# seg_complexity.py additionally needs an APRIL-MedSeg checkout at commit
# 47d3e6708673976750ed7341bbb9826d83fca76b (see ../segmentation/README.md);
# thop / timm / einops come with the Ultralytics and APRIL-MedSeg requirements.
```

## Usage

```bash
# Split-balance tests (requires the released dataset)
python analysis/stats_tests.py --data_root /path/to/TAT-Det

# Inter-rater bootstrap CIs (bundled data, no dataset needed)
python analysis/inter_rater_ci.py

# Params / GFLOPs of the 33 architectures (no trained weights needed)
python analysis/complexity.py

# Params / GFLOPs of the 9 segmentation architectures (no trained weights needed)
python analysis/seg_complexity.py --april_root /path/to/APRIL-MedSeg

# Accuracy-complexity Pareto figure (see ../figures/README.md)
python figures/plot_pareto.py --output_dir output/figures
```

## Cross-check against the original publications

The bundled complexity values were verified against the numbers reported in the
original papers / their official implementation lineage (parameter counts are
implementation-independent; FLOPs are not, see caveats below):

| Model | Ours (M / GFLOPs) | Published reference | Agreement |
|-------|-------------------|--------------------|-----------|
| UNet | 31.04 / 96.6 | original paper reports no size; canonical 64→1024 implementation ≈31 M | matches canonical UNet (the 7.8 M "UNet" in LV-UNet / RWKV-UNet tables is a half-width re-implementation) |
| Att-UNet | 31.39 / 98.8 | original paper reports no size; canonical UNet + attention gates ≈31.4 M | matches canonical Att-UNet (8.7 M in those tables = half-width variant) |
| UNet++ | 9.05 / 59.9 | 9.16 M / 34.71 G (RWKV-UNet Tab. VI), 9.2 M / 34.77 G (LV-UNet Tab. II) | params within 1%; FLOPs −14% (implementation variant) |
| TransUNet | 105.32 / 64.5 | 105.3 M / 33.42 G (RWKV-UNet Tab. VI) | params exact; FLOPs −3.5% after convention alignment |
| Swin-Unet | 41.38 / 17.4 | 41.4 M (as cited in VT-UNet, arXiv:2203.00131, and GLAC-Unet) | params exact; FLOPs differ by counting convention / variant |
| LV-UNet | 0.93 / 0.4 | 0.9 M / 0.22 G (LV-UNet Tab. II, arXiv:2408.16886) | matches |
| Rolling-UNet | 1.78 / 4.2 | 1.78 M / 16.82 G @512 (U-KAN Tab. 2, arXiv:2406.02918) | params exact; FLOPs exact after rescaling 512→256 |
| UKAN | 25.36 / 13.8 | 25.36 M / 8.08 G (RWKV-UNet Tab. VI); 25.4 M (LV-UNet Tab. II) | params exact; FLOPs −15% (KAN operator counting / variant); note the U-KAN paper's own default scale is 6.35 M, a different channel configuration |
| RWKV-UNet | 17.13 / 29.2 | 17.13 M / 14.50 G (RWKV-UNet Tab. VI, arXiv:2501.08458) | params exact; FLOPs +0.7% after convention alignment |

Caveats when comparing FLOPs across papers: (i) convention — several papers
report thop MACs ("FLOPs"), i.e. half of the GFLOPs used here; (ii) input size —
e.g. the U-KAN table profiles at 512×512, which quadruples the cost relative to
256×256; (iii) implementation variants — channel widths, UNet++ nesting depth
and KAN operator implementations differ between repositories, so only parameter
counts of the *same* variant are directly comparable.

## Notes

- `stats_tests.py` uses the same machine-name normalization, age parsing and
  area-ratio definitions as `../figures/plot_balance.py`, so the printed summary
  statistics match the balance figure and the manuscript caption.
- Model-level significance tests across architectures (e.g. paired bootstrap over
  test images) are **not** provided: they would require per-image predictions of
  the original training runs, which are not part of this release.