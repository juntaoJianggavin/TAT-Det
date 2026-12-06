# TAT-Det Paper Figures

Code for the statistical / visualization figures of the TAT-Det Data Note.
Each script reproduces one published figure; all paths are parameterized
(`--data_root`, `--output_dir`), no hardcoded local paths.

## Figure ↔ script mapping

| Paper figure | Script | Data dependency |
|--------------|--------|-----------------|
| `paper_timeline.pdf` (enrollment timeline) | `plot_timeline.py` | bundled `data/timeline_data.json` |
| `TAT_Det_Dataset_Organization.pdf` (directory tree) | `plot_dataset_structure.py` | none (static tree) |
| `paper_distribution.pdf` (resolution / bbox / mask) | `plot_distribution.py` | TAT-Det dataset |
| `paper_pos_neg.pdf` (positive / negative counts) | `plot_pos_neg.py` | published counts (constants in script) |
| `dataset_balance_analysis.pdf` (4-panel balance) | `plot_balance.py` | TAT-Det dataset + bundled `data/patient_summary.csv` |
| `2883.png` (annotation showcase, bbox + mask) | `plot_annotation_viz.py` | TAT-Det dataset |
| `paper_pareto.pdf` (accuracy vs. params / GFLOPs) | `plot_pareto.py` | bundled `../analysis/data/benchmark_results.csv` |

Figures **without code** (manually drawn / composed, not reproducible by script):

- `TAT_Det_Figure1.pdf` — data collection & preprocessing workflow diagram
- `main_green.pdf` — annotation workflow diagram
- `visualization_results.pdf` — qualitative model-result comparison, composed
  from detection / segmentation prediction outputs (see `detection/inference.py
  --save_pred` and `segmentation/test_all.py --save_pred`)

## Bundled data files

- `data/timeline_data.json` — monthly enrolled-patient counts (Sep 2022 –
  Aug 2025, 36 months, 1,203 patients). Bundled as an aggregated cache so the
  figure is fully reproducible without access to the source records.
- `data/patient_summary.csv` — per-image metadata limited to `image`,
  `machine`, `age` (no patient identifiers), used by the balance analysis
  (machine-type and age-group panels). Age strings use the "N岁M月"
  (years + months) format.

## Installation

```bash
pip install -r figures/requirements.txt   # matplotlib, numpy<2, Pillow
```

## Usage

```bash
# No dataset needed
python figures/plot_timeline.py           --output_dir output/figures
python figures/plot_dataset_structure.py  --output_dir output/figures
python figures/plot_pos_neg.py            --output_dir output/figures
python figures/plot_pareto.py             --output_dir output/figures

# Require the released TAT-Det dataset
python figures/plot_distribution.py   --data_root /path/to/TAT-Det --output_dir output/figures
python figures/plot_balance.py        --data_root /path/to/TAT-Det --output_dir output/figures
python figures/plot_annotation_viz.py --data_root /path/to/TAT-Det --output_dir output/figures
```

Outputs use the paper file names (the structure figure is saved as both
`paper_dataset_structure.png` and `.pdf`; the annotation showcase is
`paper_bbox_show.png`, renamed to `2883.png` in the manuscript).

## Notes

- `plot_pos_neg.py` uses the published patient/image counts as constants
  (941/131/131 patients, 2021/289/290 images); they are properties of the
  released split, not recomputed at plot time.
- `plot_annotation_viz.py` samples 10 training images with a fixed seed (42)
  after filtering by bbox area (3%–45%) and aspect ratio (1.50–1.60), so the
  showcase is deterministic given the released dataset.
- `plot_balance.py` also prints the summary tables (area ratios, small-lesion
  fractions, machine / age distributions) reported in the paper caption.
- `plot_pareto.py` reads the published test metrics plus architecture-level
  complexity from `../analysis/data/benchmark_results.csv` (complexity columns are
  recomputed by `../analysis/complexity.py`); it prints the Pareto-front members
  quoted in the manuscript.
- Fonts: Arial/Helvetica with DejaVu Sans fallback; install Arial for exact
  visual parity with the published figures.