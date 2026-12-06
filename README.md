# TAT-Det: Technical Validation Benchmarks

Reproducible training / inference code for the **TAT-Det** dataset (testicular appendage
torsion detection and segmentation in pediatric scrotal ultrasound), accompanying the
GigaScience Data Note:

> **TAT-Det: A Dataset for Testicular Appendage Torsion Detection and Segmentation in Ultrasound Images**

This repository contains the two benchmark suites reported in the paper:

| Suite | Framework | Models | Task |
|-------|-----------|--------|------|
| `detection/` | Ultralytics YOLO | 33 models across 7 generations | object detection (mAP@0.50, mAP@0.50:0.95) |
| `segmentation/` | APRIL-MedSeg | 9 representative architectures | semantic segmentation (Dice, IoU, HD95) |

All hyper-parameters follow the **Methods** section of the paper.

---

## 1. Pinned code versions

The exact framework versions used for the benchmarks:

| Dependency | Version / commit |
|------------|------------------|
| Ultralytics | `8.4.30` |
| APRIL-MedSeg | `47d3e67` (full hash in §4.2) |
| LabelMe | `6.3.1` (annotation / label conversion only) |
| PyTorch | `>= 2.4` (CUDA 12.4+) |
| NumPy | `< 2` |

See `segmentation/README.md` for why the APRIL-MedSeg snapshot is pinned.

**Hardware:** single NVIDIA GeForce RTX 4090 (24 GB VRAM), CUDA enabled.

---

## 2. Repository layout

```
TAT-Det-code/
├── README.md                  # this file
├── requirements.txt           # detection deps (Ultralytics pinned)
├── .gitignore
├── detection/
│   ├── models.py              # 33-model registry (7 YOLO generations)
│   ├── train.py               # batch training with the paper's hyper-parameters
│   ├── inference.py           # val/test evaluation + prediction export
│   └── data.yaml              # YOLO dataset config template
├── segmentation/
│   ├── README.md              # APRIL-MedSeg install (@47d3e67) + usage
│   ├── configs/               # 9 self-contained YAML configs (TAT-Det, binary seg)
│   │   ├── unet.yaml
│   │   ├── attention_unet.yaml
│   │   ├── unetpp.yaml
│   │   ├── transunet.yaml
│   │   ├── swinunet.yaml      # img_size 224 (ImageNet pretrained compatibility)
│   │   ├── lv_unet.yaml
│   │   ├── rolling_unet.yaml
│   │   ├── ukan.yaml
│   │   └── rwkv_unet.yaml
│   ├── train_all.py           # runner: invokes APRIL-MedSeg train.py per config
│   └── test_all.py            # runner: invokes APRIL-MedSeg test.py per config
├── tools/
│   ├── requirements.txt       # LabelMe pinned to 6.3.1 (pre-July-2026 latest)
│   └── yolo2labelme.py        # YOLO txt -> LabelMe JSON (for annotation editing)
├── analysis/
│   ├── README.md              # statistical tests / complexity notes
│   ├── data/                  # bundled inter-rater IoU + benchmark metrics CSVs
│   ├── stats_tests.py         # split-balance tests (chi2 / KW / KS / bootstrap CI)
│   ├── inter_rater_ci.py      # inter-rater bootstrap 95% CI
│   ├── complexity.py          # Params / GFLOPs of the 33 detection architectures
│   └── seg_complexity.py      # Params / GFLOPs of the 9 segmentation architectures
└── figures/
    ├── README.md              # figure <-> script mapping, bundled data notes
    ├── requirements.txt       # matplotlib / numpy<2 / Pillow
    ├── data/                  # bundled aggregates (timeline JSON, patient CSV)
    ├── plot_timeline.py       # enrollment timeline (paper_timeline.pdf)
    ├── plot_dataset_structure.py  # directory tree (TAT_Det_Dataset_Organization)
    ├── plot_distribution.py   # resolution / bbox / mask histograms
    ├── plot_pos_neg.py        # positive / negative patient & image counts
    ├── plot_balance.py        # 4-panel dataset balance analysis
    ├── plot_pareto.py         # accuracy vs. params / GFLOPs (paper_pareto.pdf)
    └── plot_annotation_viz.py # annotation showcase (bbox + mask, 2883.png)
```

---

## 3. Dataset

**TAT-Det** is a single-center pediatric scrotal ultrasound dataset for testicular
appendage torsion (TAT): 1,203 patients, 2,600 images (1,725 positive with a torsed
appendage, 875 lesion-free negatives), split at the patient level into train / val /
test (2021 / 289 / 290). Every positive image carries a bounding box and a
pixel-level binary mask, annotated by three sonographers with consensus arbitration.

The released **TAT-Det** dataset is organized as:

```
TAT-Det/
├── train/   images/ (2021)  labels/ (2021, YOLO txt)  masks/ (2021, 0/255 PNG)
├── val/     images/ (289)   labels/ (289)            masks/ (289)
└── test/    images/ (290)   labels/ (290)            masks/ (290)
```

- **Detection** uses `images/` + `labels/` (YOLO format, `nc=1`, class `0` = torsed appendage).
- **Segmentation** uses `images/` + `masks/` (single-channel 8-bit PNG, background `0`, lesion `255`).

Both suites take a `--data_root` argument pointing to the `TAT-Det/` directory above.
Patient-level splitting is already enforced in the released layout (no patient appears in
more than one split).

### Access

The dataset is released under **CC BY 4.0** with additional Terms of Use and a
**controlled-access** model (commercial use is not permitted):

- **General users:** email your research purpose and institutional ethics approval
  documentation to **juntaojiang@zju.edu.cn**; a secure access link is provided after
  written authorization.
- **Editors / reviewers:** use the dedicated access link given in the manuscript.

All data are de-identified. Please cite the Data Note (§7) in any publication or
presentation using the dataset.

---

## 4. Installation

### 4.1 Detection (Ultralytics)

```bash
pip install -r requirements.txt
# PyTorch with CUDA 12.4+ for RTX 4090 (if not pulled automatically):
# pip install torch>=2.4 torchvision --index-url https://download.pytorch.org/whl/cu124
```

### 4.2 Segmentation (APRIL-MedSeg @ early-July commit)

```bash
git clone https://github.com/juntaoJianggavin/APRIL-MedSeg.git
cd APRIL-MedSeg
git checkout 47d3e6708673976750ed7341bbb9826d83fca76b   # 2026-07-02 snapshot
pip install -r requirements.txt
pip install -e .
```

See `segmentation/README.md` for details.

### 4.3 Annotation tools (optional, LabelMe 6.3.1)

```bash
pip install -r tools/requirements.txt   # labelme==6.3.1 (2026-05-27, pre-July latest)
```

---

## 5. Usage

### 5.1 Detection

```bash
# Train all 33 models (paper settings: 300 epochs, batch 16, imgsz 640, optimizer=auto, seed 0)
python detection/train.py --data_root /path/to/TAT-Det --output_dir runs/detection

# Train a subset
python detection/train.py --data_root /path/to/TAT-Det --gens v11,v26 --sizes n,s,m

# Evaluate trained checkpoints on val + test, export metrics CSV and predictions
python detection/inference.py --data_root /path/to/TAT-Det --runs_dir runs/detection --save_pred
```

### 5.2 Segmentation

```bash
# Train all 9 models (200 epochs, batch 8, AdamW 1e-4, cosine->1e-6, CE 0.4 + Dice 0.6)
python segmentation/train_all.py \
    --april_root /path/to/APRIL-MedSeg \
    --data_root  /path/to/TAT-Det \
    --output_dir output/segmentation

# Evaluate best checkpoints on the test set (Dice / IoU / HD95), save predictions
python segmentation/test_all.py \
    --april_root /path/to/APRIL-MedSeg \
    --data_root  /path/to/TAT-Det \
    --output_dir output/segmentation --save_pred
```

### 5.3 Label conversion / re-annotation (LabelMe 6.3.1)

```bash
# Convert YOLO txt labels to LabelMe JSON (written next to each image)
python tools/yolo2labelme.py --data_root /path/to/TAT-Det

# Open an image folder in LabelMe to inspect / edit boxes
labelme /path/to/TAT-Det/train/images
```

The generated JSON uses `"version": "6.3.1"`, matching the pinned LabelMe
release (the latest before July 2026; the 7.x series started on 2026-07-02).

### 5.4 Paper figures

```bash
pip install -r figures/requirements.txt

# No dataset needed (bundled aggregates / published constants)
python figures/plot_timeline.py          --output_dir output/figures
python figures/plot_dataset_structure.py --output_dir output/figures
python figures/plot_pos_neg.py           --output_dir output/figures

# Require the released TAT-Det dataset
python figures/plot_distribution.py   --data_root /path/to/TAT-Det --output_dir output/figures
python figures/plot_balance.py        --data_root /path/to/TAT-Det --output_dir output/figures
python figures/plot_annotation_viz.py --data_root /path/to/TAT-Det --output_dir output/figures
```

See `figures/README.md` for the figure ↔ script mapping and notes on the three
manually composed figures (workflow diagrams, qualitative result comparison).

### 5.5 Statistical analysis & model complexity

```bash
pip install numpy scipy Pillow   # in addition to the detection requirements

# Split-balance tests: chi-square (+ permutation p), Kruskal-Wallis,
# KS with Holm correction, bootstrap 95% CI, effect sizes
python analysis/stats_tests.py --data_root /path/to/TAT-Det

# Inter-rater agreement bootstrap 95% CI (bundled per-image IoU, no dataset needed)
python analysis/inter_rater_ci.py

# Params / GFLOPs of all 33 architectures (no trained weights needed);
# updates analysis/data/benchmark_results.csv and prints LaTeX table rows
python analysis/complexity.py

# Params / GFLOPs of the 9 segmentation architectures at their training input
# sizes (no trained weights needed); requires an APRIL-MedSeg checkout @ 47d3e67
python analysis/seg_complexity.py --april_root /path/to/APRIL-MedSeg

# Accuracy-complexity Pareto figure from the bundled benchmark CSV
python figures/plot_pareto.py --output_dir output/figures
```

See `analysis/README.md` for the test definitions, bundled-data provenance and
the scope limitation (no model-level significance tests without per-image
predictions of the original runs).

---

## 6. Reproduction notes

- **Detection hyper-parameters** (see `detection/train.py`) match the paper: `epochs=300`,
  `batch=16`, `imgsz=640`, `optimizer=auto`, `lrf=0.01`, `weight_decay=5e-4`,
  `warmup_epochs=3`, `warmup_bias_lr=0.1`, `warmup_momentum=0.8`, `cos_lr=False`,
  `seed=0`, `deterministic=True`, `amp=True`, Mosaic disabled in the last 10 epochs
  (`close_mosaic=10`), `copy_paste=0.2`, horizontal + vertical flipping, rotation, HSV
  jitter, random erasing and translation. COCO-pretrained weights initialize every model.
- **YOLOv5** refers to the Ultralytics **YOLOv5u** implementation (`yolov5nu/su/mu/lu/xu`),
  reported as `YOLOv5n/s/m/l/x` in the paper.
- **Segmentation** configs use APRIL-MedSeg `generic` data loading, `num_classes=2`
  (background excluded from metrics), `img_size=256` (`224` for Swin-UNet), AdamW
  (`lr=1e-4`, `weight_decay=1e-4`), cosine schedule to `min_lr=1e-6`, compound
  `CE(0.4)+Dice(0.6)` loss, `batch_size=8`, `epochs=200`, AMP, deterministic seed.
  The best validation checkpoint is selected for final test evaluation.
- Augmentation intensities not numerically specified in the paper use Ultralytics /
  APRIL-MedSeg defaults; they are exposed in the scripts/configs for easy adjustment.

---

## 7. Citation

If you use TAT-Det or this benchmark code, please cite the Data Note and the frameworks:

```bibtex
@misc{jiang2026tatdetdatasettesticularappendage,
      title={TAT-Det: A Dataset for Testicular Appendage Torsion Detection and Segmentation in Ultrasound Images}, 
      author={Ying Jiang and Juntao Jiang and Linxuan Fan and Lingling Li and Yaqi Wang and Xiuzhen Yang and Yong Liu and Jiangning Zhang and Jingjing Ye},
      year={2026},
      eprint={2611.33940},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.33940}, 
}

@article{jiang2026april,
  title   = {APRIL-MedSeg: A Modular Medical Image Segmentation Toolbox Embracing Modern Paradigms},
  author  = {Jiang, Juntao and Bai, Jinsheng and Fan, Linxuan and Bi, Yali and Zhang, Jiangning and Liu, Yong},
  journal = {arXiv preprint arXiv:2606.30577},
  year    = {2026}
}
```

Ultralytics YOLO: https://github.com/ultralytics/ultralytics (AGPL-3.0).
APRIL-MedSeg: https://github.com/juntaoJianggavin/APRIL-MedSeg (Apache-2.0).

## 8. License

The benchmark, analysis and figure-generation code in this repository is released
under the **MIT License** (see [`LICENSE`](LICENSE)).

The TAT-Det dataset itself is distributed under **CC BY 4.0** with controlled access
(commercial use is not permitted; see the Data Note for the full Terms of Use).
Upstream frameworks retain their own licenses (Ultralytics YOLO: AGPL-3.0;
APRIL-MedSeg: Apache-2.0).