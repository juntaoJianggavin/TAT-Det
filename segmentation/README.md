# TAT-Det Segmentation Benchmarks (APRIL-MedSeg)

Reproduces the semantic segmentation experiments of the TAT-Det Data Note
(Table 6): 9 representative architectures evaluated with Dice / IoU / HD95.

## Pinned framework version (early-July 2026)

| Item | Value |
|------|-------|
| Repository | https://github.com/juntaoJianggavin/APRIL-MedSeg |
| Commit | `47d3e6708673976750ed7341bbb9826d83fca76b` |
| Date | 2026-07-02 (`fix: YAML float parsing and train pipeline robustness`) |

This snapshot **predates** the later July fixes (07.20 GenericDataset split fix,
07.24 multi-class mask loading fix, 07.26 RWKV-UNet WKV kernel fix). The paper's
numbers correspond to this early-July state; do **not** use `main` for exact
reproduction. The runners warn if the checkout HEAD differs from the pinned commit.

## Installation

```bash
git clone https://github.com/juntaoJianggavin/APRIL-MedSeg.git
cd APRIL-MedSeg
git checkout 47d3e6708673976750ed7341bbb9826d83fca76b
pip install -r requirements.txt
pip install -e .
```

Environment: Python 3.11, PyTorch >= 2.4 (CUDA 12.4+), NumPy < 2,
single NVIDIA GeForce RTX 4090 (24 GB).

## Models and configs

`configs/` contains one self-contained YAML per model (paper order):

| Config | Paper name | Family | img_size |
|--------|-----------|--------|----------|
| `unet.yaml` | UNet | CNN | 256 |
| `attention_unet.yaml` | Att-UNet | CNN | 256 |
| `unetpp.yaml` | UNet++ | CNN | 256 |
| `transunet.yaml` | TransUNet | Transformer | 256 |
| `swinunet.yaml` | Swin-Unet | Transformer | **224** (ImageNet pretrained compatibility) |
| `lv_unet.yaml` | LV-UNet | sequence modeling | 256 |
| `rolling_unet.yaml` | Rolling-UNet | sequence modeling | 256 |
| `ukan.yaml` | UKAN | sequence modeling | 256 |
| `rwkv_unet.yaml` | RWKV-UNet | sequence modeling | 256 |

Shared settings (paper Methods):

- `num_classes: 2` (background + lesion; background excluded from metrics)
- `data.type: generic` with explicit `train/val/test` image + mask directories
  (TAT-Det masks are single-channel 0/255 PNGs, matching the generic loader)
- 200 epochs, batch size 8, AMP, deterministic `random_state: 0`
- AdamW `lr=1e-4`, `weight_decay=1e-4`; cosine schedule to `min_lr=1e-6`
- compound loss: CE (weight 0.4) + Dice (weight 0.6)
- `val_interval: 1` so the best validation checkpoint is selected every epoch
  (the paper evaluates the best validation checkpoint on the test set)

Paths use a `DATA_ROOT` placeholder; the runners replace it with the absolute
`--data_root` path and write `config_resolved.yaml` into each model's output
directory. Configs can also be edited manually and passed to APRIL directly:

```bash
cd /path/to/APRIL-MedSeg
python train.py --config /path/to/config_resolved.yaml --output_dir output/unet --amp
python test.py  --config /path/to/config_resolved.yaml \
    --checkpoint output/unet/best_model.pth --save_pred --output_dir test_output/
```

## Usage (runners)

```bash
# Train all 9 models
python segmentation/train_all.py \
    --april_root /path/to/APRIL-MedSeg \
    --data_root  /path/to/TAT-Det \
    --output_dir output/segmentation

# Train a subset
python segmentation/train_all.py ... --models unet,transunet,rwkv_unet

# Evaluate best checkpoints on the test set (Dice / IoU / HD95)
python segmentation/test_all.py \
    --april_root /path/to/APRIL-MedSeg \
    --data_root  /path/to/TAT-Det \
    --output_dir output/segmentation --save_pred
```

Outputs per model: `output/segmentation/<model>/` containing the resolved
config, APRIL training logs / TensorBoard events, `best_model.pth`, and
(optional) `test_pred/` predicted masks. Test metrics are printed by APRIL's
`test.py` (HD95 in pixel units, background excluded).

## Notes

- Pretrained weights: TransUNet (ViT) and Swin-Unet (Swin) use the released
  ImageNet-pretrained weights handled internally by APRIL-MedSeg; the other
  models train from scratch, as in the paper.
- Rolling-UNet uses the default registered variant (`rolling_unet`); s/m/l
  variants exist in APRIL but are not used in the paper.
- Augmentation follows APRIL-MedSeg defaults (not numerically specified in the
  paper); adjust `training.augmentation` in the configs if needed.