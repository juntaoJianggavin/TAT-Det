"""Registry of the 33 detection models benchmarked in the TAT-Det Data Note.

Seven YOLO generations (paper Methods / Table 5):
  - YOLOv5:  n, s, m, l, x   (Ultralytics YOLOv5u implementation, assets yolov5{size}u.pt)
  - YOLOv8:  n, s, m, l, x
  - YOLOv9:  c, e
  - YOLOv10: n, s, m, b, l, x
  - YOLO11:  n, s, m, l, x
  - YOLO12:  n, s, m, l, x
  - YOLO26:  n, s, m, l, x

All weights are MS COCO pretrained checkpoints resolved by Ultralytics
(pinned version 8.4.30, released 2026-03-26; see repository README).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str        # unique run identifier, e.g. "yolov5n", "yolo11m"
    display: str    # name used in the paper tables, e.g. "YOLOv5n", "YOLO11m"
    gen: str        # generation tag used by --gens filter: v5/v8/v9/v10/v11/v12/v26
    size: str       # scale tag used by --sizes filter: n/s/m/b/l/x/c/e
    weights: str    # Ultralytics COCO-pretrained asset name


def _spec(key, display, gen, size, weights):
    return ModelSpec(key=key, display=display, gen=gen, size=size, weights=weights)


# YOLOv5 in the paper = Ultralytics YOLOv5u (anchor-free) implementation.
MODELS = [
    _spec("yolov5n", "YOLOv5n", "v5", "n", "yolov5nu.pt"),
    _spec("yolov5s", "YOLOv5s", "v5", "s", "yolov5su.pt"),
    _spec("yolov5m", "YOLOv5m", "v5", "m", "yolov5mu.pt"),
    _spec("yolov5l", "YOLOv5l", "v5", "l", "yolov5lu.pt"),
    _spec("yolov5x", "YOLOv5x", "v5", "x", "yolov5xu.pt"),

    _spec("yolov8n", "YOLOv8n", "v8", "n", "yolov8n.pt"),
    _spec("yolov8s", "YOLOv8s", "v8", "s", "yolov8s.pt"),
    _spec("yolov8m", "YOLOv8m", "v8", "m", "yolov8m.pt"),
    _spec("yolov8l", "YOLOv8l", "v8", "l", "yolov8l.pt"),
    _spec("yolov8x", "YOLOv8x", "v8", "x", "yolov8x.pt"),

    _spec("yolov9c", "YOLOv9c", "v9", "c", "yolov9c.pt"),
    _spec("yolov9e", "YOLOv9e", "v9", "e", "yolov9e.pt"),

    _spec("yolov10n", "YOLOv10n", "v10", "n", "yolov10n.pt"),
    _spec("yolov10s", "YOLOv10s", "v10", "s", "yolov10s.pt"),
    _spec("yolov10m", "YOLOv10m", "v10", "m", "yolov10m.pt"),
    _spec("yolov10b", "YOLOv10b", "v10", "b", "yolov10b.pt"),
    _spec("yolov10l", "YOLOv10l", "v10", "l", "yolov10l.pt"),
    _spec("yolov10x", "YOLOv10x", "v10", "x", "yolov10x.pt"),

    _spec("yolo11n", "YOLO11n", "v11", "n", "yolo11n.pt"),
    _spec("yolo11s", "YOLO11s", "v11", "s", "yolo11s.pt"),
    _spec("yolo11m", "YOLO11m", "v11", "m", "yolo11m.pt"),
    _spec("yolo11l", "YOLO11l", "v11", "l", "yolo11l.pt"),
    _spec("yolo11x", "YOLO11x", "v11", "x", "yolo11x.pt"),

    _spec("yolo12n", "YOLO12n", "v12", "n", "yolo12n.pt"),
    _spec("yolo12s", "YOLO12s", "v12", "s", "yolo12s.pt"),
    _spec("yolo12m", "YOLO12m", "v12", "m", "yolo12m.pt"),
    _spec("yolo12l", "YOLO12l", "v12", "l", "yolo12l.pt"),
    _spec("yolo12x", "YOLO12x", "v12", "x", "yolo12x.pt"),

    _spec("yolo26n", "YOLO26n", "v26", "n", "yolo26n.pt"),
    _spec("yolo26s", "YOLO26s", "v26", "s", "yolo26s.pt"),
    _spec("yolo26m", "YOLO26m", "v26", "m", "yolo26m.pt"),
    _spec("yolo26l", "YOLO26l", "v26", "l", "yolo26l.pt"),
    _spec("yolo26x", "YOLO26x", "v26", "x", "yolo26x.pt"),
]

GENERATIONS = ["v5", "v8", "v9", "v10", "v11", "v12", "v26"]
SIZES = ["n", "s", "m", "b", "l", "x", "c", "e"]


def get_models(gens=None, sizes=None, keys=None):
    """Return the filtered model list (paper order preserved).

    Args:
        gens:  optional iterable of generation tags, e.g. ["v11", "v26"].
        sizes: optional iterable of scale tags, e.g. ["n", "s", "m"].
        keys:  optional iterable of exact model keys, e.g. ["yolo11m"].
    """
    selected = MODELS
    if keys:
        keys = set(keys)
        unknown = keys - {m.key for m in MODELS}
        if unknown:
            raise ValueError(f"Unknown model keys: {sorted(unknown)}")
        selected = [m for m in selected if m.key in keys]
    if gens:
        gens = set(gens)
        unknown = gens - set(GENERATIONS)
        if unknown:
            raise ValueError(f"Unknown generations: {sorted(unknown)}")
        selected = [m for m in selected if m.gen in gens]
    if sizes:
        sizes = set(sizes)
        selected = [m for m in selected if m.size in sizes]
    return selected


if __name__ == "__main__":
    assert len(MODELS) == 33, f"expected 33 models, got {len(MODELS)}"
    for m in MODELS:
        print(f"{m.key:10s} {m.display:10s} gen={m.gen:4s} size={m.size} weights={m.weights}")