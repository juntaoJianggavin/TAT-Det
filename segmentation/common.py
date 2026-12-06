"""Shared helpers for the TAT-Det segmentation benchmark runners.

Framework: APRIL-MedSeg pinned at commit
47d3e6708673976750ed7341bbb9826d83fca76b (2026-07-02, early-July snapshot).
"""

import subprocess
import sys
from pathlib import Path

PINNED_APRIL_COMMIT = "47d3e6708673976750ed7341bbb9826d83fca76b"

# The 9 segmentation baselines in paper Table 6 order.
MODELS = [
    ("unet", "UNet"),
    ("attention_unet", "Att-UNet"),
    ("unetpp", "UNet++"),
    ("transunet", "TransUNet"),
    ("swinunet", "Swin-Unet"),
    ("lv_unet", "LV-UNet"),
    ("rolling_unet", "Rolling-UNet"),
    ("ukan", "UKAN"),
    ("rwkv_unet", "RWKV-UNet"),
]

CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def select_models(names=None):
    if not names:
        return MODELS
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    by_key = dict(MODELS)
    unknown = [n for n in wanted if n not in by_key]
    if unknown:
        raise ValueError(f"Unknown model names: {unknown}; valid: {list(by_key)}")
    return [(k, by_key[k]) for k in wanted]


def check_april_root(april_root: Path):
    """Validate the APRIL-MedSeg checkout and warn if the commit differs."""
    april_root = Path(april_root).resolve()
    for script in ("train.py", "test.py"):
        if not (april_root / script).is_file():
            raise FileNotFoundError(
                f"{april_root / script} not found; --april_root must point to an "
                "APRIL-MedSeg checkout (see segmentation/README.md)."
            )
    try:
        head = subprocess.run(
            ["git", "-C", str(april_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        if head != PINNED_APRIL_COMMIT:
            print(
                f"[WARN] APRIL-MedSeg HEAD is {head[:12]}, paper benchmarks used "
                f"{PINNED_APRIL_COMMIT[:12]} (2026-07-02). Run:\n"
                f"       git -C {april_root} checkout {PINNED_APRIL_COMMIT}",
                file=sys.stderr,
            )
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("[WARN] Could not verify APRIL-MedSeg git commit (not a git checkout?).",
              file=sys.stderr)
    return april_root


def check_data_root(data_root: Path):
    data_root = Path(data_root).resolve()
    for split in ("train", "val", "test"):
        for sub in ("images", "masks"):
            d = data_root / split / sub
            if not d.is_dir():
                raise FileNotFoundError(f"Missing {d}; check --data_root")
    return data_root


def resolve_config(key: str, data_root: Path, out_dir: Path) -> Path:
    """Copy configs/<key>.yaml with DATA_ROOT replaced by the absolute data path."""
    template = CONFIG_DIR / f"{key}.yaml"
    text = template.read_text(encoding="utf-8")
    if "DATA_ROOT" not in text:
        raise ValueError(f"{template} does not contain the DATA_ROOT placeholder")
    resolved = text.replace("DATA_ROOT", str(data_root).replace("\\", "/"))
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "config_resolved.yaml"
    target.write_text(resolved, encoding="utf-8")
    return target


def run_april(april_root: Path, script: str, extra_args: list):
    """Invoke APRIL-MedSeg train.py / test.py as a subprocess."""
    cmd = [sys.executable, str(april_root / script), *extra_args]
    print("[CMD]", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=str(april_root)).returncode