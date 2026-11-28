"""Train both five-epoch arms from the same checksum-verified checkpoint."""
import torch
from ultralytics import YOLO

from lab import ROOT, WEIGHTS


if __name__ == "__main__":
    torch.set_num_threads(3)
    for tag, freeze in (("full", 0), ("freeze10", 10)):
        YOLO(str(WEIGHTS)).train(
            data=str(ROOT / "data.yaml"), device="cpu", imgsz=416, epochs=5,
            batch=8, workers=0, seed=42, deterministic=True, optimizer="AdamW",
            lr0=.001, mosaic=0., mixup=0., scale=.20, plots=False,
            project=str(ROOT / "runs/task04"), name=tag, exist_ok=True,
            verbose=False, freeze=freeze,
        )
