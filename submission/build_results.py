"""Generate evidence from the lab's actual predictions and manually marked boxes."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys

import cv2
import numpy as np
import onnx
import onnxruntime
import torch
import torchvision
import ultralytics

from lab import DATA, ROOT, WEIGHTS, load_detector, predict_frame, read_annotations

SUB = ROOT / "submission"
LABELS = {
    "rt-125": ("val", (46, 304, 165, 423)),
    "rt-150": ("val", (0, 241, 34, 347)),
    "rt-200": ("val", None),
    "plos02-055": ("train", (1077, 574, 1158, 644)),
}


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def write_csv(path, columns, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def samples(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_sample(stem, split="val"):
    path = DATA / "images" / split / f"{stem}.jpg"
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return image


def draw(frame, box, color, center=False):
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (round(x1), round(y1)), (round(x2), round(y2)), color, 2, cv2.LINE_AA)
    mid = [(x1+x2)/2, (y1+y2)/2]
    if center:
        cv2.drawMarker(frame, tuple(map(round, mid)), color, cv2.MARKER_CROSS, 18, 2)
    return mid


def caption(frame, lines):
    panel = cv2.copyMakeBorder(frame, 23 * len(lines), 0, 0, 0, cv2.BORDER_CONSTANT)
    for i, line in enumerate(lines):
        cv2.putText(panel, line, (8, 17+i*23), 0, .5, (255,255,255), 1, cv2.LINE_AA)
    return panel


def task01():
    out = SUB / "task01"
    versions = {m.__name__: m.__version__ for m in
                (torch, torchvision, ultralytics, cv2, np, onnx, onnxruntime)}
    versions.update(python=sys.version.split()[0], executable=sys.executable,
                    kernel=platform.release(), torch_cuda_available=torch.cuda.is_available(),
                    onnx_providers=onnxruntime.get_available_providers(), device="CPU")
    save_json(out / "environment.json", versions)
    detector, category = load_detector(WEIGHTS)
    image = read_sample("rt-100")
    boxes, elapsed = predict_frame(detector, category, image, 640, .25)
    for match in boxes:
        draw(image, match["bbox_xyxy"], (60, 240, 70))
    output = caption(image, ["rt-100 | YOLO11n CPU | 640 / 0.25",
                             f"sports ball confidence {max(b['confidence'] for b in boxes):.6f}"])
    cv2.imwrite(str(out / "rt-100.png"), output)
    save_json(out / "first-inference.json", dict(
        weight=WEIGHTS.name, sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        source="dataset-curated/images/val/rt-100.jpg", device="cpu", imgsz=640, conf=.25,
        category="sports ball", elapsed_ms=elapsed, detections=boxes,
        command="PYTHONPATH=. python submission/build_results.py 1"))
    original = read_sample("rt-225")
    flipped = cv2.flip(original, 1)
    cv2.imwrite(str(out / "rt-225-flipped.png"), flipped)
    records, images = [], []
    for tag, sample in (("rt-225.jpg", original), ("rt-225-flipped.png", flipped)):
        detections, _ = predict_frame(detector, category, sample, 640, .10)
        top = max(detections, key=lambda b: b["confidence"])
        center = draw(sample, top["bbox_xyxy"], (60, 240, 70), center=True)
        records.append(dict(image=tag, center_px=center, **top))
        images.append(caption(sample, [tag, f"center ({center[0]:.2f}, {center[1]:.2f})",
                                      f"confidence {top['confidence']:.6f}"]))
    cv2.imwrite(str(out / "rt-225-centers.png"), np.hstack(images))
    save_json(out / "rt-225-centers.json", records)
    replay = ROOT / "runs/replay-full.jsonl"
    picked = []
    for row in samples(replay):
        if row["frame"] in (200, 225):
            top = max(row["detections"], key=lambda b: b["confidence"], default=None)
            box = None if top is None else top["bbox_xyxy"]
            row["center_xy"] = None if box is None else [(box[0]+box[2])/2,(box[1]+box[3])/2]
            picked.append(row)
    (out / "replay-200-225.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in picked))


def task02():
    from zipfile import ZipFile

    out = SUB / "task02"
    rows = []
    with ZipFile(out / "cvat-yolo-detection.zip") as archive:
        paths = archive.namelist()
        for stem, (split, manual) in LABELS.items():
            image = read_sample(stem, split)
            height, width = image.shape[:2]
            label = next((p for p in paths if p.endswith(f"/{stem}.txt")), None)
            values = archive.read(label).decode().strip().split() if label else []
            if values:
                cls, x, y, w, h = map(float, values)
                assert cls == 0 and manual is not None
                decoded = [(x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height]
                assert np.allclose(decoded, manual, atol=.1), (stem, decoded, manual)
                draw(image, decoded, (55, 240, 70))
            else:
                assert manual is None
            rows.append([stem+".jpg", width, height, "basketball (0)" if values else "empty"])
            if stem in ("rt-150", "plos02-055"):
                cv2.imwrite(str(out/f"{stem}-restored.png"), caption(
                    image, [f"{stem}.jpg | restored label | source {width} x {height}"]))
    write_csv(out/"label-check.csv", ["image", "width", "height", "label"], rows)


def comparison(task, tags):
    out = SUB / f"task{task:02}"
    rows = []
    for tag in tags:
        summary = json.loads((out/f"{tag}.summary.json").read_text())
        groups = summary["groups"]
        edge, empty = groups["edge"], groups["empty"]
        present = [stats for name, stats in groups.items() if name != "empty"]
        hits = sum(s["hits"] for s in present)
        total = sum(s["frames"] for s in present)
        extra = sum(s["extra_boxes"] for s in groups.values())
        rows.append([tag, summary["imgsz"], summary["conf"], summary["match_iou"],
                     f"{hits}/{total}", f"{edge['hits']}/{edge['frames']}",
                     f"{empty['false_alarm_frames']}/{empty['frames']}", extra])
    write_csv(out/"comparison.csv", ["group","imgsz","conf","match_iou","ball_matches",
              "edge_matches","empty_false_alarms","extra_boxes"], rows)
    if task != 3:
        return
    for frame in (25, 275):
        images = []
        for tag in tags:
            row = next(r for r in samples(out/f"{tag}.jsonl") if r["frame"] == frame)
            image = read_sample(f"rt-{frame:03}")
            draw(image, row["annotation_xyxy"], (255, 185, 40))
            for detection in row["detections"]:
                draw(image, detection["bbox_xyxy"], (80, 240, 80))
            conf = max((b["confidence"] for b in row["detections"]), default=0)
            summary = json.loads((out/f"{tag}.summary.json").read_text())
            images.append(caption(image, [
                f"rt-{frame:03} | {tag.upper()} {summary['imgsz']} / conf {summary['conf']:.2f}",
                f"GT blue | pred green | conf {conf:.3f}" if conf else "GT blue | no prediction",
                f"best IoU {row['best_iou']:.4f} | {'match' if row['matched'] else 'miss'}"]))
        cv2.imwrite(str(out/f"rt-{frame:03}-comparison.png"), np.hstack(images))


def task05():
    out = SUB / "task05"
    sources = defaultdict(set)
    for r in read_annotations():
        sources[r["split"]].add(r["source"])
    write_csv(out/"source-split.csv", ["split","video_sources"],
              [[split," ".join(sorted(sources[split]))] for split in ("train","val","test")])
    rows = []
    for sample in samples(out/"test.jsonl"):
        frame = sample["frame"]
        label = sample["annotation_xyxy"]
        boxes = sample["detections"]
        hit = sample["matched"]
        rows.append([frame, sample["time_s"], json.dumps(label), json.dumps(boxes),
                     sample["best_iou"], int(hit), int(bool(label) and not hit),
                     int(not label and bool(boxes)), len(boxes)-int(hit)])
        if boxes:
            image = read_sample(f"jackson-{frame:03}", "test")
            if label:
                draw(image, label, (255,185,40))
            for box in boxes:
                draw(image, box["bbox_xyxy"], (80,240,80))
            image = cv2.resize(image, (720,960), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out/f"jackson-{frame:03}.png"), caption(
                image,[f"jackson-{frame:03} | GT blue | prediction green",
                       f"IoU {sample['best_iou']:.4f} | prediction confidence {boxes[0]['confidence']:.6f}"]))
    write_csv(out/"test-frames.csv", ["frame","time_s","manual_xyxy","detections","best_iou",
              "matched","ball_missed","empty_false_alarm","extra_boxes"], rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=int, nargs="+", choices=range(1,6))
    args = parser.parse_args()
    torch.set_num_threads(3)
    task = {1: task01, 2: task02, 3: lambda: comparison(3, ("a","b","c")),
            4: lambda: comparison(4, ("full","freeze10")), 5: task05}
    for index in args.tasks:
        task[index]()
