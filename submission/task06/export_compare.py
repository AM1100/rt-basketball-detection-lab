"""Export a fixed 416x416 graph and evaluate the course switching criteria."""
import json
from pathlib import Path

import onnx
from ultralytics import YOLO

from compare_onnx import compare
from lab import WEIGHTS, iou

OUT = Path("submission/task06")
CONFIG = dict(format="onnx", imgsz=416, batch=1, dynamic=False, simplify=False,
              half=False, opset=17, nms=False, device="cpu")


if __name__ == "__main__":
    path = Path(YOLO(str(WEIGHTS)).export(**CONFIG))
    onnx.checker.check_model(path)
    result = compare(path)
    criteria = []
    for sample in result["frames"]:
        pt, available = sample["pytorch"], sample["onnxruntime"].copy()
        pairs = []
        for pred in sorted(pt, key=lambda r: r["confidence"], reverse=True):
            candidates = [r for r in available if r["class"] == pred["class"]]
            if not candidates:
                break
            match = max(candidates, key=lambda r: iou(pred["bbox_xyxy"], r["bbox_xyxy"]))
            available.remove(match)
            pairs.append(dict(class_name=pred["class"],
                              iou=iou(pred["bbox_xyxy"], match["bbox_xyxy"]),
                              confidence_delta=abs(pred["confidence"] - match["confidence"])))
        passed = len(pairs) == len(pt) and not available and all(
            p["iou"] >= .95 and p["confidence_delta"] <= .01 for p in pairs)
        criteria.append(dict(frame=sample["frame"], pairs=pairs,
                             empty_agrees=bool(pt) == bool(sample["onnxruntime"]), passed=passed))
    result["onnx_weights"] = path.name
    result["criteria"] = criteria
    (OUT / "backend-comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    metadata = dict(weights=WEIGHTS.name, export=CONFIG, conf=.10, rect=False,
                    category="sports ball", shape=result["onnx_input_shape"],
                    pt_shapes=result["pytorch_input_shapes"],
                    preprocess="same Ultralytics letterbox, resize, pad, RGB/NCHW and division by 255",
                    checker="passed")
    (OUT / "export-config.json").write_text(json.dumps(metadata, indent=2) + "\n")
