"""Create a CVAT task with four reviewed images, then export the dataset."""
import argparse
from pathlib import Path
import os

from cvat_sdk import make_client
from cvat_sdk.api_client import models

from submission.build_results import DATA, LABELS, SUB


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="http://localhost:18080")
    args = parser.parse_args()
    paths = [DATA / "images" / split / f"{stem}.jpg" for stem, (split, _) in LABELS.items()]
    spec = models.TaskWriteRequest(name="Basketball annotation exercise",
                                   labels=[models.PatchedLabelRequest(name="basketball")])
    with make_client(args.host, credentials=(os.environ["CVAT_USER"], os.environ["CVAT_PASSWORD"])) as client:
        task = client.tasks.create_from_data(spec, paths, data_params={"image_quality": 100})
        [category] = task.get_labels()
        shapes = []
        for frame, source in enumerate(task.get_meta().frames):
            _, bounds = LABELS[Path(source.name).stem]
            if bounds is not None:
                shapes.append(models.LabeledShapeRequest(
                    type="rectangle", label_id=category.id, frame=frame, points=list(bounds)))
        task.set_annotations(models.LabeledDataRequest(shapes=shapes))
        assert len(task.get_annotations().shapes) == 3
        out = SUB / "task02"
        task.export_dataset("Ultralytics YOLO Detection 1.0", out/"cvat-yolo-detection.zip",
                            include_images=True, status_check_period=1)
        task.export_dataset("CVAT for images 1.1", out/"cvat-native-annotations.zip",
                            include_images=False, status_check_period=1)
        print(f"CVAT task {task.id}: 4 images, 3 rectangles, exported two archive formats")


if __name__ == "__main__":
    main()
