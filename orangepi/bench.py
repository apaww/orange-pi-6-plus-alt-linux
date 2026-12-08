"""
Measure speed, and accuracy if you give labels.

  python bench.py --model best.cix --images ./photos
  python bench.py --model best.cix --images ./photos --labels ./labels

Labels are YOLO .txt files with the same names as the pictures.
Accuracy needs pycocotools. Speed does not.

Only works for one class models (labels use class 0).
"""

import argparse
import glob
import io
import contextlib
import json
import os
import time

import cv2

from npu import Model, preprocess, decode, to_original


def read_labels(folder, files):
    """Build a COCO style ground truth from YOLO .txt labels."""
    truth = {"images": [], "annotations": [],
             "categories": [{"id": 1, "name": "object"}]}
    number = 1
    for index, path in enumerate(files):
        img = cv2.imread(path)
        height, width = img.shape[:2]
        truth["images"].append({"id": index + 1, "width": width, "height": height})

        name = os.path.splitext(os.path.basename(path))[0] + ".txt"
        label = os.path.join(folder, name)
        if not os.path.isfile(label):
            continue
        for line in open(label):
            parts = line.split()
            if len(parts) != 5:
                continue
            _, cx, cy, bw, bh = map(float, parts)
            truth["annotations"].append({
                "id": number, "image_id": index + 1, "category_id": 1,
                "bbox": [(cx - bw / 2) * width, (cy - bh / 2) * height,
                         bw * width, bh * height],
                "area": bw * width * bh * height, "iscrowd": 0})
            number += 1
    return truth


def main():
    ap = argparse.ArgumentParser(description="Benchmark a .cix model.")
    ap.add_argument("--model", required=True, help="the .cix file")
    ap.add_argument("--images", required=True, help="folder of pictures")
    ap.add_argument("--labels", help="folder of YOLO .txt labels (for accuracy)")
    ap.add_argument("--conf", type=float, default=0.001, help="score threshold")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.images, "*.jpg")) +
                   glob.glob(os.path.join(args.images, "*.png")))
    if not files:
        raise SystemExit("no pictures in " + args.images)

    net = Model(args.model)
    print(f"model: {net.imgsz}x{net.imgsz}, {net.nc} classes")
    print(f"pictures: {len(files)}")

    results = []
    started = time.perf_counter()

    for index, path in enumerate(files):
        img = cv2.imread(path)
        height, width = img.shape[:2]

        output = net.run(preprocess(path, net.imgsz))
        boxes, scores = decode(output, net.nc, args.conf)
        boxes = to_original(boxes, net.imgsz, width, height)

        if boxes is not None:
            for box, score in zip(boxes, scores):
                results.append({
                    "image_id": index + 1, "category_id": 1,
                    "score": float(score),
                    "bbox": [float(box[0]), float(box[1]),
                             float(box[2] - box[0]), float(box[3] - box[1])]})

    took = time.perf_counter() - started
    net.close()

    print()
    print(f"speed: {took / len(files) * 1000:.2f} ms per picture")
    print(f"       {len(files) / took:.1f} pictures per second")

    if not args.labels:
        print()
        print("no --labels given, accuracy not measured")
        return

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    truth = read_labels(args.labels, files)
    json.dump(truth, open("truth.json", "w"))
    json.dump(results, open("results.json", "w"))

    # pycocotools prints a lot of noise, keep it quiet.
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO("truth.json")
        score = COCOeval(coco, coco.loadRes("results.json"), "bbox")
        score.evaluate()
        score.accumulate()
        score.summarize()

    print()
    print(f"accuracy: mAP@50:95 = {score.stats[0]:.4f}")
    print(f"          mAP@50    = {score.stats[1]:.4f}")
    print(f"          mAP@75    = {score.stats[2]:.4f}")


if __name__ == "__main__":
    main()
