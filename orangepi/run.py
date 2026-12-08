"""
Draw boxes on pictures with a .cix model.

  python run.py --model best.cix --images ./photos
  python run.py --model best.cix --images ./photos --out ./results

Results go to the output folder (default: out).
"""

import argparse
import glob
import os
import time

import cv2

from npu import Model, preprocess, decode, to_original


def main():
    ap = argparse.ArgumentParser(description="Run a .cix model on pictures.")
    ap.add_argument("--model", required=True, help="the .cix file")
    ap.add_argument("--images", required=True, help="folder of pictures")
    ap.add_argument("--out", default="out", help="where to save results")
    ap.add_argument("--conf", type=float, default=0.25, help="score threshold")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.images, "*.jpg")) +
                   glob.glob(os.path.join(args.images, "*.png")))
    if not files:
        raise SystemExit("no pictures in " + args.images)
    os.makedirs(args.out, exist_ok=True)

    net = Model(args.model)
    if not net.nc:
        raise SystemExit("this model does not look like a detector")

    print(f"model: {net.imgsz}x{net.imgsz}, {net.nc} classes")
    total, started = 0, time.perf_counter()

    for path in files:
        img = cv2.imread(path)
        height, width = img.shape[:2]

        output = net.run(preprocess(path, net.imgsz))
        boxes, scores = decode(output, net.nc, args.conf)
        boxes = to_original(boxes, net.imgsz, width, height)

        if boxes is not None:
            for box, score in zip(boxes.astype(int), scores):
                cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
                cv2.putText(img, f"{score:.2f}", (box[0], box[1] - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            total += len(boxes)

        cv2.imwrite(os.path.join(args.out, os.path.basename(path)), img)

    took = time.perf_counter() - started
    net.close()

    print(f"{len(files)} pictures, {total} boxes")
    print(f"{took / len(files) * 1000:.1f} ms per picture")
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
