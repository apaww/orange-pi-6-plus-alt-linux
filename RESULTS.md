# Results

## Conditions

| item | value |
|---|---|
| board | Orange Pi 6 Plus |
| NPU | CIX X2_1204MP3 |
| OS | ALT Linux 10.4, kernel 6.1.186 |
| compiler | CixBuilder 6.1.3407.2 |

int8 means a model compiled with `pc/convert.py`.
float32 means the same ONNX run on the board CPU, for comparison.

mAP comes from pycocotools, IoU 0.50:0.95.

Latency is the mean over the test set. It changes between sessions: yolo11n was
seen between 6.2 and 10.3 ms. Only compare numbers inside one table.

## Datasets

| dataset | images | labels | used for |
|---|---|---|---|
| birds test | 534 | 1 class, boxes | all YOLO version tests |
| COCO val2017 | 5000 | 80 classes | vendor model comparison |
| ImageNette val | 1000 | 10 classes | resnet18 |

The bird set has one class, so the 80 class models are scored on their bird class
only (class 14 in COCO). They were not trained on these images.

ImageNette is 10 classes of ImageNet. Do not compare it with 1000 class numbers.

## 1. YOLO versions

534 bird images, same calibration, same test code.

| model | input | float32 | int8 | mAP@50 | mAP@75 | latency | speed |
|---|---|---|---|---|---|---|---|
| yolov8n | 640 | - | 0.2484 | - | - | 21.92 ms | 45.6 img/s |
| yolo11n | 320 | 0.6709 | 0.6565 | 0.9221 | 0.7715 | 10.05 ms | 99.5 img/s |
| yolo12n | 320 | 0.6657 | 0.6569 | 0.9228 | 0.7724 | 15.71 ms | 63.6 img/s |
| yolo26n | 320 | 0.6644 | 0.6474 | 0.9340 | 0.7497 | 6.39 ms | 156.6 img/s |

The int8 column is mAP@50:95.

- yolo11n and yolo12n differ by 0.0004 mAP. That is noise. yolo11n is 1.56 times
  faster.
- yolo26n is 0.0091 less accurate than yolo11n and 1.57 times faster. It has the
  best mAP@50 and the worst mAP@75, so its boxes are less tight.
- yolov8n used 640 input, the others 320. That row is not comparable with the rest.
- Before the converter fix (see README) yolo26n took 24.29 ms with the same
  weights.

## 2. Training domain

534 bird images.

| model | trained on | mAP@50:95 | mAP@50 | mAP@75 | latency |
|---|---|---|---|---|---|
| YOLOv8n (vendor) | 80 classes | 0.281 | 0.493 | 0.282 | 21.07 ms |
| YOLOv8n (converted) | 80 classes | 0.248 | 0.444 | 0.249 | 21.92 ms |
| YOLOv8s (converted) | birds only | 0.653 | 0.989 | 0.748 | 11.4 ms |

Training on one class gives 2.63 times the mAP of the 80 class models. The 80
class models never saw these pictures, so this compares training data, not models.

## 3. Vendor model comparison

COCO val2017, 5000 images. Vendor model:
https://www.modelscope.cn/models/cix/ai_model_hub_25_Q3/tree/master/models/ComputeVision/Object_Detection/onnx_yolov8_n

| model | mAP@50:95 | mAP@50 | mAP@75 | latency | speed |
|---|---|---|---|---|---|
| vendor YOLOv8n | 0.206 | 0.280 | 0.229 | 19.81 ms | 42.5 img/s |
| converted YOLOv8n | 0.210 | 0.286 | 0.231 | 30.05 ms | 33.1 img/s |

The converted model is 0.004 more accurate and 51.7 % slower. The float16 box
decode region kept for accuracy is the reason.

## 4. Operating system

YOLOv8s, 416 input, 534 bird images.

| | Ubuntu CPU | ALT CPU | Ubuntu NPU | ALT NPU |
|---|---|---|---|---|
| latency | 109.36 ms | 108.59 ms | 12.24 ms | 11.4 ms |
| speed | 9.0 img/s | 9.1 img/s | 81.7 img/s | 87 img/s |
| mAP@50:95 | 0.6597 | 0.6597 | 0.6510 | 0.6528 |

CPU speed is the same on both systems. The NPU is 6.9 % faster on ALT Linux, so
the gain comes from the driver, not the OS.

## 5. Quantisation loss

yolo11n, 534 bird images.

| | mAP@50:95 | mAP@50 | mAP@75 | latency |
|---|---|---|---|---|
| float32 (CPU) | 0.6709 | 0.9479 | 0.7855 | 23.31 ms |
| int8 (NPU) | 0.6565 | 0.9221 | 0.7715 | 9.94 ms |
| change | -2.1 % | -2.7 % | -1.8 % | 2.35x faster |

yolo11n never saw these pictures and still beats the bird-only YOLOv8s (0.6565
against 0.653). The float32 number is 0.6709, so the gain is the model, not the
conversion.

## 6. Classification

resnet18, ImageNette, 1000 images, 100 per class.

| | top-1 | latency |
|---|---|---|
| float32 (CPU) | 96.2 % | - |
| int8 (NPU) | 96.2 % | 1.94 ms |

962 correct, 38 wrong. int8 loses nothing. Both precisions agree on 97.9 % of
images.

| class | float32 | int8 |
|---|---|---|
| tench | 96.0 | 95.0 |
| English springer | 100.0 | 100.0 |
| cassette player | 97.0 | 98.0 |
| chain saw | 87.0 | 88.0 |
| church | 99.0 | 100.0 |
| French horn | 91.0 | 92.0 |
| garbage truck | 99.0 | 99.0 |
| gas pump | 98.0 | 97.0 |
| golf ball | 95.0 | 95.0 |
| parachute | 100.0 | 98.0 |

Every class is within 2 points. chain saw is the weakest class in both.

An ImageNet model needs its normalisation inside the ONNX graph, so the input
stays uint8 0..255. A graph that expects raw pixels gives wrong answers.

## Samples

YOLO26n, birds test set, one box each, scores 0.50 and 0.24.

![yolo26n](samples/detection_yolo26n.jpg)

![yolo26n](samples/detection_yolo26n_2.jpg)

resnet18, ImageNette. Top row correct, bottom row wrong. Green is a correct label.

![resnet18](samples/classification_resnet18.jpg)

## Notes

- Detection numbers are pycocotools mAP on YOLO labels, from `orangepi/bench.py`.
  The 80 class models need `--class-filter`.
- The cosine and MSE printed by the compiler are not a quality measure. In a
  language model test, two builds with the same cosine scored 0/16 and 5/16
  correct. Only mAP and top-1 are used here.
- CPU rows are float32 ONNX, kept only for comparison.
