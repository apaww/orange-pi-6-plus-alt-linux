# Orange Pi 6 Plus on ALT Linux

Tools to run YOLO models on the CIX NPU of the Orange Pi 6 Plus, using ALT Linux.

You convert the model on a normal computer (x86), then copy the result to the board.

## What is in here

```
pc/          runs on your computer, makes the .cix file
orangepi/    runs on the board
```

## The python files

pc/convert.py

Turns a YOLO `.pt` file or any `.onnx` model into a `.cix` file.
It also makes the calibration data from your pictures.
You need the CIX compiler for this, see below.

orangepi/npu.py

Talks to the NPU. Loads a `.cix` file and runs it.
Other scripts use this file, you do not run it yourself.

orangepi/run.py

Draws boxes on pictures and saves them.

orangepi/bench.py

Measures speed. If you also give labels, it measures accuracy too.

## How to convert a model (on your computer)

1. You need Python 3.10.

2. Make a venv and install the packages:

```
python3.10 -m venv venv
source venv/bin/activate
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r pc/requirements.txt
```

3. Install the CIX compiler.

This one is not on pip. You have to get it from CIX. Download the NPU SDK here:

https://dl.radxa.com/orion/common/cix_noe_sdk_25_q3_release.tar.gz

Unpack it and look for a file called `CixBuilder-*.whl`.

```
pip install CixBuilder-6.1.3407.2-cp310-none-linux_x86_64.whl
```

This is a big install, about 8 GB.

Do not use `--no-deps`. The compiler needs tensorflow, even for ONNX models.

Without this you have no `cixbuild` command, and `convert.py` stops with an error.

The board does not need the compiler. `npu.py` only needs the system library
`/usr/share/cix/lib/libnoe.so`, which comes with the NPU drivers.

4. Run it:

```
cd pc
python convert.py best.pt --images ./pictures
```

Or with an ONNX file:

```
python convert.py model.onnx --images ./pictures
```

The result goes to `build/<name>.cix`.

The pictures are only used to calibrate the model. 100 to 300 pictures that look
like what the camera will see is good. They do not need labels.

## How to run on the board

1. Copy these files to the board: `npu.py`, `run.py`, `bench.py` and your `.cix`.

2. Install the packages:

```
pip install -r orangepi/requirements.txt
```

3. Draw boxes on pictures:

```
python run.py --model best.cix --images ./photos
```

4. Measure speed and accuracy:

```
python bench.py --model best.cix --images ./photos --labels ./labels
```

## Model types that work

These were converted and then run on the board:

- YOLO detection: v8, v11, v12, v26 (80 classes or your own)
- Image classifiers: resnet18, mobilenet_v2, convnext_tiny, swin_t

CLIP image encoders convert and run, but the embeddings were too noisy to be
useful for search, so they are not recommended. Vision transformers in general
lose much more accuracy than normal CNNs on this NPU.

These convert fine but were not run on the board yet, so treat them as untested:

- YOLO segmentation, pose, oriented boxes (OBB), classification heads
- Vision transformer (ViT)
- RT-DETR

EfficientNet-B0 does not work. It loads, then hangs.

Language models are not on this list. They compile, but the result is not usable,
and the NPU is the wrong place for them anyway. Run LLMs on the CPU with
llama.cpp instead.

## Comparison results

See [RESULTS.md](RESULTS.md).

## NPU drivers on ALT Linux

See [ALT_LINUX_DRIVERS.md](ALT_LINUX_DRIVERS.md).

## Things to know

The NPU runs in int8. Accuracy drops a little. For YOLO it is about 1 to 2
percent, and for resnet18 it was zero.

Transformers (vision transformers, language models) lose much more accuracy.
Also keep matrix layers in int8: float16 matrix multiplication works but is about
15 times slower, so a float16 output layer can make a model much slower for no
real gain.

If a model fails to run with error `0x11`, the NPU driver is stuck. Reload it:

```
sudo modprobe -r aipu && sudo modprobe aipu
```

After that, every model fails until you reload, so do this before testing again.
