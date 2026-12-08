"""
Convert a YOLO .pt file, or any ONNX model, into a .cix file for the CIX NPU.

  python convert.py best.pt      --images ./pictures
  python convert.py model.onnx   --images ./pictures

Result: build/<name>.cix

You need the CIX compiler (cixbuild) installed. See README.md.
"""

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys

# Config given to the compiler.
CFG = """\
[Common]
mode = build

[Parser]
model_type = ONNX
model_name = {name}
{postprocess}model_domain = {domain}
input_data_format = NCHW
input_model = {onnx}
input = {in_name}
{output_line}input_shape = {in_shape}
output_dir = {out}

[Optimizer]
dataset = numpydataset
calibration_data = {calib}
calibration_batch_size = {batch}
output_dir = {out}
dump_dir = {out}
quantize_method_for_activation = per_tensor_asymmetric
quantize_method_for_weight = per_channel_symmetric_restricted_range
save_statistic_info = True
trigger_float_op = {rule}
cast_dtypes_for_lib = True

[GBuilder]
target = X2_1204MP3
outputs = {name}.cix
tiling = fps
"""


def say(text):
    print("[convert] " + text, flush=True)


def die(text):
    sys.exit("[convert] ERROR: " + text)


# --- read the graph ------------------------------------------------------

def read_onnx(path):
    """Get input name, input shape, outputs and operators."""
    import onnx
    model = onnx.load(path)
    inp = model.graph.input[0]
    in_name = inp.name
    in_shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    outputs = [o.name for o in model.graph.output]
    nodes = [(n.name, n.op_type) for n in model.graph.node]
    ops = {n.op_type for n in model.graph.node}
    in_type = inp.type.tensor_type.elem_type      # 2 = uint8, 1 = float
    return in_name, in_shape, outputs, nodes, ops, in_type, head_prefix(model)


def head_prefix(model):
    """Box-decode head folder, e.g. '/model.22'. None if it cannot be found.

    Most YOLOs mark it with a /dfl/ node. YOLO26 has no DFL, so fall back to the
    folder of the node that produces the output.
    """
    dfl = [n.name for n in model.graph.node if "/dfl/" in n.name]
    if dfl:
        return dfl[0].split("/dfl/")[0]
    outputs = {o.name for o in model.graph.output}
    maker = next((n for n in reversed(model.graph.node)
                  if any(o in outputs for o in n.output)), None)
    if maker is None or "/" not in maker.name:
        return None
    return maker.name.rsplit("/", 1)[0]


def float16_rule(head, nodes):
    """Layers to keep in float16. Box decoding needs it, convolutions do not.

    One compact pattern from the head folder keeps the float16 region tight.
    Naming nodes individually instead scatters float16 islands through the
    graph, and every boundary costs an int8<->float16 conversion.
    """
    region = "(Concat|dfl|Slice|Sigmoid|Sub|Add_1|Add_2|Div_1|Mul_2)"
    if head:
        pattern = re.compile(rf"^{re.escape(head)}/{region}")
        if any(pattern.match(n) for n, _ in nodes):
            return f"disable & <{{^{head}/{region}.*}}:float16_preferred>"

    # No decode ops (classifier, language model): keep the tail in float16 so the
    # output tensor gets float16 precision. Skip matmuls, float16 ones are slow.
    tail = [n for n, op in nodes[-24:] if op not in ("Conv", "Gemm", "MatMul")]
    if not tail:
        return "disable"
    joined = "|".join(re.escape(n) for n in tail)
    return f"disable & <{{^({joined})$}}:float16_preferred>"


# --- calibration data ----------------------------------------------------

def make_calib(images, in_shape, count, out_path, raw_pixels=False):
    """Stack pictures into the .npy the compiler wants.

    raw_pixels: the graph takes uint8 0..255, so do NOT divide by 255.
    """
    import numpy as np

    shape = tuple(in_shape[1:])
    is_image = len(in_shape) == 4 and in_shape[1] == 3
    if not is_image:
        say("input is not an image, using zeros for calibration")
        data = np.zeros((min(count, 8), 1) + shape[1:], dtype=np.float32)
        np.save(out_path, data)
        return

    import cv2
    height, width = int(shape[1]), int(shape[2])
    if len(images) > count:
        step = len(images) / count
        images = [images[int(i * step)] for i in range(count)]

    frames = []
    for path in images:
        img = cv2.imread(path)
        if img is None:
            continue
        if img.shape[0] != height or img.shape[1] != width:
            img = cv2.resize(img, (width, height))
        # BGR, no letterbox, CHW.
        if raw_pixels:
            frames.append(img.transpose(2, 0, 1).astype(np.float32))
        else:
            frames.append((img.astype(np.float32) / 255.0).transpose(2, 0, 1))
    if not frames:
        die("no calibration images could be read")

    np.save(out_path, np.stack(frames))
    say(f"calibration: {len(frames)} pictures")


def get_images(folder, yaml_path=None):
    """List pictures in a folder, or from a YOLO data.yaml."""
    if yaml_path:
        import yaml
        data = yaml.safe_load(open(yaml_path))
        root = data.get("path") or os.path.dirname(os.path.abspath(yaml_path))
        split = data.get("val") or data.get("train")
        folder = split if os.path.isabs(split) else os.path.join(root, split)
        if not os.path.isdir(folder):
            folder = os.path.dirname(folder)
    found = []
    for ext in ("jpg", "jpeg", "png"):
        found += glob.glob(os.path.join(folder, "*." + ext))
    if not found:
        die("no .jpg/.png pictures in " + folder)
    return sorted(found)


# --- compiler ------------------------------------------------------------

def find_cixbuild():
    exe = shutil.which("cixbuild")
    if exe is None:
        near = os.path.join(os.path.dirname(sys.executable), "cixbuild")
        if os.path.isfile(near):
            exe = near
    if exe is None:
        die("cixbuild not found. Install the CIX compiler first (see README.md).")
    return exe


def compile_cfg(exe, cfg_path, workdir):
    """Run cixbuild. Returns (ok, log)."""
    env = dict(os.environ)
    try:
        import AIPUBuilder
        sim = os.path.join(os.path.dirname(AIPUBuilder.__file__), "simulator-lib")
        env["LD_LIBRARY_PATH"] = sim + ":" + env.get("LD_LIBRARY_PATH", "")
    except ImportError:
        say("warning: AIPUBuilder not found, the build may fail")

    proc = subprocess.run([exe, cfg_path], cwd=workdir, env=env,
                          capture_output=True, text=True)
    return proc.returncode == 0, proc.stdout + proc.stderr


# --- main ----------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Convert a YOLO .pt or any ONNX model into a .cix.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.strip().splitlines()[2:]),
    )
    ap.add_argument("model", help=".pt weights or an .onnx file")
    ap.add_argument("--images", help="folder of pictures for calibration")
    ap.add_argument("--data", help="or a YOLO data.yaml")
    ap.add_argument("--calib-npy", help="or your own calibration .npy")
    ap.add_argument("--out", default="build", help="output folder")
    ap.add_argument("--count", type=int, default=150, help="pictures to use")
    args = ap.parse_args()

    if not os.path.isfile(args.model):
        die("file not found: " + args.model)

    name = os.path.splitext(os.path.basename(args.model))[0].replace(".", "_")
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)

    # 1. get an ONNX file
    if args.model.lower().endswith(".onnx"):
        onnx_path = os.path.abspath(args.model)
    else:
        from ultralytics import YOLO
        say("exporting ONNX ...")
        onnx_path = os.path.abspath(YOLO(args.model).export(format="onnx"))

    in_name, in_shape, outputs, nodes, ops, in_type, head = read_onnx(onnx_path)
    say(f"input: {in_name} {in_shape}")
    say(f"decode head: {head or 'none'}")

    # 2. calibration data
    if args.calib_npy:
        calib = os.path.abspath(args.calib_npy)
    else:
        if not args.images and not args.data:
            die("give --images, --data or --calib-npy")
        calib = os.path.join(out, "calibration.npy")
        make_calib(get_images(args.images or ".", args.data),
                   in_shape, args.count, calib, raw_pixels=(in_type == 2))

    # 3. build settings
    # TopK graphs break at batch > 1, so feed one picture at a time.
    batch = 1 if ({"TopK", "NonMaxSuppression"} & ops) else 40
    domain = "OBJECT_DETECTION" if head else "image_classification"
    postprocess = "detection_postprocess =\n" if head else ""
    output_line = f"output = {outputs[0]}\n" if len(outputs) == 1 else ""

    exe = find_cixbuild()
    cfg_path = os.path.join(out, "model.cfg")

    # 4. try float16 first, fall back to int8 only
    for label, rule in (("float16", float16_rule(head, nodes)),
                        ("int8", "disable")):
        with open(cfg_path, "w") as f:
            f.write(CFG.format(
                name=name, onnx=onnx_path, in_name=in_name, in_shape=in_shape,
                out=out, calib=calib, batch=batch, rule=rule, domain=domain,
                postprocess=postprocess, output_line=output_line))
        say(f"compiling ({label}) ...")
        ok, log = compile_cfg(exe, cfg_path, out)
        with open(os.path.join(out, "build.log"), "w") as f:
            f.write(log)

        for line in log.splitlines():
            if "cosine" in line or "MSE" in line:
                say(line.strip())

        cix = glob.glob(os.path.join(out, "**", name + ".cix"), recursive=True)
        if ok and cix:
            print()
            print("DONE:", cix[0], f"({os.path.getsize(cix[0]) / 1e6:.1f} MB)")
            return
        say(f"{label} build failed")

    print("build failed, see " + os.path.join(out, "build.log"), file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
