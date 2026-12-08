"""
Small wrapper for the CIX NPU (Orange Pi 6 Plus, ALT Linux).

We call the system library /usr/share/cix/lib/libnoe.so directly with ctypes.
The vendor python wheel also works, but it needs glibc >= 2.33 and ALT Linux has
2.32, so it cannot be imported there. The system library only needs 2.17.

  m = Model("model.cix")
  out = m.run(picture)      # uint8, shape (3, H, W)
  m.close()
"""

import ctypes as C
import os

import cv2
import numpy as np

LIB = "/usr/share/cix/lib/libnoe.so"

INPUT, OUTPUT = 0, 1

# Data type numbers from cix_noe_standard_api.h
TYPES = {2: np.uint8, 3: np.int8, 4: np.uint16, 5: np.int16,
         6: np.uint32, 7: np.int32, 10: np.float16, 11: np.float32}


class Context(C.Structure):
    _fields_ = [("handle", C.c_uint32)]


class TensorDesc(C.Structure):
    _fields_ = [("id", C.c_uint32), ("size", C.c_uint32), ("scale", C.c_float),
                ("zero_point", C.c_int32), ("data_type", C.c_int)]


class JobConfigNpu(C.Structure):
    _fields_ = [("misc", C.c_uint32), ("fm_idxes", C.c_void_p),
                ("fm_idxes_cnt", C.c_int32), ("dynshape", C.c_void_p)]


class JobConfig(C.Structure):
    _fields_ = [("conf_j_npu", C.POINTER(JobConfigNpu))]


def load_library():
    for path in (LIB, "libnoe.so"):
        try:
            return C.CDLL(path)
        except OSError:
            continue
    raise OSError("cannot load libnoe.so, are the NPU drivers installed?")


lib = load_library()

lib.noe_init_context.argtypes = [C.POINTER(C.POINTER(Context))]
lib.noe_deinit_context.argtypes = [C.POINTER(Context)]
lib.noe_load_graph.argtypes = [C.POINTER(Context), C.c_char_p,
                               C.POINTER(C.c_uint64), C.c_void_p]
lib.noe_unload_graph.argtypes = [C.POINTER(Context), C.c_uint64]
lib.noe_create_job.argtypes = [C.POINTER(Context), C.c_uint64,
                               C.POINTER(C.c_uint64), C.POINTER(JobConfig)]
lib.noe_clean_job.argtypes = [C.POINTER(Context), C.c_uint64]
lib.noe_job_infer_sync.argtypes = [C.POINTER(Context), C.c_uint64, C.c_int32]
lib.noe_load_tensor.argtypes = [C.POINTER(Context), C.c_uint64, C.c_uint32,
                                C.c_void_p]
lib.noe_get_tensor.argtypes = [C.POINTER(Context), C.c_uint64, C.c_int,
                               C.c_uint32, C.c_void_p]
lib.noe_get_tensor_descriptor.argtypes = [C.POINTER(Context), C.c_uint64, C.c_int,
                                          C.c_uint32, C.POINTER(TensorDesc)]

for name in ("noe_init_context", "noe_deinit_context", "noe_load_graph",
             "noe_unload_graph", "noe_create_job", "noe_clean_job",
             "noe_job_infer_sync", "noe_load_tensor", "noe_get_tensor",
             "noe_get_tensor_descriptor"):
    getattr(lib, name).restype = C.c_uint32


def check(code, where):
    if code != 0:
        raise RuntimeError(f"{where} failed (0x{code:x})")


class Model:
    """A .cix model loaded on the NPU."""

    def __init__(self, path):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

        ctx = C.POINTER(Context)()
        check(lib.noe_init_context(C.byref(ctx)), "noe_init_context")
        self.ctx = ctx

        graph = C.c_uint64()
        check(lib.noe_load_graph(ctx, path.encode(), C.byref(graph), None),
              "noe_load_graph")
        self.graph = graph.value

        self.in_size, self.in_scale, self.in_zp, self.in_type = self.describe(INPUT)
        self.out_size, self.out_scale, self.out_zp, self.out_type = self.describe(OUTPUT)

        # A real config is required: NULL makes the library crash.
        npu = JobConfigNpu(0, None, 0, None)
        cfg = JobConfig(C.pointer(npu))
        job = C.c_uint64()
        check(lib.noe_create_job(ctx, self.graph, C.byref(job), C.byref(cfg)),
              "noe_create_job")
        self.job = job.value

        # Guess detector shape: square RGB input and (4 + nc) * cells output.
        self.imgsz = None
        self.nc = None
        side = int(round((self.in_size / 3) ** 0.5))
        if side > 0 and self.in_size == 3 * side * side:
            self.imgsz = side
            cells = sum((side // s) ** 2 for s in (8, 16, 32))
            values = self.out_size // np.dtype(self.out_type).itemsize
            if cells and values % cells == 0:
                classes = values // cells - 4
                if 1 <= classes <= 1000:
                    self.nc = classes

    def describe(self, which):
        desc = TensorDesc()
        check(lib.noe_get_tensor_descriptor(self.ctx, self.graph, which, 0,
                                            C.byref(desc)), "noe_get_tensor_descriptor")
        return desc.size, desc.scale, desc.zero_point, TYPES.get(desc.data_type, np.uint8)

    def run(self, image):
        """Image: uint8 BGR, shape (3, H, W), values 0..255."""
        image = np.ascontiguousarray(image)
        if image.nbytes != self.in_size:
            raise ValueError(f"got {image.nbytes} bytes, model wants {self.in_size}")

        # Models take uint8 pixels directly when the real range is 0..1 (scale
        # 255) or 0..255 (scale 1). Both want the raw bytes.
        if self.in_type == np.uint8 and self.in_zp == 0 and self.in_scale in (1.0, 255.0):
            data = image.tobytes()
        else:
            q = image.astype(np.float32) / 255.0 * self.in_scale - self.in_zp
            data = np.clip(np.round(q), -128, 255).astype(self.in_type).tobytes()

        out = np.empty(self.out_size, dtype=np.uint8)
        check(lib.noe_load_tensor(self.ctx, self.job, 0, data), "noe_load_tensor")
        check(lib.noe_job_infer_sync(self.ctx, self.job, -1), "noe_job_infer_sync")
        check(lib.noe_get_tensor(self.ctx, self.job, OUTPUT, 0,
                                 out.ctypes.data_as(C.c_void_p)), "noe_get_tensor")

        values = np.frombuffer(out.tobytes(), dtype=self.out_type)
        return (values.astype(np.float32) + self.out_zp) / self.out_scale

    def close(self):
        if getattr(self, "job", None):
            lib.noe_clean_job(self.ctx, self.job)
        if getattr(self, "graph", None):
            lib.noe_unload_graph(self.ctx, self.graph)
        if getattr(self, "ctx", None):
            lib.noe_deinit_context(self.ctx)
        self.job = self.graph = self.ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def preprocess(path, imgsz):
    """Picture file to model input: resize, BGR, CHW."""
    img = cv2.imread(path)
    if img is None:
        raise IOError("cannot read " + path)
    if img.shape[0] != imgsz or img.shape[1] != imgsz:
        img = cv2.resize(img, (imgsz, imgsz))
    return img.transpose(2, 0, 1)


def decode(output, nc, conf=0.25, iou=0.45, limit=300):
    """Raw output to boxes and scores."""
    pred = output.reshape(4 + nc, -1).T
    scores = pred[:, 4:4 + nc].max(axis=1)
    keep = scores > conf
    if not keep.any():
        return None, None

    box = pred[keep, :4]
    boxes = np.stack([box[:, 0] - box[:, 2] / 2, box[:, 1] - box[:, 3] / 2,
                      box[:, 0] + box[:, 2] / 2, box[:, 1] + box[:, 3] / 2], axis=1)
    scores = scores[keep]

    order = scores.argsort()[::-1]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    picked = []
    while order.size and len(picked) < limit:
        i = order[0]
        picked.append(i)
        rest = order[1:]
        x1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        overlap = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        ratio = overlap / (area[i] + area[rest] - overlap + 1e-9)
        order = rest[ratio <= iou]

    picked = np.array(picked)
    return boxes[picked], scores[picked]


def to_original(boxes, imgsz, width, height):
    """Scale boxes back to the picture size."""
    if boxes is None:
        return None
    sx, sy = width / imgsz, height / imgsz
    return boxes * np.array([sx, sy, sx, sy])
