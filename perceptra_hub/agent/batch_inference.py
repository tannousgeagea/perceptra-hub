"""
Runs a model on images the way the devices do: the same runtime library
(perceptra-inference), so a score measured here is how the model behaves at
the sites.

Shared by the compute agent and the platform's inference workers; it needs
numpy, OpenCV, onnxruntime and perceptra-inference, not Django.
"""
import hashlib
import logging
import re
from typing import List

logger = logging.getLogger(__name__)

LIBRARY = "perceptra-inference"


class RunnerError(Exception):
    """The model can't be used: wrong file, unreadable, or its output doesn't fit its classes."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pick_device(wanted: str = "auto") -> str:
    """'cuda' when this onnxruntime has CUDA (and it isn't turned off), else 'cpu'."""
    if wanted == "cpu":
        return "cpu"
    try:
        # onnxruntime-gpu finds the CUDA/cuDNN libraries torch installs once torch is imported
        import torch  # noqa: F401
    except Exception:
        pass
    import onnxruntime as ort
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as e:
            logger.debug("could not preload CUDA libraries: %s", e)
    return "cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"


class Runner:
    """One loaded model. `predict` takes an image file's bytes."""

    def __init__(self, onnx_bytes: bytes, manifest: dict, device: str = "auto", expected_sha256: str = ""):
        if expected_sha256 and sha256(onnx_bytes) != expected_sha256:
            raise RunnerError("The model file doesn't match its checksum (corrupt or incomplete download)")
        classes = list(manifest.get("classes") or [])
        if not classes:
            raise RunnerError("The model's manifest has no class names")
        from perceptra_inference.backends.onnx_yolo import YOLOOnnxBackend
        from perceptra_inference.exceptions import ModelLoadError

        self.classes = classes
        self.device = pick_device(device)
        self.ir_lowered_from = None
        self._backend = YOLOOnnxBackend(onnx_bytes, classes, device=self.device)
        try:
            self._backend.load()
        except ModelLoadError as e:
            lowered = _with_supported_ir(onnx_bytes, str(e))
            if lowered is None:
                raise RunnerError(str(e)) from e
            onnx_bytes, self.ir_lowered_from = lowered
            self._backend = YOLOOnnxBackend(onnx_bytes, classes, device=self.device)
            try:
                self._backend.load()
            except ModelLoadError as e2:
                raise RunnerError(str(e2)) from e2
            logger.info("model IR version %s lowered for onnxruntime (its operator set allows it)",
                        self.ir_lowered_from)
        self._check_output()

    def _check_output(self) -> None:
        """One prediction on a blank image: the output must have a box + one score per class (as on devices)."""
        import numpy as np
        b = self._backend
        h, w = b._get_input_dims()
        out = b._session.run(None, {b._input_name: np.full((1, 3, h, w), 114 / 255.0, dtype=np.float32)})[0]
        if out.ndim != 3 or (4 + len(self.classes)) not in out.shape[1:]:
            raise RunnerError(f"The model's output {list(out.shape)} doesn't fit its {len(self.classes)} classes")

    @property
    def runtime(self) -> dict:
        import onnxruntime as ort
        import perceptra_inference
        return {
            "library": LIBRARY,
            "library_version": getattr(perceptra_inference, "__version__", ""),
            "onnxruntime": ort.__version__,
            "device": self.device,
            "providers": list(self._backend._session.get_providers()),
            **({"ir_version_lowered_from": self.ir_lowered_from} if self.ir_lowered_from else {}),
        }

    def predict(self, image_bytes: bytes, confidence: float = 0.25, iou: float = 0.45,
                max_detections: int = 100) -> List[dict]:
        """[{class_id, class_name, confidence, bbox: [x1, y1, x2, y2] normalised 0-1}]"""
        from perceptra_inference.utils.image_io import load_image
        image = load_image(image_bytes)
        preds = self._backend.predict(image, confidence_threshold=confidence, max_detections=max_detections,
                                      iou_threshold=iou)
        return [{
            "class_id": p.class_id,
            "class_name": p.class_label,
            "confidence": round(float(p.confidence), 4),
            "bbox": [round(float(v), 5) for v in p.bbox.as_list],
        } for p in preds]

    def close(self) -> None:
        self._backend.close()


# Lowest ONNX IR version each ai.onnx operator set needs (onnx.helper.VERSION_TABLE).
_MIN_IR_FOR_OPSET = [(8, 3), (9, 4), (10, 5), (11, 6), (13, 7), (18, 8), (20, 9), (22, 10), (23, 11),
                     (24, 12), (25, 13)]
_IR_REFUSED = re.compile(r"Unsupported model IR version: (\d+), max supported IR version: (\d+)")


def _varint(buf: bytes, i: int):
    value = shift = 0
    while True:
        byte = buf[i]
        i += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return value, i


def _encode_varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _top_level_fields(buf: bytes):
    """(field number, wire type, start, value start, end) of each ModelProto field."""
    i = 0
    while i < len(buf):
        start = i
        key, i = _varint(buf, i)
        field, wire = key >> 3, key & 7
        value_start = i
        if wire == 0:
            _, i = _varint(buf, i)
        elif wire == 2:
            n, i = _varint(buf, i)
            value_start = i
            i += n
        elif wire == 1:
            i += 8
        elif wire == 5:
            i += 4
        else:
            raise ValueError(f"unexpected protobuf wire type {wire}")
        yield field, wire, start, value_start, i


def _ai_onnx_opset(buf: bytes, opset_import: tuple) -> int:
    """The ai.onnx version of one OperatorSetIdProto (domain '' or 'ai.onnx')."""
    _, _, _, start, end = opset_import
    sub = buf[start:end]
    domain, version = "", 0
    for field, wire, _, vstart, vend in _top_level_fields(sub):
        if field == 1 and wire == 2:
            domain = sub[vstart:vend].decode("utf-8", "replace")
        elif field == 2 and wire == 0:
            version, _ = _varint(sub, vstart)
    return version if domain in ("", "ai.onnx") else 0


def _with_supported_ir(onnx_bytes: bytes, load_error: str):
    """
    When onnxruntime refuses a model only for its IR version: the same model
    with the IR version lowered to the newest the runtime reads, if the model's
    operator set allows it (exporters write the newest IR their onnx library
    knows, e.g. 13 for an opset-12 model that only needs 7). Else None.
    (new bytes, original IR version)
    """
    m = _IR_REFUSED.search(load_error)
    if not m:
        return None
    runtime_max = int(m.group(2))
    try:
        fields = list(_top_level_fields(onnx_bytes))
        ir = [f for f in fields if f[0] == 1 and f[1] == 0]
        opsets = [_ai_onnx_opset(onnx_bytes, f) for f in fields if f[0] == 8 and f[1] == 2]
    except (IndexError, ValueError):
        return None
    if len(ir) != 1 or not opsets:
        return None
    opset = max(opsets)
    needed = next((ir_v for max_opset, ir_v in _MIN_IR_FOR_OPSET if opset <= max_opset), None)
    if needed is None or needed > runtime_max:
        return None
    _, _, start, _, end = ir[0]
    original, _ = _varint(onnx_bytes, start + 1)
    return onnx_bytes[:start] + b"\x08" + _encode_varint(runtime_max) + onnx_bytes[end:], original


def options_of(job: dict) -> dict:
    """The prediction options of a job payload, with the defaults devices use."""
    opts = job.get("options") or {}
    return {
        "confidence": float(job.get("confidence_threshold", 0.25)),
        "iou": float(opts.get("iou_threshold", 0.45)),
        "max_detections": int(opts.get("max_detections", 100)),
    }


def describe_error(e: Exception) -> str:
    return f"{type(e).__name__}: {e}"[:500] if not isinstance(e, RunnerError) else str(e)[:500]


__all__ = ["Runner", "RunnerError", "sha256", "pick_device", "options_of", "describe_error", "LIBRARY"]
