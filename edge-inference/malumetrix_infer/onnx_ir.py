"""
When ONNX Runtime refuses a model only for its IR version: the same model with
the IR version lowered to the newest the runtime reads, if the model's operator
set allows it. Exporters write the newest IR their onnx library knows (e.g. 13
or 14 for an opset-12/18 model that only needs 7/8), which older runtimes refuse
although they can run every operator in it.

The same logic as the hub's agent/batch_inference.py (kept in step with it), on
the raw protobuf so no onnx package is needed.
"""
import re
from typing import Optional, Tuple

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


def with_supported_ir(onnx_bytes: bytes, load_error: str) -> Optional[Tuple[bytes, int]]:
    """(new bytes, original IR version), or None when lowering can't help."""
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
    needed = next((ir_v for max_opset, ir_v in _MIN_IR_FOR_OPSET if max(opsets) <= max_opset), None)
    if needed is None or needed > runtime_max:
        return None
    _, _, start, _, end = ir[0]
    original, _ = _varint(onnx_bytes, start + 1)
    return onnx_bytes[:start] + b"\x08" + _encode_varint(runtime_max) + onnx_bytes[end:], original


def load_backend(onnx_bytes: bytes, classes, device: str):
    """
    A loaded YOLOOnnxBackend, retried once with a lowered IR version when the
    runtime refuses only that. Returns (backend, original IR version or None).
    Raises perceptra_inference's ModelLoadError when it can't be loaded.
    """
    from perceptra_inference.backends.onnx_yolo import YOLOOnnxBackend
    from perceptra_inference.exceptions import ModelLoadError

    backend = YOLOOnnxBackend(onnx_bytes, classes, device=device)
    try:
        backend.load()
        return backend, None
    except ModelLoadError as e:
        lowered = with_supported_ir(onnx_bytes, str(e))
        if lowered is None:
            raise
    backend = YOLOOnnxBackend(lowered[0], classes, device=device)
    backend.load()
    return backend, lowered[1]
