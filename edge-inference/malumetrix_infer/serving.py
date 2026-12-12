"""
The models this service serves, read from the edge agent's volume:

    <data_dir>/models/<model_id>/current.json      which version is current (written by the agent)
    <data_dir>/models/<model_id>/<version_id>/model.onnx
    <data_dir>/models/<model_id>/<version_id>/manifest.json   classes, task, input_size, …

A new version is loaded next to the one being served, checked with one
prediction, and only then swapped in. If anything fails, the old version keeps
serving and the error goes back to the agent, which rolls the device back.
"""
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

log = logging.getLogger("malumetrix_infer")

SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
DETECTION_TASKS = {"object-detection", "object detection", "detection", "detect"}


class ModelError(Exception):
    """The model can't be served; the message says why (it reaches the Fleet page)."""


def pick_device(wanted: str) -> str:
    """'cuda' or 'cpu'. 'auto' uses the GPU when this image's ONNX Runtime can."""
    import onnxruntime as ort
    if wanted == "cpu":
        return "cpu"
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()  # the CUDA/cuDNN libraries from the nvidia-* wheels
        except Exception as e:
            log.warning("could not preload CUDA libraries: %s", e)
    has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
    if wanted == "cuda" and not has_cuda:
        log.warning("INFER_DEVICE=cuda but this ONNX Runtime has no CUDA support; using the CPU")
    return "cuda" if has_cuda else "cpu"


@dataclass
class Served:
    model_id: str
    version_id: str
    manifest: dict
    backend: object
    providers: List[str]
    input_hw: tuple
    loaded_at: float = field(default_factory=time.time)

    @property
    def classes(self) -> List[str]:
        return list(self.manifest.get("classes") or [])

    def describe(self) -> dict:
        m = self.manifest
        return {"model_id": self.model_id, "version_id": self.version_id, "model_name": m.get("model_name"),
                "version_name": m.get("version_name"), "task": m.get("task"), "classes": self.classes,
                "input_size": list(self.input_hw), "providers": self.providers,
                "loaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.loaded_at))}


def _check_manifest(manifest: dict, model_file: Path) -> None:
    task = str(manifest.get("task") or "object-detection").strip().lower()
    if task not in DETECTION_TASKS:
        raise ModelError(f"This inference service runs object detection models; this one is '{manifest.get('task')}'")
    fmt = manifest.get("format") or model_file.suffix.lstrip(".")
    if fmt != "onnx" or model_file.suffix != ".onnx":
        raise ModelError(f"This inference service runs ONNX models; this version is '{fmt}'. "
                         "Set MALUMETRIX_ACCEPTS=onnx on the edge agent so the platform sends ONNX.")
    if not manifest.get("classes"):
        raise ModelError("The model's manifest has no class names")


def _self_test(backend, n_classes: int) -> tuple:
    """One prediction on a blank image; the output must have a box + score column per class."""
    # The backend has no public accessor for these; they're stable in the pinned perceptra-inference.
    h, w = backend._get_input_dims()
    blob = np.full((1, 3, h, w), 114 / 255.0, dtype=np.float32)
    out = backend._session.run(None, {backend._input_name: blob})[0]
    if out.ndim != 3 or (4 + n_classes) not in out.shape[1:]:
        raise ModelError(f"The model's output {list(out.shape)} doesn't fit {n_classes} classes "
                         f"(expected a dimension of {4 + n_classes}: 4 box values + one score per class)")
    return h, w


class Models:
    def __init__(self, data_dir: Path, device: str):
        self.root = Path(data_dir) / "models"
        self.device = device
        self._served: Dict[str, Served] = {}
        self._lock = threading.Lock()
        self._loading = threading.Lock()  # one load at a time: models can be large

    def get(self, model_id: Optional[str]) -> Optional[Served]:
        with self._lock:
            if model_id:
                return self._served.get(model_id)
            return next(iter(self._served.values())) if len(self._served) == 1 else None

    def all(self) -> List[Served]:
        with self._lock:
            return list(self._served.values())

    def load(self, model_id: str, version_id: str) -> Served:
        """Load and check a version, then serve it in place of the model's current one."""
        if not SAFE_ID.match(model_id or "") or not SAFE_ID.match(version_id or ""):
            raise ModelError("Bad model or version id")
        current = self.get(model_id)
        if current and current.version_id == version_id:
            return current
        vdir = self.root / model_id / version_id
        model_file, manifest_file = vdir / "model.onnx", vdir / "manifest.json"
        try:
            manifest = json.loads(manifest_file.read_text())
        except FileNotFoundError:
            raise ModelError(f"No manifest at {manifest_file}; is the agent's volume mounted here?")
        except ValueError as e:
            raise ModelError(f"Unreadable manifest: {e}")
        if not model_file.exists():
            others = sorted(p.name for p in vdir.glob("model.*"))
            raise ModelError(f"No model.onnx for this version (found {others or 'nothing'})")
        _check_manifest(manifest, model_file)

        from perceptra_inference.exceptions import ModelLoadError
        from .onnx_ir import load_backend
        with self._loading:
            t0 = time.perf_counter()
            try:
                # Retried with a lowered IR version when this ONNX Runtime refuses only that
                backend, lowered_from = load_backend(model_file.read_bytes(), manifest["classes"], self.device)
                if lowered_from:
                    log.info("%s: model IR version %s lowered for this ONNX Runtime", version_id, lowered_from)
                input_hw = _self_test(backend, len(manifest["classes"]))
            except ModelLoadError as e:
                raise ModelError(str(e))
            except ModelError:
                raise
            except Exception as e:
                raise ModelError(f"The model failed its test prediction: {e}")
            providers = list(backend._session.get_providers())
            served = Served(model_id, version_id, manifest, backend, providers, input_hw)
            with self._lock:
                # The old version isn't closed: a prediction may still be running on it.
                # It's freed once the last one finishes.
                self._served[model_id] = served
            log.info("%s: serving %s (%s, %s, %dx%d) in %.1fs", manifest.get("model_name") or model_id, version_id,
                     manifest.get("version_name") or "", providers[0], input_hw[1], input_hw[0], time.perf_counter() - t0)
            return served

    def load_current(self) -> None:
        """At start: serve whatever the agent marked current. A model that fails is skipped (and logged)."""
        for pointer in sorted(self.root.glob("*/current.json")):
            try:
                info = json.loads(pointer.read_text())
                self.load(info["model_id"], info["version_id"])
            except Exception as e:
                log.error("not serving %s: %s", pointer.parent.name, e)
