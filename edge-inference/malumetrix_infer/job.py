"""
`malumetrix-infer run-job`: runs one inference job of the platform, then exits.

The platform starts this on a Kubernetes cluster or RunPod (the hub's
compute/runners.py) with:

    MALUMETRIX_URL       the platform's address
    MALUMETRIX_JOB_ID    the job
    MALUMETRIX_JOB_KEY   a key valid for this job only
    INFER_DEVICE         auto (default), cuda or cpu

    claim → model (checksum checked) → images in chunks → predictions in chunks → complete

The predictions are made like the platform's own workers and agents do (the
same library, letterbox and decoding), so scores are comparable wherever a job
ran. Exit code 0: the job is done, or it stopped being this runner's (cancelled,
or handed to another runner); 1: it failed (the platform has the reason);
2: the settings or the key are wrong.
"""
import hashlib
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Optional

from . import __version__

log = logging.getLogger("malumetrix_infer.job")
CHUNK = int(os.getenv("INFER_CHUNK", "16"))
LIBRARY = "perceptra-inference"


class Stopped(Exception):
    """The job isn't this runner's any more."""


class Hub:
    def __init__(self, url: str, job_id: str, key: str):
        self.base = f"{url.rstrip('/')}/api/v1/runners/inference-jobs/{job_id}"
        self.headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                        "User-Agent": f"malumetrix-infer/{__version__}"}

    def call(self, method: str, path: str, body: Optional[dict] = None, tries: int = 4) -> dict:
        """JSON in and out; network errors and 5xx are retried (the platform may be restarting)."""
        data = json.dumps(body).encode() if body is not None else None
        for attempt in range(tries):
            req = urllib.request.Request(self.base + path, data=data, method=method, headers=self.headers)
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return json.loads(resp.read() or b"{}")
            except urllib.error.HTTPError as e:
                detail = _detail(e)
                if e.code < 500 or attempt == tries - 1:
                    raise HubError(e.code, detail)
                log.warning("%s %s: %s %s; retrying", method, path, e.code, detail)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == tries - 1:
                    raise HubError(0, f"can't reach the platform: {e}")
                log.warning("%s %s: %s; retrying", method, path, e)
            time.sleep(2 ** attempt * 2)
        raise HubError(0, "unreachable")


class HubError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(f"{status or 'no answer'}: {detail}")
        self.status, self.detail = status, detail


def _detail(e: urllib.error.HTTPError) -> str:
    try:
        return json.loads(e.read()).get("detail") or e.reason
    except Exception:
        return str(e.reason)


def _download(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": f"malumetrix-infer/{__version__}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _describe(e: Exception) -> str:
    return f"{type(e).__name__}: {e}"[:500]


class Model:
    """The job's model, loaded and checked like a device loads one."""

    def __init__(self, package: dict, device: str):
        from .onnx_ir import load_backend
        from .serving import _self_test

        data = _download(package["url"], timeout=600)
        if package.get("sha256") and hashlib.sha256(data).hexdigest() != package["sha256"]:
            raise RuntimeError("The downloaded model doesn't match its checksum")
        manifest = package.get("manifest") or {}
        self.classes = list(manifest.get("classes") or [])
        if not self.classes:
            raise RuntimeError("The model's manifest has no class names")
        self.device = device
        self.backend, self.ir_lowered_from = load_backend(data, self.classes, device)
        _self_test(self.backend, len(self.classes))

    def predict(self, image_bytes: bytes, confidence: float, iou: float, max_detections: int) -> list:
        """[{class_id, class_name, confidence, bbox: [x1, y1, x2, y2] normalised 0-1}], as the platform's workers"""
        from perceptra_inference.utils.image_io import load_image
        preds = self.backend.predict(load_image(image_bytes), confidence_threshold=confidence,
                                     max_detections=max_detections, iou_threshold=iou)
        return [{"class_id": p.class_id, "class_name": p.class_label, "confidence": round(float(p.confidence), 4),
                 "bbox": [round(float(v), 5) for v in p.bbox.as_list]} for p in preds]

    @property
    def runtime(self) -> dict:
        import onnxruntime as ort
        import perceptra_inference
        return {
            "library": LIBRARY,
            "library_version": getattr(perceptra_inference, "__version__", ""),
            "onnxruntime": ort.__version__,
            "device": self.device,
            "providers": list(self.backend._session.get_providers()),
            "image": f"malumetrix-edge-inference {__version__}",
            **({"ir_version_lowered_from": self.ir_lowered_from} if self.ir_lowered_from else {}),
        }


def run(hub: Hub, device: str) -> int:
    try:
        job = hub.call("POST", "/claim", {})
    except HubError as e:
        if e.status == 409:
            log.info("nothing to do: %s", e.detail)
            return 0
        log.error("couldn't take the job: %s", e)
        return 2 if e.status in (401, 404) else 1
    log.info("job %s: %s, %s images", job.get("job_id"), job.get("purpose"), job.get("total_images"))

    try:
        model = Model(job["model"], device)
    except Exception as e:
        error = f"The model couldn't be loaded: {_describe(e)}"
        log.error(error)
        _complete(hub, error=error)
        return 1
    log.info("model %s %s on %s", (job["model"].get("manifest") or {}).get("model_name"),
             (job["model"].get("manifest") or {}).get("version_name"), model.runtime["providers"][0])

    opts = job.get("options") or {}
    confidence = float(job.get("confidence_threshold", 0.25))
    iou, max_det = float(opts.get("iou_threshold", 0.45)), int(opts.get("max_detections", 100))
    try:
        while True:
            nxt = hub.call("GET", f"/images?limit={CHUNK}")
            if nxt.get("cancelled"):
                raise Stopped()
            images = nxt.get("images") or []
            if not images:
                break
            results = []
            for img in images:
                pid = img["project_image_id"]
                try:
                    results.append({"project_image_id": pid,
                                    "predictions": model.predict(_download(img["url"], 60), confidence, iou, max_det)})
                except Exception as e:
                    log.warning("image %s: %s", pid, e)
                    results.append({"project_image_id": pid, "error": _describe(e)})
            ack = hub.call("POST", "/predictions", {"results": results})
            if ack.get("cancelled"):
                raise Stopped()
            log.info("%s/%s images", ack.get("done"), ack.get("total"))
        out = _complete(hub, runtime=model.runtime)
    except Stopped:
        log.info("the job is no longer this runner's (cancelled, or handed to another runner)")
        return 0
    except Exception as e:
        log.exception("the job failed")
        _complete(hub, error=_describe(e))
        return 1
    log.info("job %s%s", out.get("status"), f": {out.get('error')}" if out.get("error") else "")
    return 0 if out.get("status") in ("completed", "cancelled") else 1


def _complete(hub: Hub, error: str = "", runtime: Optional[dict] = None) -> dict:
    try:
        return hub.call("POST", "/complete", {"error": error or None, "runtime": runtime or {}})
    except HubError as e:
        # The claim lapses and the platform hands the job on: nothing else to do here
        log.error("couldn't report the end of the job: %s", e)
        return {}


def main() -> int:
    from .serving import pick_device

    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper(),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    url, job_id, key = (os.getenv(n, "").strip() for n in ("MALUMETRIX_URL", "MALUMETRIX_JOB_ID", "MALUMETRIX_JOB_KEY"))
    missing = [n for n, v in (("MALUMETRIX_URL", url), ("MALUMETRIX_JOB_ID", job_id), ("MALUMETRIX_JOB_KEY", key)) if not v]
    if missing:
        log.error("set %s", ", ".join(missing))
        return 2
    device = pick_device(os.getenv("INFER_DEVICE", "auto").lower())
    log.info("malumetrix-infer %s: job %s from %s on %s", __version__, job_id, url, device)
    return run(Hub(url, job_id, key), device)


if __name__ == "__main__":
    sys.exit(main())
