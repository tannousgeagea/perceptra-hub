"""
The HTTP API (port 8080):

    POST /v1/infer/{model_id}   an image (multipart "file", or the raw bytes) → detections
    POST /v1/infer              the same, when the device runs exactly one model
    GET  /v1/models             what is served, which version, on which device
    GET  /v1/healthz            200 while the service runs
    POST /v1/reload             the edge agent's hand-over hook (MALUMETRIX_NOTIFY_URL):
                                {model_id, version_id, …}; answers once the version
                                serves, or 422 with the reason (the agent then rolls back)

Settings (environment):
    MALUMETRIX_DATA_DIR       the agent's volume, mounted read-only (/var/lib/malumetrix)
    MALUMETRIX_AGENT_URL      the agent's local API, for statistics and samples
                              (e.g. http://edge-agent:7070); empty: don't report
    INFER_DEVICE              auto (default), cuda or cpu
    INFER_SAMPLES             on (default) / off: offer frames to the agent's sampler
    INFER_API_KEY             if set, /v1/infer and /v1/models need "Authorization: Bearer <key>"

`malumetrix-infer run-job` runs one inference job of the platform instead and
exits: the platform starts it on a Kubernetes cluster or RunPod (job.py).
"""
import io
import logging
import os
import secrets
import time
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import __version__
from .reporting import Reporter, agent_objects
from .serving import ModelError, Models, pick_device

log = logging.getLogger("malumetrix_infer")
MAX_IMAGE_BYTES = 25 * 1024 * 1024


class ReloadIn(BaseModel):
    model_id: str = Field(..., max_length=128)
    version_id: str = Field(..., max_length=128)
    model_path: Optional[str] = None
    manifest_path: Optional[str] = None


def _on(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() not in ("0", "off", "false", "no", "")


def create_app(data_dir: Optional[str] = None, agent_url: Optional[str] = None, device: Optional[str] = None,
               api_key: Optional[str] = None, load_at_start: bool = True) -> FastAPI:
    data_dir = data_dir or os.getenv("MALUMETRIX_DATA_DIR", "/var/lib/malumetrix")
    agent_url = os.getenv("MALUMETRIX_AGENT_URL", "") if agent_url is None else agent_url
    api_key = os.getenv("INFER_API_KEY") or None if api_key is None else api_key

    app = FastAPI(title="Malumetrix edge inference", version=__version__)
    app.state.models = Models(Path(data_dir), pick_device((device or os.getenv("INFER_DEVICE", "auto")).lower()))
    app.state.reporter = Reporter(agent_url, samples=_on("INFER_SAMPLES", "on"))
    app.state.stats = {"inferences": 0, "errors": 0, "started_at": time.time()}

    def authorized(request: Request) -> None:
        if not api_key:
            return
        given = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        if not secrets.compare_digest(given, api_key):
            raise HTTPException(401, "Send Authorization: Bearer <INFER_API_KEY>")

    @app.on_event("startup")
    def _start() -> None:
        log.info("malumetrix edge inference %s: data %s, device %s, reporting to %s", __version__, data_dir,
                 app.state.models.device, agent_url or "nobody")
        if load_at_start:
            app.state.models.load_current()

    @app.get("/v1/healthz")
    def healthz():
        return {"status": "ok", "version": __version__, "device": app.state.models.device,
                "models": [{"model_id": s.model_id, "version_id": s.version_id} for s in app.state.models.all()]}

    @app.get("/v1/models", dependencies=[Depends(authorized)])
    def models():
        st = app.state.stats
        return {"device": app.state.models.device, "reporting": app.state.reporter.enabled,
                "inferences": st["inferences"], "errors": st["errors"], "reports_dropped": app.state.reporter.dropped,
                "models": [s.describe() for s in app.state.models.all()]}

    @app.post("/v1/reload")
    def reload(body: ReloadIn):
        # Called by the agent on the device's private network, like its own local API.
        try:
            served = app.state.models.load(body.model_id, body.version_id)
        except ModelError as e:
            log.error("%s: not serving %s: %s", body.model_id, body.version_id, e)
            raise HTTPException(422, str(e))
        return {"status": "serving", **served.describe()}

    async def _predict(request: Request, model_id: Optional[str], confidence: float, iou: float,
                       max_detections: int, camera: Optional[str]):
        from PIL import Image, UnidentifiedImageError
        import numpy as np

        served = app.state.models.get(model_id)
        if served is None:
            names = [s.model_id for s in app.state.models.all()]
            if model_id:
                raise HTTPException(404, f"Model {model_id} isn't served here (serving: {names or 'nothing yet'})")
            raise HTTPException(400 if names else 503,
                                f"This device serves {len(names)} models; use /v1/infer/<model_id> ({names})"
                                if names else "No model deployed to this device yet")

        if (request.headers.get("content-type") or "").startswith("multipart/form-data"):
            form = await request.form()
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(400, "Send the image as the multipart field 'file'")
            raw = await upload.read()
        else:
            raw = await request.body()
        if not raw:
            raise HTTPException(400, "Empty image")
        if len(raw) > MAX_IMAGE_BYTES:
            raise HTTPException(413, f"Image over {MAX_IMAGE_BYTES // 1024 // 1024} MB")
        def decode():
            try:
                pil = Image.open(io.BytesIO(raw))
                return (pil.format or "jpeg").lower(), np.array(pil.convert("RGB"))
            except UnidentifiedImageError:
                raise HTTPException(400, "Not an image this service can read (send JPEG, PNG, WebP or BMP)")
            except (OSError, ValueError) as e:
                raise HTTPException(400, f"The image couldn't be decoded: {e}")

        # Decoding and the forward pass block: keep them off the event loop
        fmt, image = await run_in_threadpool(decode)
        t0 = time.perf_counter()
        try:
            preds = await run_in_threadpool(served.backend.predict, image, confidence_threshold=confidence,
                                            max_detections=max_detections, iou_threshold=iou)
        except Exception as e:
            app.state.stats["errors"] += 1
            log.exception("inference failed (%s %s)", served.model_id, served.version_id)
            raise HTTPException(500, f"Inference failed: {e}")
        ms = (time.perf_counter() - t0) * 1000
        app.state.stats["inferences"] += 1

        objects = agent_objects(preds)
        sample_fmt = {"jpeg": "jpg", "png": "png", "webp": "webp"}.get(fmt)
        app.state.reporter.record(served.model_id, objects, camera=camera,
                                  image=raw if sample_fmt else None, fmt=sample_fmt or "jpg",
                                  size=(image.shape[1], image.shape[0]))
        return {
            "model_id": served.model_id, "version_id": served.version_id,
            "model_name": served.manifest.get("model_name"), "version_name": served.manifest.get("version_name"),
            "image": {"width": int(image.shape[1]), "height": int(image.shape[0])},
            "inference_time_ms": round(ms, 2),
            # Boxes are normalised to 0–1 (x_min, y_min, x_max, y_max)
            "predictions": [{"class_id": p.class_id, "class_name": p.class_label, "confidence": round(p.confidence, 4),
                             "bbox": p.bbox.model_dump()} for p in preds],
        }

    common = dict(
        confidence=Query(0.25, ge=0.0, le=1.0), iou=Query(0.45, gt=0.0, le=1.0),
        max_detections=Query(100, ge=1, le=1000), camera=Query(None, max_length=64),
    )

    @app.post("/v1/infer/{model_id}", dependencies=[Depends(authorized)])
    async def infer_model(model_id: str, request: Request, confidence: float = common["confidence"],
                          iou: float = common["iou"], max_detections: int = common["max_detections"],
                          camera: Optional[str] = common["camera"]):
        return await _predict(request, model_id, confidence, iou, max_detections, camera)

    @app.post("/v1/infer", dependencies=[Depends(authorized)])
    async def infer_only(request: Request, confidence: float = common["confidence"], iou: float = common["iou"],
                         max_detections: int = common["max_detections"], camera: Optional[str] = common["camera"]):
        return await _predict(request, None, confidence, iou, max_detections, camera)

    return app


def main() -> None:
    import sys
    # `malumetrix-infer run-job`: one inference job of the platform, then exit (job.py)
    if sys.argv[1:2] == ["run-job"]:
        from .job import main as run_job
        sys.exit(run_job())
    import uvicorn
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper(),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    host, _, port = os.getenv("INFER_LISTEN", "0.0.0.0:8080").rpartition(":")
    uvicorn.run(create_app(), host=host or "0.0.0.0", port=int(port), log_level="warning")


if __name__ == "__main__":
    main()
