"""
Tells the edge agent what the models predicted, so Fleet shows field
statistics (counts, confidence, class mix) and the drift alerts work, and
offers frames to the agent's sampler (the platform's sampling policy decides).

Everything runs in one background thread off a bounded queue: a slow or absent
agent never slows predictions down; when the queue is full, reports are dropped.
"""
import base64
import json
import logging
import queue
import threading
import time
import urllib.request
from collections import defaultdict
from typing import List, Optional

log = logging.getLogger("malumetrix_infer")

FLUSH_S = 2.0          # predictions are sent in batches, at most this late
MAX_BATCH = 200


def agent_objects(predictions) -> List[dict]:
    """Our predictions in the agent's shape: class, confidence, bbox_xyxyn."""
    return [{"class": p.class_label, "confidence": round(float(p.confidence), 4),
             "bbox_xyxyn": [round(v, 4) for v in p.bbox.as_list]} for p in predictions]


class Reporter:
    def __init__(self, agent_url: Optional[str], samples: bool = True):
        self.url = (agent_url or "").rstrip("/")
        self.samples = samples
        self._q: "queue.Queue" = queue.Queue(maxsize=2000)
        self.dropped = 0
        self._warned_at = 0.0
        if self.url:
            threading.Thread(target=self._loop, name="malumetrix-reporter", daemon=True).start()

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    def record(self, model_id: str, objects: List[dict], camera: Optional[str] = None,
               image: Optional[bytes] = None, fmt: str = "jpg", size: Optional[tuple] = None) -> None:
        if not self.url:
            return
        try:
            self._q.put_nowait((model_id, camera, objects, image if self.samples else None, fmt, size))
        except queue.Full:
            self.dropped += 1

    # ── the thread ──
    def _post(self, path: str, body: dict, timeout: float = 5.0) -> Optional[dict]:
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read() or b"{}")
        except Exception as e:
            if time.monotonic() - self._warned_at > 300:  # at most one warning every 5 minutes
                self._warned_at = time.monotonic()
                log.warning("edge agent at %s not reachable (%s); predictions aren't reported meanwhile", self.url, e)
            return None

    def _loop(self) -> None:
        pending = defaultdict(list)   # (model_id, camera) -> [objects per inference]
        last_flush = time.monotonic()
        while True:
            try:
                item = self._q.get(timeout=FLUSH_S)
            except queue.Empty:
                item = None
            if item:
                model_id, camera, objects, image, fmt, size = item
                pending[(model_id, camera)].append(objects)
                if image is not None:
                    self._offer(model_id, camera, objects, image, fmt, size)
            due = time.monotonic() - last_flush >= FLUSH_S
            if pending and (due or any(len(v) >= MAX_BATCH for v in pending.values())):
                for (model_id, camera), batch in pending.items():
                    body = {"model_id": model_id, "batch": batch}
                    if camera:
                        body["camera"] = camera
                    self._post("/v1/predictions", body)
                pending.clear()
                last_flush = time.monotonic()
            elif not pending:
                last_flush = time.monotonic()

    def _offer(self, model_id, camera, objects, image, fmt, size) -> None:
        keep = (self._post("/v1/samples/check", {"model_id": model_id, "predictions": objects}) or {}).get("keep")
        if not keep:
            return
        body = {"model_id": model_id, "image_base64": base64.b64encode(image).decode(), "predictions": objects,
                "format": fmt}
        if camera:
            body["camera"] = camera
        if size:
            body["width"], body["height"] = size
        self._post("/v1/samples", body, timeout=15.0)
