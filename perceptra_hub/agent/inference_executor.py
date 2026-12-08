"""
Runs the inference jobs the platform hands this agent (inferences/jobs.py on
the hub), with the same runtime as the devices (agent/batch_inference.py).

    poll → model package (cached by checksum) → images in chunks → predictions
    in chunks (each renews the claim) → complete

If the hub answers "cancelled" (someone cancelled it, or the claim lapsed and
the job went back to the queue), the job is dropped; nothing is lost, since the
predictions already sent stay and a retry skips those images.
"""
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import requests

from agent.batch_inference import Runner, describe_error, options_of, sha256

logger = logging.getLogger('agent.inference')

WORK_DIR = Path('/tmp/agent-work/inference')
MODELS_DIR = WORK_DIR / 'models'
DEVICE = os.getenv('INFERENCE_DEVICE', 'auto')
CHUNK = int(os.getenv('INFERENCE_CHUNK', '16'))
KEEP_MODELS = 5  # model files kept on disk, newest first


class InferenceJobExecutor:
    """Executes inference jobs dispatched from the platform."""

    def __init__(self, client):
        self.client = client
        self._loaded: Optional[Tuple[str, Runner]] = None  # (sha256, runner): back-to-back jobs of one version

    # ── The job ──────────────────────────────────────────────────────────────

    def execute(self, job: Dict[str, Any]) -> Tuple[bool, dict, Optional[str]]:
        """Run every image of the job. Returns (success, summary, error)."""
        job_id = job['job_id']
        logger.info("Inference job %s: %s, %d images", job_id, job.get('purpose'), job.get('total_images', 0))
        try:
            runner = self._runner(job['model'])
        except Exception as e:
            error = f"The model couldn't be loaded: {describe_error(e)}"
            logger.error("Inference job %s: %s", job_id, error)
            self._complete(job_id, error=error)
            return False, {}, error

        opts = options_of(job)
        done = 0
        try:
            while True:
                nxt = self._get(f'/api/v1/agents/inference-jobs/{job_id}/images', params={'limit': CHUNK})
                if nxt.get('cancelled'):
                    logger.info("Inference job %s is no longer ours; dropped", job_id)
                    return False, {'done': done}, 'cancelled'
                images = nxt.get('images') or []
                if not images:
                    break
                results = [self._one(img, runner, opts) for img in images]
                ack = self._post(f'/api/v1/agents/inference-jobs/{job_id}/predictions', {'results': results})
                if ack.get('cancelled'):
                    logger.info("Inference job %s is no longer ours; dropped", job_id)
                    return False, {'done': done}, 'cancelled'
                done = ack.get('done', done)
                logger.info("Inference job %s: %s/%s images", job_id, done, ack.get('total'))
            out = self._complete(job_id, runtime=runner.runtime)
            ok = out.get('status') == 'completed'
            return ok, {'done': done, 'status': out.get('status')}, out.get('error')
        except Exception as e:
            error = describe_error(e)
            logger.error("Inference job %s failed: %s", job_id, error, exc_info=True)
            self._complete(job_id, error=error)
            return False, {'done': done}, error

    def _one(self, img: dict, runner: Runner, opts: dict) -> dict:
        pid = img['project_image_id']
        try:
            resp = requests.get(img['url'], timeout=60)
            resp.raise_for_status()
            return {'project_image_id': pid, 'predictions': runner.predict(resp.content, **opts)}
        except Exception as e:
            logger.warning("Image %s: %s", pid, e)
            return {'project_image_id': pid, 'error': describe_error(e)}

    # ── The model (downloaded once per checksum) ─────────────────────────────

    def _runner(self, model: dict) -> Runner:
        digest = model['sha256']
        if self._loaded and self._loaded[0] == digest:
            return self._loaded[1]
        data = self._model_bytes(model['url'], digest)
        runner = Runner(data, model.get('manifest') or {}, device=DEVICE, expected_sha256=digest)
        if self._loaded:
            self._loaded[1].close()
        self._loaded = (digest, runner)
        logger.info("Loaded %s %s on %s", (model.get('manifest') or {}).get('model_name'),
                    (model.get('manifest') or {}).get('version_name'), runner.device)
        return runner

    def _model_bytes(self, url: str, digest: str) -> bytes:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        path = MODELS_DIR / f'{digest}.onnx'
        if path.exists():
            data = path.read_bytes()
            if sha256(data) == digest:
                path.touch()
                return data
            path.unlink(missing_ok=True)
        logger.info("Downloading the model…")
        fd, tmp = tempfile.mkstemp(dir=MODELS_DIR, suffix='.part')
        try:
            with os.fdopen(fd, 'wb') as f, requests.get(url, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
            data = Path(tmp).read_bytes()
            if sha256(data) != digest:
                raise RuntimeError("The downloaded model doesn't match its checksum")
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)
        self._prune()
        return data

    def _prune(self) -> None:
        files = sorted(MODELS_DIR.glob('*.onnx'), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[KEEP_MODELS:]:
            old.unlink(missing_ok=True)

    # ── The hub ──────────────────────────────────────────────────────────────

    def _get(self, path: str, params: Optional[dict] = None) -> dict:
        resp = requests.get(f"{self.client.api_url}{path}", headers=self.client.headers, params=params, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def _post(self, path: str, body: dict) -> dict:
        resp = requests.post(f"{self.client.api_url}{path}", headers=self.client.headers, json=body, timeout=60)
        resp.raise_for_status()
        return resp.json()

    def _complete(self, job_id: str, error: str = '', runtime: Optional[dict] = None) -> dict:
        try:
            return self._post(f'/api/v1/agents/inference-jobs/{job_id}/complete',
                              {'error': error or None, 'runtime': runtime or {}})
        except Exception as e:
            # The claim lapses and the hub requeues the job: nothing else to do here
            logger.error("Could not report the end of inference job %s: %s", job_id, e)
            return {}
