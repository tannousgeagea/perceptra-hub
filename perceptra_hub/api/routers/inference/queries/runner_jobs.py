"""
Endpoints for the runners the hub starts on a cluster or RunPod (compute/runners.py),
one job each. A runner authenticates with the key it was started with
("Authorization: Bearer <MALUMETRIX_JOB_KEY>"), valid for its job only; the
steps are the agents' (api/routers/agent/queries/inference_jobs.py).

POST /api/v1/runners/inference-jobs/{job_id}/claim        → the job (model package, options), now running here
GET  /api/v1/runners/inference-jobs/{job_id}/images       → the next images to run, with download links
POST /api/v1/runners/inference-jobs/{job_id}/predictions  → a chunk of results (renews the claim)
POST /api/v1/runners/inference-jobs/{job_id}/complete     → done, or failed with the reason

Once the job stops being the runner's (cancelled, or its claim lapsed and a new
runner was started), the answers say "cancelled": true and the runner exits.
"""
import logging
import secrets

from asgiref.sync import sync_to_async
from fastapi import APIRouter, Depends, Header, HTTPException, Path, Query, Request

from compute import runners
from api.routers.agent.queries.inference_jobs import (
    ChunkAck, Completion, ImageToRun, InferenceJobPayload, ModelPackage, NextImages, ResultsChunk,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/runners/inference-jobs")


async def authenticate_inference_runner(job_id: str = Path(..., max_length=255),
                                        authorization: str = Header("")) -> str:
    """The runner's one-job key, once it matches the job's (401 otherwise)."""
    from compute.models import InferenceJob

    key =authorization.removeprefix("Bearer ").strip() if authorization.startswith("Bearer ") else ""
    if not key:
        raise HTTPException(401, "Send Authorization: Bearer <the job's key>")

    @sync_to_async
    def _hash():
        return InferenceJob.objects.filter(job_id=job_id).values_list("runner_key_hash", flat=True).first()

    stored = await _hash()
    if not stored or not secrets.compare_digest(stored, runners.key_hash(key)):
        raise HTTPException(401, "Not a key for this job")
    return key


def _base(request: Request) -> str:
    return str(request.base_url)


@router.post("/{job_id}/claim", response_model=InferenceJobPayload)
async def claim_inference_job(job_id: str, request: Request, key: str = Depends(authenticate_inference_runner)):
    from inferences import jobs

    @sync_to_async
    def _claim():
        job, why = jobs.claim_for_runner(job_id, key)
        if job is None:
            raise HTTPException(409 if why == "taken" else 401,
                                "The job isn't waiting for a runner any more" if why == "taken" else "Not a key for this job")
        try:
            model = jobs.model_payload(job, _base(request), runners.platform_url(job))
        except Exception as e:
            # The version can't be run anywhere: nothing for this runner to do
            jobs.finish(job, error=str(e))
            raise HTTPException(409, f"The job can't run: {e}")
        return InferenceJobPayload(
            job_id=job.job_id, purpose=job.purpose, model_version_id=str(job.model_version.version_id),
            project_id=str(job.project.project_id), total_images=job.total_images,
            confidence_threshold=job.confidence_threshold,
            options={k: v for k, v in (job.options or {}).items() if k != "progress_task_id"},
            model=ModelPackage(**model),
        )

    return await _claim()


@router.get("/{job_id}/images", response_model=NextImages)
async def next_runner_images(job_id: str, request: Request, limit: int = Query(16, ge=1, le=64),
                             key: str = Depends(authenticate_inference_runner)):
    from inferences import jobs

    @sync_to_async
    def _next():
        job = jobs.runner_job(job_id, key)
        if job is None:
            return NextImages(cancelled=True)
        images = jobs.next_images(job, limit, _base(request), runners.platform_url(job))
        return NextImages(images=[ImageToRun(**i) for i in images], remaining=len(jobs.remaining_ids(job)))

    return await _next()


@router.post("/{job_id}/predictions", response_model=ChunkAck)
async def submit_runner_predictions(job_id: str, body: ResultsChunk, key: str = Depends(authenticate_inference_runner)):
    from inferences import jobs

    @sync_to_async
    def _record():
        job = jobs.runner_job(job_id, key)
        if job is None:
            return ChunkAck(cancelled=True)
        done = jobs.record(job, [r.model_dump() for r in body.results])
        return ChunkAck(done=done, total=job.total_images)

    return await _record()


@router.post("/{job_id}/complete")
async def complete_runner_job(job_id: str, body: Completion, key: str = Depends(authenticate_inference_runner)):
    from inferences import jobs

    @sync_to_async
    def _complete():
        job = jobs.runner_job(job_id, key)
        if job is None:
            return {"status": "cancelled", "cancelled": True}
        where = job.provider.provider_type if job.provider else "runner"
        job = jobs.finish(job, error=body.error or "",
                          runtime={**body.runtime, "executor": where, "runner": job.external_id})
        return {"status": job.status, "error": job.error_message or None}

    return await _complete()
