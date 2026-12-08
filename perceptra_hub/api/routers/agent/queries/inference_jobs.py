"""
Agent-facing endpoints for inference jobs (inferences/jobs.py has the rules).

GET  /api/v1/agents/poll/inference-job                    → the next waiting job (now running on this agent), or empty
GET  /api/v1/agents/inference-jobs/{job_id}/images         → the next images to run, with download links
POST /api/v1/agents/inference-jobs/{job_id}/predictions    → a chunk of results (renews the claim)
POST /api/v1/agents/inference-jobs/{job_id}/complete       → done, or failed with the reason

Every call answers "cancelled": true once the job stopped being this agent's
(cancelled, or its claim lapsed and it went back to the queue): the agent drops it.
"""
import logging
from typing import List, Optional

from asgiref.sync import sync_to_async
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from api.routers.agent.utils import authenticate_agent_from_header
from compute.models import Agent, InferenceJob

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/agents")


class ModelPackage(BaseModel):
    format: str
    url: str
    sha256: str
    size_bytes: Optional[int] = None
    manifest: dict = {}


class InferenceJobPayload(BaseModel):
    job_id: Optional[str] = None
    purpose: Optional[str] = None
    model_version_id: Optional[str] = None
    project_id: Optional[str] = None
    total_images: int = 0
    confidence_threshold: float = 0.25
    options: dict = {}
    model: Optional[ModelPackage] = None


class ImageToRun(BaseModel):
    project_image_id: int
    url: str


class NextImages(BaseModel):
    images: List[ImageToRun] = []
    remaining: int = 0
    cancelled: bool = False


class ImageResult(BaseModel):
    project_image_id: int
    predictions: List[dict] = []
    error: Optional[str] = Field(None, max_length=2000)


class ResultsChunk(BaseModel):
    results: List[ImageResult] = Field(..., max_length=256)


class ChunkAck(BaseModel):
    done: int = 0
    total: int = 0
    cancelled: bool = False


class Completion(BaseModel):
    error: Optional[str] = Field(None, max_length=2000)
    runtime: dict = {}


def _base(request: Request) -> str:
    return str(request.base_url)


def _own_job(agent: Agent, job_id: str) -> Optional[InferenceJob]:
    """The job if it is running on this agent; None if it stopped being its own."""
    job = InferenceJob.objects.select_related("model_version", "project").filter(
        job_id=job_id, organization=agent.organization).first()
    if job is None:
        raise HTTPException(status_code=404, detail="Inference job not found")
    return job if job.status == "running" and job.agent_id == agent.id else None


@router.get("/poll/inference-job", response_model=InferenceJobPayload)
async def poll_for_inference_job(request: Request, agent: Agent = Depends(authenticate_agent_from_header)):
    """The oldest waiting job for this agent's organization, now claimed by it."""
    from inferences import jobs

    @sync_to_async
    def _poll():
        while True:
            job = jobs.claim_for_agent(agent)
            if job is None:
                return InferenceJobPayload()
            try:
                model = jobs.model_payload(job, _base(request))
            except Exception as e:
                # This version can't be run anywhere: fail the job, offer the next one
                jobs.finish(job, error=str(e))
                continue
            return InferenceJobPayload(
                job_id=job.job_id, purpose=job.purpose, model_version_id=str(job.model_version.version_id),
                project_id=str(job.project.project_id), total_images=job.total_images,
                confidence_threshold=job.confidence_threshold,
                options={k: v for k, v in (job.options or {}).items() if k != "progress_task_id"},
                model=ModelPackage(**model),
            )

    return await _poll()


@router.get("/inference-jobs/{job_id}/images", response_model=NextImages)
async def next_inference_images(job_id: str, request: Request, limit: int = Query(16, ge=1, le=64),
                                agent: Agent = Depends(authenticate_agent_from_header)):
    from inferences import jobs

    @sync_to_async
    def _next():
        job = _own_job(agent, job_id)
        if job is None:
            return NextImages(cancelled=True)
        images = jobs.next_images(job, limit, _base(request))
        return NextImages(images=[ImageToRun(**i) for i in images], remaining=len(jobs.remaining_ids(job)))

    return await _next()


@router.post("/inference-jobs/{job_id}/predictions", response_model=ChunkAck)
async def submit_inference_predictions(job_id: str, body: ResultsChunk,
                                       agent: Agent = Depends(authenticate_agent_from_header)):
    from inferences import jobs

    @sync_to_async
    def _record():
        job = _own_job(agent, job_id)
        if job is None:
            return ChunkAck(cancelled=True)
        done = jobs.record(job, [r.model_dump() for r in body.results])
        return ChunkAck(done=done, total=job.total_images)

    return await _record()


@router.post("/inference-jobs/{job_id}/complete")
async def complete_inference_job(job_id: str, body: Completion,
                                 agent: Agent = Depends(authenticate_agent_from_header)):
    from inferences import jobs

    @sync_to_async
    def _complete():
        job = _own_job(agent, job_id)
        if job is None:
            return {"status": "cancelled", "cancelled": True}
        job = jobs.finish(job, error=body.error or "", runtime={**body.runtime, "executor": "agent", "agent": agent.name})
        return {"status": job.status, "error": job.error_message or None}

    return await _complete()
