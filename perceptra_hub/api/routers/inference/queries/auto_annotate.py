"""
Trigger model-based auto-annotation for a set of project images.

POST /api/v1/projects/{project_id}/auto-annotate
"""

import uuid
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel, Field

from api.dependencies import RequestContext, get_request_context
from projects.dependencies import require_project_permission
from common_utils.progress.core import track_progress
from inferences import jobs
from ml_models.models import ModelVersion
from projects.models import Project, ProjectImage

router = APIRouter()


class AutoAnnotateRequest(BaseModel):
    model_version_id: str
    image_ids: list[int] = Field(..., min_length=1, max_length=5000)
    confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)


class AutoAnnotateResponse(BaseModel):
    task_id: str
    status: str
    queued_images: int
    job_id: Optional[str] = None


@router.post(
    "/projects/{project_id}/auto-annotate",
    response_model=AutoAnnotateResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def trigger_auto_annotation(
    project_id: int,
    body: AutoAnnotateRequest,
    x_request_id: Annotated[Optional[str], Header()] = None,
    ctx: RequestContext = Depends(get_request_context),
):
    """
    Queue model inference on the given images and persist predictions as annotations.

    Runs as an inference job on the organization's compute (inferences/jobs.py);
    the predictions become annotations when it completes.
    Use X-Request-ID as the task_id to poll progress via /api/v1/progress/{task_id}.
    Needs the editor role in the project (or org admin).
    """
    try:
        project = Project.objects.get(id=project_id, organization=ctx.organization, is_deleted=False)
    except Project.DoesNotExist:
        raise HTTPException(status_code=404, detail="Project not found")
    require_project_permission(ctx, project, "edit", "Auto-annotating")

    try:
        ModelVersion.objects.get(version_id=body.model_version_id, model__organization=ctx.organization)
    except ModelVersion.DoesNotExist:
        raise HTTPException(status_code=404, detail="Model version not found")

    model_version = ModelVersion.objects.select_related("model__organization", "model__project", "storage_profile") \
        .get(version_id=body.model_version_id, model__organization=ctx.organization)
    project_images = list(ProjectImage.objects.filter(project=project, image_id__in=body.image_ids, is_active=True)
                          .values_list("id", flat=True))
    if not project_images:
        raise HTTPException(status_code=400, detail="None of these images are in the project")

    task_id = x_request_id or str(uuid.uuid4())
    track_progress(task_id=task_id, percentage=0, message="Queued", status="pending")

    # An inference job: runs on the organization's compute (agent or platform workers)
    try:
        job = jobs.submit(model_version, project_images, "auto_annotate", user=ctx.user,
                          confidence=body.confidence_threshold, progress_task_id=task_id)
    except (jobs.NotRunnable, jobs.NoCompute) as e:
        track_progress(task_id=task_id, percentage=0, message=f"Failed: {e}", status="failed")
        raise HTTPException(status_code=409, detail=str(e))

    return AutoAnnotateResponse(
        task_id=task_id,
        status="queued",
        queued_images=len(project_images),
        job_id=job.job_id,
    )
