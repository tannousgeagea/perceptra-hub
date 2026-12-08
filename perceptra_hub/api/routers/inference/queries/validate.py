# api/validation.py
"""
POST /api/v1/validate-model/{model_version_id}

Runs the version on its dataset version's validation images as an inference
job on the organization's compute (inferences/jobs.py); when the job completes,
its predictions are stored per image (PredictionImageResult) for the evaluation
dashboards. Returns at once; progress is reported under X-Request-ID
(/api/v1/progress/{task_id}).
"""
import uuid
from fastapi import Header
from fastapi import APIRouter, Depends, HTTPException
from api.dependencies import RequestContext, get_request_context
from inferences import jobs
from ml_models.models import ModelVersion
from projects.dependencies import require_project_permission
from projects.models import VersionImage
from inferences.models import PredictionImageResult
from typing_extensions import Annotated
from typing import Optional
from common_utils.progress.core import track_progress

router = APIRouter()


@router.post("/validate-model/{model_version_id}")
def validate_model(
    model_version_id: int,
    x_request_id: Annotated[Optional[str], Header()] = None,
    ctx: RequestContext = Depends(get_request_context),
    ):
    task_id = x_request_id if x_request_id else str(uuid.uuid4())
    track_progress(task_id=task_id, percentage=0, message="Initiating Validation ...", status="pending")
    try:
        try:
            model_version = ModelVersion.objects.select_related("model__project", "model__organization").get(
                id=model_version_id, model__organization=ctx.organization
            )
        except ModelVersion.DoesNotExist:
            track_progress(task_id=task_id, percentage=0, message=f"Failed: Model Version not Found", status="failed")
            raise HTTPException(status_code=404, detail="Model version not found")
        # Validation runs the model and stores its predictions: project editor+.
        try:
            require_project_permission(ctx, model_version.model.project, "edit", "Validating a model")
        except HTTPException:
            track_progress(task_id=task_id, percentage=0, message="Failed: not allowed", status="failed")
            raise

        version = model_version.dataset_version
        # The dataset version's val split (as the champion/challenger comparison uses)
        version_images = VersionImage.objects.filter(version=version, split__in=["val", "valid"])

        # Images already validated keep their results
        done = set(PredictionImageResult.objects.filter(model_version=model_version, dataset_version=version)
                   .values_list("image_id", flat=True))
        todo = [vi.project_image for vi in version_images.select_related("project_image")
                if vi.project_image.image_id not in done]

        # Boxes down to 0.01 are kept so the dashboards can vary the threshold
        track_progress(task_id=task_id, percentage=0, message="Queued", status="pending")
        try:
            job = jobs.submit(model_version, todo, "validate", user=ctx.user, confidence=0.01,
                              progress_task_id=task_id)
        except (jobs.NotRunnable, jobs.NoCompute) as e:
            track_progress(task_id=task_id, percentage=0, message=f"Failed: {e}", status="failed")
            raise HTTPException(status_code=409, detail=str(e))

        return {
            "message": f"Validation queued for model version {model_version_id}",
            "job_id": job.job_id,
            "task_id": task_id,
            "total_images": version_images.count(),
            "queued_images": len(todo),
        }

    except HTTPException:
        raise
    except Exception as e:
        track_progress(task_id=task_id, message=f"Internal Server Error: {e}", status="failed")
        raise HTTPException(
            status_code=500,
            detail=f"{e}"
        )
