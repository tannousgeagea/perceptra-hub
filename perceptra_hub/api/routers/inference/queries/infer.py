
import os
from fastapi import APIRouter, Depends, HTTPException, Query
from ml_models.models import ModelVersion
from api.dependencies import RequestContext, require_permission
from django.db.models import Q
from fastapi import UploadFile, File
import requests


INFERENCE_SERVICE_URL = os.getenv("INFERENCE_SERVICE_URL", os.getenv("REMOTE_INFERENCE_URL", ""))

router = APIRouter(
    responses={404: {"description": "Not found"}},
)

@router.api_route(
    "/infer/{model_version_id}", methods=["POST"],
    )
def infer(
    model_version_id: str,
    file: UploadFile = File(...),
    confidence_threshold: float = Query(0.25, ge=0.0, le=1.0),
    max_detections: int = Query(100, ge=1, le=1000),
    # Running models is the org "operate" permission (operator and up).
    ctx: RequestContext = Depends(require_permission("operate")),
):
    """
    Run a deployed model version on one image, through the inference service.

    model_version_id: the version's id (ModelVersion.version_id, what the console
    sends); the numeric database id is still accepted for older callers. The
    service knows models by version_id (inferences/orchestrator.py loads them so).

    A plain `def`: FastAPI runs it in a worker thread, so the blocking call to the
    service doesn't hold up other requests.
    """
    if not INFERENCE_SERVICE_URL:
        raise HTTPException(status_code=503, detail="No inference service is configured on this server (INFERENCE_SERVICE_URL)")
    versions = ModelVersion.objects.filter(model__organization=ctx.organization)
    lookup = Q(version_id=model_version_id)
    if model_version_id.isdigit():
        lookup |= Q(id=int(model_version_id))
    version = versions.filter(lookup).only("version_id").first()
    if version is None:
        raise HTTPException(status_code=404, detail="Model version not found")

    files = {"file": (file.filename, file.file.read(), file.content_type)}
    params = {"confidence_threshold": confidence_threshold, "max_detections": max_detections}
    try:
        response = requests.post(f"{INFERENCE_SERVICE_URL}/v1/infer/{version.version_id}", files=files, params=params,
                                 timeout=60)
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"The inference service didn't answer: {e}")

    if response.status_code == 404:
        raise HTTPException(status_code=409, detail="This version isn't loaded in the inference service; deploy it first")
    if response.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Error in inference service ({response.status_code}): {response.text[:500]}")
    return response.json()