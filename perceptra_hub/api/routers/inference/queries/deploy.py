"""
Promote a trained ModelVersion in the model registry, or retire it.

POST /api/v1/model-versions/{version_id}/deploy   → staging or production
POST /api/v1/model-versions/{version_id}/undeploy → retired

Registry only: devices and servers get a version through Fleet ("Deploy to devices").
"""

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from api.dependencies import RequestContext, get_request_context
from inferences.orchestrator import InferenceOrchestrator
from ml_models.models import ModelVersion
from projects.dependencies import require_project_permission

router = APIRouter()


class DeployRequest(BaseModel):
    target_env: str = "production"   # "staging" | "production"


class DeployResponse(BaseModel):
    version_id: str
    deployment_status: str
    target_env: str
    deployment_id: int


@router.post(
    "/model-versions/{version_id}/deploy",
    response_model=DeployResponse,
    status_code=status.HTTP_200_OK,
)
def deploy_model_version(
    version_id: str,
    body: DeployRequest,
    ctx: RequestContext = Depends(get_request_context),
):
    user = ctx.user
    try:
        model_version = ModelVersion.objects.select_related(
            "model__organization", "model__task", "model__project", "storage_profile"
        ).get(version_id=version_id, model__organization=ctx.organization)
    except ModelVersion.DoesNotExist:
        raise HTTPException(status_code=404, detail="Model version not found")
    require_project_permission(ctx, model_version.model.project, "manage", "Deploying a model")

    try:
        orchestrator = InferenceOrchestrator(model_version)
        deployment = orchestrator.deploy(
            target_env=body.target_env,
            user=user,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    return DeployResponse(
        version_id=version_id,
        deployment_status=model_version.deployment_status,
        target_env=body.target_env,
        deployment_id=deployment.id,
    )


@router.post(
    "/model-versions/{version_id}/undeploy",
    status_code=status.HTTP_200_OK,
)
def undeploy_model_version(
    version_id: str,
    ctx: RequestContext = Depends(get_request_context),
):
    user = ctx.user
    try:
        model_version = ModelVersion.objects.select_related(
            "model__organization", "model__project"
        ).get(version_id=version_id, model__organization=ctx.organization)
    except ModelVersion.DoesNotExist:
        raise HTTPException(status_code=404, detail="Model version not found")
    require_project_permission(ctx, model_version.model.project, "manage", "Undeploying a model")

    InferenceOrchestrator(model_version).undeploy(user=user)

    return {"version_id": version_id, "deployment_status": model_version.deployment_status}
