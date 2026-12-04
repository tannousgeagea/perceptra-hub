"""
Champion/challenger evaluation API.

GET  /api/v1/model-evaluations/{evaluation_id}       → evaluation status + metrics
GET  /api/v1/models/{model_id}/evaluations           → evaluation history for a model
POST /api/v1/model-evaluations/{evaluation_id}/promote → manually promote challenger
"""

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from typing import Optional

from api.dependencies import RequestContext, get_request_context
from inferences.models import ModelEvaluation
from ml_models.models import Model
from projects.dependencies import require_project_permission

router = APIRouter()


class EvaluationSummary(BaseModel):
    evaluation_id: str
    status: str
    challenger_version_id: Optional[str]
    champion_version_id: Optional[str]
    challenger_metrics: dict
    champion_metrics: dict
    improvement_delta: Optional[float]
    challenger_field_metrics: dict = {}
    champion_field_metrics: dict = {}
    field_delta: Optional[float] = None
    recommendation: Optional[str]
    decision_reason: str = ""
    error_message: Optional[str] = None
    auto_promoted: bool
    # Whether the challenger is in production now (promoted later by hand counts too)
    challenger_in_production: bool = False
    created_at: str
    completed_at: Optional[str]


def _to_summary(ev: ModelEvaluation) -> EvaluationSummary:
    return EvaluationSummary(
        evaluation_id=ev.evaluation_id,
        status=ev.status,
        challenger_version_id=str(ev.challenger.version_id) if ev.challenger_id else None,
        champion_version_id=str(ev.champion.version_id) if ev.champion_id else None,
        challenger_metrics=ev.challenger_metrics or {},
        champion_metrics=ev.champion_metrics or {},
        improvement_delta=ev.improvement_delta,
        challenger_field_metrics=ev.challenger_field_metrics or {},
        champion_field_metrics=ev.champion_field_metrics or {},
        field_delta=ev.field_delta,
        recommendation=ev.recommendation,
        decision_reason=ev.decision_reason or "",
        error_message=ev.error_message,
        auto_promoted=ev.auto_promoted,
        challenger_in_production=ev.challenger.deployment_status == "production",
        created_at=ev.created_at.isoformat(),
        completed_at=ev.completed_at.isoformat() if ev.completed_at else None,
    )


@router.get("/model-evaluations/{evaluation_id}", response_model=EvaluationSummary)
def get_evaluation(evaluation_id: str, ctx: RequestContext = Depends(get_request_context)):
    try:
        ev = ModelEvaluation.objects.select_related("challenger__model__project", "champion").get(
            evaluation_id=evaluation_id, challenger__model__organization=ctx.organization
        )
    except ModelEvaluation.DoesNotExist:
        raise HTTPException(status_code=404, detail="Evaluation not found")
    require_project_permission(ctx, ev.challenger.model.project, "view", "Viewing this evaluation")
    return _to_summary(ev)


@router.get("/models/{model_id}/evaluations")
def list_model_evaluations(
    model_id: str,
    limit: int = 20,
    offset: int = 0,
    ctx: RequestContext = Depends(get_request_context),
):
    try:
        model = Model.objects.select_related("project").get(
            model_id=model_id, organization=ctx.organization
        )
    except Model.DoesNotExist:
        raise HTTPException(status_code=404, detail="Model not found")
    require_project_permission(ctx, model.project, "view", "Viewing evaluations")

    qs = (
        ModelEvaluation.objects.filter(challenger__model=model)
        .select_related("challenger", "champion")
        .order_by("-created_at")[offset: offset + limit]
    )

    return {
        "count": ModelEvaluation.objects.filter(challenger__model=model).count(),
        "results": [_to_summary(ev) for ev in qs],
    }


@router.post(
    "/model-evaluations/{evaluation_id}/promote",
    status_code=status.HTTP_200_OK,
)
def manually_promote_challenger(evaluation_id: str, ctx: RequestContext = Depends(get_request_context)):
    """Human-override: promote the challenger regardless of automatic recommendation."""
    user = ctx.user
    try:
        ev = ModelEvaluation.objects.select_related(
            "challenger__model__organization", "challenger__model__project"
        ).get(evaluation_id=evaluation_id, challenger__model__organization=ctx.organization)
    except ModelEvaluation.DoesNotExist:
        raise HTTPException(status_code=404, detail="Evaluation not found")
    require_project_permission(ctx, ev.challenger.model.project, "manage", "Promoting a model")

    if ev.challenger.status != "trained":
        raise HTTPException(
            status_code=422,
            detail=f"Challenger status is '{ev.challenger.status}', must be 'trained' to promote.",
        )

    from inferences.orchestrator import InferenceOrchestrator

    try:
        orchestrator = InferenceOrchestrator(ev.challenger)
        orchestrator.deploy(target_env="production", user=user)
    except (ValueError, RuntimeError) as e:
        raise HTTPException(status_code=502, detail=str(e))

    ev.recommendation = "promote"
    ev.auto_promoted = False   # manual, not auto
    ev.save(update_fields=["recommendation", "auto_promoted"])

    return {
        "evaluation_id": evaluation_id,
        "challenger_version_id": str(ev.challenger.version_id),
        "deployment_status": ev.challenger.deployment_status,
    }
