"""
Run a model version on images of its project, and look at what it predicted.

A run is an inference job (inferences/jobs.py, purpose "test") on the
organization's compute: an agent, or the platform's workers.

GET  /api/v1/projects/{project_id}/inference-runs/options          versions that can run, and where
POST /api/v1/projects/{project_id}/inference-runs                  start a run on images
GET  /api/v1/projects/{project_id}/inference-runs                  recent runs
GET  /api/v1/projects/{project_id}/inference-runs/{job_id}         one run: progress, where, scores
GET  /api/v1/projects/{project_id}/inference-runs/{job_id}/images  predictions next to the ground truth
POST /api/v1/projects/{project_id}/inference-runs/{job_id}/cancel

Scores (IoU 0.5, same class, the rule model comparisons use) only count images
that have ground truth: on unlabelled images every box would read as a false one.
"""
from typing import Literal, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from api.dependencies import ProjectContext, get_project_context

router = APIRouter()

PURPOSE = "test"
ShowFilter = Literal["all", "mistakes", "missed", "false", "failed", "no_truth"]


class RunRequest(BaseModel):
    model_version_id: str
    project_image_ids: list[int] = Field(..., min_length=1, max_length=5000)
    confidence_threshold: float = Field(default=0.25, ge=0.01, le=1.0)
    profile_id: Optional[str] = None


# ── Helpers ──────────────────────────────────────────────────────────────────

def _person(user) -> Optional[str]:
    if user is None:
        return None
    return user.get_full_name() or user.username


def _where(provider, agent=None) -> dict:
    """What ran (or will run) a job, in words."""
    from inferences import jobs

    if provider is None:
        return {"kind": None, "label": "Not decided yet"}
    if provider.provider_type == jobs.AGENT:
        return {"kind": "agent", "label": f"Agent {agent.name}" if agent else "One of your agents"}
    if provider.provider_type == "platform-gpu":
        return {"kind": "platform", "label": "The platform's GPU workers"}
    if provider.provider_type in jobs.PLATFORM:
        return {"kind": "platform", "label": "The platform's CPU workers"}
    if provider.provider_type == "kubernetes":
        return {"kind": "cluster", "label": "Your Kubernetes cluster"}
    if provider.provider_type == "runpod":
        return {"kind": "cloud", "label": "RunPod"}
    return {"kind": "other", "label": provider.name}


def _version_ref(version) -> dict:
    return {
        "model_id": str(version.model.model_id),
        "model_name": version.model.name,
        "version_id": str(version.version_id),
        "version_name": version.version_name or f"v{version.version_number}",
        "version_number": version.version_number,
        "deployment_status": version.deployment_status,
    }


def _summary(job) -> dict:
    return {
        "job_id": job.job_id,
        "purpose": job.purpose,
        "status": job.status,
        **_version_ref(job.model_version),
        "total_images": job.total_images,
        "done_images": job.done_images,
        "confidence_threshold": job.confidence_threshold,
        "where": _where(job.provider, job.agent),
        "runtime": job.runtime or {},
        "attempts": job.attempts,
        "error": job.error_message or None,
        "result_summary": job.result_summary or {},
        "created_by": _person(job.created_by),
        "created_at": job.created_at,
        "started_at": job.started_at,
        "completed_at": job.completed_at,
    }


def _get_job(project, job_id: str):
    from compute.models import InferenceJob

    job = (InferenceJob.objects.select_related("model_version__model", "provider", "agent", "created_by")
           .filter(job_id=job_id, project=project).first())
    if job is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return job


def _rows(job, confidence: float) -> list:
    """
    One row per image of the run, in the order it was asked for: the boxes kept
    at `confidence`, the ground truth, and which matched (IoU 0.5, same class).
    tp/fp/fn are None when the image has no ground truth or no result yet.
    """
    from annotations.models import Annotation, ground_truth_q
    from api.tasks.champion_challenger import match_boxes
    from compute.models import InferencePrediction
    from projects.models import ProjectImage

    results = {r.project_image_id: r for r in InferencePrediction.objects.filter(job=job)}
    truth: dict = {}
    for gt in (Annotation.objects.filter(ground_truth_q(), project_image_id__in=job.image_ids, is_active=True,
                                         is_deleted=False).select_related("annotation_class")):
        if isinstance(gt.data, list) and len(gt.data) == 4:
            truth.setdefault(gt.project_image_id, []).append({"class_name": gt.annotation_class.name,
                                                              "bbox": gt.data})
    images = {pi.id: pi for pi in ProjectImage.objects.filter(id__in=job.image_ids).select_related(
        "image__storage_profile")}

    rows = []
    for pid in job.image_ids:
        pi = images.get(pid)
        if pi is None:
            continue  # removed from the project since
        result = results.get(pid)
        gts = truth.get(pid, [])
        row = {"project_image_id": pid, "project_image": pi, "ran": result is not None,
               "error": (result.error or None) if result else None,
               "predictions": [], "truth": [{**g, "matched": False} for g in gts],
               "has_truth": bool(gts), "tp": None, "fp": None, "fn": None}
        if result is not None and not row["error"]:
            preds = [dict(p) for p in (result.predictions or []) if (p.get("confidence") or 0.0) >= confidence]
            preds.sort(key=lambda p: p.get("confidence") or 0.0, reverse=True)
            matches = match_boxes(preds, gts) if gts else {}
            for i, p in enumerate(preds):
                gt_index, iou = matches.get(i, (None, None))
                p["match"] = gt_index
                p["iou"] = round(iou, 3) if iou is not None else None
                if gt_index is not None:
                    row["truth"][gt_index]["matched"] = True
            row["predictions"] = preds
            if gts:
                row["tp"] = len(matches)
                row["fp"] = len(preds) - len(matches)
                row["fn"] = len(gts) - len(matches)
        rows.append(row)
    return rows


def _scores(rows: list) -> dict:
    scored = [r for r in rows if r["tp"] is not None]
    tp = sum(r["tp"] for r in scored)
    fp = sum(r["fp"] for r in scored)
    fn = sum(r["fn"] for r in scored)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else (0.0 if scored else None)
    by_class: dict = {}
    for r in rows:
        for p in r["predictions"]:
            by_class[p.get("class_name") or "?"] = by_class.get(p.get("class_name") or "?", 0) + 1
    return {
        "images": len(rows),
        "ran": sum(1 for r in rows if r["ran"]),
        "failed": sum(1 for r in rows if r["error"]),
        "with_truth": sum(1 for r in rows if r["has_truth"]),
        "scored": len(scored),
        "boxes": sum(len(r["predictions"]) for r in rows),
        "boxes_by_class": dict(sorted(by_class.items(), key=lambda kv: -kv[1])),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1_score": round(f1, 4) if f1 is not None else None,
    }


def _keep(row: dict, show: str) -> bool:
    if show == "all":
        return True
    if show == "failed":
        return bool(row["error"])
    if show == "no_truth":
        return row["ran"] and not row["error"] and not row["has_truth"]
    if row["tp"] is None:
        return False
    if show == "missed":
        return row["fn"] > 0
    if show == "false":
        return row["fp"] > 0
    return row["fn"] > 0 or row["fp"] > 0  # mistakes


# ── Routes ───────────────────────────────────────────────────────────────────

@router.get("/projects/{project_id}/inference-runs/options")
def run_options(project_id: UUID, project_ctx: ProjectContext = Depends(get_project_context)):
    """The project's trained versions (and whether each can run), and where a run would go per compute profile."""
    from compute.models import Agent, ComputeProfile
    from fleet import artifacts
    from inferences import jobs
    from ml_models.models import ModelVersion

    project_ctx.require_project_access()
    project, org = project_ctx.project, project_ctx.organization

    versions = []
    for v in (ModelVersion.objects.filter(model__project=project, model__is_deleted=False, is_deleted=False,
                                          status="trained")
              .select_related("model").order_by("model__name", "-version_number")):
        runnable = "onnx" in artifacts.available_formats(v)
        versions.append({**_version_ref(v), "created_at": v.created_at, "runnable": runnable,
                         "reason": None if runnable else "No ONNX file: it's exported at the end of training"})

    online = sum(1 for a in Agent.objects.filter(organization=org) if a.is_online)
    profiles = list(ComputeProfile.objects.filter(organization=org, is_active=True).select_related("provider")
                    .order_by("-is_default", "name"))
    compute = []
    for profile in profiles or [None]:
        entry = {"profile_id": profile.profile_id if profile else None,
                 "name": profile.name if profile else "Default",
                 "is_default": bool(profile.is_default) if profile else True,
                 "available": True, "where": None, "note": None}
        try:
            _, provider = jobs.pick_compute(org, profile.profile_id if profile else None)
            entry["where"] = _where(provider)
            if provider.provider_type == jobs.AGENT:
                entry["where"]["label"] = f"Your agents ({online} online)"
            elif profile is not None and profile.provider.provider_type == jobs.AGENT:
                entry["note"] = "No agent is online, so the platform's workers run it"
        except jobs.NoCompute as e:
            entry["available"] = False
            entry["note"] = str(e)
        compute.append(entry)

    return {"versions": versions, "compute": compute, "default_confidence": 0.25}


@router.post("/projects/{project_id}/inference-runs", status_code=status.HTTP_202_ACCEPTED)
def start_run(project_id: UUID, body: RunRequest, project_ctx: ProjectContext = Depends(get_project_context)):
    """Run a version on images of this project. Needs the editor role (it uses the organization's compute)."""
    from inferences import jobs
    from ml_models.models import ModelVersion
    from projects.models import ProjectImage

    project_ctx.require_edit_permission()
    project = project_ctx.project
    version = (ModelVersion.objects.select_related("model__organization", "model__project", "storage_profile")
               .filter(version_id=body.model_version_id, model__project=project, is_deleted=False).first())
    if version is None:
        raise HTTPException(status_code=404, detail="Model version not found in this project")
    ids = list(ProjectImage.objects.filter(project=project, id__in=body.project_image_ids, is_active=True)
               .values_list("id", flat=True))
    if not ids:
        raise HTTPException(status_code=400, detail="None of these images are in the project")
    order = {pid: i for i, pid in enumerate(body.project_image_ids)}
    ids.sort(key=lambda pid: order.get(pid, 0))
    try:
        job = jobs.submit(version, ids, PURPOSE, user=project_ctx.user, confidence=body.confidence_threshold,
                          profile_id=body.profile_id or None)
    except (jobs.NotRunnable, jobs.NoCompute) as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"job_id": job.job_id, "queued_images": len(ids), "skipped_images": len(body.project_image_ids) - len(ids),
            "where": _where(job.provider)}


@router.get("/projects/{project_id}/inference-runs")
def list_runs(
    project_id: UUID,
    limit: int = Query(25, ge=1, le=100),
    offset: int = Query(0, ge=0),
    model_id: Optional[str] = None,
    project_ctx: ProjectContext = Depends(get_project_context),
):
    from compute.models import InferenceJob

    project_ctx.require_project_access()
    qs = InferenceJob.objects.filter(project=project_ctx.project, purpose=PURPOSE)
    if model_id:
        qs = qs.filter(model_version__model__model_id=model_id)
    total = qs.count()
    page = qs.select_related("model_version__model", "provider", "agent", "created_by").order_by("-created_at")
    return {"total": total, "runs": [_summary(j) for j in page[offset:offset + limit]]}


@router.get("/projects/{project_id}/inference-runs/{job_id}")
def get_run(
    project_id: UUID,
    job_id: str,
    confidence: Optional[float] = Query(None, ge=0.0, le=1.0),
    project_ctx: ProjectContext = Depends(get_project_context),
):
    """The run, and its scores at `confidence` (default: the run's own threshold)."""
    project_ctx.require_project_access()
    job = _get_job(project_ctx.project, job_id)
    at = max(confidence if confidence is not None else job.confidence_threshold, job.confidence_threshold)
    return {**_summary(job), "scored_at": at, "scores": _scores(_rows(job, at))}


@router.get("/projects/{project_id}/inference-runs/{job_id}/images")
def run_images(
    project_id: UUID,
    job_id: str,
    show: ShowFilter = "all",
    confidence: Optional[float] = Query(None, ge=0.0, le=1.0),
    limit: int = Query(24, ge=1, le=100),
    offset: int = Query(0, ge=0),
    project_ctx: ProjectContext = Depends(get_project_context),
):
    """Each image's boxes at `confidence` next to its ground truth, filtered by `show`."""
    project_ctx.require_project_access()
    job = _get_job(project_ctx.project, job_id)
    at = max(confidence if confidence is not None else job.confidence_threshold, job.confidence_threshold)
    rows = [r for r in _rows(job, at) if _keep(r, show)]
    page = rows[offset:offset + limit]
    out = []
    for r in page:
        pi = r.pop("project_image")
        image = pi.image
        try:
            url = image.get_download_url(expiration=3600)
        except Exception:
            url = None
        out.append({**r, "image_id": str(image.image_id), "name": image.name or image.original_filename,
                    "url": url, "width": image.width, "height": image.height})
    return {"total": len(rows), "scored_at": at, "images": out}


@router.post("/projects/{project_id}/inference-runs/{job_id}/cancel")
def cancel_run(project_id: UUID, job_id: str, project_ctx: ProjectContext = Depends(get_project_context)):
    from inferences import jobs

    project_ctx.require_edit_permission()
    job = _get_job(project_ctx.project, job_id)
    if not jobs.cancel(job, f"Cancelled by {_person(project_ctx.user) or 'a person'}"):
        raise HTTPException(status_code=409, detail=f"The run is already {job.status}")
    return {"job_id": job.job_id, "status": "cancelled"}
