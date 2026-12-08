"""
Inference jobs: one model version run on a set of the project's images,
wherever the organization's compute is. The hub never runs models itself; it
picks where a job runs, hands out the model package and the images, keeps the
predictions and turns them into scores, annotations or validation results.

Where a job runs comes from the organization's compute profile, like training:
the profile's provider, then its fallbacks. Supported now:

    on-premise-agent   any online agent of the organization fetches the job
    platform-cpu/-gpu  the platform's inference workers (Celery queue "inference")

and, unless INFERENCE_PLATFORM_FALLBACK=false, the platform's CPU workers as the
last resort, so versions can be compared even with no agent online.

Lifecycle (InferenceJob):

    pending ── claimed ──► running ── every image has a row ──► completed
       ▲                     │  └── executor reports an error ──► failed
       └── claim lapses ─────┘      (after MAX_ATTEMPTS lapses: failed)
    pending/running ── cancel ──► cancelled

The executor uploads predictions in chunks (InferencePrediction, one row per
image: a resent chunk replaces it), and each chunk renews its claim. A retry
skips images that already have a row.
"""
import logging
import os
import uuid
from datetime import timedelta
from typing import Iterable, List, Optional, Tuple

from django.db import transaction
from django.db.models import Q
from django.utils import timezone

logger = logging.getLogger(__name__)

LEASE = timedelta(minutes=5)         # a claim lapses unless renewed within this
AGENT_WAIT = timedelta(minutes=10)   # a job waiting this long with no agent online moves to the platform
CHUNK = 16                           # images handed out per request
PLATFORM_FALLBACK = os.getenv("INFERENCE_PLATFORM_FALLBACK", "true").lower() not in ("0", "false", "no")

AGENT = "on-premise-agent"
PLATFORM = ("platform-cpu", "platform-gpu")
ACTIVE = ("pending", "running")


class NoCompute(Exception):
    """Nothing can run the job: say why, so the person can fix it."""


class NotRunnable(Exception):
    """The version can't be run (no ONNX file, or its package couldn't be prepared)."""


# ── Where a job runs ─────────────────────────────────────────────────────────

def _agents_online(organization) -> bool:
    from compute.models import Agent
    return any(a.is_online for a in Agent.objects.filter(organization=organization))


def _platform_cpu():
    from compute.models import ComputeProvider
    return ComputeProvider.objects.filter(provider_type="platform-cpu", is_active=True).first()


def pick_compute(organization, profile_id: Optional[str] = None) -> Tuple[object, object]:
    """(compute profile or None, provider) for a new job."""
    from compute.models import ComputeFallback, ComputeProfile

    profiles = ComputeProfile.objects.filter(organization=organization, is_active=True).select_related("provider")
    if profile_id:
        profile = profiles.filter(profile_id=profile_id).first()
        if profile is None:
            raise NoCompute(f"Compute profile {profile_id} not found or inactive")
    else:
        profile = profiles.filter(is_default=True).first() or profiles.first()

    candidates = []
    if profile is not None:
        candidates.append(profile.provider)
        candidates += [f.provider for f in ComputeFallback.objects.filter(profile=profile)
                       .select_related("provider").order_by("priority")]
    for provider in candidates:
        if not provider.is_active:
            continue
        if provider.provider_type == AGENT and _agents_online(organization):
            return profile, provider
        if provider.provider_type in PLATFORM:
            return profile, provider
        # Clusters and cloud services run training only for now

    fallback = _platform_cpu() if PLATFORM_FALLBACK else None
    if fallback is not None:
        return profile, fallback
    if any(p.provider_type == AGENT for p in candidates):
        raise NoCompute("No agent of this organization is online, and the platform's workers are turned off "
                        "for inference. Start an agent, or allow the platform's workers.")
    raise NoCompute("No compute can run inference: add a compute profile with an on-premise agent, "
                    "or allow the platform's workers.")


# ── The model package (the same files and checksums Fleet sends devices) ──────

def package(model_version):
    """The version's prepared ONNX artifact; raises NotRunnable with the reason."""
    from fleet import artifacts

    if "onnx" not in artifacts.available_formats(model_version):
        raise NotRunnable(f"{model_version.model.name} {model_version.version_name or model_version.version_number} "
                          "has no ONNX file; it's exported at the end of training.")
    art = artifacts.ready_artifact(model_version, ["onnx"])
    if art is None:
        prepared = [a for a in artifacts.prepare_version(model_version) if a.format == "onnx"]
        art = artifacts.ready_artifact(model_version, ["onnx"])
        if art is None:
            error = prepared[0].error if prepared else ""
            raise NotRunnable(f"The model file couldn't be prepared: {error or 'unknown error'}")
    return art


def file_url(profile, key: str, request_base: str = "") -> str:
    """A short-lived link an executor can download from (local storage too)."""
    from fleet import artifacts
    from storage.services import get_local_media_url, get_storage_adapter_for_profile

    if profile.backend == "local":
        url = get_local_media_url(f"{profile.config['base_path']}/{key}")
        return artifacts.public_base_url(request_base) + url if url.startswith("/") else url
    adapter = get_storage_adapter_for_profile(profile)
    return adapter.generate_presigned_url(key, expiration=int(artifacts.URL_TTL.total_seconds()), method="GET").url


def model_payload(job, request_base: str = "") -> dict:
    art = package(job.model_version)
    return {
        "format": art.format,
        "url": file_url(job.model_version.storage_profile, art.storage_key, request_base),
        "sha256": art.sha256,
        "size_bytes": art.size_bytes,
        "manifest": art.manifest,
    }


# ── Creating jobs ────────────────────────────────────────────────────────────

def submit(model_version, project_images: Iterable, purpose: str, *, user=None, evaluation=None,
           role: str = "", image_set: str = "", confidence: float = 0.25, options: Optional[dict] = None,
           profile_id: Optional[str] = None, progress_task_id: Optional[str] = None):
    """Queue `model_version` on `project_images`. Raises NotRunnable or NoCompute."""
    from compute.models import InferenceJob

    ids = list(dict.fromkeys(pi.id if hasattr(pi, "id") else int(pi) for pi in project_images))
    package(model_version)
    organization = model_version.model.organization
    profile, provider = pick_compute(organization, profile_id)
    job = InferenceJob.objects.create(
        job_id=str(uuid.uuid4()),
        organization=organization,
        purpose=purpose,
        compute_profile=profile,
        provider=provider,
        model_version=model_version,
        project=model_version.model.project,
        image_ids=ids,
        total_images=len(ids),
        confidence_threshold=confidence,
        options={**(options or {}), **({"progress_task_id": progress_task_id} if progress_task_id else {})},
        evaluation=evaluation,
        evaluation_role=role,
        image_set=image_set,
        created_by=user,
    )
    logger.info("inference job %s: %s %s on %d images via %s", job.job_id, purpose,
                model_version.version_id, len(ids), provider.name)
    if not ids:
        # Nothing to run: done at once (the purpose's next step still runs)
        finish(job)
    else:
        _dispatch(job)
    return job


def _dispatch(job) -> None:
    """Platform jobs go to the inference workers; agents fetch theirs."""
    if job.provider and job.provider.provider_type in PLATFORM:
        job_id = job.job_id

        def send():
            from api.tasks.inference_jobs import run_inference_job
            run_inference_job.apply_async(kwargs={"job_id": job_id}, queue="inference")
        transaction.on_commit(send)


# ── The executor's side ──────────────────────────────────────────────────────

def _start(job, agent=None) -> None:
    now = timezone.now()
    job.status = "running"
    job.agent = agent
    job.attempts += 1
    job.lease_expires_at = now + LEASE
    job.started_at = job.started_at or now
    job.save(update_fields=["status", "agent", "attempts", "lease_expires_at", "started_at"])


def claim_for_agent(agent):
    """The oldest waiting agent job of the agent's organization, now running on it (or None)."""
    from compute.models import InferenceJob

    with transaction.atomic():
        job = (InferenceJob.objects.select_for_update(skip_locked=True)
               .filter(organization=agent.organization, status="pending", provider__provider_type=AGENT)
               .order_by("created_at").first())
        if job is None:
            return None
        _start(job, agent=agent)
    return job


def claim_for_platform(job_id: str):
    """The job, now running on the platform's workers; None if it isn't waiting any more."""
    from compute.models import InferenceJob

    with transaction.atomic():
        job = InferenceJob.objects.select_for_update().filter(job_id=job_id, status="pending").first()
        if job is None:
            return None
        _start(job)
    return job


def renew(job) -> None:
    from compute.models import InferenceJob
    job.lease_expires_at = timezone.now() + LEASE
    InferenceJob.objects.filter(pk=job.pk, status="running").update(lease_expires_at=job.lease_expires_at)


def remaining_ids(job) -> List[int]:
    """Images of the job without a prediction row yet, in the job's order."""
    from compute.models import InferencePrediction
    done = set(InferencePrediction.objects.filter(job=job).values_list("project_image_id", flat=True))
    return [i for i in job.image_ids if i not in done]


def next_images(job, limit: int = CHUNK, request_base: str = "") -> List[dict]:
    """The next images to run, with download links; renews the claim."""
    from projects.models import ProjectImage

    ids = remaining_ids(job)[:max(1, min(limit, 64))]
    rows = {pi.id: pi for pi in ProjectImage.objects.filter(id__in=ids, project=job.project)
            .select_related("image__storage_profile")}
    out = []
    for i in ids:
        pi = rows.get(i)
        if pi is None:
            continue
        image = pi.image
        out.append({"project_image_id": i, "url": file_url(image.storage_profile, image.storage_key, request_base)})
    renew(job)
    return out


def record(job, results: List[dict]) -> int:
    """
    Store a chunk of results [{project_image_id, predictions, error}] (images of
    other jobs are ignored; a resent image replaces its row). Renews the claim.
    Returns how many images of the job are done.
    """
    from compute.models import InferenceJob, InferencePrediction

    allowed = set(job.image_ids)
    rows = [InferencePrediction(job=job, project_image_id=int(r["project_image_id"]),
                                predictions=list(r.get("predictions") or []),
                                error=(r.get("error") or "")[:500])
            for r in results if int(r.get("project_image_id", -1)) in allowed]
    if rows:
        InferencePrediction.objects.bulk_create(rows, update_conflicts=True, unique_fields=["job", "project_image"],
                                                update_fields=["predictions", "error"])
    done = InferencePrediction.objects.filter(job=job).count()
    job.done_images = done
    InferenceJob.objects.filter(pk=job.pk).update(done_images=done)
    renew(job)
    _progress(job, done)
    return done


def finish(job, error: str = "", runtime: Optional[dict] = None):
    """The executor is done: completed when every image has a row, failed otherwise."""
    from compute.models import InferenceJob, InferencePrediction

    with transaction.atomic():
        job = InferenceJob.objects.select_for_update().get(pk=job.pk)
        if job.status not in ACTIVE:
            return job
        missing = len(remaining_ids(job))
        if not error and missing:
            error = f"{missing} of {job.total_images} images got no result"
        rows = InferencePrediction.objects.filter(job=job)
        failed_images = rows.exclude(error="").count()
        job.status = "failed" if error else "completed"
        job.error_message = error[:2000]
        job.completed_at = timezone.now()
        job.lease_expires_at = None
        job.done_images = rows.count()
        if runtime:
            job.runtime = runtime
        job.result_summary = {
            **(job.result_summary or {}),
            "images": job.done_images,
            "failed_images": failed_images,
            "predictions": sum(len(p or []) for p in rows.values_list("predictions", flat=True)),
        }
        job.save()
        job_id = job.job_id
        transaction.on_commit(lambda: after_job(job_id))
    logger.info("inference job %s %s%s", job.job_id, job.status, f": {error}" if error else "")
    return job


def cancel(job, reason: str = "Cancelled") -> bool:
    from compute.models import InferenceJob
    n = InferenceJob.objects.filter(pk=job.pk, status__in=ACTIVE).update(
        status="cancelled", error_message=reason[:2000], completed_at=timezone.now(), lease_expires_at=None)
    if n:
        transaction.on_commit(lambda: after_job(job.job_id))
    return bool(n)


def is_cancelled(job) -> bool:
    from compute.models import InferenceJob
    return InferenceJob.objects.filter(pk=job.pk, status="cancelled").exists()


# ── Keeping jobs moving (beat, every minute) ─────────────────────────────────

def sweep(now=None) -> dict:
    """
    Lapsed claims go back to waiting (or fail after MAX_ATTEMPTS); agent jobs
    that waited AGENT_WAIT with no agent online move to the platform's workers
    (when allowed) or fail with the reason.
    """
    from compute.models import InferenceJob

    now = now or timezone.now()
    out = {"requeued": 0, "failed": 0, "moved": 0}
    for job in InferenceJob.objects.filter(status="running", lease_expires_at__lt=now).select_related("provider"):
        if job.attempts >= InferenceJob.MAX_ATTEMPTS:
            finish(job, error=f"The executor stopped responding {job.attempts} times")
            out["failed"] += 1
            continue
        n = InferenceJob.objects.filter(pk=job.pk, status="running", lease_expires_at__lt=now).update(
            status="pending", agent=None, lease_expires_at=None)
        if n:
            out["requeued"] += 1
            _dispatch(job)

    waiting = InferenceJob.objects.filter(status="pending", provider__provider_type=AGENT,
                                          created_at__lt=now - AGENT_WAIT).select_related("organization")
    for job in waiting:
        if _agents_online(job.organization):
            continue
        cpu = _platform_cpu() if PLATFORM_FALLBACK else None
        if cpu is None:
            finish(job, error=f"No agent came online within {int(AGENT_WAIT.total_seconds() // 60)} minutes")
            out["failed"] += 1
            continue
        if InferenceJob.objects.filter(pk=job.pk, status="pending").update(provider=cpu):
            job.provider = cpu
            _dispatch(job)
            out["moved"] += 1
    return out


# ── What a finished job turns into ───────────────────────────────────────────

def after_job(job_id: str) -> None:
    """Run the purpose's next step. Never raises: the job's own state is already saved."""
    from compute.models import InferenceJob

    job = InferenceJob.objects.select_related("model_version__model", "project", "evaluation").filter(job_id=job_id).first()
    if job is None:
        return
    try:
        if job.purpose == "evaluation" and job.evaluation is not None:
            from api.tasks.champion_challenger import finish_evaluation
            # By the evaluation's own id (job.evaluation_id is the row's key)
            finish_evaluation(job.evaluation.evaluation_id)
        elif job.purpose == "auto_annotate" and job.status == "completed":
            _to_annotations(job)
        elif job.purpose == "validate" and job.status == "completed":
            _to_validation_results(job)
    except Exception:
        logger.exception("inference job %s: the %s step failed", job.job_id, job.purpose)
    _progress(job, job.done_images, final=True)


def _progress(job, done: int, final: bool = False) -> None:
    """The console's progress for jobs started from a page that tracks a task id."""
    task_id = (job.options or {}).get("progress_task_id")
    if not task_id:
        return
    from common_utils.progress.core import track_progress
    total = job.total_images or 1
    if not final:
        track_progress(task_id=task_id, percentage=min(99, round(done / total * 100)),
                       message=f"Processed {done}/{job.total_images} images", status="running")
    elif job.status == "completed":
        track_progress(task_id=task_id, percentage=100, message=f"Done: {job.done_images} images", status="completed")
    else:
        track_progress(task_id=task_id, percentage=0, message=f"Failed: {job.error_message or job.status}", status="failed")


def _class_lookup(project) -> dict:
    from annotations.models import AnnotationClass, AnnotationGroup
    group = AnnotationGroup.objects.filter(project=project).first()
    if group is None:
        return {}
    return {c.name.strip().lower(): c for c in AnnotationClass.objects.filter(annotation_group=group)}


def _to_annotations(job) -> None:
    """Predictions become annotations to review (classes the project doesn't have are skipped)."""
    from annotations.models import Annotation, AnnotationType
    from compute.models import InferencePrediction
    from projects.models import ProjectImage

    classes = _class_lookup(job.project)
    bbox_type = AnnotationType.objects.filter(name__iexact="Bounding Box").first() or AnnotationType.objects.first()
    version = job.model_version
    created, annotated, skipped = 0, set(), 0
    for row in InferencePrediction.objects.filter(job=job, error=""):
        new = []
        for p in row.predictions or []:
            cls = classes.get(str(p.get("class_name", "")).strip().lower())
            box = p.get("bbox")
            if cls is None or not isinstance(box, list) or len(box) != 4:
                skipped += 1
                continue
            new.append(Annotation(project_image_id=row.project_image_id, annotation_type=bbox_type, annotation_class=cls,
                                  annotation_source="prediction", model_version=str(version.version_id),
                                  confidence=p.get("confidence", 0.0), data=box, reviewed=False, is_active=True))
        if new:
            with transaction.atomic():
                Annotation.objects.bulk_create(new)
            created += len(new)
            annotated.add(row.project_image_id)
    if annotated:
        ProjectImage.objects.filter(id__in=annotated, annotated=False).update(annotated=True)
    _summarise(job, annotations_created=created, images_annotated=len(annotated), unknown_classes=skipped)


def _to_validation_results(job) -> None:
    """Predictions kept per image for the evaluation dashboards (PredictionImageResult)."""
    from compute.models import InferencePrediction
    from inferences.models import PredictionImageResult, PredictionOverlay

    version, dataset = job.model_version, job.model_version.dataset_version
    stored = 0
    for row in InferencePrediction.objects.filter(job=job, error="").select_related("project_image__image"):
        image = row.project_image.image
        if PredictionImageResult.objects.filter(model_version=version, dataset_version=dataset, image=image).exists():
            continue
        with transaction.atomic():
            result = PredictionImageResult.objects.create(model_version=version, dataset_version=dataset, image=image)
            PredictionOverlay.objects.bulk_create([
                PredictionOverlay(prediction_result=result, class_id=p.get("class_id"), class_label=p.get("class_name", ""),
                                  confidence=p.get("confidence", 0.0), bbox=p.get("bbox"))
                for p in row.predictions or []
            ])
        stored += 1
    _summarise(job, results_stored=stored)


def _summarise(job, **counts) -> None:
    from compute.models import InferenceJob
    summary = {**(job.result_summary or {}), **counts}
    InferenceJob.objects.filter(pk=job.pk).update(result_summary=summary)
    job.result_summary = summary


def predictions_by_image(job) -> dict:
    """{project_image_id: [predictions]} of a job's images that ran (for scoring)."""
    from compute.models import InferencePrediction
    return {r.project_image_id: r.predictions or []
            for r in InferencePrediction.objects.filter(job=job).filter(Q(error="") | Q(error__isnull=True))}
