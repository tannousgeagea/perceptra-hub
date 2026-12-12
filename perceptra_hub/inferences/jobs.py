"""
Inference jobs: one model version run on a set of the project's images,
wherever the organization's compute is. The hub never runs models itself; it
picks where a job runs, hands out the model package and the images, keeps the
predictions and turns them into scores, annotations or validation results.

Where a job runs comes from the organization's compute profile, like training:
the profile's provider, then its fallbacks. Supported now:

    on-premise-agent   any online agent of the organization fetches the job
    platform-cpu/-gpu  the platform's inference workers (Celery queue "inference")
    kubernetes, runpod the hub starts a runner there for the job (compute/runners.py),
                       which runs it with a key valid for that job only

and, unless INFERENCE_PLATFORM_FALLBACK=false, the platform's CPU workers as the
last resort, so versions can be compared even with no agent online, and when a
runner can't be started (the reason is kept in the job's result summary).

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

from compute import runners

logger = logging.getLogger(__name__)

LEASE = timedelta(minutes=5)         # a claim lapses unless renewed within this
AGENT_WAIT = timedelta(minutes=10)   # a job waiting this long with no agent online moves to the platform
LAUNCH_WAIT = timedelta(minutes=15)  # a launched runner that hasn't claimed its job by then is stopped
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
        # The default among the profiles that can run inference (a training-only cloud can't)
        infers = profiles.filter(provider__provider_type__in=[t for t, what in runners.RUNS.items()
                                                              if runners.INFERENCE in what])
        profile = infers.filter(is_default=True).first() or infers.first() or profiles.filter(is_default=True).first()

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
        # A cluster or RunPod: the hub starts a runner with the profile's credentials,
        # so only as the profile's own provider (fallbacks have no credentials of their own)
        if runners.launches(provider.provider_type) and provider.pk == profile.provider_id \
                and (profile.user_credentials or {}).get("encrypted"):
            return profile, provider
        # The other cloud services run training only

    fallback = _platform_cpu() if PLATFORM_FALLBACK else None
    if fallback is not None:
        return profile, fallback
    if any(p.provider_type == AGENT for p in candidates):
        raise NoCompute("No agent of this organization is online, and the platform's workers are turned off "
                        "for inference. Start an agent, or allow the platform's workers.")
    raise NoCompute("No compute can run inference: add a compute profile with an on-premise agent, "
                    "a Kubernetes cluster or RunPod, or allow the platform's workers.")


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


def file_url(profile, key: str, request_base: str = "", base: str = "") -> str:
    """
    A short-lived link an executor can download from (local storage too). `base`:
    the platform's address as this executor reaches it, used as is (a cluster's
    runner may reach it at an internal address); else PUBLIC_URL or the request's.
    """
    from fleet import artifacts
    from storage.services import get_local_media_url, get_storage_adapter_for_profile

    if profile.backend == "local":
        url = get_local_media_url(f"{profile.config['base_path']}/{key}")
        return (base.rstrip("/") or artifacts.public_base_url(request_base)) + url if url.startswith("/") else url
    adapter = get_storage_adapter_for_profile(profile)
    return adapter.generate_presigned_url(key, expiration=int(artifacts.URL_TTL.total_seconds()), method="GET").url


def model_payload(job, request_base: str = "", base: str = "") -> dict:
    art = package(job.model_version)
    return {
        "format": art.format,
        "url": file_url(job.model_version.storage_profile, art.storage_key, request_base, base),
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
    """Platform jobs go to the inference workers; a cluster or RunPod gets a runner; agents fetch theirs."""
    ptype = job.provider.provider_type if job.provider else ""
    job_id = job.job_id
    if ptype in PLATFORM:
        def send():
            from api.tasks.inference_jobs import run_inference_job
            run_inference_job.apply_async(kwargs={"job_id": job_id}, queue="inference")
        transaction.on_commit(send)
    elif runners.launches(ptype):
        def send_launch():
            # Talks to the provider: not in the request that created the job
            from api.tasks.inference_jobs import launch_inference_runner
            launch_inference_runner.apply_async(kwargs={"job_id": job_id}, queue="activity")
        transaction.on_commit(send_launch)


# ── Runners the hub starts (a cluster, RunPod) ───────────────────────────────

def launch(job_id: str, hub_url: str = "") -> Optional[str]:
    """
    Start a runner for a waiting job, with a new one-job key (a runner started
    earlier for it is stopped and its key stops working). Returns the runner's
    id on the provider; None if the job isn't waiting for a runner any more.
    When the provider can't start one, the job moves to the platform's workers
    (or fails) with the reason.
    """
    from compute.models import InferenceJob
    from common_utils.public_url import public_url

    job = InferenceJob.objects.select_related("provider", "compute_profile").filter(job_id=job_id).first()
    if job is None or job.status != "pending" or not job.provider or not runners.launches(job.provider.provider_type):
        return None
    old = job.external_id
    try:
        if job.compute_profile is None:
            raise runners.LaunchError("The job has no compute profile to take the credentials from")
        runner = runners.for_profile(job.compute_profile, job.provider)
        if old:
            _stop_quietly(runner, old)
        url = hub_url or runners.platform_url(job) or public_url()[0]
        if not url:
            raise runners.LaunchError("The platform's public address isn't set (PUBLIC_URL), so a runner "
                                      "couldn't reach it")
        key, digest = runners.new_key()
        gpu = runner.gpu
        # The key is valid before the runner starts: store its hash first
        InferenceJob.objects.filter(pk=job.pk, status="pending").update(
            runner_key_hash=digest, external_id="", launched_at=timezone.now())
        external_id = runner.launch(job.job_id, runners.runner_env(url, job.job_id, key, gpu))
    except runners.LaunchError as e:
        logger.warning("inference job %s: no runner on %s: %s", job.job_id, job.provider.name, e)
        _runner_failed(job, str(e))
        return None
    # Keep it only while the job still waits for this runner (its key): it may have been
    # cancelled or moved meanwhile, and then the runner just started has nothing to do
    if not InferenceJob.objects.filter(pk=job.pk, status="pending", runner_key_hash=digest).update(external_id=external_id):
        logger.info("inference job %s changed while its runner started; stopping %s", job.job_id, external_id)
        _stop_quietly(runner, external_id)
        return None
    logger.info("inference job %s: runner %s started on %s", job.job_id, external_id, job.provider.name)
    return external_id


def _stop_quietly(runner, external_id: str) -> None:
    try:
        runner.stop(external_id)
    except Exception as e:
        logger.warning("could not stop runner %s: %s", external_id, e)


def stop_runner(job) -> None:
    """Stop the job's runner on its provider, if it has one (best effort)."""
    if not job.external_id or not job.provider or not runners.launches(job.provider.provider_type) \
            or job.compute_profile is None:
        return
    try:
        _stop_quietly(runners.for_profile(job.compute_profile, job.provider), job.external_id)
    except runners.LaunchError as e:
        logger.warning("inference job %s: can't stop runner %s: %s", job.job_id, job.external_id, e)


def _runner_failed(job, reason: str) -> None:
    """No runner will run the job: the platform's workers take it (when allowed), else it fails."""
    from compute.models import InferenceJob

    where = job.provider.name if job.provider else "the provider"
    cpu = _platform_cpu() if PLATFORM_FALLBACK else None
    if cpu is None:
        finish(job, error=f"{where} couldn't run it: {reason}")
        return
    summary = {**(job.result_summary or {}), "runner_failed": {"provider": where, "reason": reason[:500]}}
    if InferenceJob.objects.filter(pk=job.pk, status="pending").update(
            provider=cpu, external_id="", runner_key_hash="", result_summary=summary):
        job.provider, job.result_summary = cpu, summary
        _dispatch(job)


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


def _key_matches(job, key: str) -> bool:
    import secrets
    return bool(key and job.runner_key_hash) and secrets.compare_digest(job.runner_key_hash, runners.key_hash(key))


def claim_for_runner(job_id: str, key: str):
    """
    A launched runner takes its job: (job, None) now running, or (None, why not)
    — "unknown" for a wrong job or key, "taken" when it isn't waiting (claimed,
    finished or cancelled).
    """
    from compute.models import InferenceJob

    with transaction.atomic():
        # Only the job row is locked (provider is a nullable join: it can't be)
        job = (InferenceJob.objects.select_for_update(of=("self",)).select_related("model_version", "project", "provider")
               .filter(job_id=job_id).first())
        if job is None or not _key_matches(job, key):
            return None, "unknown"
        if job.status != "pending":
            return None, "taken"
        _start(job)
    return job, None


def runner_job(job_id: str, key: str):
    """The job, while it runs on the runner holding this key; None once it isn't its own."""
    from compute.models import InferenceJob

    job = InferenceJob.objects.select_related("model_version", "project", "provider").filter(job_id=job_id).first()
    if job is None or not _key_matches(job, key) or job.status != "running" or job.agent_id:
        return None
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


def next_images(job, limit: int = CHUNK, request_base: str = "", base: str = "") -> List[dict]:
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
        out.append({"project_image_id": i, "url": file_url(image.storage_profile, image.storage_key, request_base, base)})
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
    for job in (InferenceJob.objects.filter(status="running", lease_expires_at__lt=now)
                .select_related("provider", "compute_profile")):
        if job.attempts >= InferenceJob.MAX_ATTEMPTS:
            finish(job, error=f"The executor stopped responding {job.attempts} times")
            out["failed"] += 1
            continue
        reset = {}
        if job.provider and runners.launches(job.provider.provider_type):
            # Its runner stopped responding: stop it and forget it, so the job counts as being
            # launched (not as a waiting job whose runner failed) until the new runner starts
            stop_runner(job)
            reset = {"external_id": "", "runner_key_hash": "", "launched_at": now}
        n = InferenceJob.objects.filter(pk=job.pk, status="running", lease_expires_at__lt=now).update(
            status="pending", agent=None, lease_expires_at=None, **reset)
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

    out.update(_check_runners(now))
    return out


def _check_runners(now) -> dict:
    """
    Launched jobs no runner took yet: ask the provider how the runner is doing.
    One that won't run (image pull error, exited, gone) or hasn't taken the job
    within LAUNCH_WAIT is stopped, and the job moves to the platform's workers
    (or fails) with the reason.
    """
    from compute.models import InferenceJob

    out = {"launched": 0, "runner_failed": 0}
    waiting = (InferenceJob.objects.filter(status="pending", provider__provider_type__in=list(runners.RUNNERS))
               .select_related("provider", "compute_profile"))
    for job in waiting:
        if not job.external_id:
            # Not launched yet, or being launched (also after a requeue); a launch message that
            # got lost (worker restart) is sent again
            if (job.launched_at or job.created_at) < now - timedelta(minutes=2):
                _dispatch(job)
                out["launched"] += 1
            continue
        try:
            state = runners.for_profile(job.compute_profile, job.provider).state(job.external_id)
        except Exception as e:
            logger.warning("inference job %s: can't read runner %s: %s", job.job_id, job.external_id, e)
            state = runners.RunnerState("starting", f"The provider couldn't be asked: {e}")
        late = job.launched_at < now - LAUNCH_WAIT
        if state.phase in ("failed", "gone", "done"):
            reason = state.reason or "The runner ended without taking the job"
        elif late and state.phase == "running":
            reason = (f"The runner started but didn't take the job within {int(LAUNCH_WAIT.total_seconds() // 60)} "
                      "minutes (does its image have `malumetrix-infer run-job`, and can it reach the platform?)")
        elif late:
            reason = (f"The runner didn't start within {int(LAUNCH_WAIT.total_seconds() // 60)} minutes"
                      + (f": {state.reason}" if state.reason else ""))
        else:
            continue
        stop_runner(job)
        _runner_failed(job, reason)
        out["runner_failed"] += 1
    return out


# ── What a finished job turns into ───────────────────────────────────────────

def after_job(job_id: str) -> None:
    """Run the purpose's next step. Never raises: the job's own state is already saved."""
    from compute.models import InferenceJob

    job = InferenceJob.objects.select_related("model_version__model", "project", "evaluation").filter(job_id=job_id).first()
    if job is None:
        return
    if job.external_id:
        # Its runner on a cluster or RunPod: gone with the job (it exits by itself when it
        # finished it; a cancelled or failed one may still run). Not in this request.
        try:
            from api.tasks.inference_jobs import stop_inference_runner
            stop_inference_runner.apply_async(kwargs={"job_id": job.job_id}, queue="activity")
        except Exception:
            logger.exception("inference job %s: couldn't ask to stop its runner", job.job_id)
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
