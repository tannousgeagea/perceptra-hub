"""
The platform's inference executor: runs inference jobs routed to the platform's
workers (queue "inference"), with the same runtime as the agents and devices
(agent/batch_inference.py). It reads files straight from storage; it goes
through inferences/jobs.py like any executor (claim, chunks, finish).

Also the sweep (beat, every minute) that requeues lapsed claims, moves jobs
no agent picked up and checks the runners started on a cluster or RunPod, and
the tasks that start and stop those runners.
"""
import logging
import os

from celery import shared_task

logger = logging.getLogger(__name__)

DEVICE = os.getenv("INFERENCE_DEVICE", "auto")


@shared_task(name="inference:run_job", acks_late=True)
def run_inference_job(job_id: str):
    from agent.batch_inference import Runner, describe_error, options_of
    from inferences import jobs
    from projects.models import ProjectImage
    from storage.services import get_storage_adapter_for_profile

    job = jobs.claim_for_platform(job_id)
    if job is None:
        return {"job_id": job_id, "skipped": "not waiting"}
    try:
        version = job.model_version
        art = jobs.package(version)
        model_bytes = get_storage_adapter_for_profile(version.storage_profile).download_file(art.storage_key)
        runner = Runner(model_bytes, art.manifest, device=DEVICE, expected_sha256=art.sha256)
    except Exception as e:
        logger.exception("inference job %s: model failed to load", job_id)
        jobs.finish(job, error=f"The model couldn't be loaded: {describe_error(e)}")
        return {"job_id": job_id, "status": "failed"}

    opts = options_of({"confidence_threshold": job.confidence_threshold, "options": job.options})
    try:
        while True:
            if jobs.is_cancelled(job):
                return {"job_id": job_id, "status": "cancelled"}
            ids = jobs.remaining_ids(job)[:jobs.CHUNK]
            if not ids:
                break
            images = {pi.id: pi for pi in ProjectImage.objects.filter(id__in=ids, project=job.project)
                      .select_related("image__storage_profile")}
            results = []
            for i in ids:
                pi = images.get(i)
                if pi is None:
                    results.append({"project_image_id": i, "error": "The image is no longer in the project"})
                    continue
                try:
                    data = get_storage_adapter_for_profile(pi.image.storage_profile).download_file(pi.image.storage_key)
                    results.append({"project_image_id": i, "predictions": runner.predict(data, **opts)})
                except Exception as e:
                    results.append({"project_image_id": i, "error": describe_error(e)})
            jobs.record(job, results)
        jobs.finish(job, runtime={**runner.runtime, "executor": "platform"})
        return {"job_id": job_id, "status": "finished"}
    except Exception as e:
        logger.exception("inference job %s failed", job_id)
        jobs.finish(job, error=describe_error(e))
        return {"job_id": job_id, "status": "failed"}
    finally:
        runner.close()


@shared_task(name="activity:inference_sweep")
def inference_sweep():
    from inferences import jobs
    return jobs.sweep()


@shared_task(name="activity:inference_launch_runner")
def launch_inference_runner(job_id: str):
    """Start the runner of a job routed to a cluster or RunPod (compute/runners.py)."""
    from inferences import jobs
    return {"job_id": job_id, "runner": jobs.launch(job_id)}


@shared_task(name="activity:inference_stop_runner")
def stop_inference_runner(job_id: str):
    """Stop the runner of a job that ended (best effort; a finished runner has exited already)."""
    from compute.models import InferenceJob
    from inferences import jobs
    job = InferenceJob.objects.select_related("provider", "compute_profile").filter(job_id=job_id).first()
    if job is not None:
        jobs.stop_runner(job)
    return {"job_id": job_id}
