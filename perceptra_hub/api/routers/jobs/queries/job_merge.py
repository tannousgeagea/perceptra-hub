"""
Merge jobs: the counterpart of split (job_slice.py).

The images of every selected job move into one of them (the target, by
default the oldest); the others are soft-deleted. Images keep their status,
the target keeps its name (unless renamed) and assignee, and its status is
re-derived from its images (jobs.lifecycle).
"""
import logging
from uuid import UUID

from asgiref.sync import sync_to_async
from django.db import transaction
from django.utils import timezone
from fastapi import APIRouter, Depends, HTTPException, status

from api.dependencies import ProjectContext, get_project_context
from api.routers.jobs.schemas import JobMergeRequest
from jobs.models import Job, JobImage, JobStatus

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/projects")


def merge_jobs(project, data: JobMergeRequest, user=None) -> dict:
    job_ids = list(dict.fromkeys(data.job_ids))
    if len(job_ids) < 2:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Select at least two jobs to merge")
    if data.target_job_id is not None and data.target_job_id not in job_ids:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail="The job to keep must be one of the merged jobs")

    with transaction.atomic():
        jobs = list(
            Job.objects.select_for_update()
            .filter(project=project, id__in=job_ids, is_active=True)
            .order_by("created_at", "id")
        )
        missing = sorted(set(job_ids) - {j.id for j in jobs})
        if missing:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                                detail=f"Jobs not found: {', '.join(map(str, missing))}")
        sliced = [j.name for j in jobs if j.status == JobStatus.SLICED]
        if sliced:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                                detail=f"Split jobs cannot be merged: {', '.join(sliced)}")

        target = next(j for j in jobs if j.id == data.target_job_id) if data.target_job_id else jobs[0]
        sources = [j for j in jobs if j.id != target.id]
        source_ids = [j.id for j in sources]
        now = timezone.now()

        # An image may already have a link to the target (active or not,
        # unique per job): revive that one and retire the source's.
        in_target = dict(JobImage.objects.filter(job=target).values_list("project_image_id", "id"))
        moving = JobImage.objects.filter(job_id__in=source_ids, is_active=True)
        overlap = list(moving.filter(project_image_id__in=in_target.keys()).values_list("id", "project_image_id"))
        if overlap:
            JobImage.objects.filter(id__in=[in_target[pi] for _, pi in overlap]).update(
                is_active=True, deleted_at=None, unassigned_at=None, updated_by=user
            )
            JobImage.objects.filter(id__in=[ji for ji, _ in overlap]).update(
                is_active=False, deleted_at=now, unassigned_at=now, updated_by=user
            )
        # The same image in two source jobs: it moves once.
        seen, duplicates = set(in_target), []
        for ji, pi in moving.exclude(project_image_id__in=in_target.keys()).order_by("id").values_list(
            "id", "project_image_id"
        ):
            if pi in seen:
                duplicates.append(ji)
            seen.add(pi)
        if duplicates:
            JobImage.objects.filter(id__in=duplicates).update(
                is_active=False, deleted_at=now, unassigned_at=now, updated_by=user
            )
        moved = moving.exclude(project_image_id__in=in_target.keys()).exclude(id__in=duplicates).update(
            job=target, updated_by=user
        )

        target.image_count = JobImage.objects.filter(job=target, is_active=True).count()
        update_fields = ["image_count", "updated_by", "updated_at"]
        if data.name and data.name.strip():
            target.name = data.name.strip()
            update_fields.append("name")
        target.updated_by = user
        target.save(update_fields=update_fields)

        for job in sources:
            job.image_count = 0
            job.description = f"{job.description or ''}\nMerged into {target.name} (#{target.id})".strip()
            job.save(update_fields=["image_count", "description", "updated_at"])
            job.soft_delete(user=user)

        # Bulk updates send no signals: bring the target's status in line.
        from jobs.lifecycle import sync_jobs
        target_id = target.id
        transaction.on_commit(lambda: sync_jobs([target_id], announce=False))

    logger.info("Merged jobs %s into job %s (%d images moved)", source_ids, target.id, moved)
    return {
        "message": f"Merged {len(jobs)} jobs into {target.name}",
        "job": {"id": str(target.id), "name": target.name, "image_count": target.image_count},
        "merged_job_ids": [str(i) for i in source_ids],
        "images_moved": moved,
    }


@router.post(
    "/{project_id}/jobs/merge",
    summary="Merge Jobs",
    description="Move the images of several jobs into one of them; the others are removed",
)
async def merge_project_jobs(
    project_id: UUID,
    data: JobMergeRequest,
    project_ctx: ProjectContext = Depends(get_project_context),
):
    project_ctx.require_manage_permission()
    return await sync_to_async(merge_jobs)(project_ctx.project, data, user=project_ctx.user)
