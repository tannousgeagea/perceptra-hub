"""
Retraining policy evaluator.

Called hourly by the evaluate_retraining_policies Celery Beat task.
For each active RetrainingPolicy, checks whether the trigger condition
is met and, if so, creates a new DatasetVersion snapshot and submits
a training job via the existing TrainingOrchestrator.
"""

import hashlib
import logging
import uuid
from datetime import timedelta
from typing import Optional

from django.utils import timezone

from training.models import RetrainingPolicy

logger = logging.getLogger(__name__)


class RetrainingService:

    def evaluate_all_policies(self) -> list[dict]:
        """
        Evaluate all active retraining policies.

        Returns a list of summary dicts for each policy that was triggered.
        """
        policies = RetrainingPolicy.objects.filter(is_active=True).select_related(
            "model__project", "compute_profile"
        )

        triggered = []
        for policy in policies:
            try:
                result = self._evaluate_policy(policy)
                if result:
                    triggered.append(result)
            except Exception as e:
                logger.error("Error evaluating policy %s: %s", policy.policy_id, e)

        logger.info("Retraining evaluation complete: %d/%d policies triggered", len(triggered), len(policies))
        return triggered

    def _evaluate_policy(self, policy: RetrainingPolicy) -> Optional[dict]:
        # Cooldown check
        if policy.last_triggered_at:
            elapsed_hours = (timezone.now() - policy.last_triggered_at).total_seconds() / 3600
            if elapsed_hours < policy.min_hours_between_runs:
                return None

        triggered = False
        reason = ""

        if policy.trigger_type in ("annotation_count", "combined"):
            if self._check_annotation_count(policy):
                triggered = True
                reason = "annotation_count_threshold_reached"

        if not triggered and policy.trigger_type in ("correction_rate", "combined"):
            if self._check_correction_rate(policy):
                triggered = True
                reason = "correction_rate_threshold_reached"

        if not triggered and policy.trigger_type in ("time_elapsed", "combined"):
            if self._check_time_elapsed(policy):
                triggered = True
                reason = "max_days_since_training_exceeded"

        if not triggered and policy.trigger_type == "alert":
            if self._check_alert(policy):
                triggered = True
                reason = "critical_monitoring_alert"

        if not triggered and policy.trigger_type == "field_frames":
            if self._check_field_frames(policy):
                triggered = True
                reason = "reviewed_field_frames_reached"

        if not triggered:
            return None

        logger.info("Policy %s triggered: reason=%s", policy.policy_id, reason)
        return self._trigger_retraining(policy, reason)

    # ------------------------------------------------------------------
    # Trigger condition checks
    # ------------------------------------------------------------------

    def _check_annotation_count(self, policy: RetrainingPolicy) -> bool:
        from annotations.models import Annotation

        cutoff = (
            policy.last_triggered_at
            or (timezone.now() - timedelta(days=policy.lookback_days))
        )

        count = Annotation.objects.filter(
            project_image__project=policy.model.project,
            reviewed=True,
            is_deleted=False,
            reviewed_at__gte=cutoff,
        ).count()

        logger.debug("Policy %s: new_reviewed_annotations=%d threshold=%d",
                     policy.policy_id, count, policy.min_new_annotations)
        return count >= policy.min_new_annotations

    def _check_correction_rate(self, policy: RetrainingPolicy) -> bool:
        if policy.min_correction_rate is None:
            return False

        from annotations.models import AnnotationAudit

        latest_version = policy.model.get_latest_version()
        if latest_version is None:
            return False

        cutoff = timezone.now() - timedelta(days=policy.lookback_days)
        audits = AnnotationAudit.objects.filter(
            annotation__project_image__project=policy.model.project,
            annotation__annotation_source="prediction",
            annotation__reviewed_at__gte=cutoff,
        )
        total = audits.count()
        if total == 0:
            return False

        errors = audits.filter(evaluation_status__in=["FP", "FN"]).count()
        rate = errors / total
        logger.debug("Policy %s: correction_rate=%.3f threshold=%.3f",
                     policy.policy_id, rate, policy.min_correction_rate)
        return rate >= policy.min_correction_rate

    def _check_time_elapsed(self, policy: RetrainingPolicy) -> bool:
        if policy.max_days_since_training is None:
            return False

        from ml_models.models import ModelVersion
        latest = ModelVersion.objects.filter(
            model=policy.model,
            status="trained",
        ).order_by("-created_at").first()

        if latest is None:
            return True  # Never trained — retrain now

        age_days = (timezone.now() - latest.created_at).days
        logger.debug("Policy %s: age_days=%d max_days=%d",
                     policy.policy_id, age_days, policy.max_days_since_training)
        return age_days >= policy.max_days_since_training

    def _check_alert(self, policy: RetrainingPolicy) -> bool:
        """
        A critical alert nobody acknowledged yet, on one of this model's
        versions, raised since the policy last ran (or within lookback_days).
        Acknowledging an alert means "seen, don't act on it".
        """
        from temporal_analysis.models import MetricAlert

        since = policy.last_triggered_at or (timezone.now() - timedelta(days=policy.lookback_days))
        found = MetricAlert.objects.filter(
            model_version__model=policy.model,
            severity="critical",
            is_acknowledged=False,
            alert_date__gt=since,
        ).exists()
        logger.debug("Policy %s: critical alert since %s: %s", policy.policy_id, since, found)
        return found

    def _check_field_frames(self, policy: RetrainingPolicy) -> bool:
        """
        Enough reviewed field frames that the newest version's dataset doesn't
        have (held-out field test frames don't count; a run in progress has them).
        """
        from fleet.field_test import new_training_frames

        frames = new_training_frames(policy.model)
        logger.debug("Policy %s: new reviewed field frames=%d every=%d",
                     policy.policy_id, frames["new"], policy.min_new_field_frames)
        return frames["new"] >= policy.min_new_field_frames

    # ------------------------------------------------------------------
    # Trigger action
    # ------------------------------------------------------------------

    def _trigger_retraining(self, policy: RetrainingPolicy, reason: str) -> Optional[dict]:
        from django.db import transaction
        from ml_models.models import ModelVersion
        from training.models import TrainingSession
        from training.orchestrator import TrainingOrchestrator

        model = policy.model
        project = model.project
        now = timezone.now()

        # The new version continues from the one in production (else the latest trained one)
        current_production = model.get_production_version()
        latest_trained = (
            ModelVersion.objects.filter(model=model, status="trained")
            .order_by("-version_number")
            .first()
        )
        parent = current_production or latest_trained

        # 1. The dataset: a fresh, exported snapshot of the reviewed images, or the one
        #    already in use. Training (platform worker or agent) needs the exported zip.
        # A field-frames policy always needs a new snapshot: the old dataset hasn't got
        # the new frames, so it would retrain on the same data and fire again forever.
        if policy.auto_create_dataset_version or policy.trigger_type == "field_frames":
            dataset_version = self._build_dataset(project, reason, now)
        else:
            dataset_version = self._existing_dataset(project, parent)

        # Cool down whatever happens next, so a failing export isn't retried every hour
        policy.last_triggered_at = now
        policy.save(update_fields=["last_triggered_at"])

        if dataset_version is None:
            logger.warning("Policy %s: no exported dataset to train on; retraining skipped", policy.policy_id)
            return None

        with transaction.atomic():
            # 2. Create a new ModelVersion (child of the parent above)
            new_version_number = (
                ModelVersion.objects.filter(model=model)
                .order_by("-version_number")
                .values_list("version_number", flat=True)
                .first()
                or 0
            ) + 1

            from storage.services import get_writable_storage_profile

            storage_profile = get_writable_storage_profile(model.project.organization)

            model_version = ModelVersion.objects.create(
                version_id=str(uuid.uuid4()),
                model=model,
                dataset_version=dataset_version,
                parent_version=parent,
                version_number=new_version_number,
                version_name=f"auto-{now.strftime('%Y%m%d-%H%M')}",
                status="draft",
                storage_profile=storage_profile,
                config=model.default_config or {},
            )

            # 3. Create TrainingSession
            training_session = TrainingSession.objects.create(
                session_id=str(uuid.uuid4()),
                model_version=model_version,
                storage_profile=storage_profile,
                config=model.default_config or {},
                status="pending",
            )

        # 4. Submit via TrainingOrchestrator, once the records above are committed
        #    (a worker or agent picking the job up must find them)
        if policy.auto_submit_training:
            compute_profile_id = (
                policy.compute_profile.profile_id if policy.compute_profile else None
            )
            try:
                orchestrator = TrainingOrchestrator(model_version)
                orchestrator.submit_training(
                    training_session=training_session,
                    compute_profile_id=compute_profile_id,
                )
            except Exception as e:
                logger.error(
                    "Failed to submit training for policy %s: %s",
                    policy.policy_id, e,
                )

        logger.info(
            "Retraining triggered: policy=%s model=%s new_version=%s reason=%s",
            policy.policy_id, model.name, model_version.version_id, reason,
        )
        return {
            "policy_id": policy.policy_id,
            "model_id": model.model_id,
            "model_version_id": str(model_version.version_id),
            "training_session_id": training_session.session_id,
            "reason": reason,
        }

    def _build_dataset(self, project, reason: str, now):
        """
        A new dataset version of the project's reviewed images, exported (the zip
        training downloads). None when there is nothing to train on or the export fails.

        Only images a person checked: field frames arrive carrying the model's own
        detections (annotated, not reviewed), and training on those would teach the
        model its own mistakes.
        """
        from django.db import transaction
        from django.db.models import Q
        from common_utils.dataset_export.streaming.manager import StreamingDatasetExportManager
        from projects.models import ProjectImage, Version, VersionImage
        from storage.services import get_default_storage_profile

        storage_profile = get_default_storage_profile(project.organization)
        if storage_profile is None:
            logger.warning("Project %s: no default storage profile to export a dataset to", project.id)
            return None

        from fleet.field_test import held_out_ids

        # Field frames held out to compare versions on never go into training
        held_out = held_out_ids(project)
        image_ids = [
            pid for pid in ProjectImage.objects.filter(project=project, is_active=True)
            .filter(Q(reviewed=True) | Q(finalized=True))
            .exclude(status="rejected")
            .values_list("id", flat=True)
            if pid not in held_out
        ]
        if not image_ids:
            return None

        # Each image keeps the split it had in the project's latest dataset holding it,
        # so the validation images stay the same from one version to the next (and the
        # new model is compared on images it never trained on). New images: 80/10/10.
        known = dict(
            VersionImage.objects.filter(version__project=project, project_image_id__in=image_ids)
            .order_by("version__version_number")
            .values_list("project_image_id", "split")
        )

        with transaction.atomic():
            version = Version.objects.create(
                project=project,
                version_number=self._next_version_number(project),
                version_name=f"auto-{now.strftime('%Y%m%d-%H%M')}",
                description=f"Auto-generated by retraining policy ({reason})",
                storage_profile=storage_profile,
            )
            VersionImage.objects.bulk_create([
                VersionImage(version=version, project_image_id=pid, split=known.get(pid) or self._new_split(pid))
                for pid in image_ids
            ])
            version.total_images = len(image_ids)
            version.save(update_fields=["total_images"])

        if not StreamingDatasetExportManager.export_version(version.id):
            logger.error("Dataset %s (project %s) failed to export; retraining skipped", version.version_name, project.id)
            return None
        version.refresh_from_db()
        return version

    @staticmethod
    def _existing_dataset(project, parent):
        """The parent version's dataset, else the project's latest exported one."""
        from projects.models import Version

        if parent is not None and parent.dataset_version and parent.dataset_version.export_status == "completed":
            return parent.dataset_version
        return (
            Version.objects.filter(project=project, export_status="completed")
            .order_by("-version_number")
            .first()
        )

    @staticmethod
    def _new_split(project_image_id: int) -> str:
        """80/10/10, decided by the image id so it doesn't change between runs."""
        bucket = int(hashlib.sha1(str(project_image_id).encode()).hexdigest(), 16) % 10
        return "train" if bucket < 8 else ("val" if bucket == 8 else "test")

    @staticmethod
    def _next_version_number(project) -> int:
        from projects.models import Version
        last = Version.objects.filter(project=project).order_by("-version_number").first()
        return (last.version_number + 1) if last else 1
