"""
Inference deployment orchestrator: promotes a trained ModelVersion to staging
or production in the model registry, and records it (InferenceDeployment).

Production is a status, not a server: devices and servers get the version
through Fleet ("Deploy to devices"); comparisons and auto-annotation run as
inference jobs (inferences/jobs.py). Only when a hosted inference service is
configured (INFERENCE_SERVICE_URL) is the version also loaded into it, and
that is best effort: it never blocks a promotion.
"""

import logging
import os
from typing import Optional

import requests
from django.db import transaction
from django.utils import timezone

from ml_models.models import ModelVersion

logger = logging.getLogger(__name__)


class InferenceOrchestrator:
    """
    Promotes a ModelVersion in the registry.

    Responsibilities:
    - Validate the version is trained
    - Update ModelVersion.deployment_status (retiring the previous production one)
    - Record InferenceDeployment audit entry
    - Load it into the hosted inference service, when one is configured (best effort)
    """

    def __init__(self, model_version: ModelVersion) -> None:
        self.model_version = model_version
        self.organization = model_version.model.organization

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def deploy(
        self,
        target_env: str = "production",
        user=None,
        class_names: Optional[list[str]] = None,
    ) -> "InferenceDeployment":
        """
        Promote model_version to `target_env` in the registry.

        Steps:
        1. Validate the version is trained
        2. Update ModelVersion.deployment_status
        3. If target_env == 'production': retire previous production version
        4. Record InferenceDeployment
        5. With a hosted inference service configured: load it there (best effort)

        Returns:
            InferenceDeployment record

        Raises:
            ValueError: model not ready for deployment
        """
        from inferences.models import InferenceDeployment

        self._validate_for_deployment()

        inference_url = self._get_inference_service_url()
        version_id = str(self.model_version.version_id)

        logger.info("Deploying model_version=%s target=%s", version_id, target_env)

        with transaction.atomic():
            # Retire any currently active deployment for this version
            InferenceDeployment.objects.filter(
                model_version=self.model_version, is_active=True
            ).update(is_active=False, undeployed_at=timezone.now())

            # If promoting to production, retire the previous production version
            if target_env == "production":
                self._retire_previous_production(InferenceDeployment)
                self.model_version.deployment_status = "production"
                if user:
                    self.model_version.deployed_by = user
                    self.model_version.deployed_at = timezone.now()
            else:
                self.model_version.deployment_status = "staging"

            self.model_version.save(update_fields=["deployment_status", "deployed_at", "deployed_by"])

            deployment = InferenceDeployment.objects.create(
                model_version=self.model_version,
                target_env=target_env,
                inference_service_url=inference_url,
                deployed_by=user,
                is_active=True,
            )

        if inference_url:
            self._load_into_hosted_service(inference_url, class_names)

        logger.info("Deployment complete: version=%s env=%s", version_id, target_env)
        return deployment

    def undeploy(self, user=None) -> None:
        """
        Mark the version retired (and unload it from the hosted inference
        service when one is configured, best effort). Devices keep running it
        until Fleet sends them another version.
        """
        from inferences.models import InferenceDeployment

        inference_url = self._get_inference_service_url()
        version_id = str(self.model_version.version_id)

        logger.info("Undeploying model_version=%s", version_id)

        if inference_url:
            try:
                requests.delete(f"{inference_url}/v1/models/{version_id}", timeout=15)
            except requests.RequestException as e:
                logger.warning("Could not unload %s from the hosted inference service: %s", version_id, e)

        with transaction.atomic():
            InferenceDeployment.objects.filter(
                model_version=self.model_version, is_active=True
            ).update(is_active=False, undeployed_at=timezone.now())

            self.model_version.deployment_status = "retired"
            self.model_version.save(update_fields=["deployment_status"])

        logger.info("Undeployment complete: version=%s", version_id)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _validate_for_deployment(self) -> None:
        mv = self.model_version
        if mv.status != "trained":
            raise ValueError(
                f"ModelVersion {mv.version_id} status is '{mv.status}', expected 'trained'."
            )

    def _load_into_hosted_service(self, inference_url: str, class_names: Optional[list[str]]) -> None:
        """Best effort: a hosted service that can't take the version doesn't undo the promotion."""
        from inferences.jobs import file_url, package

        version_id = str(self.model_version.version_id)
        try:
            art = package(self.model_version)
            # The same link logic as inference jobs (local storage works too)
            storage_url = file_url(self.model_version.storage_profile, art.storage_key)
            names = class_names or art.manifest.get("classes") or self._get_class_names()
            self._call_load_endpoint(inference_url, version_id, storage_url, self._get_task_name(), names)
        except Exception as e:
            logger.warning("Version %s promoted, but the hosted inference service didn't load it: %s", version_id, e)

    def _get_class_names(self) -> list[str]:
        """Retrieve ordered class names from the project's AnnotationGroup."""
        try:
            from annotations.models import AnnotationClass, AnnotationGroup
            project = self.model_version.model.project
            group = AnnotationGroup.objects.filter(project=project).first()
            if group is None:
                return []
            classes = AnnotationClass.objects.filter(
                annotation_group=group
            ).order_by("class_id").values_list("name", flat=True)
            return list(classes)
        except Exception as e:
            logger.warning("Could not retrieve class names: %s", e)
            return []

    def _get_task_name(self) -> str:
        """Map ModelTask name to inference service task string."""
        task = self.model_version.model.task
        if task is None:
            return "object-detection"
        name = task.name.lower().replace(" ", "-")
        return name

    def _get_inference_service_url(self) -> str:
        """The hosted inference service, if this server has one ("" = none)."""
        return os.getenv("INFERENCE_SERVICE_URL", os.getenv("REMOTE_INFERENCE_URL", "")).rstrip("/")

    def _call_load_endpoint(
        self,
        inference_url: str,
        version_id: str,
        storage_url: str,
        task: str,
        class_names: list[str],
    ) -> None:
        payload = {
            "version_id": version_id,
            "storage_url": storage_url,
            "task": task,
            "class_names": class_names,
        }
        try:
            resp = requests.post(
                f"{inference_url}/v1/models/load",
                json=payload,
                timeout=120,
            )
            if resp.status_code not in (200, 201):
                raise RuntimeError(
                    f"Inference service load failed ({resp.status_code}): {resp.text}"
                )
        except requests.RequestException as e:
            raise RuntimeError(f"Could not reach inference service: {e}") from e

    def _retire_previous_production(self, InferenceDeployment) -> None:
        """Mark any previous production ModelVersion as 'retired'."""
        current_production = self.model_version.model.get_production_version()
        if current_production and current_production.pk != self.model_version.pk:
            # Unload from the hosted inference service, if there is one (best-effort)
            inference_url = self._get_inference_service_url()
            if inference_url:
                try:
                    requests.delete(
                        f"{inference_url}/v1/models/{current_production.version_id}",
                        timeout=15,
                    )
                except Exception:
                    pass  # Don't block promotion if old model unload fails

            InferenceDeployment.objects.filter(
                model_version=current_production, is_active=True
            ).update(is_active=False, undeployed_at=timezone.now())

            current_production.deployment_status = "retired"
            current_production.save(update_fields=["deployment_status"])
            logger.info("Retired previous production version: %s", current_production.version_id)
