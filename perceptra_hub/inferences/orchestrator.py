"""
Inference deployment orchestrator: promotes a trained ModelVersion to staging
or production in the model registry, and records it (InferenceDeployment).

Production is a status, not a server: devices and servers (Fleet devices that
serve an endpoint) get the version through Fleet ("Deploy to devices");
comparisons, validation, auto-annotation and model runs are inference jobs on
the organization's compute (inferences/jobs.py). The hub runs no model itself.
"""

import logging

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
    ) -> "InferenceDeployment":
        """
        Promote model_version to `target_env` in the registry.

        Steps:
        1. Validate the version is trained
        2. Update ModelVersion.deployment_status
        3. If target_env == 'production': retire previous production version
        4. Record InferenceDeployment

        Returns:
            InferenceDeployment record

        Raises:
            ValueError: model not ready for deployment
        """
        from inferences.models import InferenceDeployment

        self._validate_for_deployment()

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
                inference_service_url="",  # no hosted service any more; devices get it through Fleet
                deployed_by=user,
                is_active=True,
            )

        logger.info("Deployment complete: version=%s env=%s", version_id, target_env)
        return deployment

    def undeploy(self, user=None) -> None:
        """
        Mark the version retired. Devices keep running it until Fleet sends
        them another version.
        """
        from inferences.models import InferenceDeployment

        version_id = str(self.model_version.version_id)

        logger.info("Undeploying model_version=%s", version_id)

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

    def _retire_previous_production(self, InferenceDeployment) -> None:
        """Mark any previous production ModelVersion as 'retired'."""
        current_production = self.model_version.model.get_production_version()
        if current_production and current_production.pk != self.model_version.pk:
            InferenceDeployment.objects.filter(
                model_version=current_production, is_active=True
            ).update(is_active=False, undeployed_at=timezone.now())

            current_production.deployment_status = "retired"
            current_production.save(update_fields=["deployment_status"])
            logger.info("Retired previous production version: %s", current_production.version_id)
