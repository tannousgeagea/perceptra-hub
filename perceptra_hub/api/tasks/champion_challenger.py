"""
Champion / challenger evaluation Celery task.

Runs automatically after every training job completes:
  1. Deploys the challenger (new version) to 'staging'
  2. Validates it against the val split of its dataset version
  3. Computes EvaluationReport metrics (reuses evaluation/pipeline.py dataclasses)
  4. Compares against the champion (current production version), scored on the
     same images, and on the field test set too once the model has one
     (fleet/field_test.py)
  5. Emits a recommendation with its reason; auto-promotes only when better on
     both (a person decides otherwise)
"""

import logging
import traceback

from celery import shared_task
from django.utils import timezone

logger = logging.getLogger(__name__)

# Detections below this confidence are left out when scoring (both versions alike)
SCORE_CONFIDENCE = 0.25


@shared_task(
    bind=True,
    queue='evaluation',
    max_retries=2,
    default_retry_delay=60,
    name='api.tasks.champion_challenger.run_champion_challenger_evaluation',
)
def run_champion_challenger_evaluation(self, evaluation_id: str, task_id: str = None):
    """
    Execute champion/challenger evaluation for a ModelEvaluation record.

    Called ~30 seconds after training completes (see train_model.py step 10).
    """
    from inferences.models import ModelEvaluation
    from common_utils.progress.core import track_progress

    if task_id:
        track_progress(task_id=task_id, percentage=0, message="Starting evaluation...", status="running")

    try:
        evaluation = ModelEvaluation.objects.select_related(
            "challenger__model__organization",
            "champion__model__organization",
            "dataset_version__project",
        ).get(evaluation_id=evaluation_id)
    except ModelEvaluation.DoesNotExist:
        logger.error("ModelEvaluation %s not found", evaluation_id)
        return

    evaluation.status = "running"
    evaluation.save(update_fields=["status"])

    try:
        # The challenger must be loaded in the inference service to be scored
        _ensure_deployed(evaluation.challenger)
        challenger_metrics = _evaluate_model_version(evaluation.challenger, evaluation.dataset_version)

        # The champion on the same images (its stored training metrics were measured
        # on another dataset version, so comparing them would mean nothing)
        champion_metrics = {}
        if evaluation.champion is not None:
            champion_metrics = _evaluate_model_version(evaluation.champion, evaluation.dataset_version)

        evaluation.challenger_metrics = challenger_metrics
        evaluation.champion_metrics = champion_metrics

        # Compute delta on primary metric
        primary = evaluation.primary_metric
        challenger_score = challenger_metrics.get(primary, 0.0) or 0.0
        champion_score = champion_metrics.get(primary, 0.0) or 0.0

        delta = challenger_score - champion_score
        evaluation.improvement_delta = delta

        # The field test set: frames from the devices that neither version trained on
        field = _score_field(evaluation)
        evaluation.field_delta = field["delta"]

        recommendation, evaluation.decision_reason = _decide(evaluation, delta, field)
        evaluation.recommendation = recommendation

        if task_id:
            track_progress(
                task_id=task_id, percentage=80,
                message=f"Recommendation: {recommendation} (delta={delta:+.4f})",
                status="running",
            )

        # Auto-promote if recommended
        if recommendation == "promote":
            error = _promote_challenger(evaluation)
            if error:
                evaluation.decision_reason = f"{evaluation.decision_reason} Promoting it failed: {error}"[:500]

        evaluation.status = "completed"
        evaluation.completed_at = timezone.now()
        evaluation.save()

        logger.info(
            "Evaluation %s complete: recommendation=%s delta=%+.4f auto_promoted=%s",
            evaluation_id, recommendation, delta, evaluation.auto_promoted,
        )

        if task_id:
            track_progress(task_id=task_id, percentage=100, message="Evaluation complete", status="completed")

        return {
            "evaluation_id": evaluation_id,
            "recommendation": recommendation,
            "improvement_delta": delta,
            "auto_promoted": evaluation.auto_promoted,
        }

    except Exception as e:
        error_trace = traceback.format_exc()
        logger.error("Evaluation %s failed: %s\n%s", evaluation_id, e, error_trace)
        evaluation.status = "failed"
        evaluation.error_message = str(e)
        evaluation.save(update_fields=["status", "error_message"])

        if task_id:
            track_progress(task_id=task_id, percentage=0, message=f"Failed: {e}", status="failed")

        raise self.retry(exc=e)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _evaluate_model_version(model_version, dataset_version, project_images=None, label: str = "validation") -> dict:
    """
    Run inference and compute metrics on the dataset version's val split, or on
    `project_images` (the field test set) when given.

    Reuses the stored PredictionImageResult records if they exist (kept under
    the evaluation's dataset version), otherwise calls run_inference().
    """
    from inferences.models import PredictionImageResult, PredictionOverlay
    from projects.models import VersionImage
    from common_utils.inference.utils import run_inference
    from django.db import transaction

    if project_images is None:
        project_images = [
            vi.project_image for vi in VersionImage.objects.filter(
                version=dataset_version,
                split__in=["val", "valid"],
            ).select_related("project_image__image")
        ]

    from annotations.models import Annotation, ground_truth_q

    tp = fp = fn = 0
    scored = failed = 0
    last_error = None

    for project_image in project_images:
        image = project_image.image
        result, created = PredictionImageResult.objects.get_or_create(
            model_version=model_version,
            dataset_version=dataset_version,
            image=image,
        )

        if created:
            # Need to run inference
            try:
                preds = run_inference(
                    image=image,
                    model_version_id=str(model_version.version_id),
                    confidence_threshold=SCORE_CONFIDENCE,
                )
            except Exception as e:
                logger.warning("Inference failed for image %s: %s", image.id, e)
                result.delete()
                failed += 1
                last_error = e
                continue

            overlays = []
            for pred in preds:
                bbox = pred.get("bbox", {})
                if isinstance(bbox, dict):
                    bbox_list = [
                        bbox.get("x_min", 0.0), bbox.get("y_min", 0.0),
                        bbox.get("x_max", 0.0), bbox.get("y_max", 0.0),
                    ]
                elif isinstance(bbox, list):
                    bbox_list = bbox
                else:
                    continue
                overlays.append(PredictionOverlay(
                    prediction_result=result,
                    class_id=pred.get("class_id"),
                    class_label=pred.get("class_label", ""),
                    confidence=pred.get("confidence", 0.0),
                    bbox=bbox_list,
                ))
            with transaction.atomic():
                PredictionOverlay.objects.bulk_create(overlays)

        # Compare predictions vs. ground truth: every box a person drew, imported or
        # approved (field frames carry reviewed predictions, not manual boxes)
        gt_annotations = Annotation.objects.filter(
            ground_truth_q(),
            project_image=project_image,
            is_active=True,
            is_deleted=False,
        ).select_related("annotation_class")
        # Results stored by Validate keep boxes down to 0.01: score both versions at one threshold
        overlays_qs = PredictionOverlay.objects.filter(prediction_result=result, confidence__gte=SCORE_CONFIDENCE)

        image_tp, image_fp, image_fn = _match_predictions_to_gt(
            list(overlays_qs), list(gt_annotations)
        )
        tp += image_tp
        fp += image_fp
        fn += image_fn
        scored += 1

    if scored == 0 and failed:
        # Every image failed: a score of 0 would read as "the model is useless"
        raise RuntimeError(f"Inference failed on all {failed} {label} images: {last_error}")
    if scored == 0:
        raise RuntimeError(f"There are no {label} images to compare on")

    total_gt = tp + fn
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / total_gt if total_gt > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "total_images": len(project_images),
        "scored_images": scored,
        "failed_images": failed,
    }


def _ensure_deployed(model_version) -> None:
    """Load a version that isn't in staging or production into the inference service, as staging."""
    if model_version.deployment_status in ("staging", "production"):
        return
    from inferences.orchestrator import InferenceOrchestrator
    InferenceOrchestrator(model_version).deploy(target_env="staging")


def _match_predictions_to_gt(overlays, gt_annotations, iou_threshold: float = 0.5) -> tuple[int, int, int]:
    """
    Greedy IoU matching between predictions and ground-truth boxes of the same
    class (a box around the right object with the wrong class is a miss).
    Most confident predictions match first. Returns (tp, fp, fn).
    """
    if not gt_annotations:
        return 0, len(overlays), 0
    if not overlays:
        return 0, 0, len(gt_annotations)

    def _label(name) -> str:
        return (name or "").strip().lower()

    gt_labels = [_label(gt.annotation_class.name) for gt in gt_annotations]
    matched_gt = set()
    tp = 0
    for overlay in sorted(overlays, key=lambda o: o.confidence, reverse=True):
        best_iou = 0.0
        best_gt_idx = -1
        for idx, gt in enumerate(gt_annotations):
            if idx in matched_gt or gt_labels[idx] != _label(overlay.class_label):
                continue
            iou = _bbox_iou(overlay.bbox, gt.data)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = idx

        if best_iou >= iou_threshold and best_gt_idx >= 0:
            tp += 1
            matched_gt.add(best_gt_idx)

    fp = len(overlays) - tp
    fn = len(gt_annotations) - len(matched_gt)
    return tp, fp, fn


def _bbox_iou(pred_bbox, gt_bbox) -> float:
    """
    Compute IoU between two normalized [xmin, ymin, xmax, ymax] bboxes.
    Handles both list and dict formats.
    """
    def _to_list(bbox):
        if isinstance(bbox, dict):
            return [bbox.get("x_min", 0), bbox.get("y_min", 0),
                    bbox.get("x_max", 0), bbox.get("y_max", 0)]
        return bbox

    try:
        p = _to_list(pred_bbox)
        g = _to_list(gt_bbox)
        xi1 = max(p[0], g[0]); yi1 = max(p[1], g[1])
        xi2 = min(p[2], g[2]); yi2 = min(p[3], g[3])
        inter = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
        area_p = max(0.0, p[2] - p[0]) * max(0.0, p[3] - p[1])
        area_g = max(0.0, g[2] - g[0]) * max(0.0, g[3] - g[1])
        union = area_p + area_g - inter
        return inter / union if union > 0 else 0.0
    except Exception:
        return 0.0


def _score_field(evaluation) -> dict:
    """
    Both versions on the model's field test set, when it has enough reviewed
    frames. Fills the evaluation's field metrics; returns the delta (None when
    there is no field test set yet) and the counts for the decision's wording.
    """
    from fleet import field_test

    challenger, champion = evaluation.challenger, evaluation.champion
    images, skipped = field_test.test_images(challenger.model, [challenger, champion])
    out = {"delta": None, "images": len(images), "skipped": skipped, "min_images": field_test.MIN_IMAGES}
    if len(images) < field_test.MIN_IMAGES:
        return out

    extra = {"skipped_trained_on": skipped}
    evaluation.challenger_field_metrics = {
        **_evaluate_model_version(challenger, evaluation.dataset_version, images, "field test"), **extra}
    if champion is not None:
        evaluation.champion_field_metrics = {
            **_evaluate_model_version(champion, evaluation.dataset_version, images, "field test"), **extra}
        primary = evaluation.primary_metric
        out["delta"] = (evaluation.challenger_field_metrics.get(primary) or 0.0) \
            - (evaluation.champion_field_metrics.get(primary) or 0.0)
    return out


def _decide(evaluation, val_delta: float, field: dict) -> tuple:
    """
    (recommendation, reason). Promoted automatically only when better on the
    validation images and, once the model has one, on the field test set too;
    worse with nothing better keeps production; anything else a person decides.
    """
    if evaluation.champion is None:
        return "promote", "First version: nothing in production to compare it with."

    threshold = evaluation.auto_promote_threshold
    deltas = {"validation": val_delta}
    if field["delta"] is not None:
        deltas["the field test set"] = field["delta"]

    def part(name, d):
        points = f"{d * 100:+.1f} F1 points"
        if d >= threshold:
            return f"better on {name} ({points})"
        if d < -0.01:
            return f"worse on {name} ({points})"
        return f"about the same on {name} ({points}, needs {threshold * 100:+.1f})"

    better = [d >= threshold for d in deltas.values()]
    worse = [d < -0.01 for d in deltas.values()]
    if all(better):
        recommendation, outcome = "promote", "promoted automatically."
    elif any(worse) and not any(better):
        recommendation, outcome = "keep_champion", "production stays as it is."
    else:
        recommendation, outcome = "inconclusive", "a person decides."

    reason = "; ".join(part(n, d) for n, d in deltas.items())
    reason = f"{reason[0].upper()}{reason[1:]}: {outcome}"
    if field["delta"] is None:
        reason += (f" No field test set yet ({field['images']} of {field['min_images']} reviewed"
                   f" held-out field frames), so validation decided.")
    if field["skipped"]:
        n = field["skipped"]
        reason += f" Left out of the field test set: {n} frame{'s' if n != 1 else ''} a version trained on."
    return recommendation, reason[:500]


def _promote_challenger(evaluation) -> str:
    """Deploy challenger to production and retire champion. Returns the error, if any."""
    from inferences.orchestrator import InferenceOrchestrator

    try:
        orchestrator = InferenceOrchestrator(evaluation.challenger)
        orchestrator.deploy(target_env="production")
        evaluation.auto_promoted = True
        logger.info("Auto-promoted challenger %s to production", evaluation.challenger.version_id)
        return ""
    except Exception as e:
        logger.warning("Auto-promotion failed for %s: %s", evaluation.challenger.version_id, e)
        return str(e)


def queue_evaluation(model_version) -> None:
    """
    Queue the champion/challenger comparison for a version that just finished
    training, whoever trained it (platform worker or GPU agent). Never raises:
    a failure here must not fail the training that succeeded.
    """
    import uuid as _uuid
    try:
        from inferences.models import ModelEvaluation

        champion = model_version.model.get_production_version()
        dataset_version = model_version.dataset_version
        if dataset_version is None:
            logger.warning(
                "No dataset_version on model_version %s — skipping evaluation",
                model_version.version_id,
            )
            return

        evaluation = ModelEvaluation.objects.create(
            evaluation_id=str(_uuid.uuid4()),
            challenger=model_version,
            champion=champion,
            dataset_version=dataset_version,
        )
        run_champion_challenger_evaluation.apply_async(
            kwargs={"evaluation_id": evaluation.evaluation_id},
            queue="evaluation",
            countdown=30,
        )
        logger.info(
            "Champion/challenger evaluation queued: evaluation_id=%s challenger=%s champion=%s",
            evaluation.evaluation_id, model_version.version_id,
            champion.version_id if champion else None,
        )
    except Exception as e:
        logger.warning("Failed to trigger champion/challenger evaluation: %s", e)
