"""
Champion / challenger evaluation Celery task.

Runs automatically after every training job completes, in two phases:
  1. Queues inference jobs (inferences/jobs.py): the challenger (new version)
     and the champion (production) on the val split of the challenger's
     dataset version, and on the model's field test set too once it has one
     (fleet/field_test.py). They run wherever the organization's compute is.
  2. When the last job ends (finish_evaluation), scores each version from the
     stored predictions against the ground truth, here in the hub, and emits a
     recommendation with its reason; auto-promotes only when better on both
     (a person decides otherwise).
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
    name='api.tasks.champion_challenger.run_champion_challenger_evaluation',
)
def run_champion_challenger_evaluation(self, evaluation_id: str, task_id: str = None):
    """
    Phase 1: queue the inference jobs of a ModelEvaluation. Called ~30 seconds
    after training completes (queue_evaluation). Retries are the jobs' own
    (a lapsed claim is requeued), so this task never retries.
    """
    from inferences import jobs
    from inferences.models import ModelEvaluation

    try:
        evaluation = ModelEvaluation.objects.select_related(
            "challenger__model__organization",
            "champion__model__organization",
            "dataset_version__project",
        ).get(evaluation_id=evaluation_id)
    except ModelEvaluation.DoesNotExist:
        logger.error("ModelEvaluation %s not found", evaluation_id)
        return
    if evaluation.status != "pending":
        return  # already started

    from django.db import transaction

    created = []
    try:
        sets = _image_sets(evaluation)
        if not sets["validation"]:
            raise RuntimeError("There are no validation images to compare on")

        # The champion on the same images: its stored training metrics were measured
        # on another dataset version, so comparing them would mean nothing
        versions = [("challenger", evaluation.challenger)]
        if evaluation.champion is not None:
            versions.append(("champion", evaluation.champion))
        # One transaction: no job is dispatched before all exist (a fast worker
        # must not conclude with half of them), and a failure leaves none behind
        with transaction.atomic():
            evaluation.status = "running"
            evaluation.error_message = ""
            evaluation.save(update_fields=["status", "error_message"])
            for image_set, images in (("validation", sets["validation"]), ("field", sets["field"])):
                for role, version in versions:
                    if not images:
                        continue
                    job = jobs.submit(version, images, "evaluation", evaluation=evaluation, role=role,
                                      image_set=image_set, confidence=SCORE_CONFIDENCE)
                    if image_set == "field":
                        _note(job, skipped_trained_on=sets["skipped"])
                    created.append(job)
        logger.info("Evaluation %s: %d inference jobs queued", evaluation_id, len(created))
        if task_id:
            from common_utils.progress.core import track_progress
            track_progress(task_id=task_id, percentage=10, message="Running both versions…", status="running")
        return {"evaluation_id": evaluation_id, "jobs": [j.job_id for j in created]}

    except Exception as e:
        logger.error("Evaluation %s failed: %s\n%s", evaluation_id, e, traceback.format_exc())
        evaluation.status = "failed"
        evaluation.error_message = str(e)[:2000]
        evaluation.save(update_fields=["status", "error_message"])
        return {"evaluation_id": evaluation_id, "error": str(e)}


def finish_evaluation(evaluation_id: str) -> None:
    """
    Phase 2, called when one of the evaluation's jobs ends: once none is left
    running, score both versions from their predictions, decide, and promote
    when that's the decision. A job that failed fails the evaluation with its reason.
    """
    from django.db import transaction

    from inferences.jobs import ACTIVE
    from inferences.models import ModelEvaluation

    with transaction.atomic():
        # Lock the evaluation row only (the champion join is nullable, which Postgres can't lock)
        evaluation = (ModelEvaluation.objects.select_for_update(of=("self",))
                      .select_related("challenger__model", "champion__model").filter(evaluation_id=evaluation_id).first())
        if evaluation is None or evaluation.status != "running":
            return
        all_jobs = list(evaluation.inference_jobs.select_related("model_version"))
        if any(j.status in ACTIVE for j in all_jobs):
            return
        try:
            bad = next((j for j in all_jobs if j.status != "completed"), None)
            if bad is not None:
                name = bad.model_version.version_name or f"v{bad.model_version.version_number}"
                raise RuntimeError(f"Running {name} on the {bad.image_set} images {bad.status}: "
                                   f"{bad.error_message or 'no reason given'}")
            by = {(j.evaluation_role, j.image_set): j for j in all_jobs}
            if ("challenger", "validation") not in by:
                raise RuntimeError("The comparison has no validation results")
            _conclude(evaluation, by)
        except Exception as e:
            logger.error("Evaluation %s failed: %s", evaluation_id, e)
            evaluation.status = "failed"
            evaluation.error_message = str(e)[:2000]
            evaluation.completed_at = timezone.now()
            evaluation.save(update_fields=["status", "error_message", "completed_at"])


def _conclude(evaluation, by: dict) -> None:
    """Scores, delta, decision, promotion; saves the evaluation as completed."""
    evaluation.challenger_metrics = _score(by[("challenger", "validation")], "validation")
    evaluation.champion_metrics = _score(by[("champion", "validation")], "validation") \
        if ("champion", "validation") in by else {}

    primary = evaluation.primary_metric
    delta = (evaluation.challenger_metrics.get(primary) or 0.0) - (evaluation.champion_metrics.get(primary) or 0.0)
    evaluation.improvement_delta = delta

    # The field test set: frames from the devices that neither version trained on
    field = _score_field(evaluation, by)
    evaluation.field_delta = field["delta"]

    recommendation, evaluation.decision_reason = _decide(evaluation, delta, field)
    evaluation.recommendation = recommendation
    if recommendation == "promote":
        error = _promote_challenger(evaluation)
        if error:
            evaluation.decision_reason = f"{evaluation.decision_reason} Promoting it failed: {error}"[:500]

    evaluation.status = "completed"
    evaluation.completed_at = timezone.now()
    evaluation.save()
    logger.info("Evaluation %s complete: recommendation=%s delta=%+.4f auto_promoted=%s",
                evaluation.evaluation_id, recommendation, delta, evaluation.auto_promoted)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _image_sets(evaluation) -> dict:
    """
    {"validation": the val split of the challenger's dataset version,
     "field": the model's field test set (empty below its minimum),
     "skipped": field frames left out because a version trained on them}
    """
    from fleet import field_test
    from projects.models import VersionImage

    validation = [vi.project_image for vi in VersionImage.objects.filter(
        version=evaluation.dataset_version, split__in=["val", "valid"]).select_related("project_image")]
    field, skipped = field_test.test_images(evaluation.challenger.model, [evaluation.challenger, evaluation.champion])
    return {
        "validation": validation,
        "field": field if len(field) >= field_test.MIN_IMAGES else [],
        "skipped": skipped,
    }


def _note(job, **values) -> None:
    """Keep facts about a job's images with its results (finish() merges into result_summary)."""
    from compute.models import InferenceJob
    job.result_summary = {**(job.result_summary or {}), **values}
    InferenceJob.objects.filter(pk=job.pk).update(result_summary=job.result_summary)


def _score(job, label: str) -> dict:
    """
    Precision, recall and F1 of one finished job's predictions against the
    ground truth: every box a person drew, imported or approved (field frames
    carry reviewed predictions, not manual boxes).
    """
    from annotations.models import Annotation, ground_truth_q
    from inferences.jobs import predictions_by_image

    predictions = predictions_by_image(job)
    truth: dict = {}
    for gt in (Annotation.objects.filter(ground_truth_q(), project_image_id__in=list(predictions),
                                         is_active=True, is_deleted=False).select_related("annotation_class")):
        truth.setdefault(gt.project_image_id, []).append(gt)

    tp = fp = fn = 0
    for image_id, preds in predictions.items():
        # Both versions at one threshold, whatever the job was asked for
        kept = [p for p in preds if (p.get("confidence") or 0.0) >= SCORE_CONFIDENCE]
        image_tp, image_fp, image_fn = _match_predictions_to_gt(kept, truth.get(image_id, []))
        tp += image_tp
        fp += image_fp
        fn += image_fn

    scored = len(predictions)
    failed = job.done_images - scored
    if scored == 0:
        # Every image failed: a score of 0 would read as "the model is useless"
        raise RuntimeError(f"Inference failed on all {job.total_images} {label} images")

    total_gt = tp + fn
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / total_gt if total_gt > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "total_images": job.total_images,
        "scored_images": scored,
        "failed_images": max(0, failed),
    }


def _match_predictions_to_gt(predictions, gt_annotations, iou_threshold: float = 0.5) -> tuple[int, int, int]:
    """
    Greedy IoU matching between predictions ({class_name, confidence, bbox})
    and ground-truth boxes of the same class (a box around the right object with
    the wrong class is a miss). Most confident predictions match first.
    Returns (tp, fp, fn).
    """
    truth = [{"class_name": gt.annotation_class.name, "bbox": gt.data} for gt in gt_annotations]
    tp = len(match_boxes(predictions, truth, iou_threshold))
    return tp, len(predictions) - tp, len(truth) - tp


def match_boxes(predictions, truth, iou_threshold: float = 0.5) -> dict:
    """
    {prediction index: (ground-truth index, IoU)} — greedy IoU matching between
    predictions ({class_name, confidence, bbox}) and ground-truth boxes
    ({class_name, bbox}) of the same class (a box around the right object with
    the wrong class is a miss). Most confident predictions match first.
    """
    def _label(name) -> str:
        return (name or "").strip().lower()

    gt_labels = [_label(gt.get("class_name")) for gt in truth]
    matched_gt = set()
    matches = {}
    order = sorted(range(len(predictions)), key=lambda i: predictions[i].get("confidence") or 0.0, reverse=True)
    for i in order:
        pred = predictions[i]
        best_iou = 0.0
        best_gt_idx = -1
        for idx, gt in enumerate(truth):
            if idx in matched_gt or gt_labels[idx] != _label(pred.get("class_name")):
                continue
            iou = _bbox_iou(pred.get("bbox"), gt.get("bbox"))
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = idx

        if best_iou >= iou_threshold and best_gt_idx >= 0:
            matched_gt.add(best_gt_idx)
            matches[i] = (best_gt_idx, best_iou)
    return matches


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


def _score_field(evaluation, by: dict) -> dict:
    """
    Both versions on the model's field test set, when it had enough reviewed
    frames for jobs to run on. Fills the evaluation's field metrics; returns the
    delta (None when there is no field test set yet) and the counts for the
    decision's wording.
    """
    from fleet import field_test

    challenger, champion = evaluation.challenger, evaluation.champion
    job = by.get(("challenger", "field"))
    if job is None:
        images, skipped = field_test.test_images(challenger.model, [challenger, champion])
        return {"delta": None, "images": len(images), "skipped": skipped, "min_images": field_test.MIN_IMAGES}

    skipped = (job.result_summary or {}).get("skipped_trained_on", 0)
    out = {"delta": None, "images": job.total_images, "skipped": skipped, "min_images": field_test.MIN_IMAGES}
    extra = {"skipped_trained_on": skipped}
    evaluation.challenger_field_metrics = {**_score(job, "field test"), **extra}
    if ("champion", "field") in by:
        evaluation.champion_field_metrics = {**_score(by[("champion", "field")], "field test"), **extra}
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
