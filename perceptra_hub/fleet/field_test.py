"""
The field test set: about 1 field frame in 5, held out of training, so a new
version can be compared with the one in production on images from the
devices' own cameras that neither of them learned from.

Membership comes from the sample id (stable, nothing stored, and frames that
arrived before this existed are covered too). A frame counts once a person
reviewed it (its approved boxes are the ground truth). Auto-built datasets
leave every held-out frame out; a hand-made dataset may still include one, so
the comparison skips frames either version trained on.

The other 4 in 5 are training frames: a "field_frames" retraining policy fires
once enough reviewed ones are not in the newest version's dataset yet.
"""
import hashlib

from django.db.models import Q

from fleet.models import FieldSample

SHARE = 5          # 1 in SHARE field frames is held out
MIN_IMAGES = 10    # below this the field test set is too small to decide anything


def in_field_test(sample_id) -> bool:
    return int(hashlib.sha1(str(sample_id).encode()).hexdigest(), 16) % SHARE == 0


def _registered(**filters):
    return FieldSample.objects.filter(status=FieldSample.Status.REGISTERED, project_image__isnull=False, **filters)


def held_out_ids(project) -> set:
    """Project image ids of every held-out field frame in the project (reviewed or not)."""
    rows = _registered(project_image__project=project).values_list("sample_id", "project_image_id")
    return {pid for sid, pid in rows if in_field_test(sid)}


def _reviewed_q() -> Q:
    # The same images automatic retraining trains on: checked by a person, not rejected
    return (Q(project_image__reviewed=True) | Q(project_image__finalized=True)) & Q(project_image__is_active=True) \
        & ~Q(project_image__status="rejected")


def counts(model) -> dict:
    """How far the model's field test set is: held-out frames, how many are reviewed, the minimum."""
    held = {sid for sid in _registered(model=model).values_list("sample_id", flat=True) if in_field_test(sid)}
    reviewed = {sid for sid in _registered(model=model).filter(_reviewed_q()).values_list("sample_id", flat=True)
                if in_field_test(sid)}
    return {"held_out": len(held), "reviewed": len(reviewed), "min_images": MIN_IMAGES}


def _latest_round(model):
    """The model's newest version that has (or is getting) a dataset: failed and stopped runs taught it nothing."""
    from ml_models.models import ModelVersion
    return (ModelVersion.objects.filter(model=model, dataset_version__isnull=False)
            .exclude(status__in=("failed", "cancelled")).order_by("-created_at").first())


def new_training_frames(model) -> dict:
    """
    Reviewed field frames (not held out) that are not in the dataset of the
    model's newest version: what a retrain would add. A run in progress counts
    as having them, so a policy doesn't fire again while it trains.
    """
    from projects.models import VersionImage

    rows = _registered(model=model).filter(_reviewed_q()).values_list("sample_id", "project_image_id")
    ids = {pid for sid, pid in rows if not in_field_test(sid)}
    latest = _latest_round(model)
    if latest and ids:
        ids -= set(VersionImage.objects.filter(version_id=latest.dataset_version_id, project_image_id__in=list(ids))
                   .values_list("project_image_id", flat=True))
    return {
        "new": len(ids),
        "since_version": (latest.version_name or f"v{latest.version_number}") if latest else None,
        "training_now": latest.status in ("queued", "training") if latest else False,
    }


def progress(model, now=None) -> dict:
    """For the Field tab: the field test set, and how close the next retrain from field frames is."""
    from datetime import timedelta
    from django.utils import timezone
    from training.models import RetrainingPolicy

    now = now or timezone.now()
    policy = (RetrainingPolicy.objects.filter(model=model, trigger_type="field_frames")
              .order_by("-is_active", "-created_at").first())
    cooldown_until = None
    if policy and policy.last_triggered_at:
        until = policy.last_triggered_at + timedelta(hours=policy.min_hours_between_runs)
        cooldown_until = until.isoformat() if until > now else None
    return {
        "field_test": counts(model),
        "training_frames": new_training_frames(model),
        "policy": {
            "policy_id": policy.policy_id, "is_active": policy.is_active, "every": policy.min_new_field_frames,
            "auto_submit_training": policy.auto_submit_training,
            "last_triggered_at": policy.last_triggered_at.isoformat() if policy.last_triggered_at else None,
            "cooldown_until": cooldown_until,
        } if policy else None,
    }


def test_images(model, versions) -> tuple:
    """
    (project images to score on, how many were skipped because one of `versions`
    trained on them). The images are the model's reviewed held-out field frames.
    """
    from projects.models import VersionImage

    samples = _registered(model=model).filter(_reviewed_q()).select_related("project_image__image")
    images = {s.project_image_id: s.project_image for s in samples if in_field_test(s.sample_id)}
    datasets = [v.dataset_version_id for v in versions if v is not None and v.dataset_version_id]
    trained_on = set(
        VersionImage.objects.filter(version_id__in=datasets, split="train", project_image_id__in=list(images))
        .values_list("project_image_id", flat=True)
    ) if datasets and images else set()
    return [pi for pid, pi in sorted(images.items()) if pid not in trained_on], len(trained_on)
