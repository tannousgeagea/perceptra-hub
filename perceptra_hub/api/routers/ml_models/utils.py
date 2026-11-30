
from ml_models.models import Model, ModelVersion, ModelTag, ModelFramework, ModelTask
from asgiref.sync import sync_to_async
from fastapi import HTTPException, status

# Console forms send camelCase; trainers read snake_case
TRAINING_CONFIG_KEYS = {
    'batchSize': 'batch_size',
    'learningRate': 'learning_rate',
    'modelSize': 'model_size',
}


def build_training_config(request_config: dict | None, model_defaults: dict | None) -> dict:
    """
    One run's training config: the model's saved settings (chosen when it was
    created: epochs, optimizer, scheduler, ...) with the request's values on top.
    model_size is left out here; the caller puts it in model_params.
    """
    config = {}
    for source in (model_defaults or {}, request_config or {}):
        for key, value in source.items():
            key = TRAINING_CONFIG_KEYS.get(key, key)
            if key == 'model_size' or value is None:
                continue
            config[key] = value
    # The size training will use, stated in the version's config (the deploy manifest's input_size)
    if 'image_size' not in config and 'imgsz' not in config:
        from dataclasses import fields
        from training.trainers.base import TrainingConfig
        config['image_size'] = next(f.default for f in fields(TrainingConfig) if f.name == 'image_size')
    return config


def serialize_model_version(version: ModelVersion) -> dict:
    """Serialize a model version to dict"""
    dataset_info = None
    if version.dataset_version:
        dataset = version.dataset_version
        dataset_info = {
            "id": str(dataset.id),
            "name": dataset.version_name or f"v{dataset.id}",
            "version": dataset.version_name or str(dataset.id),
            "item_count": dataset.project.project_images.count() if hasattr(dataset, 'project') else 0,
            "created_at": dataset.created_at
        }
    
    # Generate presigned URLs for artifacts
    checkpoint_url = version.get_checkpoint_url() if version.checkpoint_key else None
    onnx_url = None
    if version.onnx_model_key:
        # Similar to checkpoint URL generation
        from storage.services import get_storage_adapter_for_profile, get_local_media_url
        if version.storage_profile.backend == "local":
            onnx_url = get_local_media_url(f"{version.storage_profile.config['base_path']}/{version.onnx_model_key}")
        else:
            adapter = get_storage_adapter_for_profile(version.storage_profile)
            presigned = adapter.generate_presigned_url(version.onnx_model_key, expiration=3600, method='GET')
            onnx_url = presigned.url
    
    logs_url = version.get_logs_url() if version.training_logs_key else None
    
    return {
        "id": version.version_id,
        "pk": version.id,
        "version_number": version.version_number,
        "version_name": version.version_name,
        "status": version.status,
        "deployment_status": version.deployment_status,
        "model_size": version.model_size or "",
        "metrics": version.metrics,
        "config": version.config,
        "dataset": dataset_info,
        "artifacts": {
            "checkpoint": checkpoint_url,
            "onnx": onnx_url,
            "logs": logs_url,
        },
        "tags": sorted(tag.name for tag in version.tags.all()),
        "created_by": version.created_by.email if version.created_by else None,
        "created_at": version.created_at,
        "deployed_at": version.deployed_at
    }


@sync_to_async
def serialize_model_detail(model: Model) -> dict:
    """Serialize full model details"""
    versions = [
        serialize_model_version(v) 
        for v in model.versions.filter(is_deleted=False).order_by('-version_number')
    ]
    
    latest_version = model.get_latest_version()
    production_version = model.get_production_version()
    
    return {
        "id": model.model_id,
        "name": model.name,
        "description": model.description,
        "task": model.task.name,
        "framework": model.framework.name,
        "tags": [tag.name for tag in model.tags.all()],
        "project_id": str(model.project.project_id),
        "project_name": model.project.name,
        # Saved training settings; the train forms start from these
        "config": model.default_config or {},
        "versions": versions,
        "latest_version": serialize_model_version(latest_version) if latest_version else None,
        "production_version": serialize_model_version(production_version) if production_version else None,
        "created_by": model.created_by.email if model.created_by else None,
        "created_at": model.created_at,
        "updated_at": model.updated_at
    }

@sync_to_async
def serialize_models(models):
    result = []
    for model in models:
        latest_version = model.get_latest_version()
        production_version = model.get_production_version()
        result.append({
            "id": model.model_id,
            "name": model.name,
            "description": model.description,
            "task": model.task.name,
            "framework": model.framework.name,
            "tags": [tag.name for tag in model.tags.all()],
            "version_count": model.versions.filter(is_deleted=False).count(),
            "latest_version_number": latest_version.version_number if latest_version else None,
            "latest_status": latest_version.status if latest_version else None,
            "latest_version_model_size": model.default_config.get('model_size') if model.default_config else None,
            "has_production_version": production_version is not None,
            "production_version_number": production_version.version_number if production_version else None,
            "production_version_id": production_version.version_id if production_version else None,
            "created_at": model.created_at,
            "updated_at": model.updated_at
        })

    return result


@sync_to_async
def get_model_by_id(model_id: str, organization) -> Model:
    """Fetch model by ID with organization check"""
    try:
        return Model.objects.select_related(
            'task', 'framework', 'project', 'created_by'
        ).prefetch_related(
            'tags',
            'versions__dataset_version__project',
            'versions__created_by',
            'versions__deployed_by',
            'versions__tags',
        ).get(
            model_id=model_id,
            organization=organization,
            is_deleted=False
        )
    except Model.DoesNotExist:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model {model_id} not found"
        )