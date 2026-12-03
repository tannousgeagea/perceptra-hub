import os
import requests
from fastapi import HTTPException
from common_utils.azure_manager.core import AzureManager
from django.core.files.storage import default_storage

INFERENCE_SERVICE_URL = os.getenv("INFERENCE_SERVICE_URL", os.getenv("REMOTE_INFERENCE_URL", ""))

def image_bytes(image) -> bytes:
    """An images.Image's file, from the storage profile that holds it (local, S3, Azure, …)."""
    from storage.services import get_storage_adapter_for_profile
    return get_storage_adapter_for_profile(image.storage_profile).download_file(image.storage_key)


def run_inference(image, model_version_id:str, confidence_threshold:float=0.25):
    """
    image: an images.Image (read from its own storage profile) or, for older
    callers, a path in Django's default storage.
    """
    if isinstance(image, str):
        with default_storage.open(image, "rb") as f:
            data = f.read()
    else:
        data = image_bytes(image)

    params = {
        "confidence_threshold": confidence_threshold,
    }
    response = requests.post(f"{INFERENCE_SERVICE_URL}/v1/infer/{model_version_id}", files={"file": ("image", data)},
                             params=params, timeout=60)

    if response.status_code != 200:
        raise HTTPException(status_code=500, detail=f"Error in inference service: {response.text}")

    result = response.json()
    return result.get("predictions", [])


if __name__ == "__main__":

    import django
    django.setup()

    image = "images/AGR_gate01_left_2025-03-24_06-37-27_3ca7e74e-4ed5-4f95-8afa-75863a7cbb85_EVopA3L.jpg"
    model_version_id = 5

    result = run_inference(
        image=image,
        model_version_id=model_version_id,
    )

    print(result)