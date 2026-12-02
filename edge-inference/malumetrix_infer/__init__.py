"""Serves the models Malumetrix Fleet deploys to a device."""
import os

__version__ = os.getenv("MALUMETRIX_INFER_VERSION") or "dev"
