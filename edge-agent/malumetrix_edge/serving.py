"""
Serving: when this device is a server (serve_url set), what the platform is told
about its inference service — the address applications call, whether the
service answers its health check, and whether it asks for an API key.

The check goes to the service as the agent reaches it (serve_check_url, by
default the service behind notify_url, e.g. http://inference:8080), not to
serve_url: the public address may not be reachable from inside the device.
It expects the Malumetrix inference service's API (/v1/healthz, /v1/models).
"""
import logging
import urllib.error
import urllib.request
from typing import Optional

from .config import Config

log = logging.getLogger("malumetrix_edge.serving")
TIMEOUT_S = 3


def check_base(cfg: Config) -> Optional[str]:
    """The service's base address for the checks, or None when it can't be told."""
    if cfg.serve_check_url:
        return cfg.serve_check_url.rstrip("/")
    for url, suffix in ((cfg.notify_url, "/v1/reload"), (cfg.health_url, "/v1/healthz")):
        if url and url.rstrip("/").endswith(suffix):
            return url.rstrip("/")[: -len(suffix)]
    return None


def _status(url: str) -> int:
    """HTTP status of a GET (0: no answer)."""
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_S) as resp:
            return resp.status
    except urllib.error.HTTPError as e:
        return e.code
    except (urllib.error.URLError, OSError, ValueError):
        return 0


def report(cfg: Config) -> dict:
    """The heartbeat's "serving" block: {} when the device serves no one."""
    if not cfg.serve_url:
        return {}
    out = {"url": cfg.serve_url.rstrip("/"), "healthy": None, "auth": None, "error": None}
    base = check_base(cfg)
    if base is None:
        out["error"] = "Set MALUMETRIX_SERVE_CHECK_URL so the agent can check the inference service"
        return out
    health = _status(f"{base}/v1/healthz")
    out["healthy"] = 200 <= health < 300
    if not out["healthy"]:
        out["error"] = (f"{base}/v1/healthz answered {health}" if health else f"No answer from {base}")[:300]
        return out
    models = _status(f"{base}/v1/models")
    out["auth"] = True if models == 401 else False if 200 <= models < 300 else None
    return out
