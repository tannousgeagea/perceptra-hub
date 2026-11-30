"""
The address machines outside use to reach this server: compute agents in their
install command, edge devices for enrolment and downloads.

settings.PUBLIC_URL when it is set. Otherwise the address the person's browser
used (its Origin header: the console forwards /api, so that address reaches the
API too), and last the request's own address.
"""
from typing import Optional, Tuple
from urllib.parse import urlsplit


def _origin(value: Optional[str]) -> str:
    """'http://10.16.0.8:5173/settings' -> 'http://10.16.0.8:5173'; '' if not an http(s) URL."""
    if not value:
        return ""
    parts = urlsplit(value.strip())
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return ""
    return f"{parts.scheme}://{parts.netloc}"


def public_url(request=None) -> Tuple[str, str]:
    """(url, source): source is "setting", "browser", "request" or "" (nothing known)."""
    from django.conf import settings

    configured = (getattr(settings, "PUBLIC_URL", "") or "").rstrip("/")
    if configured:
        return configured, "setting"
    if request is not None:
        browser = _origin(request.headers.get("origin")) or _origin(request.headers.get("referer"))
        if browser:
            return browser, "browser"
        own = str(request.base_url).rstrip("/")
        if own:
            return own, "request"
    return "", ""
