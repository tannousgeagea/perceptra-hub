"""
How this server is set up, for the console's agent and Fleet screens: its
release and the address agents and devices are told to use. Any signed-in
member may read it (no secrets).
"""
from typing import Optional

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from api.dependencies import RequestContext, get_request_context
from common_utils.public_url import public_url

router = APIRouter()


class SystemInfo(BaseModel):
    release: Optional[str] = Field(None, description="This server's release (APP_VERSION); None in a local build")
    public_url: str = Field("", description="The address agents and devices are told to use")
    public_url_source: str = Field("", description='"setting" (PUBLIC_URL) or "browser"/"request": a guess')
    compute_agent_image: str
    edge_agent_image: str
    hosted_inference: bool = Field(False, description="This server has a hosted inference endpoint (INFERENCE_SERVICE_URL)")


@router.get("/system/info", response_model=SystemInfo)
def system_info(request: Request, ctx: RequestContext = Depends(get_request_context)):
    import os

    from django.conf import settings
    url, source = public_url(request)
    return SystemInfo(
        release=settings.APP_VERSION or None,
        public_url=url,
        public_url_source=source,
        compute_agent_image=f"{settings.COMPUTE_AGENT_IMAGE}:{settings.AGENT_IMAGE_TAG}",
        edge_agent_image=f"{settings.EDGE_AGENT_IMAGE}:{settings.AGENT_IMAGE_TAG}",
        hosted_inference=bool(os.getenv("INFERENCE_SERVICE_URL", os.getenv("REMOTE_INFERENCE_URL", ""))),
    )
