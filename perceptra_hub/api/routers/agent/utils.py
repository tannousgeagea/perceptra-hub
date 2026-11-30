
from fastapi import APIRouter, HTTPException, Depends, Header
from typing import List, Optional, Dict, Any

from compute.models import Agent
from compute.services.agent_manager import AgentManager
from asgiref.sync import sync_to_async


# ============= Helper Functions =============

def _release(tag: Optional[str]):
    """'v0.13.35' -> (0, 13, 35); None for 'dev', 'latest' or ''."""
    parts = (tag or "").strip().lstrip("vV").split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        return None
    return tuple(int(p) for p in parts)


def agent_uptime_seconds(agent: Agent) -> Optional[float]:
    """How long the agent process has run, from the start time it reports; None if offline or unknown."""
    import time
    started = (agent.system_info or {}).get('started_at')
    if not agent.is_online or not isinstance(started, (int, float)):
        return None
    return max(0.0, time.time() - started)


def agent_version_info(agent: Agent) -> Dict[str, Any]:
    """
    The agent's release next to this hub's. CI publishes the agent with the hub's
    tag, so the hub's own release is the one its agents should run. A hub built
    without APP_VERSION can't tell: latest_version is None, no update is flagged.
    """
    from django.conf import settings
    latest = settings.APP_VERSION or None
    current, target = _release(agent.version), _release(latest)
    if target is None:
        update = False
    elif current is None:
        # Connected but reports no release: an agent from before versions were reported
        update = bool(agent.last_heartbeat) and not agent.version
    else:
        update = current < target
    return {
        "version": agent.version or None,
        "latest_version": latest,
        "update_available": update,
        "update_image": f"{settings.COMPUTE_AGENT_IMAGE}:{latest}" if update else None,
    }

async def authenticate_agent_from_header(
    x_agent_key: Optional[str] = Header(None),
    x_agent_secret: Optional[str] = Header(None)
) -> Agent:
    """Authenticate agent from headers"""
    if not x_agent_key or not x_agent_secret:
        raise HTTPException(401, "Missing agent credentials")
    
    @sync_to_async
    def auth():
        return AgentManager.authenticate_agent(x_agent_key, x_agent_secret)
    
    agent = await auth()
    
    if not agent:
        raise HTTPException(401, "Invalid agent credentials")
    
    return agent