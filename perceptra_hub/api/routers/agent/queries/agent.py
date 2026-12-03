"""
Agent Management API Endpoints
File: api/routers/agents.py
"""
from os import getenv as env
import io
from fastapi import APIRouter, HTTPException, Depends, Header, File, UploadFile, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

from api.dependencies import get_request_context, RequestContext
from memberships.roles import roles_for_permission
from compute.models import Agent, AgentAPIKey, ComputeProvider
from compute.services.agent_manager import AgentManager
from django.db.models import Q
from django.utils import timezone
from asgiref.sync import sync_to_async
from api.routers.agent.schemas import *
from api.routers.agent.utils import *

router = APIRouter(prefix="/agents",)
# Install commands carry common_utils.public_url (settings.PUBLIC_URL, or the admin's browser address)
from common_utils.public_url import public_url
# ============= User-Facing Endpoints (Require Auth) =============

@router.post("/register", response_model=RegisterAgentResponse)
async def register_agent(
    request: RegisterAgentRequest,
    http_request: Request,
    ctx: RequestContext = Depends(get_request_context)
):
    """
    Register a new on-premise agent.
    Returns API key (only shown once!) and install command.
    Org admins only: the agent's key receives training jobs and datasets.
    """
    if not ctx.has_role(*roles_for_permission("admin")):
        raise HTTPException(
            status_code=403,
            detail="Registering a compute agent needs the admin role in the organization",
        )
    # Convert Pydantic models to dicts
    gpu_info = [gpu.model_dump() for gpu in request.gpu_info]
    system_info = request.system_info.model_dump()
    
    @sync_to_async
    def register():
        return AgentManager.register_agent(
            organization_id=ctx.organization.id,
            name=request.name,
            gpu_info=gpu_info,
            system_info=system_info,
            created_by_id=ctx.user.id
        )
    
    agent, secret_key = await register()
    
    # Get API key
    @sync_to_async
    def get_key():
        return AgentAPIKey.objects.get(agent=agent, is_active=True)
    
    api_key = await get_key()
    
    # Generate install command
    api_url, api_url_source = public_url(http_request)
    install_command = _generate_install_command(
        api_url=api_url,
        key_id=api_key.key_id,
        secret_key=secret_key,
        agent_id=agent.agent_id
    )

    return RegisterAgentResponse(
        agent_id=agent.agent_id,
        name=agent.name,
        api_key=api_key.key_id,
        secret_key=secret_key,
        install_command=install_command,
        status=agent.status,
        api_url=api_url,
        api_url_source=api_url_source,
    )


@router.get("/", response_model=List[AgentListResponse])
async def list_agents(
    status: Optional[str] = None,
    ctx: RequestContext = Depends(get_request_context)
):
    """List all agents for organization"""
    
    @sync_to_async
    def get_agents():
        query = Agent.objects.filter(
            organization__org_id=ctx.organization.org_id
        ).order_by('-created_at')
        
        if status:
            query = query.filter(status=status)
        
        agents = list(query)
        
        # Get active jobs for each
        results = []
        for agent in agents:
            # Active, completed and failed job counts (the card shows "N done")
            stats = AgentManager.get_agent_stats(agent)
            results.append(AgentListResponse(
                agent_id=agent.agent_id,
                name=agent.name,
                status=agent.status,
                is_online=agent.is_online,
                gpu_count=agent.gpu_count,
                gpu_info=agent.gpu_info,
                system_info=agent.system_info,
                active_jobs=stats['active_jobs'],
                max_concurrent_jobs=agent.max_concurrent_jobs,
                completed_jobs=stats['completed_jobs'],
                failed_jobs=stats['failed_jobs'],
                last_heartbeat=agent.last_heartbeat.isoformat() if agent.last_heartbeat else None,
                created_at=agent.created_at.isoformat(),
                uptime_seconds=agent_uptime_seconds(agent),
                **agent_version_info(agent),
            ))
        
        return results
    
    return await get_agents()


@router.get("/{agent_id}", response_model=AgentStatsResponse)
async def get_agent_stats(
    agent_id: str,
    ctx: RequestContext = Depends(get_request_context)
):
    """Get detailed stats for specific agent"""
    
    @sync_to_async
    def get_stats():
        try:
            agent = Agent.objects.get(
                agent_id=agent_id,
                organization__org_id=ctx.organization.org_id
            )
        except Agent.DoesNotExist:
            raise HTTPException(404, "Agent not found")
        
        stats = AgentManager.get_agent_stats(agent)
        
        # The manager's figure is the time since the last heartbeat, not uptime
        stats['uptime_seconds'] = agent_uptime_seconds(agent)
        return AgentStatsResponse(
            **stats,
            created_at=agent.created_at.isoformat(),
            **agent_version_info(agent),
        )
    
    return await get_stats()


@router.delete("/{agent_id}")
async def delete_agent(
    agent_id: str,
    ctx: RequestContext = Depends(get_request_context)
):
    """Delete agent (only if no active jobs)"""
    
    @sync_to_async
    def delete():
        try:
            agent = Agent.objects.get(
                agent_id=agent_id,
                organization__org_id=ctx.organization.org_id
            )
        except Agent.DoesNotExist:
            raise HTTPException(404, "Agent not found")
        
        # Check permissions
        if not ctx.has_role('admin', 'owner'):
            if agent.created_by_id != ctx.user.id:
                raise HTTPException(403, "Permission denied")
        
        # Check for active jobs
        active_jobs = AgentManager.get_agent_active_jobs(agent)
        if active_jobs:
            raise HTTPException(
                400,
                f"Cannot delete agent with {len(active_jobs)} active jobs"
            )
        
        # Deactivate API keys
        AgentAPIKey.objects.filter(agent=agent).update(is_active=False)
        
        # Delete agent
        agent_name = agent.name
        agent.delete()
        
        return {"message": f"Agent {agent_name} deleted"}
    
    return await delete()


@router.post("/keys/{key_id}/revoke")
async def revoke_api_key(
    key_id: str,
    ctx: RequestContext = Depends(get_request_context)
):
    """Revoke agent API key"""
    
    @sync_to_async
    def revoke():
        try:
            api_key = AgentAPIKey.objects.select_related('agent').get(
                key_id=key_id,
                organization__org_id=ctx.organization.org_id
            )
        except AgentAPIKey.DoesNotExist:
            raise HTTPException(404, "API key not found")
        
        # Check permissions
        if not ctx.has_role('admin', 'owner'):
            if api_key.created_by_id != ctx.user.id:
                raise HTTPException(403, "Permission denied")
        
        api_key.is_active = False
        api_key.save()
        
        # Mark agent offline
        if api_key.agent:
            api_key.agent.status = 'offline'
            api_key.agent.save()
        
        return {"message": f"API key {key_id} revoked"}
    
    return await revoke()


@router.post("/keys/{agent_id}/regenerate", response_model=RegisterAgentResponse)
async def regenerate_api_key(
    agent_id: str,
    http_request: Request,
    ctx: RequestContext = Depends(get_request_context)
):
    """Regenerate API key for agent (revokes old key)"""
    
    @sync_to_async
    def regenerate():
        try:
            agent = Agent.objects.get(
                agent_id=agent_id,
                organization__org_id=ctx.organization.org_id
            )
        except Agent.DoesNotExist:
            raise HTTPException(404, "Agent not found")
        
        # Check permissions
        if not ctx.has_role('admin', 'owner'):
            if agent.created_by_id != ctx.user.id:
                raise HTTPException(403, "Permission denied")
        
        # Revoke old keys
        AgentAPIKey.objects.filter(agent=agent).update(is_active=False)
        
        # Generate new key
        key_id, secret_key, key_hash = AgentAPIKey.generate_key()
        
        api_key = AgentAPIKey.objects.create(
            key_id=key_id,
            key_hash=key_hash,
            organization=ctx.organization,
            agent=agent,
            name=f"{agent.name} Key (Regenerated)",
            created_by_id=ctx.user.id
        )
        
        return agent, api_key, secret_key
    
    agent, api_key, secret_key = await regenerate()
    
    # Generate new install command
    api_url, api_url_source = public_url(http_request)
    install_command = _generate_install_command(
        api_url=api_url,
        key_id=api_key.key_id,
        secret_key=secret_key,
        agent_id=agent.agent_id
    )

    return RegisterAgentResponse(
        agent_id=agent.agent_id,
        name=agent.name,
        api_key=api_key.key_id,
        secret_key=secret_key,
        install_command=install_command,
        status=agent.status,
        api_url=api_url,
        api_url_source=api_url_source,
    )


# ============= Agent-Facing Endpoints (Agent Auth Required) =============

@router.post("/heartbeat")
async def agent_heartbeat(
    request: HeartbeatRequest,
    agent: Agent = Depends(authenticate_agent_from_header)
):
    """Agent sends heartbeat (every 30 seconds)"""
    
    gpu_info = [gpu.model_dump() for gpu in request.gpu_info] if request.gpu_info else None
    system_info = request.system_info.model_dump() if request.system_info else None
    
    @sync_to_async
    def handle():
        AgentManager.handle_heartbeat(
            agent=agent,
            status=request.status,
            gpu_info=gpu_info,
            system_info=system_info,
            version=request.agent_version,
        )

    await handle()
    
    return {"status": "ok", "message": "Heartbeat received"}


@router.get("/poll/job", response_model=PollJobResponse)
async def poll_for_job(
    agent: Agent = Depends(authenticate_agent_from_header)
):
    """
    Agent polls for next job to execute.
    Returns job details or null if no jobs available.
    """
    
    import logging
    @sync_to_async
    def poll():
        return AgentManager.poll_job(agent)
    
    
    job_assignment = await poll()
    
    if not job_assignment:
        return PollJobResponse()
    
    return PollJobResponse(**job_assignment)


@router.post("/jobs/progress")
async def report_job_progress(
    request: JobProgressRequest,
    agent: Agent = Depends(authenticate_agent_from_header)
):
    """Agent reports training progress; "cancel": true tells it to stop the job."""

    @sync_to_async
    def update():
        return AgentManager.update_job_progress(
            agent=agent,
            job_id=request.job_id,
            status=request.status,
            progress=request.progress,
            metrics=request.metrics,
            error=request.error
        )

    cancelled = await update()

    if cancelled:
        return {"status": "ok", "message": "Run was stopped", "cancel": True}
    return {"status": "ok", "message": "Progress updated", "cancel": False}


@router.post("/jobs/complete")
async def complete_job(
    request: JobCompleteRequest,
    agent: Agent = Depends(authenticate_agent_from_header)
):
    """Agent reports job completion"""

    @sync_to_async
    def complete():
        AgentManager.complete_job(
            agent=agent,
            job_id=request.job_id,
            success=request.success,
            artifacts=request.artifacts,
            final_metrics=request.final_metrics,
            error=request.error
        )

    await complete()

    return {"status": "ok", "message": "Job completed"}


@router.get("/datasets/{dataset_version_id}/download")
async def download_dataset(
    dataset_version_id: str,
    agent: Agent = Depends(authenticate_agent_from_header)
):
    """Stream dataset zip to agent — works for all storage backends."""

    @sync_to_async
    def _fetch():
        from projects.models import Version
        try:
            version = Version.objects.select_related('storage_profile').get(
                version_id=dataset_version_id,
                project__organization=agent.organization
            )
        except Version.DoesNotExist:
            raise HTTPException(404, "Dataset version not found")
        if not version.storage_key:
            raise HTTPException(400, "Dataset version has no exported file")
        from storage.services import get_storage_adapter_for_profile
        adapter = get_storage_adapter_for_profile(version.storage_profile)
        data = adapter.download_file(version.storage_key)
        filename = version.storage_key.rsplit('/', 1)[-1] or 'dataset.zip'
        return data, filename

    data, filename = await _fetch()

    return StreamingResponse(
        io.BytesIO(data),
        media_type='application/zip',
        headers={'Content-Disposition': f'attachment; filename="{filename}"'}
    )


@router.get("/models/{model_version_id}/checkpoint")
async def download_checkpoint(
    model_version_id: str,
    agent: Agent = Depends(authenticate_agent_from_header)
):
    """A trained version's weights, for a job that fine-tunes it (the job's parent_version_id)."""

    @sync_to_async
    def _fetch():
        from ml_models.models import ModelVersion
        from storage.services import get_storage_adapter_for_profile
        try:
            version = ModelVersion.objects.select_related('storage_profile').get(
                version_id=model_version_id,
                model__organization=agent.organization,
            )
        except ModelVersion.DoesNotExist:
            raise HTTPException(404, "Model version not found")
        if not version.checkpoint_key or version.storage_profile is None:
            raise HTTPException(404, "This version has no trained weights")
        adapter = get_storage_adapter_for_profile(version.storage_profile)
        return adapter.download_file(version.checkpoint_key), version.checkpoint_key.rsplit('/', 1)[-1]

    data, filename = await _fetch()

    return StreamingResponse(
        io.BytesIO(data),
        media_type='application/octet-stream',
        headers={'Content-Disposition': f'attachment; filename="{filename}"'}
    )


@router.post("/artifacts/upload")
async def upload_artifact(
    key: str = Query(...),
    storage_profile_id: str = Query(...),
    file: UploadFile = File(...),
    agent: Agent = Depends(authenticate_agent_from_header)
):
    """
    Receive artifact from agent and write to the configured storage backend.
    Only a job's own files (checkpoint.pt, model.onnx, training.log under its
    model version's folder, in that version's storage profile) are accepted,
    and only from the agent the job is assigned to.
    """
    @sync_to_async
    def _allowed():
        return AgentManager.artifact_upload_allowed(agent, key, storage_profile_id)

    if not await _allowed():
        raise HTTPException(403, "This agent has no running job that writes to this key")

    content = await file.read()

    @sync_to_async
    def _store():
        from storage.models import StorageProfile
        from storage.services import get_storage_adapter_for_profile
        try:
            profile = StorageProfile.objects.get(
                storage_profile_id=storage_profile_id,
                organization=agent.organization
            )
        except StorageProfile.DoesNotExist:
            raise HTTPException(404, "Storage profile not found")
        adapter = get_storage_adapter_for_profile(profile)
        adapter.upload_file(
            io.BytesIO(content),
            key,
            content_type=file.content_type or 'application/octet-stream'
        )

    await _store()
    return {"status": "ok", "key": key}


# ============= Utility Functions =============

def _generate_install_command(
    api_url: str,
    key_id: str,
    secret_key: str,
    agent_id: str
) -> str:
    """Generate one-liner install command for agent"""
    from django.conf import settings
    from scripts.generate_agent_install import generate_install_command
    # Clean API URL
    api_url = api_url.rstrip('/')

    commands = generate_install_command(
        api_url=api_url,
        agent_key=key_id,
        agent_secret=secret_key,
        agent_id=agent_id,
        # The same release as this hub (see settings.AGENT_IMAGE_TAG)
        image=f"{settings.COMPUTE_AGENT_IMAGE}:{settings.AGENT_IMAGE_TAG}",
    )
    
    # Return docker run as primary command
    return commands['docker_run']