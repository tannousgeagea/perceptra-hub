
from fastapi import APIRouter, HTTPException, Depends, Header
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


# ============= Request/Response Models =============

class GPUInfo(BaseModel):
    name: str
    memory_total: int  # MB
    memory_free: int  # MB
    uuid: str
    cuda_compute_capability: Optional[str] = None

class SystemInfo(BaseModel):
    os: str
    cpu_count: int
    memory_total: int  # MB
    python_version: str
    cuda_version: Optional[str] = None
    docker_version: Optional[str] = None
    started_at: Optional[float] = Field(None, description="When the agent process started (unix time); gives its uptime")

class RegisterAgentRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    gpu_info: List[GPUInfo]
    system_info: SystemInfo

class RegisterAgentResponse(BaseModel):
    agent_id: str
    name: str
    api_key: str  # key_id
    secret_key: str  # Only returned once!
    install_command: str
    status: str
    api_url: str = Field("", description="The server address in the install command")
    api_url_source: str = Field("", description='"setting" (PUBLIC_URL) or "browser"/"request" (a guess: check it)')

class AgentVersionFields(BaseModel):
    version: Optional[str] = Field(None, description="Release the agent reports, e.g. v0.13.35")
    latest_version: Optional[str] = Field(None, description="This hub's release, the one its agents should run (None if unknown)")
    update_available: bool = False
    update_image: Optional[str] = Field(None, description="The image to pull, when an update is available")

class AgentStatsResponse(AgentVersionFields):
    agent_id: str
    name: str
    status: str
    is_online: bool
    gpu_count: int
    gpu_info: List[Dict]
    system_info: Dict
    active_jobs: int
    max_concurrent_jobs: int
    completed_jobs: int
    failed_jobs: int
    last_heartbeat: Optional[str]
    uptime_seconds: Optional[float]
    created_at: str

class AgentListResponse(AgentVersionFields):
    agent_id: str
    name: str
    status: str
    is_online: bool
    gpu_count: int
    gpu_info: List[Dict]
    system_info: Dict
    active_jobs: int
    max_concurrent_jobs: int
    completed_jobs: int = 0
    failed_jobs: int = 0
    last_heartbeat: Optional[str]
    uptime_seconds: Optional[float]
    created_at: str

class HeartbeatRequest(BaseModel):
    status: str  # ready, busy, error
    gpu_info: Optional[List[GPUInfo]] = None
    system_info: Optional[SystemInfo] = None
    agent_version: Optional[str] = Field(None, max_length=50)  # the image's release tag

class JobProgressRequest(BaseModel):
    job_id: str
    status: str  # running, completed, failed
    progress: float  # 0-100
    metrics: Dict[str, Any]
    error: Optional[str] = None

class JobCompleteRequest(BaseModel):
    job_id: str
    success: bool
    artifacts: Dict[str, str]  # checkpoint_key, onnx_key, logs_key
    final_metrics: Dict[str, Any]
    error: Optional[str] = None

class PollJobResponse(BaseModel):
    job_id: Optional[str] = None
    training_session_id: Optional[str] = None
    model_version_id: Optional[str] = None
    organization_id: Optional[str] = None
    framework: Optional[str] = None
    task: Optional[str] = None
    config: Optional[Dict[str, Any]] = None
    dataset_version_id: Optional[str] = None
    storage_profile_id: Optional[str] = None
    # The version to fine-tune (GET /agents/models/{id}/checkpoint); None = base model
    parent_version_id: Optional[str] = None
    assigned_at: Optional[str] = None

class RevokeKeyRequest(BaseModel):
    key_id: str
