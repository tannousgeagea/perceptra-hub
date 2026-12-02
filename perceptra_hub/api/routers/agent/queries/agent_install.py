"""
Agent install script endpoint.
File: api/routers/install.py
"""

from typing import Optional

from fastapi import APIRouter, Query
from fastapi.responses import PlainTextResponse

router = APIRouter(prefix="/agents")

INSTALL_SCRIPT_TEMPLATE = """#!/bin/bash
set -e

# Colors
GREEN='\\033[0;32m'
RED='\\033[0;31m'
YELLOW='\\033[1;33m'
NC='\\033[0m'

# Parse arguments
API_URL=""
AGENT_KEY=""
AGENT_SECRET=""
AGENT_ID=""
IMAGE="{image}"

while [[ $# -gt 0 ]]; do
  case $1 in
    --api-url) API_URL="$2"; shift 2 ;;
    --key) AGENT_KEY="$2"; shift 2 ;;
    --secret) AGENT_SECRET="$2"; shift 2 ;;
    --id) AGENT_ID="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

# Validate
if [ -z "$API_URL" ] || [ -z "$AGENT_KEY" ] || [ -z "$AGENT_SECRET" ]; then
    echo -e "${{RED}}Error: Missing required arguments${{NC}}"
    echo "Usage: bash install-agent.sh --api-url URL --key KEY --secret SECRET --id ID"
    exit 1
fi

# One container and volume pair per agent, so several agents can share a machine
# (agent_69fc... -> cv-training-agent-69fc...)
SUFFIX="${{AGENT_ID#agent_}}"
SUFFIX="${{SUFFIX//_/-}}"
NAME="cv-training-agent${{SUFFIX:+-$SUFFIX}}"

echo -e "${{GREEN}}CV Training Agent Installer${{NC}}"
echo "================================"

# Check Docker
if ! command -v docker &> /dev/null; then
    echo -e "${{RED}}Error: Docker not installed${{NC}}"
    echo "Install Docker: https://docs.docker.com/get-docker/"
    exit 1
fi

# Check NVIDIA Docker
echo "Checking NVIDIA Docker support..."
if ! docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi &> /dev/null; then
    echo -e "${{RED}}Error: NVIDIA Docker not working${{NC}}"
    echo "Install nvidia-container-toolkit:"
    echo "  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg"
    echo "  curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list"
    echo "  sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit"
    echo "  sudo systemctl restart docker"
    exit 1
fi

echo -e "${{GREEN}}✓ Docker and NVIDIA support OK${{NC}}"

# Pull image
echo "Pulling agent image..."
docker pull "$IMAGE"

# Replace this agent's earlier container (running or stopped); other agents are left alone
if [ "$(docker ps -aq -f name=^${{NAME}}$)" ]; then
    echo "Replacing existing container $NAME..."
    docker rm -f "$NAME"
fi

# Run agent
echo "Starting agent..."
docker run -d \\
  --name "$NAME" \\
  --gpus all \\
  --shm-size=8g \\
  --restart unless-stopped \\
  -e API_URL="$API_URL" \\
  -e AGENT_KEY="$AGENT_KEY" \\
  -e AGENT_SECRET="$AGENT_SECRET" \\
  -e AGENT_ID="$AGENT_ID" \\
  -v "$NAME-datasets":/tmp/agent-work/datasets \\
  -v "$NAME-outputs":/tmp/agent-work/outputs \\
  "$IMAGE"

echo ""
echo -e "${{GREEN}}✓ Agent installed and running!${{NC}}"
echo ""
echo "Commands:"
echo "  View logs:    docker logs -f $NAME"
echo "  Stop agent:   docker stop $NAME"
echo "  Start agent:  docker start $NAME"
echo "  Restart:      docker restart $NAME"
echo "  Remove:       docker rm -f $NAME"
"""

@router.get("/install-agent.sh", response_class=PlainTextResponse)
async def get_install_script(
    tag: Optional[str] = Query(None, pattern=r"^[A-Za-z0-9_.-]{1,128}$",
                               description="Image tag; defaults to this hub's release"),
):
    """
    Generate agent install script.
    Usage: curl -fsSL https://platform.com/api/v1/agents/install-agent.sh | bash -s -- --key KEY --secret SECRET
    """
    from django.conf import settings
    # Only the tag can be chosen: the image itself is the platform's, never a URL parameter.
    return INSTALL_SCRIPT_TEMPLATE.format(
        image=f"{settings.COMPUTE_AGENT_IMAGE}:{tag or settings.AGENT_IMAGE_TAG}",
    )