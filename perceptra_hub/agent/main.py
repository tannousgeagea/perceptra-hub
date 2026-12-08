"""
On-Premise Training Agent - Lightweight worker that runs on user's GPU machine.
File: agent/main.py

This agent:
1. Authenticates with platform via API key
2. Sends heartbeat every 30 seconds
3. Polls for training jobs
4. Executes training using modular trainers
5. Reports progress and uploads artifacts
6. Runs inference jobs (comparisons, auto-annotation) in a second thread,
   next to training unless INFERENCE_WHILE_TRAINING=false
"""
import os
import sys
import time
import json
import logging
import signal
import threading
import requests
import GPUtil
import psutil
import platform
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('agent')

# Agent configuration from environment
API_URL = os.getenv('API_URL', 'http://localhost:8000')
AGENT_KEY = os.getenv('AGENT_KEY')
AGENT_SECRET = os.getenv('AGENT_SECRET')
AGENT_ID = os.getenv('AGENT_ID')
POLL_INTERVAL = int(os.getenv('POLL_INTERVAL', '10'))  # seconds
HEARTBEAT_INTERVAL = int(os.getenv('HEARTBEAT_INTERVAL', '30'))  # seconds
# Inference jobs (comparisons, auto-annotation) are short: run them next to a
# training run instead of waiting hours behind it. "false" waits for training to end.
INFERENCE_WHILE_TRAINING = os.getenv('INFERENCE_WHILE_TRAINING', 'true').lower() not in ('0', 'false', 'no')
# Baked into the image at build time: the hub release it belongs to
AGENT_VERSION = os.getenv('AGENT_VERSION', 'dev')
# When this agent process started (unix time), so the platform can show its uptime
STARTED_AT = time.time()

# Paths
WORK_DIR = Path('/tmp/agent-work')
DATASETS_DIR = WORK_DIR / 'datasets'
OUTPUTS_DIR = WORK_DIR / 'outputs'

# Global state
shutdown_requested = False


from agent.inference_executor import InferenceJobExecutor


class JobCancelled(BaseException):
    """Someone stopped the job on the platform.

    A BaseException on purpose: the trainers wrap progress callbacks in
    `except Exception` (a failing report must not kill training), and this
    one has to get through them to end the run.
    """


class AgentClient:
    """Client for communicating with platform API"""
    
    def __init__(self, api_url: str, key: str, secret: str):
        self.api_url = api_url.rstrip('/')
        self.key = key
        self.secret = secret
        self.headers = {
            'X-Agent-Key': key,
            'X-Agent-Secret': secret,
            'Content-Type': 'application/json'
        }
    
    def heartbeat(self, status: str, gpu_info: list, system_info: dict) -> bool:
        """Send heartbeat to platform"""
        try:
            response = requests.post(
                f'{self.api_url}/api/v1/agents/heartbeat',
                headers=self.headers,
                json={
                    'status': status,
                    'gpu_info': gpu_info,
                    'system_info': system_info,
                    'agent_version': AGENT_VERSION,
                },
                timeout=10
            )
            response.raise_for_status()
            logger.info('Heartbeat sent successfully')
            return True
        except Exception as e:
            logger.error(f'Failed to send heartbeat: {e}')
            return False
    
    def poll_job(self) -> Optional[Dict[str, Any]]:
        """Poll for next training job"""
        try:
            response = requests.get(
                f'{self.api_url}/api/v1/agents/poll/job',
                headers=self.headers,
                timeout=10
            )
            response.raise_for_status()
            data = response.json()
            if data.get('job_id'):
                logger.info(f"Received training job: {data['job_id']}")
                return data
            return None
        except Exception as e:
            logger.error(f'Failed to poll for training job: {e}')
            return None

    def poll_inference_job(self) -> Optional[Dict[str, Any]]:
        """Poll for next inference job"""
        try:
            response = requests.get(
                f'{self.api_url}/api/v1/agents/poll/inference-job',
                headers=self.headers,
                timeout=10
            )
            response.raise_for_status()
            data = response.json()
            if data.get('job_id'):
                logger.info(f"Received inference job: {data['job_id']}")
                return data
            return None
        except Exception as e:
            logger.error(f'Failed to poll for inference job: {e}')
            return None
    
    def report_progress(
        self,
        job_id: str,
        status: str,
        progress: float,
        metrics: dict,
        error: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Report job progress. Returns the platform's reply ("cancel": true means stop), or None."""
        try:
            response = requests.post(
                f'{self.api_url}/api/v1/agents/jobs/progress',
                headers=self.headers,
                json={
                    'job_id': job_id,
                    'status': status,
                    'progress': progress,
                    'metrics': metrics,
                    'error': error
                },
                timeout=10
            )
            response.raise_for_status()
            logger.debug(f'Progress reported: {status} ({progress}%)')
            try:
                return response.json()
            except ValueError:
                return {}
        except Exception as e:
            logger.error(f'Failed to report progress: {e}')
            return None
    
    def complete_job(
        self,
        job_id: str,
        success: bool,
        artifacts: dict,
        final_metrics: dict,
        error: Optional[str] = None
    ) -> bool:
        """Report job completion"""
        try:
            response = requests.post(
                f'{self.api_url}/api/v1/agents/jobs/complete',
                headers=self.headers,
                json={
                    'job_id': job_id,
                    'success': success,
                    'artifacts': artifacts,
                    'final_metrics': final_metrics,
                    'error': error
                },
                timeout=30
            )
            response.raise_for_status()
            logger.info(f'Job completion reported: success={success}')
            return True
        except Exception as e:
            logger.error(f'Failed to report completion: {e}')
            return False
    
    def download_dataset(
        self,
        dataset_version_id: str,
        storage_profile_id: str,
        output_path: Path,
        presigned_url: Optional[str] = None  # unused, kept for call-site compat
    ) -> bool:
        """Stream dataset zip from platform API and extract. Works for all storage backends."""
        try:
            logger.info('Downloading dataset from platform...')
            resp = requests.get(
                f'{self.api_url}/api/v1/agents/datasets/{dataset_version_id}/download',
                headers=self.headers,
                stream=True,
                timeout=300
            )
            resp.raise_for_status()
            zip_path = output_path / 'dataset.zip'
            with open(zip_path, 'wb') as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    f.write(chunk)
            logger.info(f'Dataset downloaded ({zip_path.stat().st_size} bytes), extracting...')
            import zipfile
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(output_path)
            zip_path.unlink()
            logger.info(f'Dataset ready at: {output_path}')
            return True
        except Exception as e:
            logger.error(f'Dataset download failed: {e}')
            return False

    def download_checkpoint(self, model_version_id: str, output_path: Path) -> Optional[Path]:
        """A previous version's weights (to fine-tune), saved under output_path; None if unavailable."""
        try:
            resp = requests.get(
                f'{self.api_url}/api/v1/agents/models/{model_version_id}/checkpoint',
                headers=self.headers,
                stream=True,
                timeout=300
            )
            resp.raise_for_status()
            path = output_path / 'parent.pt'
            with open(path, 'wb') as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    f.write(chunk)
            logger.info(f'Parent weights downloaded ({path.stat().st_size} bytes)')
            return path
        except Exception as e:
            logger.warning(f'Parent weights unavailable, starting from the base model: {e}')
            return None

    def upload_artifact(
        self,
        file_path: Path,
        storage_key: str,
        storage_profile_id: str
    ) -> bool:
        """Upload artifact directly to platform API. Works for all storage backends."""
        try:
            logger.info(f'Uploading artifact: {storage_key} ({file_path.stat().st_size} bytes)')
            # Exclude Content-Type so requests can set multipart boundary correctly
            upload_headers = {k: v for k, v in self.headers.items() if k.lower() != 'content-type'}
            with open(file_path, 'rb') as f:
                resp = requests.post(
                    f'{self.api_url}/api/v1/agents/artifacts/upload',
                    headers=upload_headers,
                    files={'file': (file_path.name, f, 'application/octet-stream')},
                    params={'key': storage_key, 'storage_profile_id': storage_profile_id},
                    timeout=600
                )
            resp.raise_for_status()
            logger.info(f'Artifact uploaded: {storage_key}')
            return True
        except Exception as e:
            logger.error(f'Artifact upload failed ({storage_key}): {e}')
            return False


class SystemMonitor:
    """Monitor system resources"""
    
    @staticmethod
    def get_gpu_info() -> list:
        """Get GPU information"""
        try:
            gpus = GPUtil.getGPUs()
            return [
                {
                    'name': gpu.name,
                    'memory_total': gpu.memoryTotal,
                    'memory_free': gpu.memoryFree,
                    'uuid': gpu.uuid,
                    'cuda_compute_capability': f"{gpu.driver}"
                }
                for gpu in gpus
            ]
        except Exception as e:
            logger.error(f'Failed to get GPU info: {e}')
            return []
    
    @staticmethod
    def get_system_info() -> dict:
        """Get system information"""
        try:
            return {
                'os': platform.platform(),
                'cpu_count': psutil.cpu_count(),
                'memory_total': psutil.virtual_memory().total // (1024 * 1024),  # MB
                'python_version': platform.python_version(),
                'cuda_version': os.getenv('CUDA_VERSION', 'unknown'),
                'docker_version': 'inside-container',
                'started_at': STARTED_AT,
            }
        except Exception as e:
            logger.error(f'Failed to get system info: {e}')
            return {}


class JobExecutor:
    """Executes training jobs"""
    
    def __init__(self, client: AgentClient):
        self.client = client
    
    def execute(self, job: Dict[str, Any]) -> tuple[bool, dict, dict, Optional[str]]:
        """
        Execute training job.
        
        Returns:
            (success, artifacts, metrics, error)
        """
        job_id = job['job_id']
        framework = job['framework']
        task = job['task']
        config = job['config']
        
        logger.info(f"Starting job {job_id}: {framework}/{task}")
        
        # Setup directories
        job_work_dir = OUTPUTS_DIR / job_id
        job_work_dir.mkdir(parents=True, exist_ok=True)
        
        dataset_dir = DATASETS_DIR / job.get('dataset_version_id', 'default')
        dataset_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # Report job started
            self.client.report_progress(
                job_id=job_id,
                status='running',
                progress=0.0,
                metrics={}
            )
            
            # Download dataset (if needed)
            if job.get('dataset_version_id'):
                logger.info('Downloading dataset...')
                self.client.download_dataset(
                    dataset_version_id=job['dataset_version_id'],
                    storage_profile_id=job['storage_profile_id'],
                    output_path=dataset_dir
                )
            
            # Continue from the previous version's weights when the job names one
            initial_weights = None
            if job.get('parent_version_id'):
                initial_weights = self.client.download_checkpoint(job['parent_version_id'], job_work_dir)

            # Get trainer
            from training.trainers.factory import get_trainer

            trainer = get_trainer(
                framework=framework,
                task=task,
                dataset_path=str(dataset_dir),
                output_dir=str(job_work_dir),
                **config,
                **({'initial_weights': str(initial_weights)} if initial_weights else {})
            )
            
            # Setup progress callback
            def progress_callback(epoch: int, total_epochs: int, metrics: dict):
                progress = (epoch / total_epochs) * 100
                # The epoch number lets the platform keep the run's epoch history.
                reply = self.client.report_progress(
                    job_id=job_id,
                    status='running',
                    progress=progress,
                    metrics={**metrics, 'epoch': epoch, 'total_epochs': total_epochs}
                )
                if reply and reply.get('cancel'):
                    logger.info(f'Job {job_id} was stopped on the platform after epoch {epoch}')
                    raise JobCancelled()
            
            trainer.set_progress_callback(progress_callback)
            
            # Train
            logger.info('Starting training...')
            result = trainer.train()
            
            # Upload artifacts
            artifacts = {}
            storage_profile_id = job['storage_profile_id']
            org_id = job['organization_id']
            mv_id = job['model_version_id']

            if result.best_checkpoint_path and Path(result.best_checkpoint_path).exists():
                storage_key = f"organizations/{org_id}/models/{mv_id}/checkpoint.pt"
                if self.client.upload_artifact(Path(result.best_checkpoint_path), storage_key, storage_profile_id):
                    artifacts['checkpoint_key'] = storage_key

            if result.onnx_path and Path(result.onnx_path).exists():
                storage_key = f"organizations/{org_id}/models/{mv_id}/model.onnx"
                if self.client.upload_artifact(Path(result.onnx_path), storage_key, storage_profile_id):
                    artifacts['onnx_key'] = storage_key

            # Training logs
            logs_path = job_work_dir / 'training.log'
            if logs_path.exists():
                storage_key = f"organizations/{org_id}/models/{mv_id}/training.log"
                if self.client.upload_artifact(logs_path, storage_key, storage_profile_id):
                    artifacts['logs_key'] = storage_key

            final_metrics = result.best_metrics.to_dict() if result.best_metrics else {}
            logger.info(f'Job {job_id} completed successfully')
            return True, artifacts, final_metrics, None
            
        except Exception as e:
            error_msg = f"Training failed: {str(e)}"
            logger.error(error_msg, exc_info=True)
            
            # Report error
            self.client.report_progress(
                job_id=job_id,
                status='failed',
                progress=0.0,
                metrics={},
                error=error_msg
            )
            
            return False, {}, {}, error_msg


class Agent:
    """Main agent class"""
    
    def __init__(self):
        self.client = AgentClient(API_URL, AGENT_KEY, AGENT_SECRET)
        self.executor = JobExecutor(self.client)
        self.inference_executor = InferenceJobExecutor(self.client)
        self.monitor = SystemMonitor()
        self.last_heartbeat = 0
        self.current_job = None        # training, run in the main loop
        self.current_inference = None  # inference, run in its own thread
        self._heartbeat_lock = threading.Lock()
    
    def run(self):
        """Main agent loop"""
        logger.info('Agent starting...')
        logger.info(f'API URL: {API_URL}')
        logger.info(f'Agent ID: {AGENT_ID}')
        
        # Setup signal handlers
        signal.signal(signal.SIGTERM, self._signal_handler)
        signal.signal(signal.SIGINT, self._signal_handler)
        
        # Initial heartbeat
        self._send_heartbeat('ready')

        # Inference jobs in their own thread (it also keeps heartbeats going while training blocks this loop)
        threading.Thread(target=self._inference_loop, name='inference', daemon=True).start()

        logger.info('Agent ready, starting main loop')

        while not shutdown_requested:
            try:
                # Send heartbeat if needed
                self._heartbeat_if_due()

                # Poll for training jobs if not busy
                if not self.current_job:
                    job = self.client.poll_job()
                    if job:
                        self._execute_job(job)
                    else:
                        time.sleep(POLL_INTERVAL)
                else:
                    # Job in progress, wait
                    time.sleep(1)
                    
            except Exception as e:
                logger.error(f'Error in main loop: {e}', exc_info=True)
                time.sleep(5)
        
        logger.info('Agent shutting down')
    
    def _send_heartbeat(self, status: str):
        """Send heartbeat to platform"""
        with self._heartbeat_lock:
            gpu_info = self.monitor.get_gpu_info()
            system_info = self.monitor.get_system_info()

            success = self.client.heartbeat(status, gpu_info, system_info)
            if success:
                self.last_heartbeat = time.time()

    def _heartbeat_if_due(self):
        if time.time() - self.last_heartbeat >= HEARTBEAT_INTERVAL:
            self._send_heartbeat('busy' if self.current_job or self.current_inference else 'ready')

    def _inference_loop(self):
        """Fetch and run inference jobs, next to training unless INFERENCE_WHILE_TRAINING is off."""
        while not shutdown_requested:
            try:
                # Training blocks the main loop: keep the platform hearing from this agent
                self._heartbeat_if_due()
                if self.current_job and not INFERENCE_WHILE_TRAINING:
                    time.sleep(POLL_INTERVAL)
                    continue
                job = self.client.poll_inference_job()
                if job:
                    self._execute_inference_job(job)
                else:
                    time.sleep(POLL_INTERVAL)
            except Exception as e:
                logger.error(f'Error in inference loop: {e}', exc_info=True)
                time.sleep(5)
    
    def _execute_job(self, job: Dict[str, Any]):
        """Execute training job"""
        job_id = job['job_id']
        self.current_job = job_id
        
        try:
            logger.info(f'Executing job: {job_id}')
            
            # Execute
            success, artifacts, metrics, error = self.executor.execute(job)
            
            # Report completion
            self.client.complete_job(
                job_id=job_id,
                success=success,
                artifacts=artifacts,
                final_metrics=metrics,
                error=error
            )

        except JobCancelled:
            # Already marked cancelled on the platform: nothing to upload or report.
            logger.info(f'Job {job_id} stopped; artifacts discarded')

        except Exception as e:
            logger.error(f'Failed to execute job: {e}', exc_info=True)
            self.client.complete_job(
                job_id=job_id,
                success=False,
                artifacts={},
                final_metrics={},
                error=str(e)
            )
        finally:
            self.current_job = None
    
    def _execute_inference_job(self, job: Dict[str, Any]):
        """Execute inference job on local GPU"""
        job_id = job['job_id']
        self.current_inference = job_id
        try:
            logger.info(f'Executing inference job: {job_id}')
            success, summary, error = self.inference_executor.execute(job)
            if not success:
                logger.error(f'Inference job {job_id} failed: {error}')
            else:
                logger.info(f'Inference job {job_id} done: {summary}')
        except Exception as e:
            logger.error(f'Failed to execute inference job: {e}', exc_info=True)
        finally:
            self.current_inference = None

    def _signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        global shutdown_requested
        logger.info(f'Received signal {signum}, shutting down gracefully...')
        shutdown_requested = True


def validate_config():
    """Validate agent configuration"""
    if not AGENT_KEY:
        logger.error('AGENT_KEY environment variable not set')
        return False
    
    if not AGENT_SECRET:
        logger.error('AGENT_SECRET environment variable not set')
        return False
    
    if not AGENT_ID:
        logger.error('AGENT_ID environment variable not set')
        return False
    
    return True


def main():
    """Main entry point"""
    logger.info('='*60)
    logger.info('CV Training Agent')
    logger.info('='*60)
    
    # Validate config
    if not validate_config():
        logger.error('Configuration validation failed')
        sys.exit(1)
    
    # Create work directories
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Start agent
    agent = Agent()
    
    try:
        agent.run()
    except Exception as e:
        logger.error(f'Agent crashed: {e}', exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()