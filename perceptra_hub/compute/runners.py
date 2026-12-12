"""
Runners the hub starts on a cluster or a cloud service for one inference job.

The hub can't wait for a long-lived agent there, so it launches a container
for the job: the edge-inference image with `malumetrix-infer run-job`. The
container gets the hub's address, the job id and a key that is valid for that
job only, runs the job through /api/v1/runners/inference-jobs/… (claim, images,
predictions, complete: the same steps as an agent) and exits. Progress,
cancelling and retries work as for agents (inferences/jobs.py); the provider
is only asked whether the runner started, and why not.

    kubernetes   a batch/v1 Job in the namespace of the profile's cluster
                 credentials: {"kubeconfig": "<YAML>"} or {"api_server", "token", "ca_cert"?}
                 settings:    namespace, gpus, cpu, memory, node_selector, tolerations,
                              image_pull_secret, service_account, image, timeout_minutes,
                              platform_url (the platform as the pods reach it; default PUBLIC_URL)
    runpod       a pod that terminates itself when the job ends (REST API v2)
                 credentials: {"runpod_api_key"}
                 instance:    the profile's instance type: a GPU type id
                              ("NVIDIA GeForce RTX 4090") or "cpu"
                 settings:    gpu_count, cloud (SECURE/COMMUNITY), cpu_flavor, vcpus, disk_gb, image

Which provider runs what is in RUNS: clusters and RunPod run inference only.
"""
import base64
import hashlib
import json
import logging
import re
import secrets
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

TRAINING, INFERENCE = "training", "inference"

# What each provider type can run here (training adapters: compute/adapters.py; inference: inferences/jobs.py)
RUNS: Dict[str, List[str]] = {
    "platform-gpu": [TRAINING, INFERENCE],
    "platform-cpu": [TRAINING, INFERENCE],
    "on-premise-agent": [TRAINING, INFERENCE],
    "aws-sagemaker": [TRAINING],
    "gcp-vertex": [TRAINING],
    "azure-ml": [TRAINING],
    "kubernetes": [INFERENCE],
    "runpod": [INFERENCE],
}


def runs(provider_type: str) -> List[str]:
    return list(RUNS.get(provider_type, []))


class LaunchError(Exception):
    """The provider refused or couldn't start the runner; the message says why."""


@dataclass
class RunnerState:
    """What the provider says about a runner.

    phase: starting (not running yet: pulling the image, waiting for a node or
    a GPU), running, done (exited), failed (won't run: the reason says why) or
    gone (the provider doesn't know it any more).
    """
    phase: str
    reason: str = ""


# ── Credentials and keys ─────────────────────────────────────────────────────

def credentials(profile) -> dict:
    """The profile's decrypted credentials ({} when it has none)."""
    stored = profile.user_credentials or {}
    if not stored.get("encrypted"):
        return {}
    from cryptography.fernet import Fernet
    from django.conf import settings
    cipher = Fernet(settings.COMPUTE_CREDENTIALS_KEY.encode())
    return json.loads(cipher.decrypt(stored["encrypted"].encode()))


def new_key() -> tuple:
    """(key for the runner, its hash for the job row)."""
    key = secrets.token_urlsafe(32)
    return key, key_hash(key)


def key_hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def image(settings_: dict, gpu: bool) -> str:
    """The runner image: the profile's own, else the release's edge-inference image (CPU or GPU)."""
    from django.conf import settings
    custom = (settings_ or {}).get("image")
    if custom:
        return str(custom)
    tag = settings.AGENT_IMAGE_TAG or "latest"
    return f"{settings.EDGE_INFERENCE_IMAGE}:{tag}{'-gpu' if gpu else ''}"


def runner_env(hub_url: str, job_id: str, key: str, gpu: bool) -> Dict[str, str]:
    return {
        "MALUMETRIX_URL": hub_url,
        "MALUMETRIX_JOB_ID": job_id,
        "MALUMETRIX_JOB_KEY": key,
        "INFER_DEVICE": "cuda" if gpu else "cpu",
    }


# ── Kubernetes ───────────────────────────────────────────────────────────────

# Waiting reasons after which the pod would never start by itself
_K8S_STUCK = {"ErrImagePull", "ImagePullBackOff", "InvalidImageName", "CreateContainerConfigError",
              "CreateContainerError", "CrashLoopBackOff"}


def _k8s_name(job_id: str) -> str:
    """A Job name (lowercase, ≤ 63): one per launch."""
    return re.sub(r"[^a-z0-9-]", "-", f"mtx-infer-{job_id[:8].lower()}-{uuid.uuid4().hex[:6]}")[:63]


class KubernetesRunner:
    provider_type = "kubernetes"

    def __init__(self, creds: dict, settings_: Optional[dict] = None, instance: str = ""):
        self.creds = creds or {}
        self.settings = settings_ or {}
        self.namespace = str(self.settings.get("namespace") or "default")
        self._api = None

    @property
    def gpu(self) -> bool:
        return int(self.settings.get("gpus") or 0) > 0

    # The client is built from the profile's credentials only: never the hub's own
    # cluster account (a tenant must not start pods with the platform's rights).
    def _kubeconfig(self) -> dict:
        c = self.creds
        if c.get("kubeconfig"):
            import yaml
            raw = c["kubeconfig"]
            cfg = yaml.safe_load(raw) if isinstance(raw, str) else raw
            if not isinstance(cfg, dict) or not cfg.get("clusters"):
                raise LaunchError("The kubeconfig has no clusters")
            return cfg
        if c.get("api_server") and c.get("token"):
            cluster = {"server": c["api_server"]}
            if c.get("ca_cert"):
                cluster["certificate-authority-data"] = base64.b64encode(c["ca_cert"].strip().encode()).decode()
            elif c.get("insecure_skip_tls_verify"):
                cluster["insecure-skip-tls-verify"] = True
            return {"apiVersion": "v1", "kind": "Config", "current-context": "mtx",
                    "clusters": [{"name": "mtx", "cluster": cluster}],
                    "users": [{"name": "mtx", "user": {"token": c["token"]}}],
                    "contexts": [{"name": "mtx", "context": {"cluster": "mtx", "user": "mtx"}}]}
        raise LaunchError("Kubernetes needs a kubeconfig, or the API server address and a service account token")

    def api(self):
        if self._api is None:
            from kubernetes import config
            self._api = config.new_client_from_config_dict(self._kubeconfig())
        return self._api

    def job_spec(self, name: str, job_id: str, env: Dict[str, str]) -> dict:
        s = self.settings
        gpus = int(s.get("gpus") or 0) if self.gpu else 0
        requests_ = {"cpu": str(s.get("cpu") or "1"), "memory": str(s.get("memory") or "2Gi")}
        limits = {"memory": requests_["memory"]}
        if gpus:
            limits["nvidia.com/gpu"] = str(gpus)
        labels = {"app.kubernetes.io/name": "malumetrix-inference", "malumetrix.io/job-id": job_id[:63]}
        pod = {
            "restartPolicy": "Never",
            "containers": [{
                "name": "runner",
                "image": image(s, gpu=bool(gpus)),
                "imagePullPolicy": "IfNotPresent",
                "args": ["run-job"],
                "env": [{"name": k, "value": v} for k, v in env.items()],
                "resources": {"requests": requests_, "limits": limits},
            }],
        }
        if s.get("node_selector"):
            pod["nodeSelector"] = dict(s["node_selector"])
        if s.get("tolerations"):
            pod["tolerations"] = list(s["tolerations"])
        elif gpus:
            pod["tolerations"] = [{"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}]
        if s.get("image_pull_secret"):
            pod["imagePullSecrets"] = [{"name": s["image_pull_secret"]}]
        if s.get("service_account"):
            pod["serviceAccountName"] = s["service_account"]
        return {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {"name": name, "labels": labels},
            "spec": {
                "backoffLimit": 0,                # the hub relaunches (with a new key) when a runner dies
                "ttlSecondsAfterFinished": 600,
                "activeDeadlineSeconds": int(s.get("timeout_minutes") or 120) * 60,
                "template": {"metadata": {"labels": labels}, "spec": pod},
            },
        }

    def launch(self, job_id: str, env: Dict[str, str]) -> str:
        from kubernetes import client
        from kubernetes.client.rest import ApiException
        name = _k8s_name(job_id)
        try:
            client.BatchV1Api(self.api()).create_namespaced_job(self.namespace, self.job_spec(name, job_id, env))
        except ApiException as e:
            raise LaunchError(f"Kubernetes refused the Job: {_k8s_message(e)}")
        except LaunchError:
            raise
        except Exception as e:
            raise LaunchError(f"Couldn't reach the cluster: {e}")
        return f"{self.namespace}/{name}"

    def state(self, external_id: str) -> RunnerState:
        from kubernetes import client
        from kubernetes.client.rest import ApiException
        namespace, _, name = external_id.partition("/")
        try:
            job = client.BatchV1Api(self.api()).read_namespaced_job(name, namespace)
            pods = client.CoreV1Api(self.api()).list_namespaced_pod(namespace, label_selector=f"job-name={name}").items
        except ApiException as e:
            if e.status == 404:
                return RunnerState("gone", "The Job no longer exists on the cluster")
            return RunnerState("starting", f"Couldn't read the Job: {_k8s_message(e)}")
        for pod in pods:
            for cs in (pod.status.container_statuses or []):
                waiting, done = cs.state.waiting, cs.state.terminated
                if waiting and waiting.reason in _K8S_STUCK:
                    return RunnerState("failed", f"{waiting.reason}: {waiting.message or ''}".strip(": "))
                if done and done.exit_code:
                    return RunnerState("failed", f"The runner exited with code {done.exit_code}"
                                       + (f" ({done.reason})" if done.reason else ""))
        if job.status.succeeded:
            return RunnerState("done")
        if job.status.failed:
            reason = next((c.message or c.reason for c in (job.status.conditions or []) if c.type == "Failed"), "")
            return RunnerState("failed", reason or "The Job failed")
        for pod in pods:
            if pod.status.phase == "Running":
                return RunnerState("running")
            unscheduled = next((c for c in (pod.status.conditions or [])
                                if c.type == "PodScheduled" and c.status == "False"), None)
            if unscheduled is not None:
                return RunnerState("starting", unscheduled.message or "Waiting for a node")
        return RunnerState("starting", "Waiting for the cluster to start the pod")

    def stop(self, external_id: str) -> None:
        from kubernetes import client
        from kubernetes.client.rest import ApiException
        namespace, _, name = external_id.partition("/")
        try:
            client.BatchV1Api(self.api()).delete_namespaced_job(
                name, namespace, body=client.V1DeleteOptions(propagation_policy="Background"))
        except ApiException as e:
            if e.status != 404:
                raise

    def test(self) -> dict:
        from kubernetes import client
        try:
            version = client.VersionApi(self.api()).get_code().git_version
            client.BatchV1Api(self.api()).list_namespaced_job(self.namespace, limit=1)
        except LaunchError as e:
            return {"valid": False, "message": str(e)}
        except Exception as e:
            msg = _k8s_message(e) if hasattr(e, "status") else str(e)
            return {"valid": False, "message": f"Couldn't use the cluster: {msg}"}
        return {"valid": True, "message": f"Connected to Kubernetes {version}; Jobs can be listed in "
                                          f"namespace '{self.namespace}'"}


def _k8s_message(e) -> str:
    """The API server's own message ("jobs.batch is forbidden: …") rather than the HTTP dump."""
    try:
        return json.loads(e.body).get("message") or e.reason
    except Exception:
        return getattr(e, "reason", None) or str(e)


# ── RunPod (REST API v2) ─────────────────────────────────────────────────────

RUNPOD_API = "https://api.runpod.io/v2"


class RunPodRunner:
    provider_type = "runpod"

    def __init__(self, creds: dict, settings_: Optional[dict] = None, instance: str = ""):
        self.key = (creds or {}).get("runpod_api_key") or ""
        self.settings = settings_ or {}
        self.instance = (instance or "").strip()

    @property
    def gpu(self) -> bool:
        return self.instance.lower() not in ("", "cpu")

    def _call(self, method: str, path: str, body: Optional[dict] = None):
        import requests
        if not self.key:
            raise LaunchError("Enter the RunPod API key in the compute profile")
        try:
            r = requests.request(method, f"{RUNPOD_API}{path}", json=body, timeout=30,
                                 headers={"Authorization": f"Bearer {self.key}"})
        except requests.RequestException as e:
            raise LaunchError(f"Couldn't reach RunPod: {e}")
        return r

    @staticmethod
    def _problem(r) -> str:
        try:
            p = r.json()
            detail = p.get("detail") or p.get("title") or ""
            extra = "; ".join(p.get("errors") or [])
            return f"{detail}{(': ' + extra) if extra else ''}" or f"HTTP {r.status_code}"
        except Exception:
            return f"HTTP {r.status_code}: {r.text[:200]}"

    def pod_body(self, job_id: str, env: Dict[str, str]) -> dict:
        s = self.settings
        body = {
            "name": f"malumetrix-inference-{job_id[:8]}",
            "image": image(s, gpu=self.gpu),
            "cmd": ["run-job"],  # the image's entrypoint is malumetrix-infer
            "env": dict(env),
            "disk": int(s.get("disk_gb") or 20),
            "cloud": str(s.get("cloud") or "SECURE").upper(),
            # The container ends with the job: the pod terminates itself, so it stops costing
            "restarts": {"policy": "NEVER", "terminateOnExit": True},
        }
        if self.gpu:
            body["gpu"] = {"id": self.instance, "count": int(s.get("gpu_count") or 1)}
        else:
            body["cpu"] = {"id": str(s.get("cpu_flavor") or "cpu5c"), "vcpuCount": int(s.get("vcpus") or 4)}
        return body

    def launch(self, job_id: str, env: Dict[str, str]) -> str:
        r = self._call("POST", "/pods", self.pod_body(job_id, env))
        if r.status_code not in (200, 201):
            raise LaunchError(f"RunPod didn't start the pod ({r.status_code}): {self._problem(r)}")
        pod_id = (r.json() or {}).get("id")
        if not pod_id:
            raise LaunchError("RunPod answered without a pod id")
        return pod_id

    def state(self, external_id: str) -> RunnerState:
        r = self._call("GET", f"/pods/{external_id}")
        if r.status_code == 404:
            return RunnerState("gone", "RunPod no longer has the pod")
        if r.status_code != 200:
            return RunnerState("starting", f"Couldn't read the pod: {self._problem(r)}")
        pod = r.json() or {}
        status = pod.get("status") or ""
        exit_code = (pod.get("restarts") or {}).get("lastExitCode")
        if status in ("PROVISIONING", "STARTING"):
            return RunnerState("starting", f"RunPod: {status.lower()}")
        if status == "RUNNING":
            return RunnerState("running")
        if status in ("EXITED", "TERMINATED"):
            if exit_code:
                return RunnerState("failed", f"The runner exited with code {exit_code}")
            return RunnerState("done")
        if status == "ERROR":
            return RunnerState("failed", "RunPod reports the pod in error")
        return RunnerState("starting", f"RunPod: {status or 'unknown state'}")

    def stop(self, external_id: str) -> None:
        r = self._call("DELETE", f"/pods/{external_id}")
        if r.status_code not in (200, 202, 204, 404):
            raise LaunchError(f"RunPod didn't terminate the pod: {self._problem(r)}")

    def test(self) -> dict:
        try:
            r = self._call("GET", "/pods")
        except LaunchError as e:
            return {"valid": False, "message": str(e)}
        if r.status_code == 200:
            return {"valid": True, "message": "Connected to RunPod; the key can read pods"}
        if r.status_code in (401, 403):
            return {"valid": False, "message": f"RunPod refused the key ({r.status_code}): it needs pods read and "
                                               f"write access. {self._problem(r)}"}
        return {"valid": False, "message": f"RunPod answered {r.status_code}: {self._problem(r)}"}


RUNNERS = {"kubernetes": KubernetesRunner, "runpod": RunPodRunner}

# The settings each runner reads, with their type
_SETTINGS = {
    "kubernetes": {"namespace": str, "gpus": int, "cpu": str, "memory": str, "node_selector": dict,
                   "tolerations": list, "image_pull_secret": str, "service_account": str, "image": str,
                   "timeout_minutes": int, "platform_url": str},
    "runpod": {"gpu_count": int, "cloud": str, "cpu_flavor": str, "vcpus": int, "disk_gb": int, "image": str},
}


def clean_settings(provider_type: str, raw: Optional[dict]) -> dict:
    """A profile's settings for its provider; ValueError names a wrong one. Empty values are dropped."""
    allowed = _SETTINGS.get(provider_type)
    raw = raw or {}
    if allowed is None:
        if raw:
            raise ValueError(f"{provider_type} takes no settings")
        return {}
    out = {}
    for name, value in raw.items():
        kind = allowed.get(name)
        if kind is None:
            raise ValueError(f"Unknown setting '{name}' (known: {', '.join(sorted(allowed))})")
        if value is None or value == "" or value == {} or value == []:
            continue
        try:
            value = kind(value) if kind in (str, int) else value
        except (TypeError, ValueError):
            raise ValueError(f"'{name}' must be a {kind.__name__}")
        if not isinstance(value, kind):
            raise ValueError(f"'{name}' must be a {'mapping' if kind is dict else 'list'}")
        if kind is int and value < 0:
            raise ValueError(f"'{name}' can't be negative")
        out[name] = value.strip() if isinstance(value, str) else value
    if provider_type == "runpod" and out.get("cloud") and out["cloud"].upper() not in ("SECURE", "COMMUNITY"):
        raise ValueError("'cloud' is SECURE or COMMUNITY")
    if provider_type == "kubernetes" and out.get("namespace") and not re.match(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$",
                                                                              out["namespace"]):
        raise ValueError("'namespace' isn't a valid Kubernetes namespace name")
    if out.get("platform_url"):
        if not re.match(r"^https?://[^/\s]+", out["platform_url"]):
            raise ValueError("'platform_url' must be an http(s) address, e.g. http://malumetrix.ml.svc:8080")
        out["platform_url"] = out["platform_url"].rstrip("/")
    return out


def platform_url(job) -> str:
    """The platform's address as the job's runner reaches it: the profile's own (a cluster may
    reach it at an internal address), else '' (then PUBLIC_URL)."""
    profile = getattr(job, "compute_profile", None)
    return str(((profile.settings if profile else None) or {}).get("platform_url") or "")


def launches(provider_type: str) -> bool:
    """Whether the hub starts a runner on this provider for each job."""
    return provider_type in RUNNERS


def for_profile(profile, provider=None):
    """The runner for a profile (its provider, or `provider` with the profile's credentials)."""
    ptype = (provider or profile.provider).provider_type
    cls = RUNNERS.get(ptype)
    if cls is None:
        raise LaunchError(f"The hub doesn't start runners on {ptype}")
    return cls(credentials(profile), profile.settings or {}, profile.default_instance_type or "")


def for_credentials(provider_type: str, creds: dict, settings_: Optional[dict] = None, instance: str = ""):
    """For testing a connection before a profile is saved."""
    return RUNNERS[provider_type](creds, settings_ or {}, instance)
