# Malumetrix edge inference

Serves the models that Fleet deploys to a device, next to the edge agent
(`../edge-agent`). The agent downloads each version to a shared volume; this
service loads it from there, checks it, and serves it over HTTP.

- **Models:** ONNX object detection (YOLOv8/v11, RT-DETR exports). Pre- and
  post-processing come from `perceptra-inference`.
- **Images:** `perceptra-edge-inference:<release>` for the CPU,
  `…:<release>-gpu` for NVIDIA GPUs (CUDA 12; the host needs the NVIDIA
  container toolkit).

## Run it

`docker-compose.yml` runs both containers. Fleet's **Add device** dialog shows
it with your server address and one-time code filled in.

```bash
curl -F file=@frame.jpg http://localhost:8080/v1/infer                # one model on the device
curl -F file=@frame.jpg "http://localhost:8080/v1/infer/<model_id>?confidence=0.4&camera=gate-1"
curl --data-binary @frame.jpg http://localhost:8080/v1/infer          # raw bytes work too
curl http://localhost:8080/v1/models                                  # what's served, on CPU or GPU
```

A prediction returns `predictions: [{class_id, class_name, confidence, bbox}]`.
The `bbox` holds `x_min`, `y_min`, `x_max` and `y_max`, normalised to 0–1.
Query options:

- `confidence`: default 0.25
- `iou`: NMS overlap, default 0.45
- `max_detections`: default 100
- `camera`: groups the field statistics

## How a new version goes live

1. The agent downloads the version, then calls `POST /v1/reload`.
2. The service loads the new version next to the one serving. It runs one test
   prediction and checks that the output fits the manifest's classes.
3. If the test passes, it swaps the new version in and answers. Predictions
   keep running during the switch.
4. If anything fails, it answers 422 with the reason and the old version keeps
   serving. The agent rolls the device back, and Fleet pauses the rollout and
   shows that reason.

## What it reports

The service sends each prediction to the agent's local API, in the background
and in batches. Fleet uses these to show field statistics and to raise drift
alerts. Frames that the platform's sampling policy asks for go to the agent's
sampler.

If the agent can't be reached, the service still predicts and the reports are
dropped.

## Settings

| Variable | Default | |
|---|---|---|
| `MALUMETRIX_DATA_DIR` | `/var/lib/malumetrix` | The agent's volume, mounted read-only |
| `MALUMETRIX_AGENT_URL` | (empty) | The agent's local API, e.g. `http://edge-agent:7070`; empty: no reports |
| `INFER_DEVICE` | `auto` | `auto`, `cuda` or `cpu` |
| `INFER_SAMPLES` | `on` | `off`: never offer frames for sampling |
| `INFER_API_KEY` | (none) | Requires `Authorization: Bearer <key>` on `/v1/infer` and `/v1/models` |
| `INFER_LISTEN` | `0.0.0.0:8080` | |

## Exposure

`/v1/reload` has no key, because the agent can't send one. It can only switch to
a version the agent already downloaded. Keep port 8080 on the device's own
network.

## Batch jobs on a cluster or RunPod

The same image runs the platform's inference jobs (model comparisons,
auto-annotation, "Run model" on selected images) when an organization's compute
profile is a Kubernetes cluster or RunPod. The platform starts one container
per job, with `malumetrix-infer run-job`:

| Setting | Meaning |
|---|---|
| `MALUMETRIX_URL` | The platform's address (its `PUBLIC_URL`) |
| `MALUMETRIX_JOB_ID` | The job |
| `MALUMETRIX_JOB_KEY` | A key valid for this job only |
| `INFER_DEVICE` | `cuda` on GPU profiles (the `-gpu` image), else `cpu` |

The container takes the job, downloads the model (checksum checked) and the
images, sends the predictions in chunks and exits. If it dies, the platform
starts a new one with a new key after five minutes; images already done aren't
run again. Exit code 0: done (or cancelled); 1: the job failed, and the
platform shows why; 2: wrong settings or key.
