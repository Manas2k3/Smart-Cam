# Smart-Cam

Smart-Cam is a self-hosted camera monitor with local object detection, an annotated live view, and event alerts. It monitors a user-drawn zone on a single network camera. Optional cloud vision adds a description and severity to event snapshots.

## Features

- MJPEG live view at up to 20 FPS, with a still-frame mode for older browsers.
- Independent YOLO26n detection and ByteTrack tracking at 5 FPS by default, with YOLO11n as the fallback checkpoint.
- Person, vehicle, pet, cow, and optional package alerts filtered by the calibrated zone, dwell time, and cooldowns.
- Optional local recognition for enrolled people and dogs, plus a configurable cue profile for possible milk deliveries.
- Local event snapshots and SQLite alert history. A cloud vision key is optional.

## Camera compatibility

The current camera adapter uses an IPv4 address and expects the RTSP path `/cam/realmonitor?channel=1&subtype=1` on port `554`. Set `CAMERA_STREAM_SUBTYPE=0` to try the camera's higher-resolution main stream for distant subjects. The adapter optionally retrieves higher-resolution JPEGs from `/cgi-bin/snapshot.cgi?channel=1` using HTTP Digest authentication. If that endpoint is unavailable, alerts use the RTSP frame that triggered the event. Cameras with different endpoints need a camera adapter change in `src/config.py`.

## Installation

Install Python 3.13, then clone the repository:

```sh
git clone https://github.com/Manas2k3/Smart-Cam.git
cd Smart-Cam
```

### macOS

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
chmod 600 .env
```

### Windows

Use 64-bit Python and run these commands in PowerShell from the project directory. For CUDA acceleration, install a compatible NVIDIA driver and run the PyTorch CUDA wheel command before installing the general requirements. The CUDA wheel command is optional for CPU-only use. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

Smart-Cam selects CUDA, Apple MPS, or CPU in that order. It downloads the standard detector checkpoint on first use. For an offline installation, place a copy of `yolo26n.pt` in the project directory.

## Configure the camera

Set these values in your local `.env`.

| Setting | Value |
| --- | --- |
| `CAMERA_IP` | Camera's LAN IPv4 address |
| `CAMERA_USERNAME` | Camera login username, defaults to `admin` |
| `CAMERA_SAFETY_CODE` | Camera's streaming password or device access code |

Git ignores `.env`, the saved zone, snapshots, and alert history. When moving an installation, copy the saved `config/zones.json` and configure `.env` on the new host.

## Calibrate the gate

Run the command for your platform with the camera connected to the LAN.

```sh
python -m src.tools.calibrate_zone
```

```powershell
.\.venv\Scripts\python.exe -m src.tools.calibrate_zone
```

In the OpenCV window, left-click around the part of the driveway or entrance where an object's feet or tires should trigger an alert. Place at least three points in order around the perimeter. Right-click undoes the last point. Press **C** to clear, **S** to save, and **Q** to quit. Calibration creates `config/zones.json` and writes the pixel coordinates, normalized coordinates, and source resolution under `front_gate`. The repository includes `config/zones.example.json` as an uncalibrated placeholder. Restart the server after changing the zone. Recalibrate if the camera is moved or the field of view changes.

## Start the dashboard

```sh
python -m src.main
```

```powershell
.\.venv\Scripts\python.exe -m src.main
```

Open `http://127.0.0.1:8000` on the host. For a phone or tablet, set `DASHBOARD_HOST=0.0.0.0`, restart, and open `http://<computer-lan-ip>:8000` on the same network. Use the computer's LAN address here. The dashboard uses plain HTTP for legacy clients and has no built-in authentication. Keep the port on a trusted LAN. On Windows, allow the port on the private firewall profile if the tablet cannot connect. Select **Use still frames** on browsers that cannot display MJPEG. The button switches to annotated JPEGs refreshed every 1.5 seconds. Alerts poll with `XMLHttpRequest` every 3 seconds.

## Detection and alerts

For enrollment, model files, and offline clip validation, see the [local recognition guide](docs/recognition.md).

- **Gate dwell and cooldowns.** The default dwell is 2 seconds. A 45-second global cooldown and a 45-second per-category cooldown limit normal alerts to one per track. A person continuously observed at the gate for at least 60 seconds between 22:00 and 06:00 in the host's local time can trigger one separate reassessment. Set `NIGHT_LOITER_SECONDS=0` to disable it.
- **Package detection.** Backpack and suitcase are optional COCO proxies and appear as possible packages. To use dedicated YOLO detection weights, set `PACKAGE_MODEL_PATH` to a trusted local `.pt` file and set `PACKAGE_PROXIES=false`. The checkpoint can have a recognizable package, parcel, or box label, or a single class. Dedicated inference runs only while a person or frame-to-frame motion is detected inside the gate. [Ultralytics tracking](https://docs.ultralytics.com/modes/track/)
- **Cloud vision.** Copy one preset from `.env.example` into your existing `.env`, remove the comment markers from its `VLM_BASE_URL` and `VLM_MODEL` lines, and set `VLM_API_KEY` to that provider's key. The presets use Google AI Studio's free tier, NVIDIA NIM's free developer endpoint, or OpenRouter's free model router. Free access depends on provider quota and account eligibility. With no explicit endpoint or model, a configured key uses `openrouter/free`. The configured provider receives the saved event image. `VLM_RESPONSE_FORMAT=prompt` accepts JSON surrounded by markdown fences or prose and validates the alert fields. Use `json_schema` or `json_object` if your provider supports those modes. If the API fails or the response has no valid alert, Smart-Cam saves a local alert. [Google AI Studio pricing](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.1-flash-lite) · [NVIDIA NIM developer endpoint](https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b/deploy) · [OpenRouter free model router](https://openrouter.ai/openrouter/free)
- **Storage.** Smart-Cam saves event JPEGs at quality 85 and up to 1280 pixels wide. The alert history is in `snapshots/alerts.sqlite3`. Both persist across restarts. Snapshots accumulate on disk until removed. Dashboard rows indicate when an event came from local detection or vision analysis.

| Endpoint | Response |
| --- | --- |
| `GET /` | Dashboard |
| `GET /video_feed` | Annotated MJPEG |
| `GET /frame.jpg` | Latest annotated JPEG |
| `GET /api/alerts` | Latest 50 gate alerts, newest first |
| `GET /snapshots/<filename>` | Saved event JPEG |

## Troubleshooting

- **Waiting for camera.** Check the LAN address, streaming credentials, and RTSP port 554. Smart-Cam retries over TCP with backoff.
- **Snapshot unavailable.** Some cameras leave the HTTP service reachable but do not respond to the snapshot CGI. The alert still includes the original RTSP frame. Look for `Camera snapshot unavailable` in the log.
- **CUDA check returns `False`.** Confirm the driver is working and that the virtual environment contains the CUDA build of PyTorch. The CUDA wheel install comes before the general requirements install.
- **Gate zone unavailable.** Run calibration on a computer with a desktop session and save the polygon with **S** before starting `src.main`.

## Contributing

Open an issue for a bug, feature idea, or camera compatibility report. For camera issues, include the host OS, Python version, and endpoint paths with credentials removed. For pull requests, describe the change and how you tested it. Use synthetic images or logs with camera details removed when sharing examples.
