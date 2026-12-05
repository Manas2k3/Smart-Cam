# Smart-Cam

Smart-Cam monitors the front gate of a single Imou Cruiser SE+. It reads the RTSP sub-stream over TCP at the camera's native rate and serves up to 20 FPS of live video. YOLO26n with ByteTrack runs independently at 5 FPS by default, with YOLO11n as the fallback checkpoint. The dashboard draws the gate and most recent detection boxes on the live video. The gate filter checks where the bottom center of each tracked object lands and requires it to stay inside the calibrated polygon before creating an alert.

The dashboard shows annotated MJPEG and the latest 50 alerts. Each event attempts a high-resolution HTTP Digest snapshot. If the camera's snapshot CGI fails, Smart-Cam uses the RTSP frame that triggered the event. An optional vision API produces a descriptive or security alert from that one JPEG. With a blank API key, Smart-Cam keeps snapshots local and reports detections from the gate filter.

## macOS setup

Use Python 3.13 on Apple Silicon. From Terminal, run:

```sh
cd ~/Desktop/Smart-Cam
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
chmod 600 .env
```

For a fresh checkout, open `.env` and set `CAMERA_IP` and `CAMERA_SAFETY_CODE` to the camera's LAN address and device safety code. The default username is `admin`. `.env`, calibrated gate coordinates, snapshots, and alert history are local files excluded from Git.

## Windows 11 setup

Install 64-bit Python 3.13 and a current NVIDIA driver for the GTX 1650. In PowerShell, run these commands from the copied project directory. They use the virtual environment's Python directly.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

Update `.env` with the camera settings on Windows. Device selection is CUDA, then Apple MPS, then CPU. When moving a working installation, copy your calibrated `config/zones.json` and configure the local `.env`. The standard checkpoint downloads to the project on first use. For an offline installation, copy the downloaded `yolo26n.pt` into the project directory with the other files. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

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

- **Waiting for camera.** Check the LAN address, device safety code, and RTSP port 554. Smart-Cam retries over TCP with backoff.
- **Snapshot unavailable.** Some cameras leave the HTTP service reachable but do not respond to the snapshot CGI. The alert still includes the original RTSP frame. Look for `Camera snapshot unavailable` in the log.
- **CUDA check returns `False`.** Confirm the driver is working and that the virtual environment contains the CUDA build of PyTorch. The CUDA wheel install comes before the general requirements install.
- **Gate zone unavailable.** Run calibration on a computer with a desktop session and save the polygon with **S** before starting `src.main`.
