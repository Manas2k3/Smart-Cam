"""Read runtime settings and validate the saved gate geometry."""

from dataclasses import dataclass, field
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote, urlsplit

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
ZONES_PATH = ROOT / "config" / "zones.json"
SNAPSHOTS_PATH = ROOT / "snapshots"
STATIC_PATH = ROOT / "static"
RECOGNITION_PATH = ROOT / ".runtime" / "recognition"


def number(key, default, minimum, maximum, convert=float):
    try:
        value = convert(os.getenv(key, str(default)))
    except ValueError:
        raise ValueError(f"{key} must be a number.") from None
    if not minimum <= value <= maximum:
        raise ValueError(f"{key} must be between {minimum} and {maximum}.")
    return value


def boolean(key, default):
    value = os.getenv(key, str(default)).lower()
    if value not in {"true", "false"}:
        raise ValueError(f"{key} must be true or false.")
    return value == "true"


@dataclass(frozen=True)
class CameraSettings:
    ip: str
    username: str
    safety_code: str = field(repr=False)
    stream_subtype: int = 1

    @classmethod
    def load(cls):
        load_dotenv(ROOT / ".env")
        try:
            ip = str(IPv4Address(os.getenv("CAMERA_IP", "")))
        except ValueError:
            raise ValueError("Set CAMERA_IP to the camera's IPv4 address in .env.") from None
        username = os.getenv("CAMERA_USERNAME", "admin")
        code = os.getenv("CAMERA_SAFETY_CODE", "")
        if not username or not code:
            raise ValueError("Set CAMERA_USERNAME and CAMERA_SAFETY_CODE in .env.")
        return cls(ip, username, code, number("CAMERA_STREAM_SUBTYPE", 1, 0, 1, int))

    @property
    def rtsp_url(self):
        username = quote(self.username, safe="")
        password = quote(self.safety_code, safe="")
        return f"rtsp://{username}:{password}@{self.ip}:554/cam/realmonitor?channel=1&subtype={self.stream_subtype}"

    @property
    def snapshot_url(self):
        return f"http://{self.ip}/cgi-bin/snapshot.cgi?channel=1"


@dataclass(frozen=True)
class Settings:
    camera: CameraSettings
    fps: float
    confidence: float
    image_size: int
    package_model: Path | None
    package_proxies: bool
    dwell: float
    cooldown: float
    global_cooldown: float
    night_loiter: float
    vlm_base_url: str
    vlm_model: str
    vlm_key: str = field(repr=False)
    vlm_format: str
    vlm_timeout: float
    host: str
    port: int
    recognition_dir: Path | None = None

    @classmethod
    def load(cls):
        camera = CameraSettings.load()
        package_value = os.getenv("PACKAGE_MODEL_PATH", "").strip()
        package_path = ROOT / Path(package_value).expanduser() if package_value else None
        if package_path is not None and (package_path.suffix.lower() != ".pt" or not package_path.is_file()):
            raise ValueError("PACKAGE_MODEL_PATH must point to an existing .pt checkpoint.")

        image_size = number("DETECTION_IMAGE_SIZE", 640, 320, 1280, int)
        if image_size % 32:
            raise ValueError("DETECTION_IMAGE_SIZE must be a multiple of 32.")

        base_url = os.getenv("VLM_BASE_URL", "https://openrouter.ai/api/v1").strip().rstrip("/")
        model = os.getenv("VLM_MODEL", "openrouter/free").strip()
        key = os.getenv("VLM_API_KEY", "").strip()
        response_format = os.getenv("VLM_RESPONSE_FORMAT", "prompt").strip()
        if response_format not in {"json_schema", "json_object", "prompt"}:
            raise ValueError("VLM_RESPONSE_FORMAT must be json_schema, json_object, or prompt.")
        if key:
            url = urlsplit(base_url)
            if (url.scheme not in {"http", "https"} or not url.hostname or url.username
                    or url.password or url.query or url.fragment or not model
                    or url.path.endswith("/chat/completions")):
                raise ValueError("Set VLM_BASE_URL to the provider's API base and set VLM_MODEL.")
            if url.scheme == "http" and url.hostname not in {"127.0.0.1", "::1", "localhost"}:
                raise ValueError("VLM_BASE_URL must use HTTPS for remote providers.")

        cooldown = number("COOLDOWN_SECONDS", 45, 0, 3600)
        dwell = number("DWELL_SECONDS", 2, 0, 300)
        night_loiter = number("NIGHT_LOITER_SECONDS", 60, 0, 3600)
        if night_loiter and night_loiter < dwell:
            raise ValueError("NIGHT_LOITER_SECONDS must be 0 or at least DWELL_SECONDS.")

        recognition_value = os.getenv("RECOGNITION_DIR", "").strip()
        recognition_dir = ROOT / Path(recognition_value).expanduser() if recognition_value else RECOGNITION_PATH
        recognition_enabled = boolean("RECOGNITION_ENABLED", bool(recognition_value) or recognition_dir.is_dir())
        if recognition_enabled and not recognition_dir.is_dir():
            raise ValueError("RECOGNITION_DIR must point to an existing local recognition directory.")

        return cls(
            camera=camera,
            fps=number("DETECTION_FPS", 5, 3, 5),
            confidence=number("DETECTION_CONFIDENCE", 0.35, 0.01, 1),
            image_size=image_size,
            package_model=package_path,
            package_proxies=boolean("PACKAGE_PROXIES", package_path is None),
            dwell=dwell,
            cooldown=cooldown,
            global_cooldown=number("GLOBAL_COOLDOWN_SECONDS", cooldown, 0, 3600),
            night_loiter=night_loiter,
            vlm_base_url=base_url,
            vlm_model=model,
            vlm_key=key,
            vlm_format=response_format,
            vlm_timeout=number("VLM_TIMEOUT_SECONDS", 25, 1, 120),
            host=os.getenv("DASHBOARD_HOST", "127.0.0.1"),
            port=number("DASHBOARD_PORT", 8000, 1, 65535, int),
            recognition_dir=recognition_dir if recognition_enabled else None,
        )


def validate_polygon(points):
    if not isinstance(points, list) or len(points) < 3:
        raise ValueError("Draw at least three gate vertices.")
    if any(
        not isinstance(point, (list, tuple)) or len(point) != 2
        or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in point)
        for point in points
    ):
        raise ValueError("Gate coordinates must be normalized to 0–1.")
    vertices = tuple(map(tuple, points))
    if len(set(vertices)) != len(vertices):
        raise ValueError("Gate vertices must be distinct.")
    edges = list(zip(vertices, vertices[1:] + vertices[:1]))
    area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in edges)) / 2
    if area < 0.00001:
        raise ValueError("Draw a gate polygon with a visible area.")
    for index, (a, b) in enumerate(edges):
        for c, d in edges[index + 1:]:
            if a in (c, d) or b in (c, d):
                continue
            if _segments_intersect(a, b, c, d):
                raise ValueError("Draw the gate vertices in order without crossing edges.")
    return vertices


def _segments_intersect(a, b, c, d):
    def side(start, end, point):
        return (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (point[0] - start[0])

    for axis in (0, 1):
        if max(a[axis], b[axis]) < min(c[axis], d[axis]) or max(c[axis], d[axis]) < min(a[axis], b[axis]):
            return False
    return side(a, b, c) * side(a, b, d) <= 0 and side(c, d, a) * side(c, d, b) <= 0


def load_zone(path=ZONES_PATH):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return validate_polygon(payload["front_gate"]["normalized"])
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Gate zone unavailable. Run python -m src.tools.calibrate_zone. ({error})") from None


def save_zone(normalized, width, height, path=ZONES_PATH):
    points = validate_polygon(normalized)
    data = {"front_gate": {
        "pixels": [[round(x * (width - 1)), round(y * (height - 1))] for x, y in points],
        "normalized": points,
        "frame_resolution": {"width": width, "height": height},
    }}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                   prefix=".zones-", suffix=".tmp", delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary as output:
            json.dump(data, output, indent=2)
            output.write("\n")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
