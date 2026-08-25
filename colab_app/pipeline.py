"""Colab-first Douyin dubbing adapter for VideoLingo.

Heavy libraries are imported lazily so cache/geometry tests stay CPU-only.
The adapter intentionally calls VideoLingo's WhisperX and Demucs modules rather
than maintaining another ASR or source-separation implementation.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import hashlib
import html
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence


DRIVE_IDS = {
    "root": "19m9SJvgUtEpoLCigNFa_m7DOO9kBaDIE",
    "input": "1rf0kqzzq0ItwHM23bohrFQGEWNtLij48",
    "output": "1KIdw-VScen_s3KO4v1sMARPaBKNxncak",
    "voice": "1tou1-ugeQqrbK5O-ulL9KhI9HZNL6tGH",
}
WORKSPACE_ROOT = Path("/content/workspace")
VIDEO_MIME = "video/mp4"
FOLDER_MIME = "application/vnd.google-apps.folder"
PROMPT_VERSION = "vi-dialogue-v3-duration-tight"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash-lite"
DEFAULT_VOICE_MODEL = "g-group-ai-lab/gwen-tts-0.6B"
VOICE_REFERENCE_VERSION = "voiced-12s-v2"
VOICE_FILES = {"VanSon": "VanSon.mp3", "Linh": "Linh.mp3"}
COOKIE_CACHE_PATH = WORKSPACE_ROOT / "_shared" / "douyin_cookies.txt"
COOKIE_DRIVE_NAME = "douyin_cookies.txt"


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Không thể JSON hóa {type(value).__name__}")


def stable_hash(value: Any) -> str:
    """Return a deterministic SHA-256 for JSON-compatible stage inputs."""
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=_json_default
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8"
    )
    tmp.replace(path)


def read_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def run_command(command: Sequence[str], *, cwd: str | Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(item) for item in command], cwd=cwd, check=True, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )


def ffprobe(path: str | Path) -> dict[str, Any]:
    result = run_command([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration:stream=index,codec_type,width,height", "-of", "json", str(path),
    ])
    data = json.loads(result.stdout)
    video = next(stream for stream in data["streams"] if stream["codec_type"] == "video")
    return {
        "duration": float(data["format"]["duration"]),
        "width": int(video["width"]),
        "height": int(video["height"]),
    }


def extract_douyin_video_id(value: str) -> str | None:
    """Extract an aweme/video ID from a resolved normal Douyin URL or metadata."""
    if not value:
        return None
    decoded = urllib.parse.unquote(value)
    patterns = (
        r"(?:douyin\.com/(?:share/)?video/)(\d{8,24})",
        r"[?&](?:aweme_id|modal_id)=(\d{8,24})",
        r'"(?:aweme_id|group_id)"\s*:\s*"?(\d{8,24})',
    )
    for pattern in patterns:
        match = re.search(pattern, decoded, flags=re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def resolve_douyin_url(value: str) -> tuple[str, str, dict[str, Any]]:
    """Resolve short links and return canonical URL, numeric ID, and yt-dlp metadata."""
    url_match = re.search(r"https?://[^\s]+", value or "")
    if not url_match:
        raise ValueError("Không tìm thấy URL trong nội dung đã nhập.")
    url = url_match.group(0).rstrip("。,.!?)]}")
    host = urllib.parse.urlparse(url).netloc.lower()
    if not (host == "douyin.com" or host.endswith(".douyin.com")):
        raise ValueError("Chỉ chấp nhận URL thuộc douyin.com.")

    import requests

    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0 Safari/537.36",
        "Referer": "https://www.douyin.com/",
    }
    response = requests.get(url, headers=headers, allow_redirects=True, timeout=25)
    response.raise_for_status()
    canonical = response.url
    video_id = extract_douyin_video_id(canonical) or extract_douyin_video_id(response.text)
    metadata: dict[str, Any] = {"requested_url": url, "resolved_url": canonical}

    try:
        from yt_dlp import YoutubeDL

        with YoutubeDL({"quiet": True, "no_warnings": True, "noplaylist": True}) as ydl:
            info = ydl.extract_info(canonical, download=False)
        metadata.update({
            key: info.get(key) for key in
            ("id", "title", "description", "uploader", "timestamp", "duration", "webpage_url")
        })
        video_id = video_id or (str(info.get("id")) if str(info.get("id", "")).isdigit() else None)
        canonical = info.get("webpage_url") or canonical
    except Exception as error:
        metadata["yt_dlp_probe_error"] = type(error).__name__

    if not video_id:
        raise ValueError("Không trích xuất được Douyin video ID từ URL đã resolve.")
    metadata["video_id"] = video_id
    return canonical, video_id, metadata


def _unescape_json_url(value: str) -> str:
    return value.replace("\\u002F", "/").replace("\\/", "/").replace("&amp;", "&")


def download_douyin(canonical_url: str, destination: str | Path, cookie_file: str | None = None) -> dict[str, Any]:
    """Download via yt-dlp; fall back to Douyin webpage play-address extraction."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    from yt_dlp import YoutubeDL

    options: dict[str, Any] = {
        "format": "bestvideo+bestaudio/best",
        "outtmpl": str(destination.with_suffix(".%(ext)s")),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "http_headers": {"Referer": "https://www.douyin.com/"},
    }
    if cookie_file:
        options["cookiefile"] = cookie_file
    try:
        with YoutubeDL(options) as ydl:
            info = ydl.extract_info(canonical_url, download=True)
        candidates = sorted(destination.parent.glob(destination.stem + ".*"))
        downloaded = next((p for p in candidates if p.suffix.lower() in {".mp4", ".mkv", ".webm"}), None)
        if not downloaded:
            raise FileNotFoundError("yt-dlp không tạo file media.")
        if downloaded != destination:
            run_command(["ffmpeg", "-y", "-i", str(downloaded), "-c", "copy", str(destination)])
        return {"backend": "yt-dlp", "title": info.get("title"), "extractor": info.get("extractor")}
    except Exception as primary_error:
        import requests

        primary_message = str(primary_error)
        cookie_rejected = "fresh cookies" in primary_message.lower() or "cookie" in primary_message.lower()

        headers = {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126 Safari/537.36",
            "Referer": "https://www.douyin.com/",
        }
        page = requests.get(canonical_url, headers=headers, timeout=30)
        page.raise_for_status()
        # Douyin changes its SSR envelope often. Search only within play-address fields.
        candidates = re.findall(
            r'(?is)(?:playAddr|play_addr).{0,1200}?(https?:\\?(?:\\u002F|/){2}[^"\']+)', page.text
        )
        if not candidates:
            cookie_hint = (
                " Cookie Douyin đã hết hạn hoặc bị từ chối; hãy export và upload cookies.txt mới."
                if cookie_rejected else " Hãy upload cookies.txt từ trình duyệt."
            )
            raise RuntimeError(
                "yt-dlp thất bại và fallback không tìm thấy playAddr." + cookie_hint
            ) from primary_error
        media_url = _unescape_json_url(candidates[0])
        with requests.get(media_url, headers=headers, stream=True, timeout=60) as media:
            media.raise_for_status()
            with destination.open("wb") as output:
                for chunk in media.iter_content(1024 * 1024):
                    if chunk:
                        output.write(chunk)
        return {
            "backend": "douyin-playAddr-fallback",
            "primary_error": type(primary_error).__name__,
            "cookie_refresh_required": cookie_rejected,
        }


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    width: int
    height: int
    start: float | None = None
    end: float | None = None

    def clamped(self, frame_width: int, frame_height: int) -> "Rect":
        x = max(0, min(int(self.x), frame_width - 2))
        y = max(0, min(int(self.y), frame_height - 2))
        width = max(2, min(int(self.width), frame_width - x))
        height = max(2, min(int(self.height), frame_height - y))
        return Rect(x, y, width, height, self.start, self.end)


def pipeline_config_from_dict(value: Mapping[str, Any]) -> "PipelineConfig":
    """Restore a config saved in Gradio state/Drive, including nested rectangles."""
    data = dict(value)
    data["blur_regions"] = [Rect(**item) for item in data.get("blur_regions", [])]
    subtitle = data.get("subtitle_region")
    data["subtitle_region"] = Rect(**subtitle) if subtitle else None
    return PipelineConfig(**data).normalized()


def infer_subtitle_rect(
    candidates: Sequence[tuple[int, Rect]], frame_width: int, frame_height: int,
) -> tuple[Rect, float]:
    """Aggregate text-like regions seen across frames into one stable subtitle box."""
    fallback = Rect(
        int(frame_width * 0.06), int(frame_height * 0.69),
        int(frame_width * 0.88), int(frame_height * 0.24),
    ).clamped(frame_width, frame_height)
    if not candidates:
        return fallback, 0.0

    bin_size = max(8, int(frame_height * 0.055))
    groups: dict[int, list[tuple[int, Rect]]] = {}
    for frame_index, rect in candidates:
        center = rect.y + rect.height / 2
        groups.setdefault(int(center // bin_size), []).append((frame_index, rect))
    best = max(
        groups.values(),
        key=lambda items: (
            len({frame for frame, _ in items}),
            sum(rect.width for _, rect in items),
            sum(rect.y for _, rect in items) / len(items),
        ),
    )
    center = sum(rect.y + rect.height / 2 for _, rect in best) / len(best)
    nearby = [
        (frame, rect) for frame, rect in candidates
        if abs((rect.y + rect.height / 2) - center) <= frame_height * 0.075
    ]
    rects = [rect for _, rect in nearby]
    left = min(rect.x for rect in rects)
    top = min(rect.y for rect in rects)
    right = max(rect.x + rect.width for rect in rects)
    bottom = max(rect.y + rect.height for rect in rects)
    pad_x, pad_y = int(frame_width * 0.035), int(frame_height * 0.018)
    detected = Rect(
        left - pad_x, top - pad_y, right - left + 2 * pad_x, bottom - top + 2 * pad_y,
    ).clamped(frame_width, frame_height)
    sampled_frames = max(frame for frame, _ in candidates) + 1
    confidence = min(1.0, len({frame for frame, _ in nearby}) / max(1, sampled_frames))
    if detected.width < frame_width * 0.22 or detected.height < frame_height * 0.025:
        return fallback, confidence * 0.25
    return detected, confidence


def detect_subtitle_region(
    video_path: str | Path, frame_width: int, frame_height: int, duration: float,
    sample_count: int = 12,
) -> tuple[Rect, float]:
    """Fast OpenCV subtitle-region detection; it detects placement, not text content."""
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    candidates: list[tuple[int, Rect]] = []
    try:
        for frame_index in range(sample_count):
            timestamp = duration * (frame_index + 1) / (sample_count + 1)
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ok, frame = capture.read()
            if not ok:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gradient = cv2.morphologyEx(
                gray, cv2.MORPH_GRADIENT,
                cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            )
            _, mask = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, frame_width // 45), 5)),
                iterations=2,
            )
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x, y, width, height = cv2.boundingRect(contour)
                if (
                    y >= frame_height * 0.25
                    and y + height <= frame_height * 0.97
                    and frame_width * 0.12 <= width <= frame_width * 0.98
                    and frame_height * 0.012 <= height <= frame_height * 0.16
                    and width / max(1, height) >= 2.0
                ):
                    candidates.append((frame_index, Rect(x, y, width, height)))
    finally:
        capture.release()
    return infer_subtitle_rect(candidates, frame_width, frame_height)


def _cookie_expiry(cookie_path: str | Path, now: float | None = None) -> tuple[bool, int]:
    """Validate Netscape cookies and report whether every Douyin cookie expired."""
    now = time.time() if now is None else now
    valid_rows, live_rows = 0, 0
    for raw_line in Path(cookie_path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if line.startswith("#HttpOnly_"):
            line = line[len("#HttpOnly_"):]
        elif not line or line.startswith("#"):
            continue
        columns = line.split("\t")
        if len(columns) < 7 or "douyin.com" not in columns[0].lower():
            continue
        valid_rows += 1
        try:
            expiry = int(columns[4])
        except ValueError:
            expiry = 0
        if expiry == 0 or expiry > now:
            live_rows += 1
    if not valid_rows:
        raise ValueError("cookies.txt không có cookie Douyin theo định dạng Netscape.")
    return live_rows == 0, valid_rows


def prepare_persistent_cookie(
    drive: "DriveStore", uploaded_cookie: str | None,
    cache_path: str | Path = COOKIE_CACHE_PATH,
) -> tuple[str | None, str]:
    """Save one uploaded cookie to Drive and reuse it until Douyin expires it."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    config_folder = drive.ensure_folder(drive.folder_ids["root"], "Config")
    if uploaded_cookie:
        source = Path(uploaded_cookie)
        expired, _ = _cookie_expiry(source)
        if expired:
            raise RuntimeError("Cookie Douyin đã hết hạn. Hãy export và upload cookies.txt mới.")
        if source.resolve() != cache_path.resolve():
            shutil.copy2(source, cache_path)
        drive.upload_relative(config_folder, cache_path, COOKIE_DRIVE_NAME, "text/plain")
        return str(cache_path), "đã lưu vĩnh viễn trên Google Drive"
    if not cache_path.exists():
        drive.download_relative(config_folder, COOKIE_DRIVE_NAME, cache_path)
    if not cache_path.exists():
        return None, "chưa có; chỉ cần upload khi Douyin yêu cầu"
    expired, _ = _cookie_expiry(cache_path)
    if expired:
        return None, "đã hết hạn; hãy upload cookies.txt mới"
    return str(cache_path), "đã tái sử dụng từ Google Drive"


def boxes_from_annotation(annotation: Mapping[str, Any] | None, width: int, height: int) -> list[Rect]:
    boxes = [] if not annotation else annotation.get("boxes") or []
    result = []
    for box in boxes:
        rect = Rect(
            int(round(float(box["xmin"]))), int(round(float(box["ymin"]))),
            int(round(float(box["xmax"]) - float(box["xmin"]))),
            int(round(float(box["ymax"]) - float(box["ymin"]))),
        ).clamped(width, height)
        result.append(rect)
    return result


def labeled_regions_from_annotation(
    annotation: Mapping[str, Any] | None, width: int, height: int,
) -> tuple[list[Rect], Rect]:
    """Parse one annotation canvas: many Blur boxes and exactly one Subtitle box."""
    raw_boxes = [] if not annotation else annotation.get("boxes") or []
    blur_regions: list[Rect] = []
    subtitle_regions: list[Rect] = []
    for raw in raw_boxes:
        label = str(raw.get("label", "")).strip().lower()
        rect = Rect(
            int(round(float(raw["xmin"]))), int(round(float(raw["ymin"]))),
            int(round(float(raw["xmax"]) - float(raw["xmin"]))),
            int(round(float(raw["ymax"]) - float(raw["ymin"]))),
        ).clamped(width, height)
        if label == "blur":
            blur_regions.append(rect)
        elif label == "subtitle":
            subtitle_regions.append(rect)
        else:
            raise ValueError("Mỗi khung phải chọn nhãn Blur hoặc Subtitle.")
    if len(subtitle_regions) != 1:
        raise ValueError("Hãy vẽ đúng một vùng Subtitle trên khung hình.")
    return blur_regions, subtitle_regions[0]


def regions_for_render(
    annotation: Mapping[str, Any] | None, width: int, height: int, mode: str,
    auto_blur: Rect | None = None,
) -> tuple[list[Rect], Rect]:
    """Honor every labeled blur and retain Auto's detected old-subtitle region."""
    blurs, subtitle = labeled_regions_from_annotation(annotation, width, height)
    if mode == "Thủ công" and not blurs:
        raise ValueError("Chế độ Thủ công cần ít nhất một vùng Blur.")
    if mode == "Tự động":
        detected = (auto_blur or subtitle).clamped(width, height)
        if detected not in blurs:
            blurs.insert(0, detected)
    return blurs, subtitle


@dataclass
class PipelineConfig:
    video_id: str
    source_url: str
    source_sha256: str
    width: int
    height: int
    duration: float
    range_start: float = 0.0
    range_end: float = 0.0
    blur_regions: list[Rect] = field(default_factory=list)
    subtitle_region: Rect | None = None
    blur_strength: int = 25
    gemini_model: str = DEFAULT_GEMINI_MODEL
    whisper_model: str = "large-v3"
    diarization_model: str = "pyannote/speaker-diarization-community-1"
    voice_mapping: dict[str, str] = field(default_factory=dict)
    voice_hashes: dict[str, str] = field(default_factory=dict)
    use_demucs: bool = True
    tts_backend: str = "gwen-tts-0.6b-icl-v3-voiced-ref"
    max_tts_speed: float = 1.15
    tts_volume: float = 1.0
    background_volume: float = 0.85
    preview_seconds: float = 15.0

    def normalized(self) -> "PipelineConfig":
        end = self.range_end or self.duration
        self.range_start = max(0.0, min(float(self.range_start), self.duration))
        self.range_end = max(self.range_start + 0.05, min(float(end), self.duration))
        self.blur_strength = max(2, min(int(self.blur_strength), 50))
        self.subtitle_region = (self.subtitle_region or Rect(0, int(self.height * .72), self.width, int(self.height * .25))).clamped(self.width, self.height)
        self.blur_regions = [rect.clamped(self.width, self.height) for rect in self.blur_regions]
        return self

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self.normalized())


def dependency_hashes(config: PipelineConfig) -> dict[str, str]:
    """Hashes encode exactly which configuration changes invalidate each stage."""
    base = {"source": config.source_sha256, "range": [config.range_start, config.range_end]}
    hashes: dict[str, str] = {"download": stable_hash({"video_id": config.video_id, "source": config.source_sha256})}
    hashes["transcript"] = stable_hash({**base, "model": config.whisper_model, "demucs": config.use_demucs})
    hashes["diarization"] = stable_hash({"transcript": hashes["transcript"], "model": config.diarization_model})
    hashes["gemini"] = stable_hash({
        "diarization": hashes["diarization"], "model": config.gemini_model,
        "prompt": PROMPT_VERSION, "target": "vi",
    })
    hashes["tts"] = stable_hash({
        "gemini": hashes["gemini"], "backend": config.tts_backend,
        "voices": config.voice_mapping, "voice_hashes": config.voice_hashes,
        "max_speed": config.max_tts_speed,
    })
    hashes["mix"] = stable_hash({
        "tts": hashes["tts"], "demucs": config.use_demucs,
        "tts_volume": config.tts_volume, "background_volume": config.background_volume,
    })
    hashes["render"] = stable_hash({
        "mix": hashes["mix"], "blur": config.blur_regions,
        "blur_strength": config.blur_strength, "subtitle": config.subtitle_region,
    })
    return hashes


class DriveStore:
    """Small Google Drive API adapter using stable folder IDs, not mounted paths."""

    def __init__(self, service: Any, folder_ids: Mapping[str, str] | None = None):
        self.service = service
        self.folder_ids = dict(folder_ids or DRIVE_IDS)

    @classmethod
    def authenticate(cls, folder_ids: Mapping[str, str] | None = None) -> "DriveStore":
        import google.auth
        from googleapiclient.discovery import build

        try:
            credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive"])
        except Exception:
            from google.colab import auth
            auth.authenticate_user()
            credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive"])
        return cls(build("drive", "v3", credentials=credentials, cache_discovery=False), folder_ids)

    @staticmethod
    def _escape(value: str) -> str:
        return value.replace("\\", "\\\\").replace("'", "\\'")

    def find_child(self, parent_id: str, name: str, mime_type: str | None = None) -> dict[str, Any] | None:
        query = f"'{parent_id}' in parents and name='{self._escape(name)}' and trashed=false"
        if mime_type:
            query += f" and mimeType='{mime_type}'"
        response = self.service.files().list(
            q=query, spaces="drive", fields="files(id,name,mimeType,md5Checksum,size,modifiedTime)",
            pageSize=10,
        ).execute()
        return next(iter(response.get("files", [])), None)

    def ensure_folder(self, parent_id: str, name: str) -> str:
        existing = self.find_child(parent_id, name, FOLDER_MIME)
        if existing:
            return existing["id"]
        created = self.service.files().create(
            body={"name": name, "mimeType": FOLDER_MIME, "parents": [parent_id]}, fields="id"
        ).execute()
        return created["id"]

    def list_folders(self, parent_id: str) -> list[dict[str, Any]]:
        query = f"'{parent_id}' in parents and mimeType='{FOLDER_MIME}' and trashed=false"
        response = self.service.files().list(
            q=query, spaces="drive", fields="files(id,name,modifiedTime)",
            orderBy="modifiedTime desc", pageSize=1000,
        ).execute()
        return response.get("files", [])

    def ensure_project(self, video_id: str) -> dict[str, str]:
        input_id = self.ensure_folder(self.folder_ids["input"], video_id)
        output_id = self.ensure_folder(self.folder_ids["output"], video_id)
        result = {"input": input_id, "output": output_id}
        for name in ("subtitles", "audio", "metadata"):
            result[name] = self.ensure_folder(output_id, name)
        return result

    def _parent_for_relative(self, root_id: str, relative: str | Path, create: bool) -> tuple[str, str]:
        relative = Path(relative)
        parent = root_id
        for part in relative.parts[:-1]:
            item = self.find_child(parent, part, FOLDER_MIME)
            if not item:
                if not create:
                    return "", relative.name
                parent = self.ensure_folder(parent, part)
            else:
                parent = item["id"]
        return parent, relative.name

    def download_relative(self, root_id: str, relative: str | Path, destination: str | Path) -> bool:
        from googleapiclient.http import MediaIoBaseDownload

        parent, name = self._parent_for_relative(root_id, relative, create=False)
        item = self.find_child(parent, name) if parent else None
        if not item or item["mimeType"] == FOLDER_MIME:
            return False
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as stream:
            downloader = MediaIoBaseDownload(stream, self.service.files().get_media(fileId=item["id"]))
            done = False
            while not done:
                _, done = downloader.next_chunk()
        return True

    def upload_relative(self, root_id: str, local_path: str | Path, relative: str | Path, mime_type: str | None = None) -> str:
        from googleapiclient.http import MediaFileUpload

        local_path = Path(local_path)
        parent, name = self._parent_for_relative(root_id, relative, create=True)
        existing = self.find_child(parent, name)
        media = MediaFileUpload(str(local_path), mimetype=mime_type, resumable=local_path.stat().st_size > 5_000_000)
        if existing:
            result = self.service.files().update(fileId=existing["id"], media_body=media, fields="id").execute()
        else:
            result = self.service.files().create(
                body={"name": name, "parents": [parent]}, media_body=media, fields="id"
            ).execute()
        return result["id"]

    @staticmethod
    def folder_url(folder_id: str) -> str:
        return f"https://drive.google.com/drive/folders/{folder_id}"


class PipelineState:
    def __init__(self, local_root: str | Path, drive: DriveStore | None = None, output_folder_id: str | None = None):
        self.local_root = Path(local_root)
        self.local_root.mkdir(parents=True, exist_ok=True)
        self.drive = drive
        self.output_folder_id = output_folder_id
        self.path = self.local_root / "output" / "metadata" / "pipeline_state.json"
        self.config_path = self.local_root / "output" / "metadata" / "pipeline_config.json"
        self.data: dict[str, Any] = {"version": 1, "stages": {}, "updated_at": None}

    def load(self) -> "PipelineState":
        if not self.path.exists() and self.drive and self.output_folder_id:
            self.drive.download_relative(self.output_folder_id, "metadata/pipeline_state.json", self.path)
        self.data = read_json(self.path, self.data)
        return self

    def save(self, config: PipelineConfig | None = None) -> None:
        self.data["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        atomic_write_json(self.path, self.data)
        if config:
            atomic_write_json(self.config_path, config.as_dict())
        if self.drive and self.output_folder_id:
            self.drive.upload_relative(self.output_folder_id, self.path, "metadata/pipeline_state.json", "application/json")
            if config:
                self.drive.upload_relative(self.output_folder_id, self.config_path, "metadata/pipeline_config.json", "application/json")

    def ensure_artifacts(self, artifacts: Iterable[str]) -> bool:
        for relative in artifacts:
            local = self.local_root / relative
            if local.exists():
                continue
            if not (self.drive and self.output_folder_id and self.drive.download_relative(self.output_folder_id, relative, local)):
                return False
        return True

    def valid(self, stage: str, input_hash: str) -> bool:
        record = self.data["stages"].get(stage, {})
        return (
            record.get("status") == "completed"
            and record.get("input_hash") == input_hash
            and self.ensure_artifacts(record.get("artifacts", []))
        )

    def complete(self, stage: str, input_hash: str, artifacts: Sequence[str], *, reused: bool, config: PipelineConfig) -> None:
        self.data["stages"][stage] = {
            "status": "completed", "input_hash": input_hash, "artifacts": list(artifacts),
            "reused": bool(reused), "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if self.drive and self.output_folder_id:
            for relative in artifacts:
                local = self.local_root / relative
                if local.exists():
                    self.drive.upload_relative(self.output_folder_id, local, relative)
        self.save(config)

    def fail(self, stage: str, error: Exception, config: PipelineConfig) -> None:
        self.data["stages"][stage] = {
            "status": "failed", "error": f"{type(error).__name__}: {error}",
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        self.save(config)


@contextlib.contextmanager
def working_directory(path: str | Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def prepare_videolingo_config(project_root: str | Path, repo_root: str | Path, config: PipelineConfig) -> None:
    """Create a project-local config consumed by reused VideoLingo modules."""
    import yaml

    project_root, repo_root = Path(project_root), Path(repo_root)
    target = project_root / "config.yaml"
    if not target.exists():
        shutil.copy2(repo_root / "config.yaml", target)
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    data["model_dir"] = "/content/model_cache/videolingo"
    data["demucs"] = bool(config.use_demucs)
    data["whisper"]["runtime"] = "local"
    data["whisper"]["model"] = config.whisper_model
    data["whisper"]["language"] = "auto"
    target.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def prepare_audio_and_transcribe(
    config: PipelineConfig, project_root: str | Path, repo_root: str | Path
) -> dict[str, Any]:
    """Reuse VideoLingo audio preprocessing, Demucs, and WhisperX alignment."""
    project_root, repo_root = Path(project_root), Path(repo_root)
    source = project_root / "input" / "source.mp4"
    audio_dir = project_root / "output" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    prepare_videolingo_config(project_root, repo_root, config)

    # Imports happen after cwd is changed because VideoLingo's config path is relative.
    with working_directory(project_root):
        from core.asr_backend.audio_preprocess import convert_video_to_audio, normalize_audio_volume
        from core.asr_backend.demucs_vl import demucs_audio
        from core.asr_backend.whisperX_local import transcribe_audio

        convert_video_to_audio(str(source))
        raw = Path("output/audio/raw.mp3")
        if config.use_demucs:
            demucs_audio()
            vocal = Path("output/audio/vocal.mp3")
            normalize_audio_volume(str(vocal), str(vocal), format="mp3")
        else:
            vocal = raw

        result = transcribe_audio(
            str(raw), str(vocal), config.range_start, config.range_end,
            language_override="auto",
        )

    transcript = {
        "language": result.get("language", "unknown"),
        "segments": result.get("segments", []),
        "range": [config.range_start, config.range_end],
    }
    output = project_root / "output" / "metadata" / "transcript.json"
    atomic_write_json(output, transcript)
    return transcript


def diarize_transcript(
    transcript: Mapping[str, Any], config: PipelineConfig, project_root: str | Path, hf_token: str
) -> dict[str, Any]:
    if not hf_token:
        raise RuntimeError(
            "Thiếu HF_TOKEN trong Colab Secrets. Token cần quyền đọc model pyannote đã chấp nhận điều khoản."
        )
    import torch
    import whisperx

    audio_path = Path(project_root) / "output" / "audio" / (
        "vocal.mp3" if config.use_demucs else "raw.mp3"
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        from whisperx.diarize import DiarizationPipeline
    except ImportError:
        DiarizationPipeline = whisperx.DiarizationPipeline
    pipeline = DiarizationPipeline(model_name=config.diarization_model, token=hf_token, device=device)
    diarized = pipeline(str(audio_path), min_speakers=1)
    assigned = whisperx.assign_word_speakers(diarized, dict(transcript))
    segments = []
    for index, segment in enumerate(assigned.get("segments", [])):
        item = dict(segment)
        item["id"] = index
        item["speaker"] = item.get("speaker") or item.get("speaker_id") or "SPEAKER_00"
        for word in item.get("words", []):
            word["speaker"] = word.get("speaker") or item["speaker"]
        segments.append(item)
    result = {"language": transcript.get("language"), "segments": segments}
    atomic_write_json(Path(project_root) / "output/metadata/diarization.json", result)
    del pipeline
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _gemini_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "segments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "speaker": {"type": "string"},
                        "start": {"type": "number"},
                        "end": {"type": "number"},
                        "source": {"type": "string"},
                        "vi": {"type": "string"},
                    },
                    "required": ["id", "speaker", "start", "end", "source", "vi"],
                },
            }
        },
        "required": ["segments"],
    }


def translate_with_gemini(
    diarization: Mapping[str, Any], config: PipelineConfig, project_root: str | Path,
    api_key: str, batch_size: int = 24, checkpoint: Callable[[Path], None] | None = None,
) -> dict[str, Any]:
    """Clean, translate, shorten, and checkpoint batches as structured JSON."""
    if not api_key:
        raise RuntimeError("Thiếu GEMINI_API_KEY trong Colab Secrets.")
    from google import genai
    from google.genai import types

    project_root = Path(project_root)
    batch_dir = project_root / "output/metadata/gemini_batches"
    batch_dir.mkdir(parents=True, exist_ok=True)
    client = genai.Client(api_key=api_key)
    source_segments = list(diarization.get("segments", []))
    translated: list[dict[str, Any]] = []

    system = (
        "Bạn là biên tập viên thoại lồng tiếng Trung→Việt. Với từng segment: sửa lỗi ASR, "
        "dịch thành tiếng Việt hội thoại tự nhiên, giữ nguyên ý/names/thuật ngữ, không bịa lời. "
        "Rút gọn mạnh để đọc tự nhiên trong duration và không vượt max_vi_chars, nhưng không làm mất ý chính. "
        "Ưu tiên câu nói ngắn, trực tiếp, tối đa hai dòng phụ đề. Giữ nguyên id, speaker, "
        "start, end và source. Viết số, ký hiệu và từ viết tắt theo cách có thể đọc thành lời tự nhiên. "
        "Chỉ trả JSON đúng schema."
    )
    for batch_index in range(0, len(source_segments), batch_size):
        batch = source_segments[batch_index: batch_index + batch_size]
        normalized = [{
            "id": int(item.get("id", batch_index + offset)),
            "speaker": item.get("speaker", "SPEAKER_00"),
            "start": round(float(item.get("start", 0)), 3),
            "end": round(float(item.get("end", 0)), 3),
            "duration": round(float(item.get("end", 0)) - float(item.get("start", 0)), 3),
            "max_vi_chars": max(
                10, round((float(item.get("end", 0)) - float(item.get("start", 0))) * 14),
            ),
            "source": str(item.get("text", "")).strip(),
        } for offset, item in enumerate(batch)]
        batch_hash = stable_hash({"model": config.gemini_model, "prompt": PROMPT_VERSION, "items": normalized})
        batch_path = batch_dir / f"{batch_index // batch_size:04d}_{batch_hash[:12]}.json"
        cached = read_json(batch_path)
        if cached:
            translated.extend(cached["segments"])
            continue

        last_error: Exception | None = None
        for attempt in range(6):
            try:
                response = client.models.generate_content(
                    model=config.gemini_model,
                    contents=system + "\nINPUT:\n" + json.dumps(normalized, ensure_ascii=False),
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json", response_json_schema=_gemini_schema()
                    ),
                )
                parsed = json.loads(response.text)
                by_id = {int(item["id"]): item for item in parsed["segments"]}
                clean = []
                for original in normalized:
                    generated = by_id.get(original["id"])
                    if not generated or not str(generated.get("vi", "")).strip():
                        raise ValueError(f"Gemini thiếu segment {original['id']}")
                    # Timestamps/source/speaker are source-of-truth, never trusted to the LLM.
                    clean.append({**original, "vi": str(generated["vi"]).strip()})
                payload = {"model": config.gemini_model, "segments": clean}
                atomic_write_json(batch_path, payload)
                if checkpoint:
                    checkpoint(batch_path)
                translated.extend(clean)
                break
            except Exception as error:
                last_error = error
                status = getattr(error, "status_code", None) or getattr(error, "code", None)
                temporary = status in (429, 500, 502, 503, 504) or any(
                    marker in str(error).lower() for marker in ("429", "quota", "tempor", "resource_exhausted")
                )
                if not temporary or attempt == 5:
                    raise RuntimeError(
                        f"Gemini dừng ở batch {batch_index // batch_size}; các batch trước đã checkpoint."
                    ) from last_error
                time.sleep(min(60, 2 ** attempt + 0.5 * attempt))

    result = {"model": config.gemini_model, "prompt_version": PROMPT_VERSION, "segments": translated}
    atomic_write_json(project_root / "output/metadata/gemini.json", result)
    return result


def normalize_reference(source: str | Path, destination: str | Path) -> Path:
    """Create a short, voiced, mono reference clip matching Gwen-TTS guidance."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    run_command([
        "ffmpeg", "-y", "-i", str(source), "-vn", "-ac", "1", "-ar", "24000",
        "-af", "silenceremove=start_periods=1:start_silence=0.15:start_threshold=-45dB,"
        "areverse,silenceremove=start_periods=1:start_silence=0.15:start_threshold=-45dB,"
        "areverse,atrim=duration=12,loudnorm=I=-20:TP=-2:LRA=7", str(destination),
    ])
    return destination


class QwenVietnameseTTSBackend:
    """MIT-licensed Vietnamese Gwen-TTS zero-shot ICL adapter."""

    def __init__(self, repo_id: str = DEFAULT_VOICE_MODEL):
        self.repo_id = repo_id
        self.model: Any = None
        self.conditioning: dict[str, Any] = {}

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Qwen Vietnamese TTS được cấu hình cho Colab GPU nhưng CUDA không khả dụng.")
        from qwen_tts import Qwen3TTSModel
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.model = Qwen3TTSModel.from_pretrained(
            self.repo_id, device_map="cuda:0", dtype=dtype, attn_implementation="sdpa"
        )

    def synthesize(
        self, text: str, reference: str | Path, reference_text: str,
        destination: str | Path,
    ) -> Path:
        import librosa
        import soundfile as sf

        self.load()
        reference = str(reference)
        prompt_key = stable_hash({"audio": file_sha256(reference), "text": reference_text})
        if prompt_key not in self.conditioning:
            ref_wav, ref_sr = librosa.load(reference, sr=None, mono=True)
            self.conditioning[prompt_key] = self.model.create_voice_clone_prompt(
                ref_audio=(ref_wav, ref_sr), ref_text=reference_text,
                x_vector_only_mode=False,
            )
        wavs, sample_rate = self.model.generate_voice_clone(
            text=text, language="Vietnamese", voice_clone_prompt=self.conditioning[prompt_key],
            do_sample=True, temperature=0.3, top_k=20, top_p=0.9,
            max_new_tokens=4096, repetition_penalty=2.0,
            subtalker_do_sample=True, subtalker_temperature=0.1,
            subtalker_top_k=20, subtalker_top_p=1.0,
        )
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        sf.write(destination, wavs[0], sample_rate)
        return destination


def edge_tts_fallback(text: str, voice_name: str, destination: str | Path) -> Path:
    import asyncio
    import edge_tts

    voice = "vi-VN-NamMinhNeural" if voice_name == "VanSon" else "vi-VN-HoaiMyNeural"
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    mp3 = destination.with_suffix(".fallback.mp3")
    asyncio.run(edge_tts.Communicate(text, voice).save(str(mp3)))
    run_command(["ffmpeg", "-y", "-i", str(mp3), "-ar", "24000", "-ac", "1", str(destination)])
    mp3.unlink(missing_ok=True)
    return destination


def generate_tts_segments(
    gemini: Mapping[str, Any], config: PipelineConfig, project_root: str | Path,
    references: Mapping[str, Path], backend: QwenVietnameseTTSBackend | None = None,
    reference_texts: Mapping[str, str] | None = None,
    manifest_name: str = "tts_manifest.json",
) -> tuple[list[dict[str, Any]], list[str]]:
    from pydub import AudioSegment

    project_root = Path(project_root)
    backend = backend or QwenVietnameseTTSBackend()
    reference_texts = dict(reference_texts or {})
    output_dir = project_root / "output/audio/tts"
    output_dir.mkdir(parents=True, exist_ok=True)
    results, fallbacks = [], []
    for segment in gemini.get("segments", []):
        speaker = segment["speaker"]
        voice = config.voice_mapping.get(speaker)
        if voice not in references:
            raise ValueError(f"Chưa gán giọng hợp lệ cho {speaker}.")
        if not reference_texts.get(voice):
            raise ValueError(f"Thiếu transcript cho giọng tham chiếu {voice}.")
        key = stable_hash({
            "text": segment["vi"], "voice": voice, "reference": config.voice_hashes[voice],
            "reference_text": reference_texts[voice],
            "backend": config.tts_backend, "model": DEFAULT_VOICE_MODEL,
        })
        destination = output_dir / f"{int(segment['id']):05d}_{key[:16]}.wav"
        engine_meta = destination.with_suffix(".engine.json")
        cached_engine = read_json(engine_meta, {})
        if destination.exists() and not cached_engine:
            # Old cache did not distinguish a clone from an Edge fallback.
            destination.unlink()
        used_fallback = bool(cached_engine.get("engine") == "edge-tts")
        clone_error = str(cached_engine.get("clone_error", ""))
        if not destination.exists():
            try:
                backend.synthesize(
                    segment["vi"], references[voice], reference_texts[voice], destination,
                )
                used_fallback = False
                clone_error = ""
            except Exception as error:
                edge_tts_fallback(segment["vi"], voice, destination)
                used_fallback = True
                clone_error = f"{type(error).__name__}: {error}"
            atomic_write_json(engine_meta, {
                "engine": "edge-tts" if used_fallback else "gwen-tts-clone",
                "clone_error": clone_error,
            })
        if used_fallback:
            fallbacks.append(str(segment["id"]))

        slot = max(0.1, float(segment["end"]) - float(segment["start"]))
        audio = AudioSegment.from_file(destination)
        duration = len(audio) / 1000.0
        speed = min(config.max_tts_speed, max(1.0, duration / slot))
        final_path = destination
        if speed > 1.001:
            adjusted = destination.with_name(destination.stem + f"_x{speed:.3f}.wav")
            if not adjusted.exists():
                try:
                    from core._10_gen_audio import adjust_audio_speed
                    adjust_audio_speed(str(destination), str(adjusted), speed)
                except Exception:
                    run_command(["ffmpeg", "-y", "-i", str(destination), "-af", f"atempo={speed:.5f}", str(adjusted)])
            final_path = adjusted
        results.append({
            **segment, "voice": voice, "audio": str(final_path), "speed": speed,
            "fallback": used_fallback, "engine": "edge-tts" if used_fallback else "gwen-tts-clone",
            "clone_error": clone_error,
        })
    atomic_write_json(project_root / "output/metadata" / manifest_name, {
        "segments": results, "fallback_ids": fallbacks,
    })
    return results, fallbacks


def prepare_voice_references(
    drive: DriveStore, uploaded_vanson: str | None = None, uploaded_linh: str | None = None,
    cache_root: str | Path = "/content/workspace/_voices",
) -> dict[str, Path]:
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    uploads = {"VanSon": uploaded_vanson, "Linh": uploaded_linh}
    result: dict[str, Path] = {}
    for voice, filename in VOICE_FILES.items():
        raw = cache_root / filename
        if uploads[voice]:
            shutil.copy2(uploads[voice], raw)
            drive.upload_relative(drive.folder_ids["voice"], raw, filename, "audio/mpeg")
        elif not drive.download_relative(drive.folder_ids["voice"], filename, raw):
            raise FileNotFoundError(f"Không tìm thấy {filename} trong thư mục Drive Voice.")
        raw_hash = file_sha256(raw)
        normalized = (
            cache_root / "normalized" /
            f"{voice}_{VOICE_REFERENCE_VERSION}_{raw_hash[:16]}.wav"
        )
        remote_relative = f"normalized/{normalized.name}"
        if not normalized.exists() and not drive.download_relative(
            drive.folder_ids["voice"], remote_relative, normalized
        ):
            normalize_reference(raw, normalized)
            drive.upload_relative(drive.folder_ids["voice"], normalized, remote_relative, "audio/wav")
        result[voice] = normalized
    return result


def prepare_voice_transcripts(
    drive: DriveStore, references: Mapping[str, Path],
    cache_root: str | Path = "/content/workspace/_voices",
) -> dict[str, str]:
    """Transcribe reference voices once for ICL cloning, then persist the text on Drive."""
    transcript_dir = Path(cache_root) / "transcripts"
    transcript_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, str] = {}
    missing: list[tuple[str, Path, Path, str]] = []
    for voice, reference in references.items():
        ref_hash = file_sha256(reference)
        local = transcript_dir / f"{voice}_{ref_hash[:16]}.json"
        remote = f"transcripts/{local.name}"
        if not local.exists():
            drive.download_relative(drive.folder_ids["voice"], remote, local)
        cached = read_json(local, {})
        text = str(cached.get("text", "")).strip()
        if text:
            result[voice] = text
        else:
            missing.append((voice, reference, local, remote))

    if missing:
        import torch
        from faster_whisper import WhisperModel

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = WhisperModel(
            "large-v3", device=device,
            compute_type="float16" if device == "cuda" else "int8",
        )
        try:
            for voice, reference, local, remote in missing:
                segments, _ = model.transcribe(
                    str(reference), language="vi", beam_size=3, vad_filter=True,
                    condition_on_previous_text=False,
                )
                text = " ".join(
                    segment.text.strip() for segment in segments if segment.text.strip()
                ).strip()
                if not text:
                    raise RuntimeError(f"Không chép được lời trong giọng tham chiếu {voice}.")
                atomic_write_json(local, {
                    "voice": voice, "reference_sha256": file_sha256(reference), "text": text,
                })
                drive.upload_relative(
                    drive.folder_ids["voice"], local, remote, "application/json",
                )
                result[voice] = text
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return result


def analyze_speaker_pitch(
    diarization: Mapping[str, Any], audio_path: str | Path, project_root: str | Path
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    import librosa
    import numpy as np
    import soundfile as sf

    waveform, sample_rate = librosa.load(str(audio_path), sr=16000, mono=True)
    by_speaker: dict[str, list[Any]] = {}
    for segment in diarization.get("segments", []):
        speaker = segment.get("speaker", "SPEAKER_00")
        start = max(0, int(float(segment.get("start", 0)) * sample_rate))
        end = min(len(waveform), int(float(segment.get("end", 0)) * sample_rate))
        if end > start:
            by_speaker.setdefault(speaker, []).append(waveform[start:end])

    sample_dir = Path(project_root) / "output/audio/speaker_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for speaker, chunks in sorted(by_speaker.items()):
        samples = np.concatenate(chunks)
        samples = samples[: sample_rate * 30]
        sample_path = sample_dir / f"{speaker}.wav"
        sf.write(sample_path, samples, sample_rate)
        f0, voiced, _ = librosa.pyin(samples, fmin=65, fmax=420, sr=sample_rate)
        values = f0[voiced & np.isfinite(f0)] if f0 is not None else np.array([])
        median_pitch = float(np.median(values)) if len(values) else math.nan
        rows.append({"speaker": speaker, "pitch_hz": median_pitch, "sample": str(sample_path)})

    valid = sorted((row for row in rows if math.isfinite(row["pitch_hz"])), key=lambda row: row["pitch_hz"])
    mapping: dict[str, str] = {}
    if len(valid) == 1:
        mapping[valid[0]["speaker"]] = "VanSon" if valid[0]["pitch_hz"] < 165 else "Linh"
    elif valid:
        spread = valid[-1]["pitch_hz"] - valid[0]["pitch_hz"]
        midpoint = (valid[0]["pitch_hz"] + valid[-1]["pitch_hz"]) / 2 if spread >= 18 else 165.0
        for row in valid:
            mapping[row["speaker"]] = "VanSon" if row["pitch_hz"] <= midpoint else "Linh"
    for index, row in enumerate(rows):
        # Missing/unstable F0 still gets a deterministic voice so rendering never blocks.
        mapping.setdefault(row["speaker"], "VanSon" if index % 2 == 0 else "Linh")
        row["suggested_voice"] = mapping[row["speaker"]]
        row["acoustic_class"] = "cao độ thấp" if mapping[row["speaker"]] == "VanSon" else "cao độ cao"
    atomic_write_json(Path(project_root) / "output/metadata/speakers.json", {"speakers": rows, "mapping": mapping})
    return rows, mapping


def mix_dubbed_audio(
    tts_segments: Sequence[Mapping[str, Any]], config: PipelineConfig, project_root: str | Path,
    output_prefix: str = "",
) -> Path:
    """Replace only the selected range; preserve original audio outside it."""
    from pydub import AudioSegment

    project_root = Path(project_root)
    source = project_root / "input/source.mp4"
    audio_dir = project_root / "output/audio"
    original_path = audio_dir / "original.wav"
    if not original_path.exists():
        run_command(["ffmpeg", "-y", "-i", str(source), "-vn", "-ac", "2", "-ar", "48000", str(original_path)])
    original = AudioSegment.from_file(original_path)
    start_ms, end_ms = round(config.range_start * 1000), round(config.range_end * 1000)
    selected_ms = end_ms - start_ms

    if config.use_demucs and (audio_dir / "background.mp3").exists():
        background = AudioSegment.from_file(audio_dir / "background.mp3")[start_ms:end_ms]
    else:
        background = original[start_ms:end_ms] - 16
    background = background.apply_gain(20 * math.log10(max(config.background_volume, 0.001)))
    voice_track = AudioSegment.silent(duration=selected_ms, frame_rate=background.frame_rate)
    for segment in tts_segments:
        clip = AudioSegment.from_file(segment["audio"])
        clip = clip.apply_gain(20 * math.log10(max(config.tts_volume, 0.001)))
        slot_ms = max(100, round((float(segment["end"]) - float(segment["start"])) * 1000))
        if len(clip) > slot_ms + 150:
            clip = clip[: slot_ms + 150].fade_out(min(120, slot_ms // 4))
        position = max(0, round((float(segment["start"]) - config.range_start) * 1000))
        voice_track = voice_track.overlay(clip, position=position)
    inside = background.overlay(voice_track)
    if len(inside) < selected_ms:
        inside += AudioSegment.silent(duration=selected_ms - len(inside), frame_rate=inside.frame_rate)
    inside = inside[:selected_ms]
    prefix = f"{output_prefix}_" if output_prefix else ""
    inside_path = audio_dir / f"{prefix}inside_mix.wav"
    inside.export(inside_path, format="wav")
    full = original[:start_ms] + inside + original[end_ms:]
    full_path = audio_dir / f"{prefix}full_mix.wav"
    full.export(full_path, format="wav")
    return full_path


def ass_timestamp(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    whole = int(seconds % 60)
    centiseconds = min(99, int(round((seconds - math.floor(seconds)) * 100)))
    return f"{hours}:{minutes:02d}:{whole:02d}.{centiseconds:02d}"


def _ass_escape(text: str) -> str:
    return str(text).replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}").replace("\n", r"\N")


def _wrap_subtitle(text: str, max_chars: int, max_lines: int = 2) -> str:
    """Wrap without ever dropping dialogue; widen lines when needed to stay compact."""
    words = str(text).split()

    def wrap_at(limit: int) -> list[str]:
        lines: list[str] = []
        current: list[str] = []
        for word in words:
            candidate = " ".join(current + [word])
            if current and len(candidate) > limit:
                lines.append(" ".join(current))
                current = [word]
            else:
                current.append(word)
        if current:
            lines.append(" ".join(current))
        return lines

    limit = max(1, int(max_chars))
    lines = wrap_at(limit)
    if len(lines) > max_lines:
        limit = max(limit, math.ceil(len(" ".join(words)) / max_lines))
        lines = wrap_at(limit)
        while len(lines) > max_lines:
            limit += 1
            lines = wrap_at(limit)
    return r"\N".join(lines)


def write_ass(
    segments: Sequence[Mapping[str, Any]], config: PipelineConfig, destination: str | Path,
    *, offset: float = 0.0, clip_duration: float | None = None,
) -> Path:
    rect = (config.subtitle_region or Rect(0, int(config.height * .72), config.width, int(config.height * .25))).clamped(config.width, config.height)
    font_size = max(22, min(72, int(rect.height * 0.34)))
    max_chars = max(12, int(rect.width / max(font_size * .56, 1)))
    center_x, bottom_y = rect.x + rect.width // 2, rect.y + rect.height - max(8, font_size // 4)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {config.width}
PlayResY: {config.height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Vietnamese,Noto Sans,{font_size},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,3,0,2,0,0,0,1

[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""
    events = []
    clip_end = offset + clip_duration if clip_duration is not None else float("inf")
    for segment in segments:
        start, end = float(segment["start"]), float(segment["end"])
        if end <= offset or start >= clip_end:
            continue
        start, end = max(start, offset) - offset, min(end, clip_end) - offset
        text = _wrap_subtitle(_ass_escape(segment.get("vi", segment.get("text", ""))), max_chars)
        longest_line = max((len(line) for line in text.split(r"\N")), default=1)
        event_font_size = max(18, min(font_size, int(rect.width / max(longest_line * .58, 1))))
        border = max(2, min(4, event_font_size // 10))
        tags = (
            f"{{\\an2\\pos({center_x},{bottom_y})"
            f"\\clip({rect.x},{rect.y},{rect.x + rect.width},{rect.y + rect.height})"
            f"\\fs{event_font_size}\\bord{border}\\shad0\\q2}}"
        )
        speaker = _ass_escape(segment.get("speaker", ""))
        events.append(f"Dialogue: 0,{ass_timestamp(start)},{ass_timestamp(end)},Vietnamese,{speaker},0,0,0,,{tags}{text}")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(header + "\n".join(events) + "\n", encoding="utf-8-sig")
    return destination


def build_blur_filter(
    regions: Sequence[Rect], strength: int, *, clip_offset: float = 0.0,
    default_start: float = 0.0, default_end: float = 1e9,
) -> tuple[str, str]:
    """Build crop/boxblur/overlay chain; coordinates remain in source pixels."""
    filters, current = [], "0:v"
    if not regions:
        return "[0:v]null[vblur]", "vblur"
    for index, region in enumerate(regions):
        start = (region.start if region.start is not None else default_start) - clip_offset
        end = (region.end if region.end is not None else default_end) - clip_offset
        start, end = max(0.0, start), max(0.0, end)
        # Most Douyin sources are 4:2:0, so the chroma planes are half-sized.
        # FFmpeg rejects a chroma radius larger than half of that smaller plane.
        smallest_side = min(region.width, region.height)
        luma_radius = min(max(1, int(strength)), max(1, (smallest_side - 1) // 2))
        chroma_radius = min(
            max(1, int(strength) // 2), max(1, (smallest_side - 1) // 4),
        )
        filters.append(f"[{current}]split=2[base{index}][cropin{index}]")
        filters.append(
            f"[cropin{index}]crop={region.width}:{region.height}:{region.x}:{region.y},"
            f"boxblur=luma_radius={luma_radius}:luma_power=2:"
            f"chroma_radius={chroma_radius}:chroma_power=2[blur{index}]"
        )
        output = f"vblur{index}"
        filters.append(
            f"[base{index}][blur{index}]overlay={region.x}:{region.y}:"
            f"enable='between(t,{start:.3f},{end:.3f})'[{output}]"
        )
        current = output
    return ";".join(filters), current


def _ffmpeg_filter_path(path: str | Path) -> str:
    return str(Path(path).resolve()).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")


def render_video(
    config: PipelineConfig, project_root: str | Path, segments: Sequence[Mapping[str, Any]],
    destination: str | Path, *, clip_start: float = 0.0, clip_duration: float | None = None,
    audio_path: str | Path | None = None,
) -> Path:
    project_root, destination = Path(project_root), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = project_root / "input/source.mp4"
    audio = Path(audio_path) if audio_path else project_root / "output/audio/full_mix.wav"
    ass = project_root / "output/subtitles" / ("preview.ass" if clip_duration else "final.ass")
    write_ass(segments, config, ass, offset=clip_start, clip_duration=clip_duration)
    blur_filter, label = build_blur_filter(
        config.blur_regions, config.blur_strength, clip_offset=clip_start,
        default_start=config.range_start, default_end=config.range_end,
    )
    complex_filter = f"{blur_filter};[{label}]ass='{_ffmpeg_filter_path(ass)}'[vout]"
    inputs: list[str] = []
    if clip_start:
        inputs += ["-ss", f"{clip_start:.3f}"]
    inputs += ["-i", str(source)]
    if clip_start:
        inputs += ["-ss", f"{clip_start:.3f}"]
    inputs += ["-i", str(audio)]
    if clip_duration:
        inputs += ["-t", f"{clip_duration:.3f}"]

    common = [
        "ffmpeg", "-y", *inputs, "-filter_complex", complex_filter,
        "-map", "[vout]", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart",
    ]
    try:
        run_command([*common, "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21", str(destination)])
    except subprocess.CalledProcessError as nvenc_error:
        try:
            run_command([*common, "-c:v", "libx264", "-preset", "medium", "-crf", "20", str(destination)])
        except subprocess.CalledProcessError as software_error:
            nvenc_detail = (nvenc_error.stderr or nvenc_error.stdout or "").strip()[-3000:]
            software_detail = (software_error.stderr or software_error.stdout or "").strip()[-6000:]
            raise RuntimeError(
                "FFmpeg không dựng được video bằng NVENC hoặc libx264.\n"
                f"NVENC:\n{nvenc_detail}\n\nlibx264:\n{software_detail}"
            ) from software_error
    if not destination.exists() or destination.stat().st_size == 0:
        raise RuntimeError("FFmpeg không tạo được video đầu ra.")
    return destination


def _relative_paths(root: Path, paths: Iterable[Path]) -> list[str]:
    return [str(path.relative_to(root)).replace("\\", "/") for path in paths if path.exists()]


class ColabController:
    def __init__(self, drive: DriveStore, repo_root: str | Path | None = None):
        self.drive = drive
        self.repo_root = Path(repo_root or Path(__file__).resolve().parents[1])
        self.tts_backend = QwenVietnameseTTSBackend()

    def load_video(
        self, url: str, force_redownload: bool = False, cookie_file: str | None = None,
        progress: Callable[..., Any] | None = None,
    ) -> tuple[dict[str, Any], str, str]:
        progress = progress or (lambda *args, **kwargs: None)
        progress(0.05, desc="Resolve URL Douyin")
        canonical, video_id, metadata = resolve_douyin_url(url)
        folders = self.drive.ensure_project(video_id)
        root = WORKSPACE_ROOT / video_id
        source = root / "input/source.mp4"
        source.parent.mkdir(parents=True, exist_ok=True)
        reused = False
        if not force_redownload:
            progress(0.15, desc="Kiểm tra cache Google Drive")
            reused = source.exists() or self.drive.download_relative(folders["input"], "source.mp4", source)
        if not reused:
            progress(0.25, desc="Tải video bằng yt-dlp")
            source.unlink(missing_ok=True)
            download_meta = download_douyin(canonical, source, cookie_file)
            metadata.update(download_meta)
            self.drive.upload_relative(folders["input"], source, "source.mp4", VIDEO_MIME)
        probe = ffprobe(source)
        metadata.update(probe)
        metadata["canonical_url"] = canonical
        metadata["download_reused"] = reused
        metadata_path = root / "input/metadata.json"
        atomic_write_json(metadata_path, metadata)
        self.drive.upload_relative(folders["input"], metadata_path, "metadata.json", "application/json")

        frame = root / "input/annotation_frame.jpg"
        run_command([
            "ffmpeg", "-y", "-ss", f"{min(1.0, probe['duration'] / 2):.3f}", "-i", str(source),
            "-frames:v", "1", "-q:v", "2", str(frame),
        ])
        source_hash = file_sha256(source)
        session = {
            "video_id": video_id, "canonical_url": canonical, "root": str(root),
            "source": str(source), "frame": str(frame), "folders": folders,
            "probe": probe, "source_sha256": source_hash, "download_reused": reused,
            "cookie_refresh_required": bool(metadata.get("cookie_refresh_required")) and not reused,
            "run_status": {"Download": "reused" if reused else "generated"},
        }
        config = PipelineConfig(
            video_id=video_id, source_url=canonical, source_sha256=source_hash, **probe,
            range_end=probe["duration"],
        )
        state = PipelineState(root, self.drive, folders["output"]).load()
        state.complete("download", dependency_hashes(config)["download"], [], reused=reused, config=config)
        progress(1.0, desc="Video sẵn sàng")
        return session, str(source), str(frame)

    def list_projects(self) -> list[str]:
        return [item["name"] for item in self.drive.list_folders(self.drive.folder_ids["output"])]

    def resume_video(self, video_id: str, progress: Callable[..., Any] | None = None) -> tuple[dict[str, Any], str, str]:
        progress = progress or (lambda *args, **kwargs: None)
        video_id = str(video_id or "").strip()
        if not re.fullmatch(r"\d{8,24}", video_id):
            raise ValueError("Douyin video ID không hợp lệ.")
        folders = self.drive.ensure_project(video_id)
        root = WORKSPACE_ROOT / video_id
        source = root / "input/source.mp4"
        metadata_path = root / "input/metadata.json"
        progress(0.2, desc="Khôi phục source từ Drive")
        if not source.exists() and not self.drive.download_relative(folders["input"], "source.mp4", source):
            raise FileNotFoundError(f"Drive/Input/{video_id}/source.mp4 không tồn tại.")
        self.drive.download_relative(folders["input"], "metadata.json", metadata_path)
        metadata = read_json(metadata_path, {})
        probe = ffprobe(source)
        frame = root / "input/annotation_frame.jpg"
        frame.parent.mkdir(parents=True, exist_ok=True)
        run_command([
            "ffmpeg", "-y", "-ss", f"{min(1.0, probe['duration'] / 2):.3f}", "-i", str(source),
            "-frames:v", "1", "-q:v", "2", str(frame),
        ])
        session = {
            "video_id": video_id,
            "canonical_url": metadata.get("canonical_url") or f"https://www.douyin.com/video/{video_id}",
            "root": str(root), "source": str(source), "frame": str(frame), "folders": folders,
            "probe": probe, "source_sha256": file_sha256(source), "download_reused": True,
            "run_status": {"Download": "reused"},
        }
        PipelineState(root, self.drive, folders["output"]).load()
        progress(1.0, desc="Project đã khôi phục")
        return session, str(source), str(frame)

    @staticmethod
    def build_config(
        session: Mapping[str, Any], entire_video: bool, start: float, end: float,
        blur_annotation: Mapping[str, Any] | None, blur_times: Any,
        subtitle_annotation: Mapping[str, Any] | None, blur_strength: int,
        gemini_model: str, use_demucs: bool, assignments: Sequence[str | None] = (),
    ) -> PipelineConfig:
        probe = session["probe"]
        range_start = 0.0 if entire_video else float(start)
        range_end = float(probe["duration"]) if entire_video else float(end)
        regions = boxes_from_annotation(blur_annotation, probe["width"], probe["height"])
        rows = blur_times.values.tolist() if hasattr(blur_times, "values") else (blur_times or [])
        timed_regions = []
        for index, rect in enumerate(regions):
            row = rows[index] if index < len(rows) else []
            try:
                blur_start = float(row[1]) if row[1] not in (None, "") else range_start
                blur_end = float(row[2]) if row[2] not in (None, "") else range_end
            except (TypeError, ValueError, IndexError):
                blur_start, blur_end = range_start, range_end
            timed_regions.append(dataclasses.replace(rect, start=blur_start, end=blur_end))
        subtitle_boxes = boxes_from_annotation(subtitle_annotation, probe["width"], probe["height"])
        speakers = session.get("speakers", [])
        voice_mapping = {
            speaker: assignments[index] for index, speaker in enumerate(speakers)
            if index < len(assignments) and assignments[index]
        }
        return PipelineConfig(
            video_id=session["video_id"], source_url=session["canonical_url"],
            source_sha256=session["source_sha256"], width=probe["width"], height=probe["height"],
            duration=probe["duration"], range_start=range_start, range_end=range_end,
            blur_regions=timed_regions, subtitle_region=subtitle_boxes[0] if subtitle_boxes else None,
            blur_strength=blur_strength, gemini_model=gemini_model.strip() or DEFAULT_GEMINI_MODEL,
            use_demucs=use_demucs, voice_mapping=voice_mapping,
            voice_hashes=dict(session.get("voice_hashes", {})),
        ).normalized()

    def analyze(
        self, session: dict[str, Any], config: PipelineConfig,
        uploaded_vanson: str | None, uploaded_linh: str | None,
        gemini_api_key: str, hf_token: str,
        progress: Callable[..., Any] | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, str]]:
        progress = progress or (lambda *args, **kwargs: None)
        root = Path(session["root"])
        state = PipelineState(root, self.drive, session["folders"]["output"]).load()
        references = prepare_voice_references(self.drive, uploaded_vanson, uploaded_linh)
        config.voice_hashes = {name: file_sha256(path) for name, path in references.items()}
        session["references"] = {name: str(path) for name, path in references.items()}
        session["voice_hashes"] = config.voice_hashes
        hashes = dependency_hashes(config)

        try:
            progress(0.10, desc="WhisperX + word alignment")
            if state.valid("transcript", hashes["transcript"]):
                transcript = read_json(root / "output/metadata/transcript.json")
                session["run_status"]["WhisperX"] = "reused"
            else:
                transcript = prepare_audio_and_transcribe(config, root, self.repo_root)
                artifacts = [root / "output/metadata/transcript.json", root / "output/audio/raw.mp3"]
                artifacts += [root / "output/audio/vocal.mp3", root / "output/audio/background.mp3"]
                state.complete("transcript", hashes["transcript"], _relative_paths(root, artifacts), reused=False, config=config)
                session["run_status"]["WhisperX"] = "generated"

            progress(0.42, desc="Pyannote speaker diarization")
            if state.valid("diarization", hashes["diarization"]):
                diarization = read_json(root / "output/metadata/diarization.json")
                session["run_status"]["Diarization"] = "reused"
            else:
                diarization = diarize_transcript(transcript, config, root, hf_token)
                state.complete("diarization", hashes["diarization"], ["output/metadata/diarization.json"], reused=False, config=config)
                session["run_status"]["Diarization"] = "generated"

            progress(0.65, desc="Gemini dịch/refine theo batch")
            if state.valid("gemini", hashes["gemini"]):
                gemini = read_json(root / "output/metadata/gemini.json")
                session["run_status"]["Gemini"] = "reused"
            else:
                def checkpoint(path: Path) -> None:
                    relative = path.relative_to(root / "output").as_posix()
                    self.drive.upload_relative(session["folders"]["output"], path, relative, "application/json")
                gemini = translate_with_gemini(diarization, config, root, gemini_api_key, checkpoint=checkpoint)
                state.complete("gemini", hashes["gemini"], ["output/metadata/gemini.json"], reused=False, config=config)
                session["run_status"]["Gemini"] = "generated"

            progress(0.84, desc="Phân tích F0 và gợi ý giọng")
            vocal = root / "output/audio" / ("vocal.mp3" if config.use_demucs else "raw.mp3")
            rows, mapping = analyze_speaker_pitch(diarization, vocal, root)
            progress(0.93, desc="Chép lời hai giọng tham chiếu cho ICL")
            reference_texts = prepare_voice_transcripts(self.drive, references)
            speakers = [row["speaker"] for row in rows]
            session.update({
                "speakers": speakers, "speaker_rows": rows, "suggested_mapping": mapping,
                "config": config.as_dict(), "gemini_segments": gemini["segments"],
                "reference_texts": reference_texts,
            })
            progress(1.0, desc="Sẵn sàng chọn giọng")
            return session, rows, mapping
        except Exception as error:
            stage = "transcript" if "transcript" not in locals() else "diarization" if "diarization" not in locals() else "gemini"
            state.fail(stage, error, config)
            raise

    def render(
        self, session: dict[str, Any], config: PipelineConfig, *, preview: bool,
        progress: Callable[..., Any] | None = None,
    ) -> tuple[dict[str, Any], Path, str]:
        progress = progress or (lambda *args, **kwargs: None)
        root = Path(session["root"])
        state = PipelineState(root, self.drive, session["folders"]["output"]).load()
        hashes = dependency_hashes(config)
        references = {name: Path(path) for name, path in session["references"].items()}
        reference_texts = dict(session.get("reference_texts") or {})
        if set(reference_texts) != set(references):
            reference_texts = prepare_voice_transcripts(self.drive, references)
            session["reference_texts"] = reference_texts
        if set(config.voice_mapping) != set(session.get("speakers", [])) or any(
            value not in references for value in config.voice_mapping.values()
        ):
            raise ValueError("Hãy chọn VanSon hoặc Linh cho mọi speaker trước khi render.")
        if not state.valid("transcript", hashes["transcript"]) or not state.valid("diarization", hashes["diarization"]):
            raise ValueError("Khoảng thời gian hoặc cấu hình ASR đã đổi; hãy chạy Phân tích lại trước khi render.")
        if state.valid("gemini", hashes["gemini"]):
            gemini = read_json(root / "output/metadata/gemini.json")
        else:
            diarization = read_json(root / "output/metadata/diarization.json")
            gemini = translate_with_gemini(
                diarization, config, root, _read_colab_secret("GEMINI_API_KEY"),
                checkpoint=lambda path: self.drive.upload_relative(
                    session["folders"]["output"], path,
                    path.relative_to(root / "output").as_posix(), "application/json",
                ),
            )
            state.complete("gemini", hashes["gemini"], ["output/metadata/gemini.json"], reused=False, config=config)
            session["run_status"]["Gemini"] = "generated"

        if preview:
            preview_duration = min(config.preview_seconds, config.range_end - config.range_start)
            clip_start = config.range_start
            clip_end = clip_start + preview_duration
            preview_gemini = {
                **gemini,
                "segments": [
                    item for item in gemini["segments"]
                    if float(item["end"]) > clip_start and float(item["start"]) < clip_end
                ],
            }
            preview_tts_hash = stable_hash({
                "tts": hashes["tts"], "start": clip_start, "duration": preview_duration,
                "segments": [item["id"] for item in preview_gemini["segments"]],
            })
            preview_manifest = root / "output/metadata/tts_preview_manifest.json"
            progress(0.08, desc="TTS chỉ cho preview 15 giây")
            if state.valid("preview_tts", preview_tts_hash):
                manifest = read_json(preview_manifest)
                tts_segments, fallbacks = manifest["segments"], manifest.get("fallback_ids", [])
                session["run_status"]["TTS"] = "preview reused"
            else:
                tts_segments, fallbacks = generate_tts_segments(
                    preview_gemini, config, root, references, self.tts_backend,
                    reference_texts=reference_texts,
                    manifest_name=preview_manifest.name,
                )
                artifacts = [preview_manifest, *(Path(item["audio"]) for item in tts_segments)]
                state.complete(
                    "preview_tts", preview_tts_hash, _relative_paths(root, artifacts),
                    reused=False, config=config,
                )
                session["run_status"]["TTS"] = "preview generated"

            preview_mix_hash = stable_hash({"mix": hashes["mix"], "preview_tts": preview_tts_hash})
            preview_mix = root / "output/audio/preview_full_mix.wav"
            progress(0.55, desc="Trộn audio preview")
            if state.valid("preview_mix", preview_mix_hash):
                session["run_status"]["Mix"] = "preview reused"
            else:
                preview_mix_config = dataclasses.replace(config, range_end=clip_end)
                preview_mix = mix_dubbed_audio(
                    tts_segments, preview_mix_config, root, output_prefix="preview",
                )
                state.complete(
                    "preview_mix", preview_mix_hash,
                    ["output/audio/preview_inside_mix.wav", "output/audio/preview_full_mix.wav"],
                    reused=False, config=config,
                )
                session["run_status"]["Mix"] = "preview generated"

            output = root / "output/preview.mp4"
            stage, stage_hash = "preview", stable_hash({"render": hashes["render"], "start": clip_start, "duration": preview_duration})
            progress(0.76, desc="Render preview")
            if state.valid(stage, stage_hash):
                session["run_status"]["Render"] = "reused"
            else:
                render_video(
                    config, root, gemini["segments"], output,
                    clip_start=clip_start, clip_duration=preview_duration,
                    audio_path=preview_mix,
                )
                state.complete(stage, stage_hash, ["output/preview.mp4", "output/subtitles/preview.ass"], reused=False, config=config)
                session["run_status"]["Render"] = "generated"
        else:
            progress(0.08, desc="TTS toàn bộ video (reuse các câu preview)")
            if state.valid("tts", hashes["tts"]):
                manifest = read_json(root / "output/metadata/tts_manifest.json")
                tts_segments, fallbacks = manifest["segments"], manifest.get("fallback_ids", [])
                session["run_status"]["TTS"] = "reused"
            else:
                tts_segments, fallbacks = generate_tts_segments(
                    gemini, config, root, references, self.tts_backend,
                    reference_texts=reference_texts,
                )
                audio_files = [Path(item["audio"]) for item in tts_segments]
                artifacts = [root / "output/metadata/tts_manifest.json", *audio_files]
                state.complete("tts", hashes["tts"], _relative_paths(root, artifacts), reused=False, config=config)
                session["run_status"]["TTS"] = "generated"

            progress(0.58, desc="Trộn TTS + background, giữ audio ngoài vùng")
            if state.valid("mix", hashes["mix"]):
                session["run_status"]["Mix"] = "reused"
            else:
                mix_dubbed_audio(tts_segments, config, root)
                state.complete(
                    "mix", hashes["mix"], ["output/audio/inside_mix.wav", "output/audio/full_mix.wav"],
                    reused=False, config=config,
                )
                session["run_status"]["Mix"] = "generated"

            output = root / "output/final.mp4"
            stage, stage_hash = "render", hashes["render"]
            progress(0.76, desc="Render final")
            if state.valid(stage, stage_hash):
                session["run_status"]["Render"] = "reused"
            else:
                render_video(config, root, gemini["segments"], output)
                state.complete(stage, stage_hash, ["output/final.mp4", "output/subtitles/final.ass"], reused=False, config=config)
                session["run_status"]["Render"] = "completed"
            if not output.exists() or output.stat().st_size == 0:
                raise RuntimeError("Xác minh final.mp4 thất bại.")
            for temporary in root.glob("output/audio/**/*.fallback.mp3"):
                temporary.unlink(missing_ok=True)
        progress(1.0, desc="Hoàn tất")
        session["config"] = config.as_dict()
        if fallbacks:
            first_error = next(
                (str(item.get("clone_error", "")) for item in tts_segments if item.get("fallback")),
                "không rõ lỗi",
            )
            fallback_note = (
                f"\n\n⚠️ **KHÔNG PHẢI GIỌNG CLONE:** {len(fallbacks)} câu đang dùng Edge TTS. "
                f"Lỗi đầu tiên: `{first_error[:500]}`"
            )
        else:
            fallback_note = "\n\n✓ TTS engine: Gwen-TTS voice clone từ giọng mẫu."
        return session, output, fallback_note


def _read_colab_secret(name: str) -> str:
    try:
        from google.colab import userdata
        return userdata.get(name) or ""
    except Exception:
        return os.environ.get(name, "")


def auto_subtitle_region_for_session(
    drive: DriveStore, session: Mapping[str, Any],
) -> tuple[Rect, float, bool]:
    """Reuse subtitle-region detection by source hash, otherwise detect and checkpoint it."""
    root = Path(session["root"])
    metadata_path = root / "output/metadata/subtitle_region_auto.json"
    if not metadata_path.exists():
        drive.download_relative(
            session["folders"]["output"], "metadata/subtitle_region_auto.json", metadata_path,
        )
    cached = read_json(metadata_path, {})
    if cached.get("source_sha256") == session["source_sha256"] and cached.get("rect"):
        return (
            Rect(**cached["rect"]).clamped(
                session["probe"]["width"], session["probe"]["height"],
            ),
            float(cached.get("confidence", 0)),
            True,
        )
    probe = session["probe"]
    rect, confidence = detect_subtitle_region(
        session["source"], probe["width"], probe["height"], probe["duration"],
    )
    atomic_write_json(metadata_path, {
        "source_sha256": session["source_sha256"],
        "rect": dataclasses.asdict(rect),
        "confidence": confidence,
    })
    drive.upload_relative(
        session["folders"]["output"], metadata_path,
        "metadata/subtitle_region_auto.json", "application/json",
    )
    return rect, confidence, False


def config_from_regions(
    session: Mapping[str, Any], blur_regions: Sequence[Rect], subtitle_region: Rect,
    voice_mapping: Mapping[str, str] | None = None,
) -> PipelineConfig:
    """Build the fixed fast-pipeline config from one shared annotation canvas."""
    probe = session["probe"]
    duration = float(probe["duration"])
    timed_blurs = [dataclasses.replace(rect, start=0.0, end=duration) for rect in blur_regions]
    return PipelineConfig(
        video_id=session["video_id"], source_url=session["canonical_url"],
        source_sha256=session["source_sha256"], width=probe["width"], height=probe["height"],
        duration=duration, range_start=0.0, range_end=duration,
        blur_regions=timed_blurs, subtitle_region=subtitle_region,
        blur_strength=25, gemini_model=DEFAULT_GEMINI_MODEL, use_demucs=True,
        voice_mapping=dict(voice_mapping or {}),
        voice_hashes=dict(session.get("voice_hashes", {})),
    ).normalized()


def voice_mapping_from_table(table: Any, speakers: Sequence[str]) -> dict[str, str]:
    """Read user-overridable VanSon/Linh choices without trusting editable speaker cells."""
    rows = table.values.tolist() if hasattr(table, "values") else (table or [])
    mapping: dict[str, str] = {}
    for index, speaker in enumerate(speakers):
        value = str(rows[index][2]).strip() if index < len(rows) and len(rows[index]) > 2 else ""
        if value not in VOICE_FILES:
            raise ValueError(f"Giọng cho {speaker} phải là VanSon hoặc Linh.")
        mapping[speaker] = value
    return mapping


def build_app(drive: DriveStore | None = None, repo_root: str | Path | None = None):
    """Build one-canvas Auto/Manual UI with preview gating before final render."""
    import gradio as gr
    from gradio_image_annotation import image_annotator

    drive = drive or DriveStore.authenticate()
    controller = ColabController(drive, repo_root)

    with gr.Blocks(title="Douyin VideoLingo Colab", theme=gr.themes.Soft()) as app:
        session = gr.State({})
        gr.Markdown(
            "# Douyin → lồng tiếng Việt\n"
            "Chọn **Tự động** hoặc **Thủ công**, kiểm tra preview 15 giây rồi mới Render All. "
            "Mọi checkpoint được lưu trên Google Drive."
        )
        mode = gr.Radio(
            choices=["Tự động", "Thủ công"], value="Tự động", label="Chế độ vùng hình",
        )
        douyin_url = gr.Textbox(
            label="Douyin URL", placeholder="https://www.douyin.com/video/... hoặc v.douyin.com/...",
        )
        cookie_file = gr.File(
            label="cookies.txt — chỉ upload lần đầu hoặc khi được báo hết hạn",
            type="filepath", file_types=[".txt"],
        )
        cookie_status = gr.Markdown("Cookie sẽ được lưu trong Google Drive/Config và tự dùng lại.")
        analyze_button = gr.Button("1. Tải và phân tích", variant="primary")
        gr.Markdown(
            "**Thủ công:** trên một khung hình, tạo nhiều box nhãn `Blur` và đúng một box "
            "nhãn `Subtitle`. Phím `C`: vẽ, `D`: kéo, `E`: đổi nhãn, `Delete`: xóa. "
            "**Tự động:** vùng phụ đề cũ được blur sẵn; mọi box Blur bạn vẽ thêm đều được dùng. "
            "Box Subtitle màu xanh chỉ quyết định vị trí chữ Việt."
        )
        editor = image_annotator(
            label="Một khung hình cho Blur + Subtitle",
            image_type="filepath", label_list=["Blur", "Subtitle"],
            label_colors=[(255, 80, 80), (40, 210, 120)],
            disable_edit_boxes=False, single_box=False, use_default_label=False,
            boxes_alpha=0.22, height=620, show_download_button=False,
        )
        speaker_table = gr.Dataframe(
            headers=["Speaker", "F0 trung vị (Hz)", "Voice: VanSon hoặc Linh"],
            datatype=["str", "number", "str"], interactive=True,
            label="Có thể sửa cột Voice trước khi tạo preview",
        )
        with gr.Accordion("Kiểm tra giọng mẫu và transcript clone", open=False):
            gr.Markdown(
                "Gwen-TTS cần transcript khớp chính xác audio mẫu. Hệ thống tự chép; "
                "nếu nghe thấy khác, hãy sửa transcript trước khi tạo preview."
            )
            with gr.Row():
                reference_vanson = gr.Audio(label="Giọng mẫu VanSon", interactive=False)
                reference_linh = gr.Audio(label="Giọng mẫu Linh", interactive=False)
            reference_text_vanson = gr.Textbox(label="Transcript chính xác của VanSon")
            reference_text_linh = gr.Textbox(label="Transcript chính xác của Linh")
        preview_button = gr.Button("2. Tạo Preview 15 giây", variant="primary", interactive=False)
        preview_video = gr.Video(label="Preview 15 giây")
        tts_sample = gr.Audio(label="Nghe riêng câu TTS đầu tiên", interactive=False)
        tts_engine_status = gr.Markdown()
        final_button = gr.Button("3. Render All", variant="primary", interactive=False)
        final_video = gr.Video(label="Play Final Video")
        status = gr.Markdown()
        logs = gr.Textbox(label="Trạng thái cache/checkpoint", lines=7, interactive=False)
        actions = gr.HTML()
        another = gr.Button("Process Another Video")

        def analyze_cb(url, uploaded_cookie, selected_mode, progress=gr.Progress()):
            if not str(url or "").strip():
                raise gr.Error("Hãy dán URL Douyin.")
            progress(0.01, desc="Chuẩn bị cookie")
            try:
                cookie_path, cookie_note = prepare_persistent_cookie(drive, uploaded_cookie)
                current, video, _ = controller.load_video(url, False, cookie_path, progress)
                if current.get("cookie_refresh_required"):
                    cookie_note = "Douyin đã từ chối cookie; fallback vẫn tải được. Hãy upload cookie mới ở lần sau"
                probe = current["probe"]
                fallback = Rect(
                    int(probe["width"] * .06), int(probe["height"] * .69),
                    int(probe["width"] * .88), int(probe["height"] * .24),
                ).clamped(probe["width"], probe["height"])
                boxes = []
                geometry_note = "hãy tự vẽ các box Blur và một box Subtitle"
                analysis_subtitle = fallback
                analysis_blurs: list[Rect] = []
                if selected_mode == "Tự động":
                    progress(0.08, desc="Tự phát hiện vùng phụ đề cũ")
                    rect, confidence, region_reused = auto_subtitle_region_for_session(drive, current)
                    boxes = [{
                        "xmin": rect.x, "ymin": rect.y,
                        "xmax": rect.x + rect.width, "ymax": rect.y + rect.height,
                        "label": "Subtitle", "color": (40, 210, 120),
                    }]
                    current["auto_region"] = dataclasses.asdict(rect)
                    analysis_subtitle, analysis_blurs = rect, [rect]
                    geometry_note = (
                        "vùng tự động từ cache" if region_reused
                        else f"vùng tự động, tin cậy {confidence:.0%}"
                    )

                config = config_from_regions(
                    current, analysis_blurs, analysis_subtitle,
                )
                current, rows, mapping = controller.analyze(
                    current, config, None, None, _read_colab_secret("GEMINI_API_KEY"),
                    _read_colab_secret("HF_TOKEN"), progress,
                )
            except Exception as error:
                message = str(error)
                if "cookie" in message.lower():
                    message += " Cookie đã lưu trên Drive sẽ được thay thế khi bạn upload file mới."
                raise gr.Error(message) from error
            table = [[
                row["speaker"],
                None if math.isnan(row["pitch_hz"]) else round(row["pitch_hz"], 1),
                mapping[row["speaker"]],
            ] for row in rows]
            run_log = "\n".join(f"{key}: {value}" for key, value in current["run_status"].items())
            current["editor_mode"] = selected_mode
            note = (
                f"✓ Phân tích xong · Douyin `{current['video_id']}` · {geometry_note}. "
                "Kiểm tra box và cột Voice, sau đó tạo preview."
            )
            return (
                current, {"image": current["frame"], "boxes": boxes}, table,
                current["references"]["VanSon"], current["references"]["Linh"],
                current["reference_texts"]["VanSon"], current["reference_texts"]["Linh"],
                note, run_log, gr.update(interactive=True), gr.update(interactive=False),
                f"Cookie: {cookie_note}", "",
            )

        analyze_button.click(
            analyze_cb, [douyin_url, cookie_file, mode],
            [
                session, editor, speaker_table, reference_vanson, reference_linh,
                reference_text_vanson, reference_text_linh, status, logs,
                preview_button, final_button, cookie_status, actions,
            ],
        )

        def preview_cb(
            current, selected_mode, annotation, table, vanson_text, linh_text,
            progress=gr.Progress(),
        ):
            if not current or not current.get("speakers"):
                raise gr.Error("Hãy tải và phân tích video trước.")
            probe = current["probe"]
            try:
                mapping = voice_mapping_from_table(table, current["speakers"])
                auto_region = current.get("auto_region")
                blurs, subtitle = regions_for_render(
                    annotation, probe["width"], probe["height"], selected_mode,
                    Rect(**auto_region) if selected_mode == "Tự động" and auto_region else None,
                )
                reference_texts = {
                    "VanSon": str(vanson_text or "").strip(),
                    "Linh": str(linh_text or "").strip(),
                }
                if not all(reference_texts.values()):
                    raise ValueError("Transcript của VanSon và Linh không được để trống.")
                current["reference_texts"] = reference_texts
                config = config_from_regions(current, blurs, subtitle, mapping)
                config.voice_hashes = {
                    voice: stable_hash({
                        "audio": current["voice_hashes"][voice],
                        "reference_text": reference_texts[voice],
                        "reference_version": VOICE_REFERENCE_VERSION,
                    })
                    for voice in VOICE_FILES
                }
                current["render_config"] = config.as_dict()
                current, output, fallback_note = controller.render(
                    current, config, preview=True, progress=progress,
                )
            except Exception as error:
                raise gr.Error(str(error)) from error

            manifest = read_json(Path(current["root"]) / "output/metadata/tts_preview_manifest.json", {})
            first_audio = next(
                (item.get("audio") for item in manifest.get("segments", []) if item.get("audio")), None,
            )
            fallback_segments = [item for item in manifest.get("segments", []) if item.get("fallback")]
            if fallback_segments:
                first_error = str(fallback_segments[0].get("clone_error", "không rõ lỗi"))
                engine_note = (
                    f"❌ **Voice clone thất bại:** {len(fallback_segments)} câu đang là Edge TTS, "
                    f"không phải giọng mẫu. `{first_error[:500]}`"
                )
            else:
                engine_note = "✅ **Voice engine: Gwen-TTS clone từ VanSon/Linh.**"
            run_log = "\n".join(f"{key}: {value}" for key, value in current["run_status"].items())
            note = (
                "✓ Preview hoàn tất. Hãy nghe cả video và câu TTS riêng. "
                f"Nếu ổn, bấm **Render All**.{fallback_note}"
            )
            return (
                current, str(output), first_audio, engine_note, note, run_log,
                gr.update(interactive=True), "",
            )

        preview_button.click(
            preview_cb,
            [
                session, mode, editor, speaker_table,
                reference_text_vanson, reference_text_linh,
            ],
            [
                session, preview_video, tts_sample, tts_engine_status,
                status, logs, final_button, actions,
            ],
        )

        def final_cb(current, progress=gr.Progress()):
            if not current or not current.get("render_config"):
                raise gr.Error("Hãy tạo preview trước.")
            config = pipeline_config_from_dict(current["render_config"])
            current, output, fallback_note = controller.render(current, config, preview=False, progress=progress)
            run_log = "\n".join(f"{key}: {value}" for key, value in current["run_status"].items())
            folder_url = DriveStore.folder_url(current["folders"]["output"])
            note = (
                "✓ Processing completed\n\n"
                f"Douyin: {current['video_id']}\n\n"
                f"Saved to: Google Drive/video/Output/{current['video_id']}/\n\n"
                + " · ".join(f"{key}: {value}" for key, value in current["run_status"].items())
                + fallback_note
            )
            action_html = (
                f'<p><a target="_blank" href="{html.escape(folder_url)}">📁 Open Output Folder</a></p>'
            )
            try:
                gr.Info("✓ Processing completed")
            except Exception:
                pass
            return current, str(output), note, run_log, action_html

        final_button.click(
            final_cb, [session], [session, final_video, status, logs, actions],
        )

        def reset_cb():
            return (
                {}, "", None, [], None, None, "", "", None, None, None, "", "", "",
                gr.update(interactive=False), gr.update(interactive=False), "",
            )
        another.click(
            reset_cb,
            outputs=[
                session, douyin_url, editor, speaker_table,
                reference_vanson, reference_linh, reference_text_vanson, reference_text_linh,
                preview_video, tts_sample, final_video, tts_engine_status, status, logs,
                preview_button, final_button, actions,
            ],
        )

    return app
