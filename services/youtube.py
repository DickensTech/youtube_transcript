"""YouTube URL parsing, video metadata lookup, and transcript extraction."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, urlparse
from urllib.request import Request, urlopen

from youtube_transcript_api import YouTubeTranscriptApi

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}


class TranscriptServiceError(Exception):
    """User-facing error raised when a YouTube video or transcript cannot be loaded."""


@dataclass(frozen=True)
class VideoMetadata:
    """Basic metadata for previewing a YouTube video."""

    video_id: str
    title: str
    channel: str
    thumbnail_url: str
    watch_url: str


@dataclass(frozen=True)
class TranscriptSegment:
    """Single normalized caption segment."""

    text: str
    start: float
    duration: float

    @property
    def timestamp_label(self) -> str:
        return format_timestamp(self.start)


@dataclass(frozen=True)
class TranscriptResult:
    """Fetched and formatted transcript payload."""

    video_id: str
    segments: tuple[TranscriptSegment, ...]
    plain_text: str
    timestamped_text: str
    language: str
    language_code: str
    is_generated: bool
    duration_seconds: float
    word_count: int


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS or HH:MM:SS."""
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_duration_label(seconds: float) -> str:
    """Format total video duration in a human-readable way."""
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}h {minutes}m"
    if minutes > 0:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def extract_video_id(url_or_id: str) -> str:
    """Extract and validate an 11-character YouTube video ID from a URL or raw ID."""
    raw = (url_or_id or "").strip()
    if not raw:
        raise ValueError("Please enter a YouTube video URL or video ID.")

    if _VIDEO_ID_RE.match(raw):
        return raw

    candidate = raw if "://" in raw else f"https://{raw}"
    parsed = urlparse(candidate)
    host = parsed.netloc.lower().split(":")[0]
    path_parts = [part for part in parsed.path.split("/") if part]

    video_id: str | None = None

    if host in {"youtu.be", "www.youtu.be"}:
        if path_parts:
            video_id = path_parts[0]
    elif host in _YOUTUBE_HOSTS:
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [None])[0]
        elif path_parts and path_parts[0] in {"shorts", "live", "embed", "v", "e"}:
            if len(path_parts) >= 2:
                video_id = path_parts[1]
        elif "v" in parse_qs(parsed.query):
            video_id = parse_qs(parsed.query).get("v", [None])[0]

    if video_id and _VIDEO_ID_RE.match(video_id):
        return video_id

    raise ValueError(
        "That doesn't look like a valid YouTube link. "
        "Paste a standard watch, youtu.be, shorts, or live URL (or an 11-character video ID)."
    )


def fetch_video_metadata(video_id: str, timeout: float = 4.0) -> VideoMetadata:
    """Fetch public video title and channel via YouTube oEmbed, with a safe fallback."""
    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    thumbnail_url = f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"
    oembed_url = f"https://www.youtube.com/oembed?url={quote(watch_url, safe='')}&format=json"

    try:
        req = Request(oembed_url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return VideoMetadata(
            video_id=video_id,
            title=str(payload.get("title") or f"YouTube Video ({video_id})"),
            channel=str(payload.get("author_name") or "YouTube"),
            thumbnail_url=str(payload.get("thumbnail_url") or thumbnail_url),
            watch_url=watch_url,
        )
    except (HTTPError, URLError, TimeoutError, ValueError, OSError):
        return VideoMetadata(
            video_id=video_id,
            title=f"Video ID: {video_id}",
            channel="YouTube",
            thumbnail_url=thumbnail_url,
            watch_url=watch_url,
        )


def _clean_caption_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _normalize_raw_entries(entries: Any) -> tuple[TranscriptSegment, ...]:
    """Normalize transcript snippets from either dict entries (v0.x) or snippet objects (v1.x+)."""
    if hasattr(entries, "to_raw_data"):
        entries = entries.to_raw_data()

    segments: list[TranscriptSegment] = []
    for entry in entries:
        if isinstance(entry, dict):
            raw_text = str(entry.get("text", ""))
            start = float(entry.get("start", 0.0))
            duration = float(entry.get("duration", 0.0))
        else:
            raw_text = str(getattr(entry, "text", ""))
            start = float(getattr(entry, "start", 0.0))
            duration = float(getattr(entry, "duration", 0.0))

        cleaned = _clean_caption_text(raw_text)
        if cleaned:
            segments.append(TranscriptSegment(text=cleaned, start=start, duration=duration))

    return tuple(segments)


def _select_transcript_from_list(transcript_list: Any, preferred_languages: list[str]) -> Any:
    """Pick the best available transcript object from a TranscriptList."""
    # 1. Try preferred languages (prefers manually created captions over auto-generated).
    if preferred_languages:
        try:
            return transcript_list.find_transcript(preferred_languages)
        except Exception:
            pass

    # 2. Fall back to English variants if not already checked.
    english_codes = [c for c in ("en", "en-US", "en-GB") if c not in preferred_languages]
    if english_codes:
        try:
            return transcript_list.find_transcript(english_codes)
        except Exception:
            pass

    # 3. Fall back to any available transcript (preferring manual over generated).
    available = list(transcript_list)
    if not available:
        raise TranscriptServiceError("No transcripts are available for this video.")

    manual = [t for t in available if not getattr(t, "is_generated", False)]
    return manual[0] if manual else available[0]


def _fetch_transcript_raw(video_id: str, preferred_languages: list[str]) -> tuple[Any, str, str, bool]:
    """Support both youtube-transcript-api >=1.0 (instance .list/.fetch) and <1.0 (class methods)."""
    # Detect v1.x+ instance API vs v0.x classmethod API.
    if hasattr(YouTubeTranscriptApi, "list_transcripts"):
        transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
        chosen = _select_transcript_from_list(transcript_list, preferred_languages)
        entries = chosen.fetch()
    else:
        api = YouTubeTranscriptApi()
        transcript_list = api.list(video_id)
        chosen = _select_transcript_from_list(transcript_list, preferred_languages)
        entries = chosen.fetch()

    language = str(getattr(chosen, "language", "Unknown"))
    language_code = str(getattr(chosen, "language_code", ""))
    is_generated = bool(getattr(chosen, "is_generated", False))
    return entries, language, language_code, is_generated


def _map_transcript_exception(exc: Exception) -> TranscriptServiceError:
    name = type(exc).__name__
    if "TranscriptsDisabled" in name:
        return TranscriptServiceError(
            "Captions are disabled for this video by the creator."
        )
    if "NoTranscriptFound" in name or "NoTranscriptAvailable" in name:
        return TranscriptServiceError(
            "No captions or transcript could be found for this video."
        )
    if "VideoUnavailable" in name or "VideoUnplayable" in name:
        return TranscriptServiceError(
            "This video is unavailable, private, or cannot be accessed."
        )
    if "InvalidVideoId" in name:
        return TranscriptServiceError("The YouTube video ID appears to be invalid.")
    if "RequestBlocked" in name or "IpBlocked" in name or "TooManyRequests" in name:
        return TranscriptServiceError(
            "YouTube temporarily rate-limited transcript requests from this network. Please try again shortly."
        )
    return TranscriptServiceError(f"Could not retrieve transcript: {exc}")


def fetch_transcript(url_or_id: str, preferred_language: str = "auto") -> TranscriptResult:
    """Fetch and normalize the transcript for a YouTube video."""
    try:
        video_id = extract_video_id(url_or_id)
    except ValueError as exc:
        raise TranscriptServiceError(str(exc)) from exc

    lang = (preferred_language or "auto").strip()
    preferred = [] if lang.lower() == "auto" else [lang]

    try:
        entries, language, language_code, is_generated = _fetch_transcript_raw(video_id, preferred)
    except TranscriptServiceError:
        raise
    except Exception as exc:
        raise _map_transcript_exception(exc) from exc

    segments = _normalize_raw_entries(entries)
    if not segments:
        raise TranscriptServiceError("The transcript for this video is empty.")

    plain_text = " ".join(seg.text for seg in segments)
    timestamped_text = "\n".join(f"[{seg.timestamp_label}] {seg.text}" for seg in segments)
    last_seg = segments[-1]
    duration_seconds = last_seg.start + last_seg.duration
    word_count = len(plain_text.split())

    return TranscriptResult(
        video_id=video_id,
        segments=segments,
        plain_text=plain_text,
        timestamped_text=timestamped_text,
        language=language,
        language_code=language_code,
        is_generated=is_generated,
        duration_seconds=duration_seconds,
        word_count=word_count,
    )
