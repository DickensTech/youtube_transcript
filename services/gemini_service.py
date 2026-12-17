"""Gemini API integration for model discovery, note generation, and grounded Q&A."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

DEFAULT_MODEL = "gemini-3.1-flash-lite"

SUPPORTED_MODELS = (
    "gemini-3.1-flash-lite",
    "gemini-3.1-pro-preview",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
)

_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

NOTE_FORMATS: dict[str, str] = {
    "Concise Summary": (
        "Write a crisp, high-signal summary of roughly 180 to 250 words. "
        "Open with a 2-sentence overview of the speaker's main thesis, followed by "
        "3 to 5 bulleted key points. Avoid filler or generic intro phrases."
    ),
    "Structured Notes": (
        "Organize the content into clean study notes using Markdown headings: "
        "1) Overview (2-3 sentences), 2) Core Topics & Arguments (grouped logically with bullet points), "
        "3) Key Terms or Frameworks (only if introduced in the video), and "
        "4) Main Takeaways."
    ),
    "Actionable Takeaways": (
        "Extract practical, concrete takeaways from the video. "
        "Organize into: 1) Core Principle, 2) Key Recommendations (numbered, specific, and actionable), "
        "and 3) Caveats or Context mentioned by the speaker."
    ),
    "Key Moments & Quotes": (
        "Create a chronological breakdown of the video using the [MM:SS] timestamps from the transcript. "
        "Highlight major topic transitions, key claims, and notable phrasing. "
        "Format each item as `- **[MM:SS]** — concise description`."
    ),
}

DETAIL_GUIDANCE: dict[str, str] = {
    "Brief": "Keep the output tight and scannable. Prioritize brevity over exhaustiveness.",
    "Standard": "Balance clarity and completeness so a reader grasps all major points without bloat.",
    "Detailed": "Provide thorough coverage of arguments, examples, nuances, and supporting details.",
}

OUTPUT_LANGUAGES = (
    "English",
    "Match Transcript",
    "Spanish",
    "French",
    "German",
    "Portuguese",
    "Arabic",
    "Hindi",
    "Japanese",
)

# Guardrail for extraordinarily long transcripts.
_MAX_TRANSCRIPT_CHARS = 350_000


class GeminiServiceError(Exception):
    """User-facing error raised when Gemini generation or model discovery fails."""


@dataclass(frozen=True)
class NoteRequest:
    """Parameters controlling how transcript notes are generated."""

    transcript_text: str
    timestamped_text: str
    video_title: str = ""
    note_format: str = "Structured Notes"
    detail_level: str = "Standard"
    output_language: str = "English"
    custom_instruction: str = ""
    model_name: str = DEFAULT_MODEL


def build_notes_prompt(request: NoteRequest) -> str:
    """Assemble a clean, deterministic prompt for note generation."""
    format_instruction = NOTE_FORMATS.get(
        request.note_format, NOTE_FORMATS["Structured Notes"]
    )
    detail_instruction = DETAIL_GUIDANCE.get(
        request.detail_level, DETAIL_GUIDANCE["Standard"]
    )

    use_timestamps = request.note_format == "Key Moments & Quotes"
    source_text = request.timestamped_text if use_timestamps else request.transcript_text
    if len(source_text) > _MAX_TRANSCRIPT_CHARS:
        source_text = source_text[:_MAX_TRANSCRIPT_CHARS] + "\n\n[Transcript truncated for length.]"

    language_line = (
        "Write the response in the same language as the transcript."
        if request.output_language == "Match Transcript"
        else f"Write the response in {request.output_language}."
    )

    title_context = f"Video Title: {request.video_title}\n" if request.video_title else ""
    custom_block = (
        f"\nAdditional user instruction:\n{request.custom_instruction.strip()}\n"
        if request.custom_instruction and request.custom_instruction.strip()
        else ""
    )

    return (
        "You are an expert editor turning raw spoken video transcripts into clean, accurate, "
        "well-structured written notes.\n\n"
        "Strict rules:\n"
        "- Base every claim strictly on the provided transcript. Do not invent facts or outside context.\n"
        "- Ignore transcript filler words, stutters, and sponsorship/subscribe fluff unless central to the topic.\n"
        "- Use clean Markdown (headings, concise bullets, bold lead-ins where helpful).\n"
        f"- {language_line}\n\n"
        f"Format requirement:\n{format_instruction}\n\n"
        f"Depth requirement:\n{detail_instruction}\n"
        f"{custom_block}\n"
        f"{title_context}"
        "Transcript:\n"
        f"{source_text}"
    )


def build_qa_prompt(
    question: str,
    timestamped_text: str,
    video_title: str = "",
    history: Sequence[tuple[str, str]] = (),
) -> str:
    """Assemble a grounded Q&A prompt referencing the timestamped transcript."""
    bounded_transcript = timestamped_text
    if len(bounded_transcript) > _MAX_TRANSCRIPT_CHARS:
        bounded_transcript = (
            bounded_transcript[:_MAX_TRANSCRIPT_CHARS] + "\n\n[Transcript truncated for length.]"
        )

    history_block = ""
    if history:
        recent = history[-6:]
        formatted_turns = "\n".join(
            f"User: {q}\nAssistant: {a}" for q, a in recent
        )
        history_block = f"\nRecent conversation:\n{formatted_turns}\n"

    title_context = f"Video Title: {video_title}\n" if video_title else ""

    return (
        "Answer the user's question using ONLY the video transcript below. "
        "Cite relevant [MM:SS] timestamps inline when pointing to specific moments. "
        "If the transcript does not contain enough information to answer, say so clearly.\n\n"
        f"{title_context}"
        f"Transcript:\n{bounded_transcript}\n"
        f"{history_block}\n"
        f"Current question: {question.strip()}"
    )


def _normalize_model_id(raw_name: str) -> str:
    name = (raw_name or "").strip()
    if name.startswith("models/"):
        return name[len("models/"):]
    return name


def _parse_http_error(exc: HTTPError) -> tuple[int, str]:
    status = exc.code
    raw_body = ""
    try:
        raw_body = exc.read().decode("utf-8", errors="replace")
        payload = json.loads(raw_body)
        err = payload.get("error", {})
        message = str(err.get("message") or raw_body or exc.reason)
        return status, message
    except Exception:
        return status, raw_body or str(exc.reason or exc)


def _format_api_error(status: int, detail: str, model_name: str) -> GeminiServiceError:
    lowered = detail.lower()
    if status in (401, 403) or "api key not valid" in lowered or "permission" in lowered:
        return GeminiServiceError(
            f"API key rejected ({detail}). Check GOOGLE_API_KEY and ensure the Generative Language API is enabled."
        )
    if status == 404 or "not found" in lowered:
        return GeminiServiceError(
            f"Model `{model_name}` was not found or is not enabled for your key ({detail}). "
            "Try selecting another model from the dropdown."
        )
    if status == 429 or "quota" in lowered or "resource_exhausted" in lowered:
        return GeminiServiceError(
            f"Rate limit or quota exceeded for `{model_name}` ({detail}). "
            "Wait a moment or try a lighter model like `gemini-3.1-flash-lite`."
        )
    return GeminiServiceError(f"Gemini API error ({status}): {detail}")


def _extract_text_from_response(payload: dict) -> str:
    candidates = payload.get("candidates") or []
    if not candidates:
        feedback = payload.get("promptFeedback") or {}
        block_reason = feedback.get("blockReason")
        if block_reason:
            raise GeminiServiceError(
                f"Gemini blocked the prompt ({block_reason})."
            )
        raise GeminiServiceError("Gemini returned no candidates.")

    first = candidates[0]
    parts = (first.get("content") or {}).get("parts") or []
    # Skip model thinking parts so only the final response text is returned.
    visible_chunks = [
        str(part["text"])
        for part in parts
        if isinstance(part, dict) and part.get("text") and not part.get("thought")
    ]
    joined = "".join(visible_chunks).strip()
    if joined:
        return joined

    finish_reason = first.get("finishReason")
    if finish_reason and finish_reason != "STOP":
        raise GeminiServiceError(
            f"Gemini finished without output (reason: {finish_reason})."
        )
    raise GeminiServiceError("Gemini returned an empty response.")


def _sort_models(model_ids: Sequence[str]) -> list[str]:
    """Order discovered models with Gemini 3.1 and curated models first."""
    priority = {model: idx for idx, model in enumerate(SUPPORTED_MODELS)}
    unique = list(dict.fromkeys(model_ids))

    def _key(model_id: str) -> tuple[int, int, str]:
        if model_id in priority:
            return (0, priority[model_id], model_id)
        if model_id.startswith("gemini-3.1"):
            return (1, 0, model_id)
        if model_id.startswith("gemini-4"):
            return (2, 0, model_id)
        if model_id.startswith("gemini-3"):
            return (3, 0, model_id)
        return (4, 0, model_id)

    return sorted(unique, key=_key)


def list_available_models(api_key: str, timeout: float = 8.0) -> tuple[list[str], str | None]:
    """Query Gemini API for models supporting generateContent for this API key."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        return [], "No API key configured."

    discovered: list[str] = []
    page_token: str | None = None

    try:
        for _ in range(5):
            query = {"pageSize": "100"}
            if page_token:
                query["pageToken"] = page_token
            url = f"{_GEMINI_API_BASE}/models?{urlencode(query)}"
            req = Request(
                url,
                headers={"x-goog-api-key": clean_key},
                method="GET",
            )
            with urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))

            for item in payload.get("models") or []:
                methods = item.get("supportedGenerationMethods") or []
                if "generateContent" not in methods:
                    continue
                model_id = _normalize_model_id(str(item.get("name", "")))
                if not model_id or "embedding" in model_id or "imagen" in model_id:
                    continue
                discovered.append(model_id)

            page_token = payload.get("nextPageToken")
            if not page_token:
                break

        return _sort_models(discovered), None
    except HTTPError as exc:
        status, detail = _parse_http_error(exc)
        return [], str(_format_api_error(status, detail, ""))
    except (URLError, TimeoutError, ValueError, OSError) as exc:
        return [], f"Could not reach Gemini API to list models: {exc}"


def _invoke_gemini(prompt: str, model_name: str, api_key: str, timeout: float = 90.0) -> str:
    """Call Gemini REST generateContent directly so all current & preview models work cleanly."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise GeminiServiceError(
            "Missing GOOGLE_API_KEY. Add it to your .env file or enter it in Model & transcript options."
        )

    clean_model = _normalize_model_id(model_name) or DEFAULT_MODEL
    endpoint = f"{_GEMINI_API_BASE}/models/{quote(clean_model, safe='')}:generateContent"
    body = json.dumps(
        {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}],
                }
            ]
        }
    ).encode("utf-8")

    req = Request(
        endpoint,
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": clean_key,
        },
        method="POST",
    )

    try:
        with urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return _extract_text_from_response(payload)
    except HTTPError as exc:
        status, detail = _parse_http_error(exc)
        raise _format_api_error(status, detail, clean_model) from exc
    except (URLError, TimeoutError, ValueError, OSError) as exc:
        raise GeminiServiceError(f"Network or response error calling Gemini: {exc}") from exc


def generate_notes(request: NoteRequest, api_key: str) -> str:
    """Generate structured notes for a video transcript."""
    prompt = build_notes_prompt(request)
    return _invoke_gemini(prompt, request.model_name, api_key)


def answer_transcript_question(
    question: str,
    timestamped_text: str,
    api_key: str,
    video_title: str = "",
    history: Sequence[tuple[str, str]] = (),
    model_name: str = DEFAULT_MODEL,
) -> str:
    """Answer a follow-up question grounded in the video transcript."""
    if not (question or "").strip():
        raise GeminiServiceError("Please enter a question to ask about the video.")
    prompt = build_qa_prompt(
        question=question,
        timestamped_text=timestamped_text,
        video_title=video_title,
        history=history,
    )
    return _invoke_gemini(prompt, model_name, api_key)
