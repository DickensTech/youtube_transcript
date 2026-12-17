"""Transcript Notes — Streamlit frontend for YouTube transcript synthesis and Q&A."""

from __future__ import annotations

import os
import re

from dotenv import load_dotenv
import streamlit as st

from services.gemini_service import (
    DEFAULT_MODEL,
    DETAIL_GUIDANCE,
    NOTE_FORMATS,
    OUTPUT_LANGUAGES,
    SUPPORTED_MODELS,
    GeminiServiceError,
    NoteRequest,
    answer_transcript_question,
    generate_notes,
    list_available_models,
)
from services.youtube import (
    TranscriptResult,
    TranscriptServiceError,
    VideoMetadata,
    extract_video_id,
    fetch_transcript,
    fetch_video_metadata,
)
from ui.styles import (
    inject_styles,
    render_empty_state,
    render_header,
    render_metadata_strip,
    render_transcript_rows,
    render_video_preview,
)

load_dotenv()

st.set_page_config(
    page_title="Transcript Notes",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_metadata(video_id: str) -> VideoMetadata:
    return fetch_video_metadata(video_id)


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_transcript(video_id: str, preferred_language: str) -> TranscriptResult:
    return fetch_transcript(video_id, preferred_language=preferred_language)


@st.cache_data(ttl=900, show_spinner=False)
def _cached_available_models(api_key: str) -> tuple[list[str], str | None]:
    return list_available_models(api_key)


def _slugify_filename(text: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", (text or "").strip()).strip("-._").lower()
    return cleaned[:60] if cleaned else fallback


def _init_session_state() -> None:
    defaults = {
        "active_result": None,
        "qa_history": [],
        "qa_video_id": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _resolve_api_key(session_override: str) -> str:
    override = (session_override or "").strip()
    if override:
        return override
    return os.getenv("GOOGLE_API_KEY", "").strip()


def _render_notes_tab(result: dict) -> None:
    notes: str = result["notes"]
    meta: VideoMetadata = result["metadata"]
    slug = _slugify_filename(meta.title, meta.video_id)

    st.markdown(notes)
    st.divider()

    dl_col1, dl_col2, _spacer = st.columns([1, 1, 2])
    dl_col1.download_button(
        label="Download Markdown (.md)",
        data=f"# {meta.title}\n\nSource: {meta.watch_url}\n\n{notes}\n",
        file_name=f"{slug}-notes.md",
        mime="text/markdown",
        use_container_width=True,
    )
    dl_col2.download_button(
        label="Download Text (.txt)",
        data=notes,
        file_name=f"{slug}-notes.txt",
        mime="text/plain",
        use_container_width=True,
    )

    with st.expander("Copy raw Markdown"):
        st.code(notes, language="markdown")


def _render_transcript_tab(result: dict) -> None:
    transcript: TranscriptResult = result["transcript"]
    meta: VideoMetadata = result["metadata"]
    slug = _slugify_filename(meta.title, meta.video_id)

    ctrl_col1, ctrl_col2 = st.columns([2.2, 1])
    query = ctrl_col1.text_input(
        "Filter transcript",
        placeholder="Search keywords or timestamp (e.g. 04:15)...",
        label_visibility="collapsed",
        key="transcript_filter",
    )
    ctrl_col2.download_button(
        label="Download Transcript (.txt)",
        data=transcript.timestamped_text,
        file_name=f"{slug}-transcript.txt",
        mime="text/plain",
        use_container_width=True,
    )

    shown = render_transcript_rows(transcript, query=query)
    if query.strip() and shown > 0:
        st.caption(f"Showing {shown} matching caption segments out of {len(transcript.segments)}.")
    else:
        st.caption("Click any timestamp to open that exact moment on YouTube.")


def _render_qa_tab(result: dict, api_key: str, model_name: str) -> None:
    transcript: TranscriptResult = result["transcript"]
    meta: VideoMetadata = result["metadata"]
    history: list[tuple[str, str]] = st.session_state["qa_history"]

    st.caption(
        "Ask follow-up questions about this video. Answers are grounded strictly in the transcript."
    )

    with st.form("qa_form", clear_on_submit=True):
        q_col, btn_col = st.columns([4.2, 1])
        question = q_col.text_input(
            "Question",
            placeholder="e.g. What examples did the speaker give for scaling?",
            label_visibility="collapsed",
        )
        asked = btn_col.form_submit_button("Ask", type="primary", use_container_width=True)

    if asked:
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            with st.spinner("Searching transcript and drafting answer..."):
                try:
                    answer = answer_transcript_question(
                        question=question,
                        timestamped_text=transcript.timestamped_text,
                        api_key=api_key,
                        video_title=meta.title,
                        history=history,
                        model_name=model_name,
                    )
                    history.append((question.strip(), answer))
                    st.session_state["qa_history"] = history
                except GeminiServiceError as exc:
                    st.error(str(exc))

    if history:
        for user_q, assistant_a in history:
            with st.chat_message("user"):
                st.markdown(user_q)
            with st.chat_message("assistant"):
                st.markdown(assistant_a)

        if st.button("Clear conversation", key="clear_qa"):
            st.session_state["qa_history"] = []
            st.rerun()
    else:
        st.info("No questions asked yet. Try asking for specific evidence, definitions, or timestamps.")


def main() -> None:
    _init_session_state()
    inject_styles()

    env_key_present = bool(os.getenv("GOOGLE_API_KEY", "").strip())
    session_key_input = st.session_state.get("session_api_key", "")
    effective_key_preview = _resolve_api_key(session_key_input)
    render_header(has_api_key=bool(effective_key_preview))

    left_col, right_col = st.columns([0.95, 1.55], gap="large")

    with left_col:
        youtube_input = st.text_input(
            "YouTube URL or Video ID",
            placeholder="https://www.youtube.com/watch?v=...",
            help="Supports youtube.com/watch, youtu.be, Shorts, Live links, or an 11-character video ID.",
            key="youtube_url_input",
        )

        parsed_video_id: str | None = None
        preview_meta: VideoMetadata | None = None

        if youtube_input.strip():
            try:
                parsed_video_id = extract_video_id(youtube_input)
                preview_meta = _cached_metadata(parsed_video_id)
                render_video_preview(preview_meta)
            except ValueError as exc:
                st.warning(str(exc))

        note_format = st.selectbox(
            "Output format",
            options=list(NOTE_FORMATS.keys()),
            index=1,
        )

        opt_col1, opt_col2 = st.columns(2)
        detail_level = opt_col1.selectbox(
            "Depth",
            options=list(DETAIL_GUIDANCE.keys()),
            index=1,
        )
        output_language = opt_col2.selectbox(
            "Output language",
            options=OUTPUT_LANGUAGES,
            index=0,
        )

        with st.expander("Model & transcript options", expanded=not env_key_present):
            discovered_models: list[str] = []
            discovery_error: str | None = None
            if effective_key_preview:
                discovered_models, discovery_error = _cached_available_models(effective_key_preview)

            available_list = discovered_models if discovered_models else list(SUPPORTED_MODELS)
            model_choices = available_list + ["Custom..."]
            default_index = (
                model_choices.index(DEFAULT_MODEL)
                if DEFAULT_MODEL in model_choices
                else 0
            )
            selected_model_option = st.selectbox(
                "Gemini model",
                options=model_choices,
                index=default_index,
                help=(
                    "Populated from your Gemini API key when available."
                    if discovered_models
                    else "Curated defaults including Gemini 3.1 models."
                ),
            )
            if discovery_error:
                st.caption(f"Model lookup note: {discovery_error}")
            elif discovered_models:
                st.caption(f"Loaded {len(discovered_models)} active models from your API key.")

            if selected_model_option == "Custom...":
                model_name = st.text_input(
                    "Custom model ID",
                    value=DEFAULT_MODEL,
                    placeholder="e.g. gemini-3.1-pro-preview",
                ).strip() or DEFAULT_MODEL
            else:
                model_name = selected_model_option

            preferred_caption_lang = st.text_input(
                "Preferred caption language code",
                value="auto",
                help="Use 'auto' to pick the best available transcript, or enter a code like 'en', 'es', or 'hi'.",
            )

            custom_instruction = st.text_area(
                "Custom focus (optional)",
                placeholder="e.g. Highlight system architecture decisions and omit intro banter.",
                height=78,
            )

            api_key_override = st.text_input(
                "Gemini API key (session only)",
                type="password",
                placeholder="Paste GOOGLE_API_KEY if not configured in .env",
                key="session_api_key",
            )

        effective_api_key = _resolve_api_key(api_key_override)
        generate_clicked = st.button(
            "Generate Notes",
            type="primary",
            use_container_width=True,
        )

        if generate_clicked:
            if not youtube_input.strip():
                st.error("Paste a YouTube video URL or video ID first.")
            elif not parsed_video_id:
                st.error("Please enter a valid YouTube video URL or 11-character ID.")
            elif not effective_api_key:
                st.error(
                    "Missing Gemini API key. Add GOOGLE_API_KEY to your .env file or enter it under Model & transcript options."
                )
            else:
                with st.spinner("Fetching transcript and generating notes..."):
                    try:
                        transcript = _cached_transcript(parsed_video_id, preferred_caption_lang)
                        meta = preview_meta or _cached_metadata(parsed_video_id)
                        notes_md = generate_notes(
                            NoteRequest(
                                transcript_text=transcript.plain_text,
                                timestamped_text=transcript.timestamped_text,
                                video_title=meta.title,
                                note_format=note_format,
                                detail_level=detail_level,
                                output_language=output_language,
                                custom_instruction=custom_instruction,
                                model_name=model_name,
                            ),
                            api_key=effective_api_key,
                        )

                        if st.session_state["qa_video_id"] != parsed_video_id:
                            st.session_state["qa_history"] = []
                            st.session_state["qa_video_id"] = parsed_video_id

                        st.session_state["active_result"] = {
                            "metadata": meta,
                            "transcript": transcript,
                            "notes": notes_md,
                            "model_name": model_name,
                            "note_format": note_format,
                        }
                    except (TranscriptServiceError, GeminiServiceError) as exc:
                        st.error(str(exc))

    with right_col:
        active = st.session_state["active_result"]
        if not active:
            render_empty_state()
        else:
            render_metadata_strip(
                transcript=active["transcript"],
                model_name=active["model_name"],
                note_format=active["note_format"],
            )
            tab_notes, tab_transcript, tab_qa = st.tabs(
                ["Notes", "Transcript", "Ask Video"]
            )
            with tab_notes:
                _render_notes_tab(active)
            with tab_transcript:
                _render_transcript_tab(active)
            with tab_qa:
                _render_qa_tab(
                    active,
                    api_key=effective_api_key,
                    model_name=model_name,
                )


if __name__ == "__main__":
    main()
