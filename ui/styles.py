"""Restrained editorial CSS and HTML presentation helpers."""

from __future__ import annotations

import html
import streamlit as st

from services.youtube import TranscriptResult, VideoMetadata, format_duration_label

_CUSTOM_CSS = """
<style>
  /* Hide default Streamlit chrome noise while keeping layout responsive */
  #MainMenu { visibility: hidden; }
  footer { visibility: hidden; }
  [data-testid="stDeployButton"] { display: none; }

  .block-container {
    max-width: 1180px;
    padding-top: 2rem;
    padding-bottom: 3rem;
  }

  /* Typography hierarchy */
  .app-header {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 1rem;
    padding-bottom: 1.15rem;
    margin-bottom: 1.5rem;
    border-bottom: 1px solid #E2E8F0;
  }

  .app-title {
    margin: 0;
    font-size: 1.65rem;
    font-weight: 650;
    letter-spacing: -0.025em;
    color: #0F172A;
    line-height: 1.2;
  }

  .app-subtitle {
    margin: 0.3rem 0 0 0;
    font-size: 0.94rem;
    color: #475569;
    line-height: 1.45;
  }

  .status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.3rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 500;
    white-space: nowrap;
    border: 1px solid #E2E8F0;
    background: #FFFFFF;
    color: #334155;
  }

  .status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
  }

  .status-dot-ok { background-color: #16A34A; }
  .status-dot-warn { background-color: #D97706; }

  /* Video preview card */
  .video-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    overflow: hidden;
    margin-top: 0.5rem;
    margin-bottom: 1rem;
  }

  .video-thumb {
    width: 100%;
    aspect-ratio: 16 / 9;
    object-fit: cover;
    display: block;
    background: #F1F5F9;
    border-bottom: 1px solid #E2E8F0;
  }

  .video-card-body {
    padding: 0.85rem 1rem;
  }

  .video-title {
    margin: 0;
    font-size: 0.95rem;
    font-weight: 600;
    color: #0F172A;
    line-height: 1.38;
  }

  .video-meta-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-top: 0.45rem;
    font-size: 0.82rem;
    color: #64748B;
  }

  .video-link {
    color: #2563EB;
    text-decoration: none;
    font-weight: 500;
  }

  .video-link:hover {
    text-decoration: underline;
  }

  /* Output surface and metadata strip */
  .meta-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem 1.25rem;
    padding: 0.7rem 0.95rem;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    margin-bottom: 1rem;
    font-size: 0.82rem;
    color: #475569;
    font-variant-numeric: tabular-nums;
  }

  .meta-item strong {
    color: #0F172A;
    font-weight: 600;
  }

  .notes-surface {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 1.35rem 1.5rem;
    margin-bottom: 0.85rem;
  }

  /* Empty state */
  .empty-state {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 2rem 1.75rem;
  }

  .empty-state h3 {
    margin: 0 0 0.4rem 0;
    font-size: 1.05rem;
    font-weight: 600;
    color: #0F172A;
  }

  .empty-state p {
    margin: 0 0 1.25rem 0;
    font-size: 0.9rem;
    color: #475569;
    line-height: 1.5;
  }

  .step-list {
    display: grid;
    gap: 0.75rem;
    margin: 0;
    padding: 0;
    list-style: none;
  }

  .step-item {
    display: flex;
    align-items: flex-start;
    gap: 0.75rem;
    font-size: 0.88rem;
    color: #334155;
    line-height: 1.45;
  }

  .step-num {
    flex: 0 0 auto;
    width: 22px;
    height: 22px;
    border-radius: 6px;
    background: #EFF6FF;
    color: #1D4ED8;
    font-size: 0.78rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-top: 1px;
  }

  /* Transcript segment list */
  .transcript-container {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    max-height: 520px;
    overflow-y: auto;
    padding: 0.5rem 0.75rem;
  }

  .transcript-row {
    display: flex;
    align-items: baseline;
    gap: 0.85rem;
    padding: 0.45rem 0.4rem;
    border-bottom: 1px solid #F1F5F9;
    font-size: 0.89rem;
    line-height: 1.5;
    color: #1E293B;
  }

  .transcript-row:last-child {
    border-bottom: none;
  }

  .ts-badge {
    flex: 0 0 auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.78rem;
    font-variant-numeric: tabular-nums;
    color: #1D4ED8;
    background: #EFF6FF;
    padding: 0.12rem 0.42rem;
    border-radius: 5px;
    text-decoration: none;
  }

  .ts-badge:hover {
    background: #DBEAFE;
    text-decoration: none;
  }

  /* Tighter, cleaner buttons & inputs */
  .stButton > button[kind="primary"] {
    font-weight: 600;
    border-radius: 8px;
    padding-top: 0.55rem;
    padding-bottom: 0.55rem;
  }

  .stDownloadButton > button {
    border-radius: 8px;
    font-weight: 500;
  }
</style>
"""


def inject_styles() -> None:
    """Apply clean editorial styling to the Streamlit page."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


def render_header(has_api_key: bool) -> None:
    """Render the compact page header with API key status."""
    dot_class = "status-dot-ok" if has_api_key else "status-dot-warn"
    status_text = "Gemini key configured" if has_api_key else "API key needed"
    st.markdown(
        f"""
        <div class="app-header">
          <div>
            <h1 class="app-title">Transcript Notes</h1>
            <p class="app-subtitle">
              Turn YouTube videos into structured notes, searchable transcripts, and grounded answers.
            </p>
          </div>
          <div class="status-pill">
            <span class="status-dot {dot_class}"></span>
            <span>{html.escape(status_text)}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_video_preview(meta: VideoMetadata) -> None:
    """Render a clean 16:9 thumbnail and metadata card for the selected video."""
    title = html.escape(meta.title)
    channel = html.escape(meta.channel)
    thumb = html.escape(meta.thumbnail_url)
    watch_url = html.escape(meta.watch_url)
    st.markdown(
        f"""
        <div class="video-card">
          <img class="video-thumb" src="{thumb}" alt="Video thumbnail" />
          <div class="video-card-body">
            <p class="video-title">{title}</p>
            <div class="video-meta-row">
              <span>{channel}</span>
              <a class="video-link" href="{watch_url}" target="_blank" rel="noopener noreferrer">
                Open on YouTube
              </a>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state() -> None:
    """Render a calm, helpful empty state before notes are generated."""
    st.markdown(
        """
        <div class="empty-state">
          <h3>Ready when you are</h3>
          <p>
            Paste any YouTube video URL on the left to preview the video, extract its captions,
            and generate clean written notes.
          </p>
          <ul class="step-list">
            <li class="step-item">
              <span class="step-num">1</span>
              <span><strong>Paste a link</strong> — supports standard watch URLs, <code>youtu.be</code>, Shorts, and Live streams.</span>
            </li>
            <li class="step-item">
              <span class="step-num">2</span>
              <span><strong>Pick a format</strong> — concise summary, structured study notes, actionable takeaways, or timestamped moments.</span>
            </li>
            <li class="step-item">
              <span class="step-num">3</span>
              <span><strong>Explore &amp; export</strong> — filter the full transcript with clickable timestamps, ask follow-up questions, or download Markdown.</span>
            </li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metadata_strip(transcript: TranscriptResult, model_name: str, note_format: str) -> None:
    """Render compact statistics about the fetched transcript and generated notes."""
    duration = html.escape(format_duration_label(transcript.duration_seconds))
    read_minutes = max(1, round(transcript.word_count / 200))
    caption_kind = "Auto-generated" if transcript.is_generated else "Manual"
    lang_label = html.escape(transcript.language or transcript.language_code or "Unknown")
    model_label = html.escape(model_name)
    format_label = html.escape(note_format)

    st.markdown(
        f"""
        <div class="meta-strip">
          <span class="meta-item"><strong>Duration:</strong> {duration}</span>
          <span class="meta-item"><strong>Transcript:</strong> {transcript.word_count:,} words (~{read_minutes} min read)</span>
          <span class="meta-item"><strong>Captions:</strong> {lang_label} ({caption_kind})</span>
          <span class="meta-item"><strong>Format:</strong> {format_label}</span>
          <span class="meta-item"><strong>Model:</strong> {model_label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_transcript_rows(transcript: TranscriptResult, query: str = "") -> int:
    """Render filterable transcript rows with deep links to each YouTube timestamp."""
    needle = query.strip().lower()
    matching = [
        seg for seg in transcript.segments
        if not needle or needle in seg.text.lower() or needle in seg.timestamp_label
    ]

    if not matching:
        st.info("No transcript segments match that filter.")
        return 0

    rows_html = []
    for seg in matching:
        secs = max(0, int(seg.start))
        jump_url = html.escape(f"https://www.youtube.com/watch?v={transcript.video_id}&t={secs}s")
        ts = html.escape(seg.timestamp_label)
        text = html.escape(seg.text)
        rows_html.append(
            f'<div class="transcript-row">'
            f'<a class="ts-badge" href="{jump_url}" target="_blank" rel="noopener noreferrer">{ts}</a>'
            f"<span>{text}</span>"
            f"</div>"
        )

    st.markdown(
        f'<div class="transcript-container">{"".join(rows_html)}</div>',
        unsafe_allow_html=True,
    )
    return len(matching)
