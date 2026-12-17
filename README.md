# Transcript Notes

A clean Streamlit application for turning YouTube video transcripts into structured notes, searchable timestamped transcripts, and grounded Q&A using Google Gemini.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Configure your Gemini API key by copying `.env.example` to `.env`:
   ```bash
   GOOGLE_API_KEY=your_gemini_api_key_here
   ```
   (You can also paste a session-only key inside **Model & transcript options** in the UI.)
3. Run the application:
   ```bash
   streamlit run app.py
   ```

## Project Structure

- `app.py` — Streamlit UI entrypoint and workspace state management
- `services/youtube.py` — YouTube URL parsing, oEmbed video preview lookup, and transcript normalization
- `services/gemini_service.py` — Gemini prompt assembly, note generation, and transcript-grounded Q&A
- `ui/styles.py` — Editorial theme styling and HTML presentation components
- `.streamlit/config.toml` — Light editorial Streamlit theme configuration
- `tests/` — Unit tests for URL parsing, formatting, and prompt construction

## Running Tests

```bash
python -m unittest discover -s tests
```
