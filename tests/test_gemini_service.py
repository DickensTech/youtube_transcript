"""Tests for Gemini prompt construction and error handling."""

import unittest

from services.gemini_service import (
    SUPPORTED_MODELS,
    GeminiServiceError,
    NoteRequest,
    _extract_text_from_response,
    _sort_models,
    answer_transcript_question,
    build_notes_prompt,
    build_qa_prompt,
)


class GeminiPromptTests(unittest.TestCase):
    def test_build_notes_prompt_uses_timestamped_text_for_key_moments(self) -> None:
        req = NoteRequest(
            transcript_text="Plain transcript text",
            timestamped_text="[00:12] Timestamped transcript text",
            video_title="Sample Talk",
            note_format="Key Moments & Quotes",
            detail_level="Brief",
            output_language="English",
        )
        prompt = build_notes_prompt(req)
        self.assertIn("[00:12] Timestamped transcript text", prompt)
        self.assertIn("Video Title: Sample Talk", prompt)
        self.assertIn("Write the response in English.", prompt)

    def test_build_notes_prompt_includes_custom_instruction(self) -> None:
        req = NoteRequest(
            transcript_text="Plain transcript text",
            timestamped_text="[00:00] Plain transcript text",
            custom_instruction="Focus on tradeoffs.",
        )
        prompt = build_notes_prompt(req)
        self.assertIn("Focus on tradeoffs.", prompt)

    def test_build_qa_prompt_includes_recent_history(self) -> None:
        prompt = build_qa_prompt(
            question="What happened next?",
            timestamped_text="[00:10] Step one.\n[00:20] Step two.",
            video_title="Demo",
            history=[("What is step one?", "Step one at [00:10].")],
        )
        self.assertIn("User: What is step one?", prompt)
        self.assertIn("Current question: What happened next?", prompt)

    def test_empty_question_raises_service_error(self) -> None:
        with self.assertRaises(GeminiServiceError):
            answer_transcript_question(
                question="   ",
                timestamped_text="[00:00] Hello",
                api_key="fake-key",
            )

    def test_supported_models_include_gemini_3_1(self) -> None:
        self.assertIn("gemini-3.1-flash-lite", SUPPORTED_MODELS)
        self.assertIn("gemini-3.1-pro-preview", SUPPORTED_MODELS)

    def test_extract_text_skips_thinking_parts(self) -> None:
        payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "internal reasoning", "thought": True},
                            {"text": "Final answer."},
                        ]
                    },
                    "finishReason": "STOP",
                }
            ]
        }
        self.assertEqual(_extract_text_from_response(payload), "Final answer.")

    def test_sort_models_prioritizes_gemini_3_1(self) -> None:
        ordered = _sort_models(["gemini-2.5-pro", "gemini-3.1-pro-preview", "gemini-3.1-flash-lite"])
        self.assertEqual(ordered[0], "gemini-3.1-flash-lite")
        self.assertEqual(ordered[1], "gemini-3.1-pro-preview")


if __name__ == "__main__":
    unittest.main()
