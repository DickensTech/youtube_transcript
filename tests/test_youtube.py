"""Tests for YouTube URL parsing, timestamp formatting, and transcript normalization."""

import unittest

from services.youtube import (
    _normalize_raw_entries,
    extract_video_id,
    format_duration_label,
    format_timestamp,
)


class ExtractVideoIdTests(unittest.TestCase):
    def test_standard_watch_url(self) -> None:
        self.assertEqual(
            extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ"),
            "dQw4w9WgXcQ",
        )

    def test_watch_url_with_timestamp_and_playlist(self) -> None:
        self.assertEqual(
            extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PL123&t=42s"),
            "dQw4w9WgXcQ",
        )

    def test_short_youtu_be_url(self) -> None:
        self.assertEqual(
            extract_video_id("https://youtu.be/dQw4w9WgXcQ?si=share123"),
            "dQw4w9WgXcQ",
        )

    def test_shorts_live_and_embed_urls(self) -> None:
        self.assertEqual(
            extract_video_id("https://www.youtube.com/shorts/dQw4w9WgXcQ"),
            "dQw4w9WgXcQ",
        )
        self.assertEqual(
            extract_video_id("https://youtube.com/live/dQw4w9WgXcQ?feature=share"),
            "dQw4w9WgXcQ",
        )
        self.assertEqual(
            extract_video_id("https://www.youtube.com/embed/dQw4w9WgXcQ"),
            "dQw4w9WgXcQ",
        )

    def test_raw_video_id(self) -> None:
        self.assertEqual(extract_video_id("dQw4w9WgXcQ"), "dQw4w9WgXcQ")

    def test_invalid_urls_raise_value_error(self) -> None:
        for bad in ("", "https://example.com/watch?v=dQw4w9WgXcQ", "not-a-video-id"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    extract_video_id(bad)


class FormattingAndNormalizationTests(unittest.TestCase):
    def test_format_timestamp(self) -> None:
        self.assertEqual(format_timestamp(0), "00:00")
        self.assertEqual(format_timestamp(65), "01:05")
        self.assertEqual(format_timestamp(3661), "1:01:01")

    def test_format_duration_label(self) -> None:
        self.assertEqual(format_duration_label(45), "45s")
        self.assertEqual(format_duration_label(125), "2m 5s")
        self.assertEqual(format_duration_label(3720), "1h 2m")

    def test_normalize_dict_entries(self) -> None:
        raw = [
            {"text": " Hello \n world ", "start": 1.2, "duration": 2.0},
            {"text": "   ", "start": 3.5, "duration": 1.0},
            {"text": "Second line", "start": 5.0, "duration": 1.5},
        ]
        segments = _normalize_raw_entries(raw)
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0].text, "Hello world")
        self.assertEqual(segments[0].timestamp_label, "00:01")
        self.assertEqual(segments[1].text, "Second line")


if __name__ == "__main__":
    unittest.main()
