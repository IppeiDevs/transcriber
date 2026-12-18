import tempfile
import unittest
from pathlib import Path

from app.config import apply_env_file
from app.generate import call_summary_prompt, response_text
from app.main import _wants_summary
from app.media import (
    AudioInputError,
    filename_from_url,
    ip_is_blocked,
    suffix_for_audio,
    validate_audio_url,
)
from app.summary_text import (
    empty_recording_summary,
    normalize_summary,
    parse_summary_text,
    summary_user_message,
)
from app.transcript import (
    clip_transcript,
    duration_seconds,
    normalize_transcript_format,
    render_paragraphs,
    render_transcript,
    segments_from_result,
    speaker_order,
)


class TranscriptTests(unittest.TestCase):
    def test_segments_default_missing_speaker_and_strip_text(self):
        segments = segments_from_result(
            {
                "segments": [
                    {"start": 0, "end": 1.2394, "text": " Hello "},
                    {"start": "bad", "end": 2, "text": "skip"},
                    "nope",
                ]
            }
        )

        self.assertEqual(
            segments,
            [
                {
                    "start": 0.0,
                    "end": 1.239,
                    "text": "Hello",
                    "speaker": "UNKNOWN",
                }
            ],
        )

    def test_render_skips_blank_lines_and_keeps_first_speaker(self):
        segments = [
            {"start": 0, "end": 1, "text": "Hi", "speaker": "SPEAKER_01"},
            {"start": 1, "end": 2, "text": "   ", "speaker": "SPEAKER_00"},
            {"start": 2, "end": 3.5, "text": "I need a quote", "speaker": "SPEAKER_00"},
        ]

        self.assertEqual(
            render_transcript(segments),
            "SPEAKER_01: Hi\nSPEAKER_00: I need a quote",
        )
        self.assertEqual(speaker_order(segments), ["SPEAKER_01", "SPEAKER_00"])
        self.assertEqual(duration_seconds(segments), 3.5)
        self.assertEqual(duration_seconds([]), 0.0)

    def test_paragraphs_join_a_speaker_turn_and_split_when_the_speaker_changes(self):
        segments = [
            {"text": "Hello.", "speaker": "SPEAKER_01"},
            {"text": "I need a quote.", "speaker": "SPEAKER_01"},
            {"text": "   ", "speaker": "SPEAKER_00"},
            {"text": "We can come at 9.", "speaker": "SPEAKER_00"},
            {"text": "Thank you.", "speaker": "SPEAKER_01"},
        ]

        self.assertEqual(
            render_paragraphs(segments),
            "SPEAKER_01: Hello. I need a quote.\n"
            "SPEAKER_00: We can come at 9.\n"
            "SPEAKER_01: Thank you.",
        )

    def test_format_defaults_to_segments(self):
        self.assertEqual(normalize_transcript_format(None), "segments")
        self.assertEqual(normalize_transcript_format("  "), "segments")
        self.assertEqual(normalize_transcript_format("Paragraphs"), "paragraph")
        with self.assertRaises(ValueError):
            normalize_transcript_format("json")

    def test_clip_keeps_the_start_and_the_end(self):
        text = "START" + ("x" * 100) + "END"
        clipped = clip_transcript(text, 80)

        self.assertTrue(clipped.startswith("START"))
        self.assertTrue(clipped.endswith("END"))
        self.assertIn("middle of the call omitted", clipped)
        self.assertLessEqual(len(clipped), 80)
        self.assertEqual(clip_transcript("short call", 80), "short call")


class SummaryTests(unittest.TestCase):
    def test_parse_fenced_json_and_drop_unknown_outcome(self):
        raw = """```json
        {"overview": " Caller asked about a leak. ", "key_points": ["Kitchen leak", 3], "action_items": [], "outcome": "signed", "sentiment": "Positive"}
        ```"""

        summary = parse_summary_text(raw)

        self.assertEqual(summary["overview"], "Caller asked about a leak.")
        self.assertEqual(summary["key_points"], ["Kitchen leak"])
        self.assertEqual(summary["outcome"], "unknown")
        self.assertEqual(summary["sentiment"], "positive")

    def test_normalize_rejects_a_missing_overview(self):
        with self.assertRaises(ValueError):
            normalize_summary({"key_points": []})

    def test_empty_recording_and_context_message(self):
        self.assertIn("No speech", empty_recording_summary()["overview"])
        message = summary_user_message("SPEAKER_00: Hello", "Roofing co", 1000)
        self.assertIn("Roofing co", message)
        self.assertIn("SPEAKER_00: Hello", message)


class SummarizeToggleTests(unittest.TestCase):
    def test_summarize_defaults_on_and_false_turns_it_off(self):
        self.assertTrue(_wants_summary(None))
        self.assertTrue(_wants_summary("  "))
        self.assertTrue(_wants_summary("true"))
        self.assertTrue(_wants_summary("TRUE"))
        self.assertFalse(_wants_summary("false"))
        self.assertFalse(_wants_summary("False"))
        self.assertFalse(_wants_summary("0"))
        self.assertFalse(_wants_summary("no"))
        self.assertFalse(_wants_summary("off"))


class GenerateTests(unittest.TestCase):
    def test_response_text_keeps_the_answer_only(self):
        text = response_text(
            {
                "model": "qwen3:4b",
                "response": " Caller asked for a quote. ",
                "thinking": "Reason about the call at length.",
                "context": [1, 2, 3],
                "done": True,
            }
        )

        self.assertEqual(text, "Caller asked for a quote.")

    def test_response_text_drops_a_think_tag_left_in_the_answer(self):
        text = response_text(
            {"response": "<think>hidden notes</think>\nThe caller booked a visit."}
        )

        self.assertEqual(text, "The caller booked a visit.")
        leaked = response_text(
            {"response": 'Reasoning about the call.\n</think>\n\nHello!'}
        )
        self.assertEqual(leaked, "Hello!")

    def test_response_text_rejects_an_empty_answer(self):
        with self.assertRaises(RuntimeError):
            response_text({"response": "  ", "thinking": "only reasoning"})

    def test_prompt_includes_the_transcript_and_context(self):
        prompt = call_summary_prompt("SPEAKER_00: Hello", "Roofing co", 1000)

        self.assertIn("Roofing co", prompt)
        self.assertIn("SPEAKER_00: Hello", prompt)
        self.assertIn("Do not invent", prompt)


class MediaTests(unittest.TestCase):
    def test_blocks_local_and_private_targets(self):
        import ipaddress

        self.assertTrue(ip_is_blocked(ipaddress.ip_address("127.0.0.1")))
        self.assertTrue(ip_is_blocked(ipaddress.ip_address("10.1.1.1")))
        self.assertTrue(ip_is_blocked(ipaddress.ip_address("169.254.169.254")))
        self.assertFalse(ip_is_blocked(ipaddress.ip_address("8.8.8.8")))

        with self.assertRaises(AudioInputError):
            validate_audio_url("file:///C:/secret.wav", resolve=False)
        with self.assertRaises(AudioInputError):
            validate_audio_url("http://127.0.0.1/call.wav")
        with self.assertRaises(AudioInputError):
            validate_audio_url("https://user:secret@example.com/call.wav", resolve=False)
        with self.assertRaises(AudioInputError):
            validate_audio_url("http://localhost/call.wav", resolve=False)

        self.assertEqual(
            validate_audio_url("https://cdn.example.com/call.mp3", resolve=False),
            "https://cdn.example.com/call.mp3",
        )

    def test_names_and_suffixes(self):
        self.assertEqual(
            filename_from_url("https://cdn.example.com/recordings/call.mp3?sig=1"),
            "call.mp3",
        )
        self.assertEqual(filename_from_url("https://cdn.example.com/recordings/"), "recording.wav")
        self.assertEqual(suffix_for_audio("call.bin", "audio/mpeg; charset=binary"), ".mp3")
        self.assertEqual(suffix_for_audio("call.ogg", None), ".ogg")
        self.assertEqual(suffix_for_audio("RE123", None), ".wav")


class EnvFileTests(unittest.TestCase):
    def test_apply_env_file_does_not_override_existing_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text(
                '\n'.join(
                    [
                        "# comment",
                        "export HF_TOKEN=\"abc\"",
                        "API_KEY='local-secret'",
                        "BATCH_SIZE=8",
                        "NOT_A_PAIR",
                    ]
                ),
                encoding="utf-8",
            )
            environ = {"BATCH_SIZE": "4"}

            apply_env_file(path, environ)

        self.assertEqual(environ["HF_TOKEN"], "abc")
        self.assertEqual(environ["API_KEY"], "local-secret")
        self.assertEqual(environ["BATCH_SIZE"], "4")
        self.assertNotIn("NOT_A_PAIR", environ)


if __name__ == "__main__":
    unittest.main()
