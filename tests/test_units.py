import tempfile
import unittest
from pathlib import Path

from app.config import apply_env_file, build_mongo_uri
from app.media import (
    AudioInputError,
    filename_from_url,
    ip_is_blocked,
    suffix_for_audio,
    validate_audio_url,
)
from app.transcript import (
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
            environ = {"BATCH_SIZE": "4", "API_KEY": ""}

            apply_env_file(path, environ)

        self.assertEqual(environ["HF_TOKEN"], "abc")
        self.assertEqual(environ["API_KEY"], "local-secret")
        self.assertEqual(environ["BATCH_SIZE"], "4")
        self.assertNotIn("NOT_A_PAIR", environ)

    def test_missing_env_file_leaves_os_values_unchanged(self):
        environ = {"HF_TOKEN": "from-os"}
        apply_env_file(Path("missing.env"), environ)
        self.assertEqual(environ["HF_TOKEN"], "from-os")

    def test_build_mongo_uri_adds_user_password_and_auth_source(self):
        uri = build_mongo_uri(
            "mongodb+srv://transcription.3f84tf.mongodb.net/",
            "transcriber",
            "p@ss:word",
            "admin",
        )

        self.assertEqual(
            uri,
            "mongodb+srv://transcriber:p%40ss%3Aword@transcription.3f84tf.mongodb.net/?authSource=admin",
        )
        already_complete = (
            "mongodb+srv://transcriber:secret@transcription.3f84tf.mongodb.net/"
        )
        self.assertEqual(
            build_mongo_uri(already_complete, "other", "pass", "admin"),
            already_complete,
        )


if __name__ == "__main__":
    unittest.main()
