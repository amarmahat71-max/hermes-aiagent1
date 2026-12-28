import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import agent_runtime
import orchestrator
from audio.audio_director import choose_music
from production.media_validation import validate_media


class AgentRuntimeTests(unittest.TestCase):
    def test_groq_model_configuration_is_used_without_runtime_migration(self):
        response = type("Response", (), {
            "raise_for_status": lambda self: None,
            "json": lambda self: {"choices": [{"message": {"content": "response"}}]},
        })()
        with patch.dict("os.environ", {
                "GROQ_API_KEY": "test-key",
                "GROQ_MODEL": "openai/gpt-oss-120b",
        }, clear=True), \
             patch.object(agent_runtime, "load_local_env"), \
             patch.object(agent_runtime.requests, "post", return_value=response) as post, \
             patch.object(agent_runtime.time, "sleep"):
            result = agent_runtime.run_agent("test prompt")

        self.assertEqual(result, "response")
        self.assertEqual(post.call_args.kwargs["json"]["model"], "openai/gpt-oss-120b")

    def test_agent_retries_transient_provider_error(self):
        response = type("Response", (), {
            "raise_for_status": lambda self: None,
            "json": lambda self: {"choices": [{"message": {"content": "response"}}]},
        })()
        with patch.dict("os.environ", {"NVIDIA_API_KEY": "test-key"}), \
             patch.object(agent_runtime.requests, "post",
                          side_effect=[agent_runtime.requests.Timeout("temporary"), response]) as post, \
             patch.object(agent_runtime.time, "sleep") as sleep:
            result = agent_runtime.run_agent("test prompt")

        self.assertEqual(result, "response")
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(1)

    def test_agent_records_provider_failure_after_retry_limit(self):
        with patch.dict("os.environ", {"NVIDIA_API_KEY": "test-key"}), \
             patch.object(agent_runtime.requests, "post",
                          side_effect=agent_runtime.requests.ConnectionError("network unavailable")) as post, \
             patch.object(agent_runtime.time, "sleep"):
            result = agent_runtime.run_agent("test prompt")

        self.assertIsNone(result)
        self.assertEqual(post.call_count, agent_runtime.PROVIDER_ATTEMPTS)
        self.assertIn("network unavailable", agent_runtime.LAST_AGENT_ERROR)

    def test_orchestrator_records_agent_failure_reason(self):
        with patch.object(agent_runtime, "run_agent", return_value=None), \
             patch.object(agent_runtime, "LAST_AGENT_ERROR", "HTTPError: 429"), \
             patch.object(orchestrator, "activity") as activity, \
             patch.object(orchestrator, "log") as log:
            self.assertIsNone(orchestrator.run_hermes("test prompt"))

        self.assertEqual(activity.call_args_list[-1].kwargs["error"], "HTTPError: 429")
        log.assert_called_with("AI_AGENT_STATUS=FAILED; HTTPError: 429")

class VideoDurationLimitTests(unittest.TestCase):
    def test_rendered_music_video_must_not_exceed_twelve_seconds(self):
        with patch.object(orchestrator, "probe_footage", return_value=(12.0, 1080, 1920, "vertical")):
            self.assertEqual(orchestrator._validate_rendered_duration("video.mp4"), 12.0)

        with patch.object(orchestrator, "probe_footage", return_value=(12.01, 1080, 1920, "vertical")):
            with self.assertRaisesRegex(ValueError, "maximum is 12.0s"):
                orchestrator._validate_rendered_duration("video.mp4")

    def test_unmeasurable_rendered_duration_is_rejected(self):
        with patch.object(orchestrator, "probe_footage", return_value=(0.0, 0, 0, "unknown")):
            with self.assertRaisesRegex(ValueError, "could not determine"):
                orchestrator._validate_rendered_duration("video.mp4")


class MusicSelectionTests(unittest.TestCase):
    def test_local_track_selection_does_not_use_license_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "fake.mp3"
            audio.write_bytes(b"simulated audio bytes")
            catalog = Path(tmp) / "music_catalog.json"
            catalog.write_text(json.dumps({"tracks": [{"path": str(audio), "mood": "cinematic",
                                                       "energy": 0.4, "license_status": "unverified"}]}))
            selected = choose_music({"mood": "cinematic", "energy": 0.4},
                                    catalog_path=catalog, audio_root=tmp)
            self.assertEqual(selected["path"], str(audio))


class MediaValidationTests(unittest.TestCase):
    def fake_runner(self, width=1080, height=1920, decode_ok=True, silence=""):
        def runner(args, **kwargs):
            if args[0] == "ffprobe":
                payload = {"format": {"duration": "25.0"}, "streams": [
                    {"codec_type": "video", "codec_name": "h264", "width": width,
                     "height": height, "start_time": "0", "duration": "25"},
                    {"codec_type": "audio", "codec_name": "aac", "start_time": "0", "duration": "25"},
                ]}
                return type("Result", (), {"returncode": 0, "stdout": json.dumps(payload), "stderr": ""})()
            if any("blackdetect" in str(arg) for arg in args):
                return type("Result", (), {"returncode": 0, "stdout": "", "stderr": silence})()
            return type("Result", (), {"returncode": 0 if decode_ok else 1, "stdout": "", "stderr": "decode failed"})()
        return runner

    def test_valid_fake_media_passes_all_media_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / "fake.mp4"
            media.write_bytes(b"x" * 2048)
            result = validate_media(media, runner=self.fake_runner())
        self.assertEqual(result["width"], 1080)
        self.assertTrue(result["full_decode"])

    def test_invalid_dimensions_corruption_and_silence_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / "fake.mp4"
            media.write_bytes(b"x" * 2048)
            with self.assertRaises(ValueError):
                validate_media(media, runner=self.fake_runner(width=720, height=1280))
            with self.assertRaises(ValueError):
                validate_media(media, runner=self.fake_runner(decode_ok=False))
            with self.assertRaises(ValueError):
                validate_media(media, runner=self.fake_runner(silence="silence_start:1 silence_duration:2.2"))


if __name__ == "__main__":
    unittest.main()
