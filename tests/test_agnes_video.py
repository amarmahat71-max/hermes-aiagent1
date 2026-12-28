import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from production import agnes_video


class FakeResponse:
    def __init__(self, *, payload=None, content=b"", status_code=200, headers=None):
        self.payload = payload
        self.content = content
        self.status_code = status_code
        self.headers = headers or {}
        self.closed = False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise agnes_video.requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self.payload

    def iter_content(self, chunk_size):
        yield self.content

    def close(self):
        self.closed = True


class AgnesVideoClientTests(unittest.TestCase):
    def test_submits_portrait_video_polls_and_downloads_completion(self):
        submission = FakeResponse(payload={"video_id": "video-123"})
        status = FakeResponse(payload={
            "status": "completed", "video_url": "https://cdn.example/video.mp4",
        })
        download = FakeResponse(content=b"generated video", headers={"Content-Length": "15"})
        with tempfile.TemporaryDirectory() as temp, \
             patch.dict(os.environ, {"AGNES_API_KEY": "test-key"}), \
             patch.object(agnes_video.requests, "post", return_value=submission) as post, \
             patch.object(agnes_video.requests, "get", side_effect=[status, download]) as get, \
             patch.object(agnes_video, "_validate_download_url"), \
             patch.object(agnes_video.time, "sleep"):
            output = agnes_video.generate_video(
                "A cinematic everyday social moment", Path(temp) / "agnes.mp4"
            )

            self.assertEqual(output.read_bytes(), b"generated video")
            request = post.call_args.kwargs
            self.assertEqual(request["headers"]["Authorization"], "Bearer test-key")
            self.assertEqual(request["json"]["seconds"], "12")
            self.assertEqual(request["json"]["aspect_ratio"], "9:16")
            self.assertEqual(request["json"]["size"], "720P")
            self.assertEqual(get.call_count, 2)
            self.assertEqual(get.call_args_list[0].kwargs["params"]["video_id"], "video-123")
            self.assertTrue(download.closed)

    def test_retries_transient_download_http_error(self):
        submission = FakeResponse(payload={"video_id": "video-123"})
        status = FakeResponse(payload={
            "status": "completed", "video_url": "https://cdn.example/video.mp4",
        })
        transient = FakeResponse(status_code=503)
        download = FakeResponse(content=b"generated video", headers={"Content-Length": "15"})
        with tempfile.TemporaryDirectory() as temp, \
             patch.dict(os.environ, {"AGNES_API_KEY": "test-key"}), \
             patch.object(agnes_video.requests, "post", return_value=submission), \
             patch.object(agnes_video.requests, "get", side_effect=[status, transient, download]) as get, \
             patch.object(agnes_video, "_validate_download_url"), \
             patch.object(agnes_video.time, "sleep") as sleep:
            output = agnes_video.generate_video(
                 "A cinematic everyday social moment", Path(temp) / "agnes.mp4",
                 sleep=sleep,
            )

            self.assertEqual(output.read_bytes(), b"generated video")
            self.assertEqual(get.call_count, 3)
            sleep.assert_called_once_with(agnes_video.DOWNLOAD_RETRY_INTERVAL_SECONDS)

    def test_missing_key_fails_without_calling_agnes(self):
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(agnes_video.requests, "post") as post:
            with self.assertRaisesRegex(agnes_video.AgnesGenerationError, "AGNES_API_KEY"):
                agnes_video.generate_video("Prompt", "/tmp/output.mp4")
        post.assert_not_called()

    def test_reads_agnes_key_from_project_env(self):
        import agent_runtime

        with tempfile.TemporaryDirectory() as temp:
            env_file = Path(temp) / ".env"
            env_file.write_text("AGNES_API_KEY=agnes-test-key\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True), \
                 patch.object(agent_runtime, "ENV_FILE", env_file):
                agent_runtime.load_local_env()
                self.assertEqual(agnes_video._configured_api_key(None), "agnes-test-key")

    def test_failed_generation_does_not_download(self):
        submission = FakeResponse(payload={"id": "video-123"})
        status = FakeResponse(payload={"status": "failed"})
        with patch.dict(os.environ, {"AGNES_API_KEY": "test-key"}), \
             patch.object(agnes_video.requests, "post", return_value=submission), \
             patch.object(agnes_video.requests, "get", return_value=status) as get:
            with self.assertRaisesRegex(agnes_video.AgnesGenerationError, "failed"):
                agnes_video.generate_video("Prompt", "/tmp/output.mp4")
        get.assert_called_once()


class AgnesProductionFallbackTests(unittest.TestCase):
    def test_successful_agnes_roblox_story_uses_blocky_game_prompt_and_native_audio(self):
        import orchestrator

        with tempfile.TemporaryDirectory() as temp:
            cycle = Path(temp) / "cycle-1"
            cycle.mkdir()
            strategy = cycle / "strategy.json"
            script = cycle / "script.txt"
            manifest = cycle / "project.json"
            output = cycle / "final.mp4"
            strategy.write_text(json.dumps({
                "selected_hook": "In this town, your shadow goes to school for you.",
            }),
                                encoding="utf-8")
            script.write_text(
                "In this town, your shadow goes to school for you.\n"
                "Today my shadow got detention for falling asleep.\n"
                "Now I have to stay invisible until five.\n",
                encoding="utf-8",
            )
            manifest.write_text(json.dumps({
                "cycle_id": "cycle-1", "selected_topic": "Every lie makes you taller",
                "script_path": str(script), "output": str(output), "clips": [],
                "audio_plan": {}, "publishing_metadata": {},
            }), encoding="utf-8")

            def write_prompt(_stage, _prompt, expected_paths):
                expected_paths[0].write_text("A vivid portrait scene.", encoding="utf-8")
                return "prompt generated"

            def generate(_prompt, *, required_tool=None):
                self.assertEqual(required_tool, "agnes_video_generator")
                (cycle / "agnes_source.mp4").write_bytes(b"mp4 bytes")
                return "video generated"

            with patch.object(orchestrator, "ACTIVE_ACTIVITY",
                              SimpleNamespace(cycle_id="cycle-1")), \
                 patch.object(orchestrator, "activity"), \
                 patch.object(orchestrator, "_run_cycle_stage", side_effect=write_prompt) as stage, \
                 patch.object(orchestrator.agent_runtime, "load_local_env"), \
                 patch.object(orchestrator, "run_hermes", side_effect=generate), \
                 patch.object(orchestrator.subprocess, "run", return_value=SimpleNamespace(
                     returncode=0, stdout='{"streams":[{"index":0}]}', stderr="")), \
                 patch.object(orchestrator, "probe_footage",
                              return_value=(12.0, 720, 1280, "vertical")):
                used_agnes = orchestrator._try_agnes_roblox_video(
                    "common context", selected_topic="Every lie makes you taller",
                    strategy_path=strategy,
                    script_path=script, manifest_path=manifest, output_path=output,
                )

            project = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertTrue(used_agnes)
            self.assertEqual(project["production_format"], "agnes_roblox_story")
            self.assertEqual(project["visual_generation"]["provider"], "Agnes AI")
            self.assertEqual(Path(project["clips"][0]["path"]).name, "agnes_source.mp4")
            self.assertIsNone(project["narration"])
            self.assertIsNone(project["music"])
            self.assertEqual(project["audio_plan"]["audio_source"], "agnes_native")
            prompt_request = stage.call_args.args[1]
            self.assertIn("12-second", prompt_request)
            self.assertIn("Roblox-inspired", prompt_request)
            self.assertIn("[0-4s]", prompt_request)
            self.assertIn("[4-8s]", prompt_request)
            self.assertIn("[8-12s]", prompt_request)
            self.assertIn("zero dead air", prompt_request)
            saved_prompt = (cycle / "agnes_video_prompt.txt").read_text(encoding="utf-8")
            self.assertIn("stylized 3D blocky animation", saved_prompt)
            self.assertIn("natural conversational speech", saved_prompt)
            self.assertIn("continuous", saved_prompt)
            self.assertIn("background music bed", saved_prompt)
            self.assertIn("In this town, your shadow goes to school for you.", saved_prompt)
            self.assertIn("Today my shadow got detention for falling asleep.", saved_prompt)
            self.assertIn("Now I have to stay invisible until five.", saved_prompt)

    def test_agent_tool_contract_requires_roblox_style_story(self):
        import agent_runtime

        tool = next(
            item["function"] for item in agent_runtime.TOOLS
            if item.get("function", {}).get("name") == "agnes_video_generator"
        )
        self.assertIn("Roblox-inspired blocky 3D story", tool["description"])
        self.assertIn("exact 59-word, three-line spoken script", tool["description"])
        self.assertIn("continuous original", tool["description"])

    def test_agnes_failure_stops_without_pexels_or_storyboard_fallback(self):
        import orchestrator

        with tempfile.TemporaryDirectory() as temp:
            cycle = Path(temp) / "cycle-2"
            cycle.mkdir()
            strategy = cycle / "strategy.json"
            script, manifest, output = cycle / "script.txt", cycle / "project.json", cycle / "final.mp4"
            strategy.write_text(json.dumps({
                "selected_hook": "In this town, your shadow goes to school for you.",
            }),
                                encoding="utf-8")
            script.write_text(
                "In this town, your shadow goes to school for you.\n"
                "Today my shadow got detention for falling asleep.\n"
                "Now I have to stay invisible until five.\n",
                encoding="utf-8",
            )
            manifest.write_text(json.dumps({
                "cycle_id": "cycle-2", "selected_topic": "Every lie makes you taller",
                "script_path": str(script), "output": str(output), "clips": [],
            }), encoding="utf-8")

            def write_prompt(_stage, _prompt, expected_paths):
                expected_paths[0].write_text("A vivid prompt.", encoding="utf-8")
                return "prompt generated"

            with patch.object(orchestrator, "ACTIVE_ACTIVITY",
                              SimpleNamespace(cycle_id="cycle-2")), \
                 patch.object(orchestrator, "activity"), \
                 patch.object(orchestrator, "_run_cycle_stage", side_effect=write_prompt), \
                 patch.object(orchestrator.agent_runtime, "load_local_env"), \
                 patch.object(orchestrator, "run_hermes", return_value=None), \
                 patch.object(orchestrator.agent_runtime, "LAST_AGENT_ERROR", "service unavailable"), \
                 patch.object(orchestrator, "log") as log:
                used_agnes = orchestrator._try_agnes_roblox_video(
                    "common context", selected_topic="Every lie makes you taller",
                    strategy_path=strategy,
                    script_path=script, manifest_path=manifest, output_path=output,
                )

            self.assertFalse(used_agnes)
            self.assertFalse((cycle / "agnes_source.mp4").exists())
            self.assertIn("AGNES_VIDEO=FAILED; no fallback", log.call_args.args[0])


class RobloxStoryScriptGuardTests(unittest.TestCase):
    def test_loads_selected_hook_before_prompting_for_story(self):
        import orchestrator

        with tempfile.TemporaryDirectory() as temp:
            strategy_path = Path(temp) / "strategy.json"
            strategy_path.write_text(json.dumps({
                "selected_hook": "Spotlight steals your scene",
                "hook_candidates": ["Spotlight steals your scene"],
            }), encoding="utf-8")
            strategy, selected_hook = orchestrator._load_content_strategy(strategy_path)

        self.assertEqual(selected_hook, "Spotlight steals your scene")
        self.assertEqual(strategy["hook_candidates"], ["Spotlight steals your scene"])

    def test_rejects_strategy_without_selected_hook(self):
        import orchestrator

        with tempfile.TemporaryDirectory() as temp:
            strategy_path = Path(temp) / "strategy.json"
            strategy_path.write_text(json.dumps({"hook_candidates": []}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing selected_hook"):
                orchestrator._load_content_strategy(strategy_path)

    def test_accepts_three_short_story_lines_starting_with_selected_hook(self):
        import orchestrator

        with tempfile.TemporaryDirectory() as temp:
            script = Path(temp) / "script.txt"
            strategy = Path(temp) / "strategy.json"
            hook = "At this school, every lie makes your hair grow one foot taller before the final bell rings each day."
            strategy.write_text(json.dumps({"selected_hook": hook}))
            script.write_text(
                f"{hook}\n"
                "I told my crush I felt fearless, then climbed aboard the tallest roller coaster at our town fair after lunch.\n"
                "Now my head is stuck in the clouds, and tiny birds are asking me for directions home before the sunset.\n",
                encoding="utf-8",
            )
            self.assertTrue(orchestrator._enforce_story_script(script, strategy))

    def test_rewrites_too_short_story_that_would_leave_dead_air(self):
        import orchestrator

        with tempfile.TemporaryDirectory() as temp:
            script = Path(temp) / "script.txt"
            strategy = Path(temp) / "strategy.json"
            hook = "The obby looked easy until the floor moved"
            strategy.write_text(json.dumps({"selected_hook": hook}))
            script.write_text(
                f"{hook}\n"
                "My friend missed that checkpoint again\n"
                "We reached the finish line together\n",
                encoding="utf-8",
            )
            with patch.object(orchestrator, "_run_cycle_stage", return_value=None) as correction:
                self.assertFalse(orchestrator._enforce_story_script(script, strategy))
            correction.assert_called_once()
            self.assertIn("59 words total", correction.call_args.args[1])

    def test_rejects_overlong_story_instead_of_sending_it_to_agnes(self):
        import orchestrator

        with tempfile.TemporaryDirectory() as temp:
            script = Path(temp) / "script.txt"
            strategy = Path(temp) / "strategy.json"
            hook = "The obby looked easy until the floor moved"
            strategy.write_text(json.dumps({"selected_hook": hook}))
            script.write_text(
                f"{hook}\n"
                "My friend rushed ahead and missed the checkpoint again but then kept going\n"
                "We made the jump together and reached the finish\n",
                encoding="utf-8",
            )
            with patch.object(orchestrator, "_run_cycle_stage", return_value=None) as correction:
                self.assertFalse(orchestrator._enforce_story_script(script, strategy))
            correction.assert_called_once()
            self.assertIn("three short lines", correction.call_args.args[1])


if __name__ == "__main__":
    unittest.main()
