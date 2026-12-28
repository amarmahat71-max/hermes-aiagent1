import hashlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import publish_youtube
import retention_quality_gate as qc
from publishing_metadata import CORE_DESCRIPTION_HASHTAGS
from production.video_editor import build_caption_filter


class RetentionQualityGateTests(unittest.TestCase):
    def make_cycle(self, root: Path):
        cycle_id = "simulated-random-story-cycle"
        project_dir = root / cycle_id
        project_dir.mkdir()
        hook = ("In this town, every lie makes you grow one inch taller before the school "
                "bell rings each morning today.")
        line_two = ("I told my crush I wasn't scared, then climbed aboard the tallest roller "
                    "coaster at our county fair after lunch.")
        line_three = ("Now my head floats inside the clouds, waving at tiny birds that think "
                      "I'm their new neighborhood mayor up there.")
        script = "\n".join((hook, line_two, line_three))
        script_path = project_dir / "script.txt"
        script_path.write_text(script, encoding="utf-8")
        final = project_dir / "final.mp4"
        final.write_bytes(b"simulated final mp4 bytes")
        passages = [
            "In this town, every lie makes you grow one inch taller",
            "before the school bell rings each morning today.",
            "I told my crush I wasn't scared, then climbed aboard",
            "the tallest roller coaster at our county fair after lunch.",
            "Now my head floats inside the clouds, waving at tiny birds",
            "that think I'm their new neighborhood mayor",
            "up there.",
        ]
        clips = []
        captions = ["Every lie makes you taller", "The bell is almost here", "I said I wasn't scared",
                    "The coaster reaches the clouds", "Tiny birds spot the rider", "They ask for directions",
                    "The mayor floats away"]
        for index, passage in enumerate(passages):
            clip = project_dir / f"clip{index}.mp4"
            clip.write_bytes(b"simulated video source")
            clips.append({
                "path": str(clip), "duration": 4.0, "scene": f"surreal game story beat {index}",
                "narration_text": passage,
                "visual_role": "hook" if index == 0 else "payoff" if index == 6 else "story",
                "motion": "slow_push" if index % 2 == 0 else "pan_left",
                "transition": "cut", "caption": captions[index], "caption_y_fraction": 0.64,
            })
        checks = {key: "clear" for key in (
            "clarity", "curiosity", "emotional_relevance", "credibility",
            "immediate_comprehension",
        )}
        manifest = {
            "cycle_id": cycle_id, "selected_topic": "Every lie makes you grow one inch taller",
            "viewer_relevance": "A strange rule grows into a big visual surprise for viewers.",
            "topic_evaluation": {
                "score": 100,
                "factors": {"originality": 25, "visual_payoff": 25, "clarity": 25, "variety": 25},
                "weights": {"originality": 25, "visual_payoff": 25, "clarity": 25, "variety": 25},
                "rationale": "Fresh fictional rule with a clear visual payoff.",
            },
            "script_path": str(script_path), "hook": hook,
            "retention": {
                "hook_format": "surreal_rule", "hook": hook,
                "hook_candidates": [
                    {"format": "surreal_rule", "line": hook, "checks": checks},
                    {"format": "goal_led", "line": "The school bell is about to ring.", "checks": checks},
                    {"format": "climax", "line": "My head is floating above the clouds.", "checks": checks},
                    {"format": "surprise", "line": "Tiny birds think I'm their mayor.", "checks": checks},
                    {"format": "visual_payoff", "line": "The roller coaster keeps getting taller.", "checks": checks},
                ],
                "selected_hook_reason": "The strange rule sets up a visual story.",
                "curiosity_gap": "Every lie makes you grow one inch taller.",
                "payoff": "The rider ends up inside the clouds.",
                "replay_potential": "The absurd rule connects the opening and final visual gag.",
            },
            "clips": clips, "output": str(final),
            "artifact_sha256": hashlib.sha256(final.read_bytes()).hexdigest(),
            "publishing_metadata": {
                "title": "Every Lie Makes You Taller #shorts #roblox",
                "description": (
                    "A strange school rule sends one roller coaster ride into the clouds. "
                    "Tiny birds have a surprising question for the new mayor. "
                    + " ".join(CORE_DESCRIPTION_HASHTAGS)
                ),
                "tags": ["roblox story", "surreal animation", "fictional short", "roller coaster", "blocky game"],
            },
        }
        manifest_path = project_dir / "project.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return manifest_path, final

    def fake_media(self, path, **kwargs):
        return {"path": str(Path(path).resolve()), "duration_s": 28.0,
                "width": 1080, "height": 1920, "video_codec": "h264",
                "audio_codec": "aac", "full_decode": True, "valid": True}

    def test_simulated_cycle_scores_evidence_and_binds_hash(self):
        with tempfile.TemporaryDirectory(dir=qc.CYCLES) as temp:
            manifest_path, video = self.make_cycle(Path(temp))
            report = qc.evaluate_manifest(manifest_path, media_validator=self.fake_media)
            self.assertTrue(report["passed"], report["errors"])
            self.assertGreaterEqual(report["score"], 80)
            self.assertEqual(report["artifact_sha256"], hashlib.sha256(video.read_bytes()).hexdigest())
            self.assertEqual(sum(report["rubric"].values()), report["score"])

    def test_invalid_pacing_or_caption_zone_fails_the_gate(self):
        with tempfile.TemporaryDirectory(dir=qc.CYCLES) as temp:
            manifest_path, _ = self.make_cycle(Path(temp))
            data = json.loads(manifest_path.read_text())
            data["clips"][1]["duration"] = 8.0
            data["clips"][2]["caption_y_fraction"] = 0.9
            manifest_path.write_text(json.dumps(data))
            report = qc.evaluate_manifest(manifest_path, media_validator=self.fake_media)
            self.assertFalse(report["passed"])
            self.assertTrue(any("visual_pacing" in item for item in report["errors"]))
            self.assertTrue(any("caption_safe_zone" in item for item in report["errors"]))

    def test_publish_artifact_validation_is_independent_of_qc_score(self):
        with tempfile.TemporaryDirectory(dir=qc.CYCLES) as temp:
            manifest_path, video = self.make_cycle(Path(temp))
            report = qc.evaluate_manifest(manifest_path, media_validator=self.fake_media)
            report_path = Path(report["manifest_path"]).parent / "retention_qc.json"
            qc.write_report(report, report_path)
            with patch.object(publish_youtube, "validate_media", return_value={"valid": True}):
                accepted = publish_youtube.validate_artifact(video, manifest_path)
            metadata = json.loads(manifest_path.read_text())["publishing_metadata"]
            publish_youtube.validate_publish_metadata(
                accepted, metadata["title"], metadata["description"], ",".join(metadata["tags"]),
            )
            with self.assertRaisesRegex(ValueError, "differs"):
                publish_youtube.validate_publish_metadata(
                    accepted, "Different title", metadata["description"], ",".join(metadata["tags"]),
                )
            report["score"] = 79
            qc.write_report(report, report_path)
            with patch.object(publish_youtube, "validate_media", return_value={"valid": True}):
                self.assertEqual(publish_youtube.validate_artifact(video, manifest_path)["cycle_id"],
                                 accepted["cycle_id"])
            report["passed"] = False
            report["score"] = 10
            qc.write_report(report, report_path)
            with patch.object(publish_youtube, "validate_media", return_value={"valid": True}):
                self.assertEqual(publish_youtube.validate_artifact(video, manifest_path)["cycle_id"],
                                 accepted["cycle_id"])

    def test_publish_entrypoint_acknowledges_failed_qc_and_calls_scheduler(self):
        with tempfile.TemporaryDirectory(dir=qc.CYCLES) as temp:
            manifest_path, video = self.make_cycle(Path(temp))
            manifest = json.loads(manifest_path.read_text())
            metadata = manifest["publishing_metadata"]
            argv = ["publish_youtube.py", str(video), metadata["title"],
                    "2026-11-20T09:00:00+05:45", metadata["description"],
                    ",".join(metadata["tags"]), str(manifest_path)]
            failed_qc = {
                "passed": False, "score": 79, "manifest_path": str(manifest_path),
                "output": str(video), "artifact_sha256": manifest["artifact_sha256"],
                "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "cycle_id": manifest["cycle_id"], "script_path": manifest["script_path"],
                "script_sha256": hashlib.sha256(Path(manifest["script_path"]).read_bytes()).hexdigest(),
                "media_validation": {"valid": True},
            }
            completed = subprocess.CompletedProcess(args=[], returncode=0)
            with patch.object(publish_youtube.sys, "argv", argv), \
                 patch.object(publish_youtube, "evaluate_manifest", return_value=failed_qc) as evaluate, \
                 patch.object(publish_youtube, "validate_media", return_value={"valid": True}), \
                 patch.object(publish_youtube, "write_report",
                              side_effect=lambda report, path: path.write_text(json.dumps(report))), \
                 patch.object(publish_youtube.subprocess, "run", return_value=completed) as scheduler, \
                 patch("sys.stdout", new_callable=io.StringIO), \
                 patch("sys.stderr", new_callable=io.StringIO):
                self.assertEqual(publish_youtube.main(), 0)
            evaluate.assert_called_once_with(manifest_path)
            scheduler.assert_called_once()

    def test_publish_entrypoint_blocks_independent_media_integrity_failure(self):
        with tempfile.TemporaryDirectory(dir=qc.CYCLES) as temp:
            manifest_path, video = self.make_cycle(Path(temp))
            manifest = json.loads(manifest_path.read_text())
            metadata = manifest["publishing_metadata"]
            argv = ["publish_youtube.py", str(video), metadata["title"],
                    "2026-11-20T09:00:00+05:45", metadata["description"],
                    ",".join(metadata["tags"]), str(manifest_path)]
            invalid_media_qc = {
                "passed": False, "score": 79, "manifest_path": str(manifest_path),
                "output": str(video), "artifact_sha256": manifest["artifact_sha256"],
                "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "cycle_id": manifest["cycle_id"], "script_path": manifest["script_path"],
                "script_sha256": hashlib.sha256(Path(manifest["script_path"]).read_bytes()).hexdigest(),
                "media_validation": {"valid": False},
            }
            with patch.object(publish_youtube.sys, "argv", argv), \
                 patch.object(publish_youtube, "evaluate_manifest", return_value=invalid_media_qc), \
                 patch.object(publish_youtube, "validate_media", return_value={"valid": False}), \
                 patch.object(publish_youtube, "write_report",
                              side_effect=lambda report, path: path.write_text(json.dumps(report))), \
                 patch.object(publish_youtube.subprocess, "run") as scheduler, \
                 patch("sys.stderr", new_callable=io.StringIO):
                self.assertEqual(publish_youtube.main(), 2)
            scheduler.assert_not_called()

    def test_publish_entrypoint_blocks_canonical_manifest_hash_mismatch(self):
        with tempfile.TemporaryDirectory(dir=qc.CYCLES) as temp:
            manifest_path, video = self.make_cycle(Path(temp))
            manifest = json.loads(manifest_path.read_text())
            manifest["artifact_sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest))
            metadata = manifest["publishing_metadata"]
            argv = ["publish_youtube.py", str(video), metadata["title"],
                    "2026-11-20T09:00:00+05:45", metadata["description"],
                    ",".join(metadata["tags"]), str(manifest_path)]
            with patch.object(publish_youtube.sys, "argv", argv), \
                 patch.object(publish_youtube.subprocess, "run") as scheduler, \
                 patch("sys.stderr", new_callable=io.StringIO):
                self.assertEqual(publish_youtube.main(), 2)
            scheduler.assert_not_called()

    def test_passed_gate_calls_only_the_shared_scheduler(self):
        with tempfile.TemporaryDirectory(dir=qc.CYCLES) as temp:
            manifest_path, video = self.make_cycle(Path(temp))
            manifest = json.loads(manifest_path.read_text())
            metadata = manifest["publishing_metadata"]
            argv = ["publish_youtube.py", str(video), metadata["title"],
                    "2026-11-20T09:00:00+05:45", metadata["description"],
                    ",".join(metadata["tags"]), str(manifest_path)]
            passing_qc = qc.evaluate_manifest(manifest_path, media_validator=self.fake_media)
            completed = subprocess.CompletedProcess(args=[], returncode=0)
            with patch.object(publish_youtube.sys, "argv", argv), \
                 patch.object(publish_youtube, "evaluate_manifest", return_value=passing_qc), \
                 patch.object(publish_youtube, "validate_media", return_value={"valid": True}), \
                 patch.object(publish_youtube, "write_report",
                              side_effect=lambda report, path: path.write_text(json.dumps(report))), \
                 patch.object(publish_youtube.subprocess, "run", return_value=completed) as scheduler, \
                 patch("sys.stdout", new_callable=io.StringIO):
                self.assertEqual(publish_youtube.main(), 0)
            scheduler.assert_called_once()
            self.assertEqual(scheduler.call_args.args[0][1], str(publish_youtube.SCHEDULER_SCRIPT))

    def test_caption_filter_enforces_shorts_safe_band(self):
        self.assertIn("y=h*0.640", build_caption_filter("Safe caption", "normal", False))
        with self.assertRaisesRegex(ValueError, "safe zone"):
            build_caption_filter("Unsafe caption", "normal", False, 0.8)


if __name__ == "__main__":
    unittest.main()
