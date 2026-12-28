import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import continuous_agent
import orchestrator


class SimplifiedWakeTests(unittest.TestCase):
    def setUp(self):
        self.config = {"enabled": True, "timezone": "Europe/London",
                       "active_start": "00:00", "active_end": "23:59",
                       "minimum_buffer": 6, "buffer_target": 6,
                       "maximum_buffer": 9, "target_uploads_per_day": 1}

    def test_sufficient_buffer_exits_without_model_or_subprocess_calls(self):
        with patch.object(continuous_agent, "load_config", return_value=self.config), \
             patch.object(continuous_agent, "is_active_hours", return_value=True), \
             patch.object(continuous_agent, "get_buffer_count", return_value=6), \
             patch.object(continuous_agent.subprocess, "run") as run, \
             patch.object(continuous_agent, "log"), \
             contextlib.redirect_stdout(io.StringIO()):
            continuous_agent.main()
        run.assert_not_called()

    def test_low_buffer_hands_off_once_to_existing_orchestrator(self):
        result = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
        with patch.object(continuous_agent, "load_config", return_value=self.config), \
             patch.object(continuous_agent, "is_active_hours", return_value=True), \
             patch.object(continuous_agent, "get_buffer_count", return_value=4), \
             patch.object(continuous_agent.subprocess, "run", return_value=result) as run, \
             patch.object(continuous_agent, "log"), \
             contextlib.redirect_stdout(io.StringIO()):
            continuous_agent.main()
        run.assert_called_once()
        args = run.call_args.args[0]
        self.assertEqual(args[-1], "--fill-buffer")

    def test_stored_analytics_context_is_read_only_and_does_not_invent_swipe_data(self):
        with tempfile.TemporaryDirectory() as temp:
            learning = Path(temp) / "learning"
            learning.mkdir()
            (learning / "performance_memory.json").write_text(json.dumps({
                "updated_at": "2026-11-10T10:00:00",
                "videos": [{"title": "Cloud roller coaster story", "views": 800, "analytics": {
                    "views": 800, "averageViewPercentage": 87.5,
                    "averageViewDuration": 22, "engagedViews": 700,
                }}],
            }))
            with patch.object(orchestrator, "BASE_DIR", Path(temp)):
                context = orchestrator.load_self_learning_context()
        self.assertEqual(context["status"], "available")
        self.assertEqual(context["videos"][0]["average_percentage_viewed"], 87.5)
        self.assertEqual(context["viewed_vs_swiped_away"], "unavailable_in_stored_analytics")

    def test_strategy_context_uses_random_story_seed_and_stored_analytics(self):
        topic = {"selected_topic": "Every lie makes you grow one inch taller"}
        analytics = {"status": "unavailable"}
        context = orchestrator.build_strategy_context(topic, analytics)
        self.assertEqual(context["random_story_seed"], topic)
        self.assertEqual(context["stored_youtube_analytics"], analytics)

    def test_active_orchestration_uses_random_story_seeds_without_demand_scoring(self):
        source = Path(orchestrator.__file__).read_text(encoding="utf-8").casefold()
        self.assertNotIn("topic_demand", source)
        self.assertIn("random story seed", source)


if __name__ == "__main__":
    unittest.main()
