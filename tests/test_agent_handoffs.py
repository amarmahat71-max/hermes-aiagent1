import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import orchestrator


class AgentHandoffTests(unittest.TestCase):
    def test_strategy_stage_requires_the_declared_file(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "content_strategy.json"
            with patch.object(orchestrator, "run_hermes", return_value="Strategy written."):
                result = orchestrator._run_cycle_stage("content_strategy", "strategy prompt", [output])
            self.assertIsNone(result)
            self.assertFalse(output.exists())

    def test_strategy_stage_accepts_the_declared_file(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "content_strategy.json"

            def write_strategy(_prompt):
                output.write_text('{"selected_hook":"A strange rule changes everything today."}',
                                  encoding="utf-8")
                return "Strategy written."

            with patch.object(orchestrator, "run_hermes", side_effect=write_strategy):
                result = orchestrator._run_cycle_stage("content_strategy", "strategy prompt", [output])
            self.assertEqual(result, "Strategy written.")
            self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
