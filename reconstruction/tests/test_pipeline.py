"""These tests need only the standard library and never load photos or weights."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from reconstruction import __main__ as pipeline
from reconstruction.paths import ROOT, STAGES


class PipelineTests(unittest.TestCase):
    def test_steps_have_runnable_modules(self):
        self.assertEqual(list(pipeline.STEPS), list(STAGES))
        for stage, steps in pipeline.STEPS.items():
            for step in steps:
                src = ROOT / "reconstruction" / stage / f"{step}.py"
                text = src.read_text(encoding="utf-8")
                self.assertIn("__main__", text, str(src))
                compile(text, str(src), "exec")

    def test_plan_works_without_data_or_dependencies(self):
        with TemporaryDirectory() as folder:
            target = Path(folder) / "new run"
            proc = subprocess.run(
                [sys.executable, "-B", "-S", "-m", "reconstruction", "all", "--plan"],
                cwd=ROOT,
                env=dict(os.environ, PYTHONUTF8="1", LOWALT3D_RESULTS=str(target)),
                capture_output=True,
                encoding="utf-8",
                check=True,
            )
            for stage, path in STAGES.items():
                self.assertIn(str(target.resolve() / path.name), proc.stdout)
                self.assertIn(" → ".join(pipeline.STEPS[stage]), proc.stdout)
            self.assertFalse(target.exists())

    def test_stop_on_error_and_keep_logs_in_selected_stage(self):
        with TemporaryDirectory() as folder:
            target = Path(folder)
            with (
                patch.dict(pipeline.STAGES, campus=target),
                patch.object(pipeline, "RESULTS", target.parent),
                patch.object(pipeline.subprocess, "run") as run,
                patch("builtins.print"),
            ):
                run.return_value.returncode = 7
                self.assertEqual(pipeline.main(["campus", "--from-step", "pack"]), 7)
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0][-1], "reconstruction.campus.pack")
                self.assertEqual(run.call_args.kwargs["cwd"], ROOT)
                self.assertEqual(run.call_args.kwargs["env"]["LOWALT3D_RESULTS"], str(target.parent))
                self.assertTrue((target / "work/pack.err").exists())
                self.assertFalse((target / "work/audit.log").exists())


if __name__ == "__main__":
    unittest.main()
