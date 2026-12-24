"""Exercise the release controls without contacting crates.io or starting Cargo."""

from contextlib import ExitStack, redirect_stdout
import io
import json
import subprocess
import sys
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import publish


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        packages = [
            {"name": name, "version": "0.1.0", "publish": None}
            for name in ("broomstick-core", "broomstick")
        ]
        metadata = json.dumps({"packages": packages})
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch("publish.subprocess.check_output", return_value=metadata))
        self.run_command = stack.enter_context(patch("publish.subprocess.run"))
        self.index = stack.enter_context(patch("publish.urlopen"))
        stack.enter_context(redirect_stdout(io.StringIO()))

    def test_default_checks_then_dry_runs_the_workspace(self):
        with patch.object(sys, "argv", ["publish.py"]):
            self.assertEqual(publish.main(), 0)

        check, cargo = self.run_command.call_args_list
        self.assertEqual(check.args[0], [sys.executable, "scripts/check.py"])
        self.assertTrue(check.kwargs["check"])
        self.assertEqual(cargo.args[0], [
            "cargo", "publish", "--workspace", "--registry", "crates-io",
            "--all-features", "--dry-run", "--allow-dirty",
        ])

    def test_failed_checks_stop_publication(self):
        self.run_command.side_effect = subprocess.CalledProcessError(1, "check.py")
        with patch.object(sys, "argv", ["publish.py", "--publish"]):
            self.assertEqual(publish.main(), 1)
        self.run_command.assert_called_once_with(
            [sys.executable, "scripts/check.py"], cwd=publish.ROOT, check=True
        )

    def test_resume_skips_only_exact_versions(self):
        self.index.side_effect = [
            io.BytesIO(b'{"vers":"0.1.0","yanked":false}'),
            io.BytesIO(b'{"vers":"0.0.1","yanked":false}'),
        ]
        with patch.object(sys, "argv", ["publish.py", "--publish", "--resume"]):
            self.assertEqual(publish.main(), 0)
        cargo = self.run_command.call_args.args[0]
        self.assertEqual(cargo[-2:], ["--exclude", "broomstick-core"])
        self.assertNotIn("--dry-run", cargo)
        self.assertNotIn("--allow-dirty", cargo)

    def test_finished_release_is_a_no_op(self):
        self.index.side_effect = [io.BytesIO(b'{"vers":"0.1.0","yanked":false}') for _ in range(2)]
        publish.release(publish=True, resume=True)
        self.run_command.assert_not_called()

    def test_resume_rejects_yanked_versions(self):
        self.index.return_value = io.BytesIO(b'{"vers":"0.1.0","yanked":true}')
        with self.assertRaisesRegex(RuntimeError, "yanked"):
            publish.release(publish=True, resume=True)
        self.run_command.assert_not_called()

    def test_only_404_means_the_crate_does_not_exist(self):
        self.index.side_effect = HTTPError("url", 404, "Not Found", {}, None)
        self.assertFalse(publish.published("broomstick", "0.1.0"))

        self.index.side_effect = HTTPError("url", 429, "Too Many Requests", {}, None)
        with self.assertRaises(HTTPError):
            publish.release(publish=True, resume=True)
        self.run_command.assert_not_called()
