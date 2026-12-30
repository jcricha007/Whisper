"""Profile contract tests. No CFD result is implied by a simulated probe."""
import subprocess
import unittest
from unittest.mock import patch

from whisper.slipstream import foam_runtime as runtime


class ProfileTests(unittest.TestCase):
    def test_probe_records_only_complete_identities(self):
        base = runtime.ROOT
        binary = base + "/platforms/test/bin/simpleFoam"
        text = f"root\t{base}\n" + "1"*64 + f"  {base}/etc/bashrc\n"
        text += "2"*64 + f"  {base}/lib/libOpenFOAM.so\ntool\tsimpleFoam\t{binary}\n"
        text += "3"*64 + f"  {binary}\n"
        for code, output, expected in [(0, text, True), (72, text, False),
                                        (0, text.replace(binary, "/usr/bin/simpleFoam"), False),
                                        (0, text.rsplit("\n", 2)[0], False)]:
            with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], code, output)) as cmd:
                status = runtime.inspect(["simpleFoam"])
                self.assertEqual(status["available"], expected)
                self.assertEqual(cmd.call_args.args[0][-2:], [base, "simpleFoam"])
                if expected:
                    self.assertEqual(status["tools"]["simpleFoam"]["sha256"], "3"*64)
                    self.assertEqual(runtime.argv(status, ["simpleFoam", "-help"])[-3:],
                                     [binary, "3"*64, "-help"])

    def test_reject_unknown_or_absent_commands(self):
        for commands in [(), ("unregistered",)]:
            with self.assertRaises(ValueError):
                runtime.inspect(commands)
        with patch.object(subprocess, "run", side_effect=FileNotFoundError("missing")):
            self.assertFalse(runtime.inspect()["available"])

    def test_version_and_path_controls(self):
        self.assertEqual(runtime.VERSION, "2612")
        self.assertEqual(runtime.DISTRO, "Ubuntu")
        self.assertIn("set --", runtime.SETUP)
        self.assertIn("WM_PROJECT_VERSION", runtime.SETUP)
        self.assertIn("WM_PROJECT_DIR", runtime.SETUP)
        self.assertNotIn("2606", runtime.SETUP)


if __name__ == "__main__":
    unittest.main()
