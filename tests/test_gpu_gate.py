"""Tests for run_phase2.py's GPU right-of-way gate (plan Task 8,
docs/superpowers/plans/2026-09-17-gpu-right-of-way.md; spec docs/superpowers/
specs/2026-09-17-gpu-right-of-way-design.md).

Written on 2026-09-17 after an independent review found that VOYAGER 2's gate
had no test at all, while VOYAGER 1's did. The code mirrored run_phase1.py's
correctly on inspection, but a typo or a wrong keyword there would have been
caught by nothing.

_check_gpu_right_of_way() is called once in main(), immediately after the
command line is parsed and before Metashape is ever touched, so a launch from
a terminal that bypasses the desktop UI's runner still refuses to collide with
another model-tier run. It is advisory only: it never claims, because
vicarius_ui_os/runner.py's start_job() already made the binding claim with
this process's own pid before spawning it.

CRITICAL TEST SAFETY: a real VOYAGER reconstruction may be running on this box
right now. subprocess.Popen and subprocess.run are stubbed for the length of
every test in this file (setUp and tearDown below), so nothing here can start a
process, and the stub never leaks into another test file sharing pytest's one
process (the end-to-end tests need the real subprocess to run the fake
Metashape). Every test also mocks run_phase2.gpu_claim.check directly, so
nothing here makes a real HTTP call to port 5090 or touches the real claims
registry.

Since the Voyager 2 rewrite (2026-09-27) the gate proceeds only on "granted"
or "unregistered"; "wait" and any value it does not know stop the run, as the
chain D spec section 5.5 requires of every caller.
"""
import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)

import run_phase2  # noqa: E402


class CheckGpuRightOfWayTests(unittest.TestCase):
    """The gate lets a run proceed, or stops it, on the decision it is given."""

    def setUp(self):
        """Stub process creation for this test only."""
        self._patchers = [mock.patch("subprocess.Popen", name="subprocess.Popen (stubbed)"),
                          mock.patch("subprocess.run", name="subprocess.run (stubbed)")]
        for patcher in self._patchers:
            patcher.start()

    def tearDown(self):
        """Restore the real subprocess functions."""
        for patcher in self._patchers:
            patcher.stop()

    def test_wait_stops_the_run_and_says_when_to_start_again(self):
        """A wait (a manual edit window holds the memory) must stop a card launch, not start it."""
        with mock.patch.object(run_phase2.gpu_claim, "check",
                               return_value={"decision": "wait", "message": "GPU right of way: wait."}):
            with mock.patch("sys.stderr", new=mock.MagicMock()) as fake_stderr:
                with self.assertRaises(SystemExit) as caught:
                    run_phase2._check_gpu_right_of_way()
        self.assertEqual(caught.exception.code, 1)
        written = "".join(str(c.args[0]) for c in fake_stderr.write.call_args_list)
        self.assertIn("Start it again", written)

    def test_an_unknown_decision_stops_the_run(self):
        """Only granted and unregistered mean start; anything else fails closed."""
        with mock.patch.object(run_phase2.gpu_claim, "check", return_value={"decision": "maybe"}):
            with mock.patch("sys.stderr", new=mock.MagicMock()):
                with self.assertRaises(SystemExit) as caught:
                    run_phase2._check_gpu_right_of_way()
        self.assertEqual(caught.exception.code, 1)

    def test_granted_returns_silently(self):
        """A granted decision must let the run continue with no exit."""
        with mock.patch.object(run_phase2.gpu_claim, "check",
                               return_value={"decision": "granted"}):
            run_phase2._check_gpu_right_of_way()

    def test_unregistered_returns_silently(self):
        """Port 5090 being down is fail-open: the science still runs."""
        with mock.patch.object(run_phase2.gpu_claim, "check",
                               return_value={"decision": "unregistered",
                                             "reason": "connection refused"}):
            run_phase2._check_gpu_right_of_way()

    def test_refused_exits_non_zero_with_the_message_on_stderr(self):
        """A refusal must stop the run and say which run holds the cards."""
        message = ("GPU right of way: VOYAGER holds the cards "
                   "(TCRMP_17sep26_LO_GKT3, since 13:59 AST).")
        with mock.patch.object(run_phase2.gpu_claim, "check",
                               return_value={"decision": "refused", "message": message}):
            with mock.patch("sys.stderr", new=mock.MagicMock()) as fake_stderr:
                with self.assertRaises(SystemExit) as caught:
                    run_phase2._check_gpu_right_of_way()
        self.assertNotEqual(caught.exception.code, 0)
        written = "".join(str(c.args[0]) for c in fake_stderr.write.call_args_list)
        self.assertIn("VOYAGER", written)
        self.assertIn("TCRMP_17sep26_LO_GKT3", written)

    def test_needs_pin_also_stops_the_run(self):
        """A headless reconstruction cannot answer a PIN prompt, so
        needs_pin must stop it rather than proceed as if granted."""
        with mock.patch.object(run_phase2.gpu_claim, "check",
                               return_value={"decision": "needs_pin",
                                             "message": "Bypass with the admin PIN"}):
            with mock.patch("sys.stderr", new=mock.MagicMock()):
                with self.assertRaises(SystemExit) as caught:
                    run_phase2._check_gpu_right_of_way()
        self.assertNotEqual(caught.exception.code, 0)

    def test_the_gate_never_claims(self):
        """Advisory only: the desktop runner already made the binding claim,
        so a second claim here would double-count the same process."""
        with mock.patch.object(run_phase2.gpu_claim, "check",
                               return_value={"decision": "granted"}):
            with mock.patch.object(run_phase2.gpu_claim, "claim") as claimed:
                with mock.patch.object(run_phase2.gpu_claim, "release") as released:
                    run_phase2._check_gpu_right_of_way()
        claimed.assert_not_called()
        released.assert_not_called()

    def test_a_helper_that_raises_never_stops_the_science(self):
        """gpu_claim is contracted never to raise, but if it ever did, a
        reconstruction must not die for the safety system's sake."""
        with mock.patch.object(run_phase2.gpu_claim, "check",
                               side_effect=RuntimeError("helper blew up")):
            try:
                run_phase2._check_gpu_right_of_way()
            except SystemExit:
                self.fail("a raising helper must not stop the run")
            except RuntimeError:
                self.fail("a raising helper must be caught, not propagated")


if __name__ == "__main__":
    unittest.main(verbosity=2)
