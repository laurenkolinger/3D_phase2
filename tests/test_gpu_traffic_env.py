"""Tests for run_phase2.py's GPU traffic per-card environment and notice
(spec docs/superpowers/specs/2026-09-28-gpu-traffic-design.md, sections 7 and
12; plan docs/superpowers/plans/2026-09-28-gpu-traffic.md, task T4).

On a "granted" decision from a GPU run (self.gpu_mask non-zero;
--cpu-only/mask 0 never calls the gate at all), _check_gpu_right_of_way() now
also applies the answer's per-card environment (_apply_gpu_env()) to
os.environ, unless a launcher already set CUDA_VISIBLE_DEVICES, so
run_child()'s "env = dict(os.environ, ...)" (Metashape) inherits it.
Whenever the answer carries a "notice" (this run is allowed on fewer than
every card), it is printed once on its own stdout line. Nothing changes on
"unregistered" (backward compatible: a caller that sends none of the new
fields behaves exactly as before).

T1 is rewriting run_phase2.py's own copy of gpu_claim.py concurrently to add
launch_env(); this file never depends on that being finished. Every scenario
below stubs run_phase2.gpu_claim.launch_env directly (a plain function
assigned onto the module, restored in tearDown).

Metashape ignores CUDA_VISIBLE_DEVICES (TODO T20260930-132925), so
step2_export.py keeps only the plan's gpu_mask bits on the cards pinned
there, found by PCI bus, and refuses when a pinned card is missing; the last
part of this file pins that against a stand-in Metashape and nvidia-smi.

CRITICAL TEST SAFETY: subprocess.Popen and subprocess.run are stubbed for the
length of every test (setUp/tearDown), matching tests/test_gpu_gate.py's
convention, so nothing here can start a process or touch a card, and no
test calls gpu_claim.check() or gpu_claim.launch_env() for real.
"""
import io
import os
import sys
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)

import run_phase2  # noqa: E402
import step2_export  # noqa: E402

GRANTED_WITH_ENV = {
    "decision": "granted",
    "row": "voyager2",
    "cards": [{"index": 1, "uuid": "GPU-b", "bus": "00000000:a1:00.0"}],
    "env": {"CUDA_VISIBLE_DEVICES": "GPU-b", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
    "device": "1",
    "notice": "GPU traffic: VOYAGER 2 runs on card 1 only (set 2026-09-28 19:20 AST by LO).",
}


class GpuEnvAndNoticeTestCase(unittest.TestCase):
    def setUp(self):
        self._popen_patcher = mock.patch("subprocess.Popen", name="subprocess.Popen (stubbed)")
        self._run_patcher = mock.patch("subprocess.run", name="subprocess.run (stubbed)")
        self._popen_patcher.start()
        self._run_patcher.start()
        self._orig_launch_env = run_phase2.gpu_claim.__dict__.get("launch_env")
        self._orig_environ = dict(os.environ)

    def tearDown(self):
        self._popen_patcher.stop()
        self._run_patcher.stop()
        if self._orig_launch_env is not None:
            run_phase2.gpu_claim.launch_env = self._orig_launch_env
        elif hasattr(run_phase2.gpu_claim, "launch_env"):
            del run_phase2.gpu_claim.launch_env
        os.environ.clear()
        os.environ.update(self._orig_environ)


class AppliesEnvOnGranted(GpuEnvAndNoticeTestCase):
    def test_granted_applies_env_when_cvd_is_unset(self):
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        run_phase2.gpu_claim.launch_env = lambda answer: dict(answer["env"])
        with mock.patch.object(run_phase2.gpu_claim, "check", return_value=GRANTED_WITH_ENV):
            run_phase2._check_gpu_right_of_way()
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "GPU-b")
        self.assertEqual(os.environ.get("CUDA_DEVICE_ORDER"), "PCI_BUS_ID")

    def test_granted_leaves_an_already_set_cvd_alone(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-already-pinned"
        run_phase2.gpu_claim.launch_env = mock.MagicMock(
            side_effect=AssertionError("launch_env must never be called when CVD is already set"))
        with mock.patch.object(run_phase2.gpu_claim, "check", return_value=GRANTED_WITH_ENV):
            run_phase2._check_gpu_right_of_way()  # must not raise
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-already-pinned")

    def test_unregistered_applies_no_env_even_if_one_were_present(self):
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        answer = dict(GRANTED_WITH_ENV, decision="unregistered")
        run_phase2.gpu_claim.launch_env = mock.MagicMock(
            side_effect=AssertionError("launch_env must never be called on unregistered"))
        with mock.patch.object(run_phase2.gpu_claim, "check", return_value=answer):
            run_phase2._check_gpu_right_of_way()
        self.assertNotIn("CUDA_VISIBLE_DEVICES", os.environ)

    def test_refused_applies_no_env(self):
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        answer = dict(GRANTED_WITH_ENV, decision="refused", message="held")
        run_phase2.gpu_claim.launch_env = mock.MagicMock(
            side_effect=AssertionError("launch_env must never be called on refused"))
        with mock.patch.object(run_phase2.gpu_claim, "check", return_value=answer):
            with mock.patch("sys.stderr", new_callable=io.StringIO):
                with self.assertRaises(SystemExit):
                    run_phase2._check_gpu_right_of_way()
        self.assertNotIn("CUDA_VISIBLE_DEVICES", os.environ)


class NoticePrinting(GpuEnvAndNoticeTestCase):
    def test_notice_is_printed_once_on_its_own_line(self):
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        run_phase2.gpu_claim.launch_env = lambda answer: dict(answer["env"])
        with mock.patch.object(run_phase2.gpu_claim, "check", return_value=GRANTED_WITH_ENV):
            with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                run_phase2._check_gpu_right_of_way()
        lines = [l for l in out.getvalue().splitlines() if l]
        self.assertIn(GRANTED_WITH_ENV["notice"], lines)
        self.assertEqual(lines.count(GRANTED_WITH_ENV["notice"]), 1)

    def test_no_notice_key_prints_nothing(self):
        with mock.patch.object(run_phase2.gpu_claim, "check", return_value={"decision": "granted"}):
            with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                run_phase2._check_gpu_right_of_way()
        self.assertEqual(out.getvalue(), "")

    def test_control_characters_in_the_notice_print_as_one_safe_line(self):
        hostile = "GPU traffic: VOYAGER 2\r\nruns on\tcard 1 only.\x07"
        answer = dict(GRANTED_WITH_ENV, notice=hostile)
        run_phase2.gpu_claim.launch_env = lambda ans: dict(ans["env"])
        with mock.patch.object(run_phase2.gpu_claim, "check", return_value=answer):
            with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                run_phase2._check_gpu_right_of_way()
        printed = out.getvalue()
        lines = [l for l in printed.splitlines() if l]
        self.assertEqual(len(lines), 1, lines)
        self.assertNotIn("\r", printed)
        self.assertNotIn("\x07", printed)
        self.assertIn("VOYAGER 2", lines[0])
        self.assertIn("card 1 only.", lines[0])

    def test_a_notice_that_is_only_control_characters_prints_nothing(self):
        answer = dict(GRANTED_WITH_ENV, notice="\r\n\t\x00")
        run_phase2.gpu_claim.launch_env = lambda ans: dict(ans["env"])
        with mock.patch.object(run_phase2.gpu_claim, "check", return_value=answer):
            with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                run_phase2._check_gpu_right_of_way()
        self.assertEqual(out.getvalue(), "")

    def test_a_non_string_notice_is_ignored_not_crashed_on(self):
        answer = dict(GRANTED_WITH_ENV, notice=12345)
        run_phase2.gpu_claim.launch_env = lambda ans: dict(ans["env"])
        with mock.patch.object(run_phase2.gpu_claim, "check", return_value=answer):
            with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                run_phase2._check_gpu_right_of_way()  # must not raise
        self.assertEqual(out.getvalue(), "")


class AdversarialEnvTests(GpuEnvAndNoticeTestCase):
    def test_env_of_the_wrong_type_is_ignored_and_warned(self):
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        answer = dict(GRANTED_WITH_ENV, env="not-a-mapping")
        run_phase2.gpu_claim.launch_env = lambda ans: {}
        with mock.patch.object(run_phase2.gpu_claim, "check", return_value=answer):
            with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                run_phase2._check_gpu_right_of_way()  # must not raise
        self.assertNotIn("CUDA_VISIBLE_DEVICES", os.environ)
        self.assertIn("not a mapping", err.getvalue())

    def test_launch_env_raising_is_caught_and_warned(self):
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        run_phase2.gpu_claim.launch_env = mock.MagicMock(side_effect=RuntimeError("helper blew up"))
        with mock.patch.object(run_phase2.gpu_claim, "check", return_value=GRANTED_WITH_ENV):
            with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                run_phase2._check_gpu_right_of_way()  # must not raise
        self.assertNotIn("CUDA_VISIBLE_DEVICES", os.environ)
        self.assertIn("launch_env failed", err.getvalue())

    def test_launch_env_returning_a_non_dict_is_ignored_and_warned(self):
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        run_phase2.gpu_claim.launch_env = lambda ans: "GPU-b"
        with mock.patch.object(run_phase2.gpu_claim, "check", return_value=GRANTED_WITH_ENV):
            with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                run_phase2._check_gpu_right_of_way()  # must not raise
        self.assertNotIn("CUDA_VISIBLE_DEVICES", os.environ)
        self.assertIn("did not return a mapping", err.getvalue())

    def test_launch_env_missing_entirely_is_caught_as_an_attribute_error(self):
        """Before T1's rewrite lands, run_phase2.gpu_claim has no launch_env
        attribute at all; the granted path must still not crash the run."""
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        if hasattr(run_phase2.gpu_claim, "launch_env"):
            del run_phase2.gpu_claim.launch_env
        with mock.patch.object(run_phase2.gpu_claim, "check", return_value=GRANTED_WITH_ENV):
            with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                run_phase2._check_gpu_right_of_way()  # must not raise
        self.assertNotIn("CUDA_VISIBLE_DEVICES", os.environ)
        self.assertIn("launch_env failed", err.getvalue())

    def test_env_keys_or_values_of_the_wrong_type_inside_a_dict_are_skipped_one_by_one(self):
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        os.environ.pop("CUDA_DEVICE_ORDER", None)
        run_phase2.gpu_claim.launch_env = lambda ans: {
            "CUDA_VISIBLE_DEVICES": "GPU-b", "CUDA_DEVICE_ORDER": 12345, 7: "bad-key"}
        with mock.patch.object(run_phase2.gpu_claim, "check", return_value=GRANTED_WITH_ENV):
            run_phase2._check_gpu_right_of_way()
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "GPU-b")
        self.assertNotIn("CUDA_DEVICE_ORDER", os.environ)

    def test_a_key_outside_the_allow_list_is_dropped_and_warned_never_applied(self):
        """An answer must never be able to set an arbitrary variable on this
        process (LD_PRELOAD is the sharpest example): only
        CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER are ever merged in, no
        matter what else a malformed or hostile "env" names. PATH is
        included as a second disallowed key, checked by value rather than
        by absence, since a real PATH is already set in every process."""
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        os.environ.pop("LD_PRELOAD", None)
        original_path = os.environ.get("PATH")
        run_phase2.gpu_claim.launch_env = lambda ans: {
            "CUDA_VISIBLE_DEVICES": "GPU-b", "LD_PRELOAD": "/tmp/evil.so", "PATH": "/tmp/evil:/bin"}
        with mock.patch.object(run_phase2.gpu_claim, "check", return_value=GRANTED_WITH_ENV):
            with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                run_phase2._check_gpu_right_of_way()
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "GPU-b")
        self.assertNotIn("LD_PRELOAD", os.environ)
        self.assertEqual(os.environ.get("PATH"), original_path)
        warning = err.getvalue()
        self.assertIn("LD_PRELOAD", warning)
        self.assertIn("PATH", warning)
        self.assertIn("dropped", warning)


# --- step2_export: the pinned cards hold the plan's gpu_mask, by PCI bus ------

# What nvidia-smi --query-gpu=index,uuid,pci.bus_id prints on this box, and
# what Metashape 2.2.2's enumGPUDevices() listed for the same two cards.
BUS_LINES = "0, GPU-a, 00000000:41:00.0\n1, GPU-b, 00000000:A1:00.0\n"
DEVICES = [{"name": "NVIDIA GeForce RTX 5090", "pci_bus_id": 65, "pci_domain_id": 0},
           {"name": "NVIDIA GeForce RTX 5090", "pci_bus_id": 161, "pci_domain_id": 0}]


class _Done:
    """A stand-in for subprocess.run's CompletedProcess."""

    def __init__(self, stdout="", returncode=0):
        self.stdout = stdout
        self.returncode = returncode


def _bus_run(stdout=BUS_LINES, returncode=0):
    """A stand-in nvidia-smi answering the bus query; records each command it gets."""
    def run(cmd, **kwargs):
        run.calls.append(list(cmd))
        return _Done(stdout, returncode)
    run.calls = []
    return run


def _never_run(cmd, **kwargs):
    """A runner that fails the test if step2_export asks nvidia-smi anything."""
    raise AssertionError(f"nvidia-smi must not be asked here: {cmd}")


class ExportGpuMaskTestCase(unittest.TestCase):
    """Base: a stand-in Metashape app and an environment restored after each test."""

    def setUp(self):
        self.app = types.SimpleNamespace(gpu_mask=0, cpu_enable=False, enumGPUDevices=lambda: list(DEVICES))
        self.ms = types.SimpleNamespace(app=self.app, Document=mock.MagicMock(
            side_effect=AssertionError("the psx must not be opened")))
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)

    def exporter(self, gpu_mask, psx="/nonexistent/MRS_T1_2023_2025.psx"):
        """An Exporter over a plan that carries only what the GPU mask and the open read."""
        plan = {"params": {"min_free_disk_gb": 1}, "output_folder": "/nonexistent/out", "psx": psx,
                "gpu_mask": gpu_mask}
        return step2_export.Exporter(self.ms, plan)


class BusToMask(ExportGpuMaskTestCase):
    def test_hex_bus_strings_with_or_without_a_domain(self):
        self.assertEqual(step2_export.pci_bus_number("00000000:41:00.0"), 65)
        self.assertEqual(step2_export.pci_bus_number("0000:A1:00.0"), 161)
        self.assertEqual(step2_export.pci_bus_number("a1:00.0"), 161)
        for bad in ("", "41", "zz:00.0", "00000000:41", "00000000:41:00.9", None, 65):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    step2_export.pci_bus_number(bad)

    def test_both_cards_one_card_and_a_card_metashape_does_not_list(self):
        self.assertEqual(step2_export.metashape_gpu_mask([65, 161], DEVICES), 3)
        self.assertEqual(step2_export.metashape_gpu_mask([65], list(reversed(DEVICES))), 2)
        with self.assertRaises(step2_export.Refused) as ctx:
            step2_export.metashape_gpu_mask([65, 161], [DEVICES[1], {"pci_bus_id": "65"}, "odd"])
        self.assertIn("65", str(ctx.exception))

    def test_uuids_and_indexes_map_to_their_bus_and_a_missing_card_refuses(self):
        self.assertEqual(step2_export.assigned_card_buses(" GPU-b , 0 ", _bus_run()), [161, 65])
        with self.assertRaises(step2_export.Refused) as ctx:
            step2_export.assigned_card_buses("GPU-gone", _bus_run())
        self.assertIn("GPU-gone", str(ctx.exception))
        for run in (_bus_run(returncode=9), _bus_run("0, GPU-a\n"), _bus_run("")):
            with self.subTest(run=run):
                with self.assertRaises(step2_export.Refused):
                    step2_export.assigned_card_buses("GPU-a", run)


class HeldGpuMask(ExportGpuMaskTestCase):
    def test_a_cpu_run_touches_no_card_and_asks_nothing(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-b"
        self.app.enumGPUDevices = mock.MagicMock(side_effect=AssertionError("no enumeration on a CPU run"))
        self.assertEqual(self.exporter(0).gpu_mask(run=_never_run), 0)

    def test_without_a_pin_the_plan_mask_stands(self):
        self.app.enumGPUDevices = mock.MagicMock(side_effect=AssertionError("no enumeration without a pin"))
        self.assertEqual(self.exporter(3).gpu_mask(run=_never_run), 3)

    def test_a_pin_keeps_only_the_plan_bits_on_the_pinned_card(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-b"
        self.assertEqual(self.exporter(3).gpu_mask(run=_bus_run()), 2)
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-a,GPU-b"
        self.assertEqual(self.exporter(3).gpu_mask(run=_bus_run()), 3)

    def test_a_plan_mask_naming_none_of_the_pinned_cards_refuses(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-b"
        with self.assertRaises(step2_export.Refused) as ctx:
            self.exporter(1).gpu_mask(run=_bus_run())
        self.assertIn("GPU-b", str(ctx.exception))

    def test_open_document_refuses_a_missing_card_before_the_psx_opens(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-gone"
        exporter = self.exporter(3)
        with mock.patch.object(step2_export.subprocess, "run", _bus_run()):
            with self.assertRaises(step2_export.Refused) as ctx:
                exporter.open_document()
        self.assertIn("GPU-gone", str(ctx.exception))
        self.assertEqual(self.app.gpu_mask, 0)
        self.ms.Document.assert_not_called()

    def test_open_document_sets_the_held_mask(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-a"
        self.ms.Document = mock.MagicMock(return_value=types.SimpleNamespace(open=lambda *a, **k: None,
                                                                             read_only=False))
        with mock.patch.object(step2_export.subprocess, "run", _bus_run()):
            self.exporter(3).open_document()
        self.assertEqual(self.app.gpu_mask, 1)
        self.assertTrue(self.app.cpu_enable)


if __name__ == "__main__":
    unittest.main()
