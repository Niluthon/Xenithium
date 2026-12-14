"""Host checks for result validation/ranking and safe runner command construction; no GPU or packages."""
import copy
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

SPEC = importlib.util.spec_from_file_location("tp1_gu_sweep", Path(__file__).resolve().parents[1] / "scripts/tp1-gu-sweep.py")
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def metadata(profile=False):
    return {"type": "meta", "schema": 1, "baseline_split": 8, "steps": 4, "profile": profile, "graphs": False,
            "contexts": [8192], "shapes": [{"seqs": 1, "rows": 4}], "rounds": 2, "splits": [4, 8]}


def trials():
    out = []
    for rep in range(2):
        for order, role, split, time in [(0, "before", 8, 10.0), (1, "candidate", 4, 9.0), (2, "after", 8, 12.0)]:
            out.append({"type": "trial", "context": 8192, "seqs": 1, "rows": 4, "round": rep, "order": order,
                        "role": role, "split": split, "median_ms": time, "samples_ms": [time] * 4,
                        "timed_position": 8209, "graph_count": 0, "audit_unequal": 0, "audit_max_abs": 0.0,
                        "audit_relative_rms": 0.0, "audit_rows": 4, "audit_picks_equal": 4,
                        "gpu_ms": {"gate_up": 3.0, "span": 8.0}})
    return out


def write_phase(root, name, profile=False, complete=True, graphs=False):
    meta = metadata(profile)
    meta["graphs"] = graphs
    rows = [meta] + trials()
    if graphs:
        for r in rows[1:]:
            r["graph_count"] = 4
    if complete:
        rows.append({"type": "complete"})
    path = root / (name + ".jsonl")
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


class SweepTests(unittest.TestCase):
    def test_interpolates_baseline_anchors(self):
        rows = RUNNER.paired_results(metadata(), trials())
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["baseline_ms"], 11)
        self.assertAlmostEqual(rows[0]["delta_pct"], (9 / 11 - 1) * 100)
        self.assertAlmostEqual(rows[0]["anchor_drift_pct"], 20)

    def test_rejects_mismatched_history(self):
        rows = trials()
        rows[1]["timed_position"] += 1
        with self.assertRaisesRegex(ValueError, "different context"):
            RUNNER.paired_results(metadata(), rows)

    def test_rejects_missing_round_and_candidate(self):
        with self.assertRaisesRegex(ValueError, "round groups"):
            RUNNER.paired_results(metadata(), trials()[:3])
        rows = trials()
        del rows[1]
        with self.assertRaisesRegex(ValueError, "split candidates"):
            RUNNER.paired_results(metadata(), rows)

    def test_rejects_duplicate_anchor(self):
        rows = trials()
        rows.append(copy.deepcopy(rows[0]))
        with self.assertRaisesRegex(ValueError, "one baseline anchor"):
            RUNNER.paired_results(metadata(), rows)

    def test_rejects_incomplete_phase(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_phase(Path(tmp), "eager", complete=False)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                RUNNER.read_phase(path)

    def test_rejects_nonfinite_times_and_unrepeatable_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_phase(Path(tmp), "eager")
            rows = [metadata()] + trials() + [{"type": "complete"}]
            rows[1]["samples_ms"][0] = float("nan")
            path.write_text("\n".join(json.dumps(r) for r in rows))
            with self.assertRaisesRegex(ValueError, "invalid step samples"):
                RUNNER.read_phase(path)
            rows[1] = trials()[0]
            rows[1]["audit_unequal"] = 1
            path.write_text("\n".join(json.dumps(r) for r in rows))
            with self.assertRaisesRegex(ValueError, "baseline output"):
                RUNNER.read_phase(path)

    def test_profile_wall_times_never_enter_ranking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_phase(root, "profile", profile=True)
            write_phase(root, "eager")
            write_phase(root, "graphs", graphs=True)
            self.assertTrue(RUNNER.analyze(root))
            result = json.loads((root / "analysis.json").read_text())
            self.assertEqual(len(result["summary"]), 2)
            self.assertEqual(result["summary"][0]["rounds"], 2)
            self.assertEqual(len(result["profiles"]), 6)
            self.assertTrue((root / "RESULTS.md").is_file())

    def test_graph_mode_requires_recorded_graphs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_phase(Path(tmp), "graphs")
            text = path.read_text().replace('"graphs": false', '"graphs": true')
            path.write_text(text)
            with self.assertRaisesRegex(ValueError, "did not record"):
                RUNNER.read_phase(path)

    def test_missing_phase_is_not_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_phase(root, "eager")
            self.assertFalse(RUNNER.analyze(root))
            result = json.loads((root / "analysis.json").read_text())
            self.assertIn("Missing graphs.jsonl", result["errors"])

    def test_dry_run_and_drafter_requirement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model with spaces"
            model.mkdir()
            (model / "config.json").write_text("{}")
            prompt = root / "prompt.txt"
            prompt.write_text("example source text")
            common = ["--model", str(model), "--prompt", str(prompt), "--dry-run"]
            with self.assertRaises(SystemExit) as exc, contextlib.redirect_stderr(io.StringIO()):
                RUNNER.main(common + ["--shapes", "1x16"])
            self.assertEqual(exc.exception.code, 2)
            out = root / "out"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(RUNNER.main(common + ["--out", str(out)]), 0)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(len(manifest["commands"]), 3)
            name, cmd = manifest["commands"][0]
            self.assertEqual(name, "profile")
            self.assertEqual(cmd[cmd.index("--model") + 1], str(model.resolve()))
            self.assertEqual(cmd[cmd.index("--graphs") + 1], "0")
            self.assertEqual(cmd[cmd.index("--profile") + 1], "1")
            self.assertEqual(manifest["selected_env"]["XEN_TP1_MIX_NORM"], "0")

    def test_failed_probe_preserves_logs_and_nonzero_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text("{}")
            prompt = root / "prompt.txt"
            prompt.write_text("example source text")
            out = root / "failed-run"
            args = ["--model", str(model), "--prompt", str(prompt), "--out", str(out), "--probe", str(root / "missing-probe")]
            with mock.patch.object(RUNNER, "command_output", return_value={}), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(RUNNER.main(args), 1)
            status = json.loads((out / "status.json").read_text())
            self.assertFalse(status["complete"])
            self.assertTrue(status["error"])
            self.assertTrue((out / "profile.log").exists())
            self.assertTrue((out / "RESULTS.md").exists())


if __name__ == "__main__":
    unittest.main()
