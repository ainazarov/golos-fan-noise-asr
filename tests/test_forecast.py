from datetime import datetime, timedelta
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forecast import build_forecast


class ForecastTests(unittest.TestCase):
    def inputs(self):
        golos = {"splits": {"train": {"recordings": 17, "hours": 1.0}}}
        sova = {"splits": {"train_mixed": {"recordings": 33, "hours": 2.0}}}
        benchmark = {"status": "complete", "mel_bins": 128, "results": {
            name: {"status": "passed", "batch_size": 16, "precision": 32, "mean_seconds_per_step": rate}
            for name, rate in (("golos", 2.0), ("mixed", 3.0), ("mixed_noise", 4.0))
        }}
        configs = {phase: {
            "trainer": {"max_epochs": epochs, "precision": 32},
            "model": {"train_ds": {"batch_size": 16}, "preprocessor": {"features": 128}, "encoder": {"feat_in": 128}},
        } for phase, epochs in (("baseline", 10), ("mixed", 25), ("noise", 5))}
        return golos, sova, benchmark, configs

    def test_ceiling_steps_and_sequential_finishes(self):
        start = datetime.fromisoformat("2026-11-19T13:00:00+00:00")
        report = build_forecast(*self.inputs(), start, allowance=0.15)
        self.assertEqual(report["total_epochs"], 40)
        self.assertEqual(report["phase_order"], ["baseline", "mixed", "noise"])
        self.assertEqual(report["stages"]["baseline"]["steps_per_epoch"], 2)
        self.assertEqual(report["stages"]["mixed"]["steps_per_epoch"], 3)
        self.assertEqual(report["stages"]["noise"]["steps_per_epoch"], 3)
        expected_seconds = {"baseline": 10 * 2 * 2, "mixed": 25 * 3 * 3, "noise": 5 * 3 * 4}
        cumulative = 0
        for phase, seconds in expected_seconds.items():
            cumulative += seconds
            stage = report["stages"][phase]
            self.assertAlmostEqual(stage["training_only_hours"], seconds / 3600)
            self.assertEqual(datetime.fromisoformat(stage["training_only_finish_moscow"]), start + timedelta(seconds=cumulative))
            self.assertEqual(datetime.fromisoformat(stage["planning_finish_moscow"]), start + timedelta(seconds=cumulative * 1.15))
        self.assertAlmostEqual(report["total_training_only_hours"], 325 / 3600)
        self.assertAlmostEqual(report["total_planning_hours"], 325 * 1.15 / 3600)
        self.assertEqual(report["planning_finish_moscow"], report["stages"]["noise"]["planning_finish_moscow"])
        self.assertEqual(report["hypothetical_start_moscow"], "2026-11-19T16:00:00+03:00")
        self.assertFalse(report["actual_training_started"])

    def test_rejects_invalid_start_and_allowance(self):
        for start in ("2026-11-19T16:00:00", "not-a-date", datetime(2026, 11, 19)):
            with self.subTest(start=start), self.assertRaises(ValueError):
                build_forecast(*self.inputs(), start)
        for allowance in (-0.01, float("nan"), float("inf")):
            with self.subTest(allowance=allowance), self.assertRaises(ValueError):
                build_forecast(*self.inputs(), "2026-11-19T16:00:00+03:00", allowance)

    def test_accumulation_counts_partial_final_update_without_doubling_runtime(self):
        golos, sova, benchmark, configs = self.inputs()
        for config in configs.values():
            config["trainer"]["accumulate_grad_batches"] = 2
        for result in benchmark["results"].values():
            result["accumulate_grad_batches"] = 2
            result["mean_seconds_per_batch"] = result["mean_seconds_per_step"]
            result["mean_seconds_per_step"] *= 2
        report = build_forecast(golos, sova, benchmark, configs, "2026-11-20T12:00:00+03:00")
        baseline, mixed = report["stages"]["baseline"], report["stages"]["mixed"]
        self.assertEqual(baseline["batches_per_epoch"], 2)
        self.assertEqual(baseline["optimizer_steps_per_epoch"], 1)
        self.assertEqual(mixed["batches_per_epoch"], 3)
        self.assertEqual(mixed["optimizer_steps_per_epoch"], 2)
        self.assertEqual(mixed["effective_batch_size"], 32)
        self.assertAlmostEqual(report["total_training_only_hours"], 325 / 3600)

    def test_filtered_counts_replace_original_manifest_sizes(self):
        golos, sova, benchmark, configs = self.inputs()
        for config in configs.values():
            config["model"]["train_ds"]["max_duration"] = 10
        for result in benchmark["results"].values():
            result["max_duration"] = 10
        duration_audit = {"max_duration": 10, "splits": {
            "train": {"recordings": 16, "hours": 0.8},
            "train_mixed": {"recordings": 17, "hours": 1.4},
        }}
        report = build_forecast(golos, sova, benchmark, configs, "2026-11-20T12:00:00+03:00",
                                duration_audit=duration_audit)
        self.assertEqual(report["stages"]["baseline"]["steps_per_epoch"], 1)
        self.assertEqual(report["stages"]["mixed"]["steps_per_epoch"], 2)
        self.assertEqual(report["stages"]["noise"]["train_recordings"], 17)
        self.assertEqual(report["stages"]["noise"]["train_hours"], 1.4)
        self.assertAlmostEqual(report["total_training_only_hours"], (10 * 2 + 25 * 2 * 3 + 5 * 2 * 4) / 3600)
        with self.assertRaisesRegex(ValueError, "filtered training counts"):
            build_forecast(golos, sova, benchmark, configs, "2026-11-20T12:00:00+03:00")
        duration_audit["max_duration"] = 20
        with self.assertRaisesRegex(ValueError, "duration audit"):
            build_forecast(golos, sova, benchmark, configs, "2026-11-20T12:00:00+03:00",
                           duration_audit=duration_audit)

    def test_rejects_stale_benchmark_after_batch_or_accumulation_change(self):
        for field, value in (("accumulate_grad_batches", 2), ("batch_size", 32)):
            inputs = self.inputs()
            config = inputs[3]["baseline"]
            if field == "batch_size":
                config["model"]["train_ds"][field] = value
            else:
                config["trainer"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "differs from benchmark"):
                build_forecast(*inputs, "2026-11-20T12:00:00+03:00")

    def test_rejects_stale_benchmark_duration_even_when_counts_match(self):
        golos, sova, benchmark, configs = self.inputs()
        for config in configs.values():
            config["model"]["train_ds"]["max_duration"] = 10
        duration_audit = {"max_duration": 10, "splits": {
            "train": golos["splits"]["train"], "train_mixed": sova["splits"]["train_mixed"],
        }}
        for old_cap in (None, 20):
            benchmark["results"]["golos"]["max_duration"] = old_cap
            with self.subTest(old_cap=old_cap), self.assertRaisesRegex(ValueError, "maximum duration differs"):
                build_forecast(golos, sova, benchmark, configs, "2026-11-20T12:00:00+03:00",
                               duration_audit=duration_audit)

    def test_rejects_invalid_accumulation_and_batch_timing(self):
        for invalid in (0, -1, True, 1.5):
            inputs = self.inputs()
            inputs[3]["baseline"]["trainer"]["accumulate_grad_batches"] = invalid
            with self.subTest(accumulation=invalid), self.assertRaisesRegex(ValueError, "positive integer"):
                build_forecast(*inputs, "2026-11-20T12:00:00+03:00")
        inputs = self.inputs()
        inputs[2]["results"]["golos"]["mean_seconds_per_batch"] = float("nan")
        with self.assertRaisesRegex(ValueError, "seconds per batch"):
            build_forecast(*inputs, "2026-11-20T12:00:00+03:00")


if __name__ == "__main__":
    unittest.main()
