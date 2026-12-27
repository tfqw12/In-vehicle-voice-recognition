"""CPU-only checks for source isolation, local projection and paired summaries."""

import csv
import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts.target_benchmark import stage7_controlled_source_mixture as source


class ControlledSourceMetricsTests(unittest.TestCase):
    def test_silent_exact_and_empty_projection_have_no_finite_score(self):
        ref = np.sin(np.linspace(0, 20, 1600))
        self.assertIsNone(source.si_sdr(ref, ref))
        self.assertIsNone(source.si_sdr(ref, ref * 0))
        self.assertIsNone(source.si_sdr([], []))

    def test_local_projection_uses_only_masked_samples_and_is_gain_invariant(self):
        target = np.array([1.0, -1.0, 1.0, -1.0, 500.0])
        competitor = np.array([2.0, 2.0, -2.0, -2.0, 1000.0])
        mask = np.array([True, True, True, True, False])
        result = source.source_energy(target, competitor, mask)
        self.assertAlmostEqual(result["target_power_share"], 0.2)
        self.assertAlmostEqual(result["competitor_power_share"], 0.8)
        self.assertAlmostEqual(result["target_si_sdr_db"], -10 * np.log10(4))
        self.assertAlmostEqual(
            source.si_sdr(3 * (target + competitor)[mask], competitor[mask]), 10 * np.log10(4)
        )

    def test_cross_term_closes_energy_budget(self):
        target = np.ones(100)
        mask = np.zeros(100, dtype=bool)
        mask[25:75] = True
        result = source.source_energy(target, target, mask)
        self.assertEqual(result["target_component_energy"], 50.0)
        self.assertEqual(result["competitor_component_energy"], 50.0)
        self.assertEqual(result["cross_term_energy"], 100.0)
        self.assertEqual(result["mixture_energy"], 200.0)

    def test_competitor_guard(self):
        own = [dict(start=100.0, end=101.0, text="yes")]
        for start in [100.5, 101.09]:
            self.assertFalse(source.solo_intervals(own, [dict(start=start, end=102.0, text="voice")]))
        self.assertEqual(source.solo_intervals(own, [dict(start=101.11, end=102.0, text="voice")]), own)
        self.assertFalse(source.solo_intervals([dict(start=88.0, end=89.0, text="voice")], []))

    def test_donors_are_distinct_and_speaker_sets_disjoint(self):
        pool = [
            dict(session=k, source=k, people=set(k), speaker=k[0], seconds=d, interval=[90, 90 + d])
            for k in ("ab", "cd")
            for d in (1.5, 1.6)
        ]
        pairs = list(source.pair_sources(pool))
        self.assertEqual(len(pairs), 2)
        self.assertEqual(len({id(x) for pair in pairs for x in pair}), 4)
        for a, b in pairs:
            self.assertNotEqual(a["session"], b["session"])
            self.assertTrue(a["people"].isdisjoint(b["people"]))

    def test_requested_rms_after_padding_and_truncation(self):
        for n in (300, 600):
            waves = [np.sin(np.arange(500)).astype("f"), np.cos(np.arange(n)).astype("f")]
            with patch.object(source, "read_slice", side_effect=waves):
                mix, t, c, _ = source.make_components(
                    dict(
                        target_source="a",
                        competitor_source="b",
                        target_interval=[0, 1],
                        competitor_interval=[0, 1],
                        condition="overlap_plus6db",
                    )
                )
            self.assertAlmostEqual(20 * np.log10(source.rms(c) / source.rms(t)), 6.0, places=4)
            self.assertAlmostEqual(float(np.max(np.abs(mix))), 0.9, places=5)
            np.testing.assert_array_equal(mix, t + c)

    def test_counterfactuals_require_positive_dual_source_support(self):
        for condition, count in [("target_only", 2), ("competitor_only", 1), ("overlap_0db", 0)]:
            self.assertEqual(
                source.methods_for(dict(condition=condition, added_samples=count)), source.METHODS
            )
        self.assertEqual(len(source.methods_for(dict(condition="overlap_0db", added_samples=1))), 8)

    def test_paired_aggregation_counts_each_mixture_once(self):
        rows = []
        for i, n, errors in [(1, 2, [0, 2, 1, 1]), (2, 8, [0, 0, 3, 3])]:
            for method, e in zip(("hard_025", "fallback", "add_target", "add_competitor"), errors):
                rows.append(
                    dict(
                        example_id_hash=str(i),
                        split="Eval1",
                        pair_id=i,
                        session_id_hash="A",
                        condition="overlap_0db",
                        method=method,
                        added_samples=10,
                        added_target_component_energy=1,
                        added_competitor_component_energy=i,
                        competitor_power_share=i / (1 + i),
                        reference_units=n,
                        errors=e,
                        insertions=e,
                        substitutions=0,
                        deletions=0,
                    )
                )
        pooled = next(
            r
            for r in source.paired_contrasts(rows)
            if r["split"] == "Pooled" and r["condition"] == "all_overlap" and r["subset"] == "added"
        )
        self.assertEqual(pooled["reference_units"], 10)
        self.assertEqual(pooled["added_samples"], 20)
        self.assertAlmostEqual(pooled["competitor_energy_share"], 0.6)
        self.assertEqual(pooled["fallback_delta_pp"], 20)
        self.assertEqual(pooled["add_target_delta_insertions"], 4)

    def test_refuse_duplicate_routes(self):
        row = dict(example_id="a")
        with self.assertRaises(ValueError):
            source.checked_routes([row], dict(complete=True, records=[row, row]))


class PublicSourceAudit(unittest.TestCase):
    def test_public_source_results_without_audio_or_gpu(self):
        root = source.PUBLIC
        with (root / "controlled_source_task_metrics.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        report = json.loads((root / "controlled_source_report.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rows), report["waveform_tasks"])
        grouped = {}
        for row in rows:
            method = row["method"]
            record = grouped.setdefault(row["example_id_hash"], {})
            self.assertNotIn(method, record)
            record[method] = row
            self.assertEqual(
                int(row["errors"]),
                sum(int(row[k]) for k in ("substitutions", "deletions", "insertions")),
            )
            if int(row["silent_input"]):
                self.assertEqual(row["nonempty_output"], "0")
        self.assertEqual(len(grouped), 870)
        self.assertEqual(len({x["pair_id"] for x in rows}), 145)
        self.assertEqual(len({x["session_id_hash"] for x in rows}), 25)
        affected = []
        for item in grouped.values():
            f = item["fallback"]
            self.assertEqual(len({x["reference_units"] for x in item.values()}), 1)
            positive = int(f["added_samples"]) > 0 and f["condition"].startswith("overlap")
            self.assertEqual(set(item), set(source.METHODS + (source.ADDITIONAL if positive else ())))
            if positive:
                affected.append(item)
            e = sum(
                float(f[k])
                for k in (
                    "added_target_component_energy",
                    "added_competitor_component_energy",
                    "added_cross_term_energy",
                )
            )
            np.testing.assert_allclose(e, float(f["added_mix_energy"]), rtol=1e-5, atol=1e-10)
        selected = report["overlap_added"]
        self.assertEqual(len(affected), selected["examples"])
        self.assertEqual(len(affected), 36)
        t, c = [
            sum(float(x["fallback"][f"added_{k}_component_energy"]) for x in affected)
            for k in ("target", "competitor")
        ]
        self.assertAlmostEqual(c / (t + c), selected["competitor_energy_share"])
        denominator = sum(int(x["hard_025"]["reference_units"]) for x in affected)
        for m in ("hard_025", "fallback", "add_target", "add_competitor"):
            self.assertAlmostEqual(
                sum(int(x[m]["errors"]) for x in affected) / denominator, selected[m + "_cer"]
            )


if __name__ == "__main__":
    unittest.main()
