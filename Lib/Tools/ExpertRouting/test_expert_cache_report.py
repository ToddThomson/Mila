#!/usr/bin/env python3
"""The expert cache report's own tests: the trace format, each cache's eviction, and the report end to end.

    python test_expert_cache_report.py
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import expert_cache_report as report


def steps_of(layer_rows: list[tuple[str, list[int]]], pass_kind: int = report.PASS_DECODE) -> list[report.Step]:
    return [report.Step(pass_kind, layer, [(layer, expert) for expert in sorted(set(row))], 1, "all")
            for layer, row in layer_rows]


def hits(cache, keys) -> list[bool]:
    return [cache.access(key, position) for position, key in enumerate(keys)]


class TraceFormatTests(unittest.TestCase):

    def test_written_trace_reads_back(self):
        writer = report.TraceWriter("conversation", "master")
        writer.routing(report.PASS_PREFILL, "net.tf_layer_0.ffn.router", 8, 2, [[3, 7], [1, 0]],
                       [[0.75, 0.25], [0.5, 0.5]])
        writer.tag("conversation", "worker")
        writer.routing(report.PASS_DECODE, "net.tf_layer_1.ffn.router", 8, 2, [[5, 6]])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.mert"
            writer.save(path)
            trace = report.read_trace(path)

        self.assertEqual(trace.layers, ["net.tf_layer_0.ffn.router", "net.tf_layer_1.ffn.router"])
        self.assertEqual(len(trace.routings), 2)

        prefill, decode = trace.routings
        self.assertEqual(prefill.pass_kind, report.PASS_PREFILL)
        self.assertEqual(prefill.row(1), [1, 0])
        self.assertEqual(prefill.weights, [0.75, 0.25, 0.5, 0.5])
        self.assertEqual(prefill.role, "master")
        self.assertEqual(decode.role, "worker")
        self.assertEqual(decode.layer, "net.tf_layer_1.ffn.router")
        self.assertIsNone(decode.weights)

    def test_truncated_trace_is_refused(self):
        writer = report.TraceWriter()
        writer.routing(report.PASS_DECODE, "router", 8, 2, [[1, 2]])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.mert"
            path.write_bytes(bytes(writer.buffer[:-1]))

            with self.assertRaises(report.TraceError):
                report.read_trace(path)

    def test_other_version_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.mert"
            path.write_bytes(report.MAGIC + b"\x02\x00\x00\x00")

            with self.assertRaises(report.TraceError):
                report.read_trace(path)

    def test_unlabelled_routing_is_classified_by_rows(self):
        single = report.Routing(report.PASS_UNLABELLED, "r", 8, 2, 1, [1, 2], None, "", "", "")
        several = report.Routing(report.PASS_UNLABELLED, "r", 8, 2, 2, [1, 2, 3, 4], None, "", "", "")

        self.assertEqual(report.classify(single, "rows"), report.PASS_DECODE)
        self.assertEqual(report.classify(several, "rows"), report.PASS_PREFILL)
        self.assertIsNone(report.classify(single, "drop"))


class CacheTests(unittest.TestCase):

    def test_lru_evicts_the_least_recently_used(self):
        # c evicts b, then b evicts a: the last a misses.
        self.assertEqual(hits(report.LruCache(2), ["a", "b", "a", "c", "b", "a"]),
                         [False, False, True, False, False, False])

    def test_layer_lru_keeps_layers_apart(self):
        cache = report.LayerLruCache(2, 2)
        keys = [("x", 1), ("y", 1), ("x", 2), ("y", 1), ("x", 1)]

        self.assertEqual(hits(cache, keys), [False, False, False, True, False])

    def test_lfu_keeps_the_most_used(self):
        self.assertEqual(hits(report.LfuCache(2), ["a", "a", "b", "c", "a", "b"]),
                         [False, True, False, False, True, False])

    def test_optimal_evicts_the_furthest_next_use(self):
        keys = ["a", "b", "c", "a", "b"]
        sequence = [(position, key) for position, key in enumerate(keys)]
        cache = report.OptimalCache(2, report.next_uses(sequence))

        # c is needed never again, so it bypasses and a and b stay.
        self.assertEqual(hits(cache, keys), [False, False, False, True, True])

    def test_optimal_never_hits_less_than_any_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.mert"
            report.synthetic_trace(path, layers=4, experts=32, top_k=4, turns=2, prompt_tokens=20, decode_tokens=60,
                                   chunk=8)
            steps = report.steps_from([report.read_trace(path)], "all", "rows")

        for capacity in (8, 24, 64):
            best = report.simulate(steps, "optimal", capacity, 4, "touch", 0.5, 0.5, 0)

            for policy in ("lru", "lru-layer", "lfu", "pinned-oracle", "pinned-layer-oracle"):
                tally = report.simulate(steps, policy, capacity, 4, "touch", 0.5, 0.5, 0)

                self.assertGreaterEqual(best.decode_hits + best.prefill_hits, tally.decode_hits + tally.prefill_hits,
                                        f"{policy} at {capacity}")

    def test_cache_of_every_expert_misses_only_once_each(self):
        steps = steps_of([("x", [1, 2]), ("y", [1, 3]), ("x", [2, 4]), ("y", [3, 1])])
        tally = report.simulate(steps, "lru", 100, 2, "touch", 0.5, 0.5, 0)

        self.assertEqual(tally.decode_accesses, 8)
        self.assertEqual(tally.decode_misses, 5)
        self.assertEqual(tally.decode_steps, 2)

    def test_pinned_oracle_pins_the_most_used(self):
        steps = steps_of([("x", [1]), ("x", [1]), ("x", [2]), ("x", [1])])
        tally = report.simulate(steps, "pinned-oracle", 1, 1, "touch", 0.5, 0.5, 0)

        self.assertEqual(tally.decode_hits, 3)

    def test_trained_policy_is_scored_after_its_training_part(self):
        steps = steps_of([("x", [1]), ("x", [1]), ("x", [2]), ("x", [2])])
        tally = report.simulate(steps, "pinned-train", 1, 1, "touch", 0.5, 0.5, 0)

        # Ranked on the first two steps, which pin expert 1; the two scored steps want expert 2.
        self.assertEqual(tally.decode_accesses, 2)
        self.assertEqual(tally.decode_hits, 0)

    def test_bypassed_prefill_leaves_the_cache_cold(self):
        steps = steps_of([("x", [1, 2])], report.PASS_PREFILL) + steps_of([("x", [1, 2])])
        touched = report.simulate(steps, "lru", 4, 1, "touch", 0.5, 0.5, 0)
        bypassed = report.simulate(steps, "lru", 4, 1, "bypass", 0.5, 0.5, 0)

        self.assertEqual(touched.decode_hits, 2)
        self.assertEqual(bypassed.decode_hits, 0)

    def test_warmup_steps_are_loaded_but_not_scored(self):
        steps = steps_of([("x", [1]), ("x", [1]), ("x", [1])])
        tally = report.simulate(steps, "lru", 1, 1, "touch", 0.5, 0.5, 1)

        self.assertEqual(tally.decode_accesses, 2)
        self.assertEqual(tally.decode_hits, 2)


class ReportTests(unittest.TestCase):

    def test_report_writes_json_and_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            trace = folder / "synthetic.mert"
            report.synthetic_trace(trace, layers=3, experts=16, top_k=2, turns=2, prompt_tokens=10, decode_tokens=20,
                                   chunk=4)

            status = report.main([str(trace), "--sizes", "2,4", "--gb", "0.01", "--by", "role",
                                  "--json", str(folder / "report.json"), "--csv", str(folder / "report.csv")])

            self.assertEqual(status, 0)

            written = json.loads((folder / "report.json").read_text())
            self.assertEqual({group["group"] for group in written["groups"]}, {"master", "worker"})
            self.assertEqual(len(written["groups"][0]["rows"]), 3 * len(report.POLICIES))

            lines = (folder / "report.csv").read_text().splitlines()
            self.assertEqual(len(lines), 1 + 2 * 3 * len(report.POLICIES))

    def test_expert_bytes_default_is_gemma_26b_at_q4_0(self):
        self.assertEqual(report.GEMMA_26B_Q4_0_EXPERT_BYTES, 3345408)


if __name__ == "__main__":
    unittest.main()
