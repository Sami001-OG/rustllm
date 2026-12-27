import unittest

from paired_stats import summarize


def samples(a, b):
    return {name: {"prefill_tok_s": values, "decode_tok_s": values}
            for name, values in (("rustllm", a), ("llama_cpp", b))}


class PairedStatsTest(unittest.TestCase):
    def test_pairing_before_median(self):
        stats = summarize(samples([1, 5, 100], [1, 99, 98]))["decode"]
        self.assertEqual(stats["median_pair_delta"], 0)
        self.assertEqual((stats["wins"], stats["ties"]), (1, 1))
        self.assertIsNone(stats["ci95"])

    def test_exact_interval_ranks(self):
        for n, bounds in [(5, None), (6, [1, 6]), (10, [2, 9]), (24, [7, 18])]:
            stats = summarize(samples(list(range(n + 1, 1, -1)), [1] * n))
            self.assertEqual(stats["prefill"]["ci95"], bounds)

    def test_invalid_measurements(self):
        for invalid in ([], [1, 2], [False], [0], [-1], ["2"], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                summarize(samples(invalid, [1]))


if __name__ == "__main__":
    unittest.main()
