import os
import sys
import unittest
from types import SimpleNamespace

from paired_cpu import BenchError, peak_rss_mb_from_rusage, run_cmd_rss


class RssTest(unittest.TestCase):
    def test_peak_rss_unit_conversion(self):
        expected = 2048.0 / (1024 * 1024) if sys.platform == "darwin" else 2048.0 / 1024
        self.assertAlmostEqual(
            peak_rss_mb_from_rusage(SimpleNamespace(ru_maxrss=2048)), expected
        )
        self.assertIsNone(peak_rss_mb_from_rusage(SimpleNamespace(ru_maxrss=0)))
        self.assertIsNone(peak_rss_mb_from_rusage(SimpleNamespace()))

    @unittest.skipUnless(hasattr(os, "wait4"), "os.wait4 unavailable on this platform")
    def test_wait4_measures_only_that_child(self):
        cp, rss = run_cmd_rss(
            [sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr)"],
            30, "python child",
        )
        self.assertEqual(cp.returncode, 0)
        self.assertEqual(cp.stdout, "out\n")
        self.assertEqual(cp.stderr, "err\n")
        self.assertIsNotNone(rss)
        self.assertGreater(rss, 0.0)

    @unittest.skipUnless(hasattr(os, "wait4"), "os.wait4 unavailable on this platform")
    def test_wait4_timeout_kills_child(self):
        with self.assertRaisesRegex(BenchError, "timed out"):
            run_cmd_rss([sys.executable, "-c", "import time; time.sleep(10)"], 1, "sleeper")


if __name__ == "__main__":
    unittest.main()
