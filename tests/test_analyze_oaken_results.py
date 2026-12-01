import tempfile
import unittest
from pathlib import Path

from scripts.analyze_oaken_results import parse_logs


class ParseLogsValidationTests(unittest.TestCase):
    def test_malformed_metric_and_sparsity_are_reported_without_crashing(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temp:
            root = Path(temp)
            (root / "original").mkdir()
            (root / "oaken").mkdir()
            (root / "original" / "smollm2-360m-piqa-baseline.txt").write_text(
                "Batch size: 8\n{'piqa': {'acc,none': broken, 'acc_stderr,none': 0.1}}\n",
                encoding="utf-8",
            )
            (root / "oaken" / "smollm2-360m-piqa-0.04_0.90_0.06-nanfix.txt").write_text(
                "Batch size: 8\n"
                "{'piqa': {'acc,none': 0.7, 'acc_stderr,none': 0.1}}\n"
                "Decoder 0 Sparsity: Key - [0.1, broken, 0.8], Value - [0.1, 0.8, 0.1]\n",
                encoding="utf-8",
            )

            metrics, sparsity, warnings, _, _ = parse_logs(root)

        self.assertEqual(len(metrics), 2)
        self.assertFalse(next(row for row in metrics if row["method"] == "original")["valid"])
        self.assertTrue(any(not row["valid"] for row in sparsity))
        self.assertTrue(any("Malformed acc,none value" in warning for warning in warnings))
        self.assertTrue(any("Invalid key sparsity vector" in warning for warning in warnings))


if __name__ == "__main__":
    unittest.main()
