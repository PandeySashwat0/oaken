import unittest

import torch

from src.oaken.quantize import MultiThresholdTokenwiseQuantizer, OakenQuantizer


class UniformQuantizationThresholdTests(unittest.TestCase):
    def test_all_zero_tensor_with_tensor_range_is_preserved(self):
        tensor = torch.zeros((2, 8), dtype=torch.float16)
        bounds = torch.zeros((2, 1), dtype=torch.float16)

        result = OakenQuantizer.uniform_quantization_threshold(tensor, 5, bounds, bounds)

        self.assertTrue(torch.isfinite(result).all().item())
        torch.testing.assert_close(result, tensor, rtol=0, atol=0)

    def test_constant_nonzero_rows_are_preserved(self):
        tensor = torch.tensor([[2.0] * 4, [-3.0] * 4], dtype=torch.float16)
        bounds = tensor[:, :1]

        result = OakenQuantizer.uniform_quantization_threshold(tensor, 4, bounds, bounds)

        self.assertTrue(torch.isfinite(result).all().item())
        torch.testing.assert_close(result, tensor, rtol=0, atol=0)

    def test_mixed_degenerate_and_non_degenerate_rows(self):
        tensor = torch.tensor([[0.0] * 4, [0.0, 0.25, 0.5, 1.0]], dtype=torch.float32)
        minval = tensor.min(dim=-1).values.unsqueeze(-1)
        maxval = tensor.max(dim=-1).values.unsqueeze(-1)

        result = OakenQuantizer.uniform_quantization_threshold(tensor, 4, minval, maxval)

        self.assertTrue(torch.isfinite(result).all().item())
        torch.testing.assert_close(result[0], tensor[0], rtol=0, atol=0)

        # The non-degenerate row must retain the pre-fix calculation exactly.
        old_range = maxval[1] - minval[1]
        old_qx = (2**4 - 1) / old_range
        old_offset = minval[1] * old_qx
        old_quantized = torch.round(old_qx * tensor[1] - old_offset)
        old_quantized = torch.nan_to_num(old_quantized, nan=2**4 - 1)
        expected = (old_quantized + old_offset) / old_qx
        torch.testing.assert_close(result[1], expected, rtol=0, atol=0)

    def test_scalar_zero_range_is_preserved(self):
        tensor = torch.zeros((2, 4), dtype=torch.float16)

        result = OakenQuantizer.uniform_quantization(tensor, 4)

        self.assertTrue(torch.isfinite(result).all().item())
        torch.testing.assert_close(result, tensor, rtol=0, atol=0)

    def test_small_float16_range_uses_finite_scale_fallback(self):
        tensor = torch.tensor([[0.0, 0.0001, 0.0002]], dtype=torch.float16)
        minval = tensor.min(dim=-1).values.unsqueeze(-1)
        maxval = tensor.max(dim=-1).values.unsqueeze(-1)

        result = OakenQuantizer.uniform_quantization_threshold(tensor, 4, minval, maxval)

        self.assertTrue(torch.isfinite(result).all().item())
        # Reference the same quantization formula in FP32, then cast back.
        tensor32, min32, max32 = tensor.float(), minval.float(), maxval.float()
        qx32 = (2**4 - 1) / (max32 - min32)
        offset32 = min32 * qx32
        quantized32 = torch.round(qx32 * tensor32 - offset32)
        expected = ((quantized32 + offset32) / qx32).to(dtype=tensor.dtype)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_ordinary_float16_range_matches_original_scalar_path(self):
        tensor = torch.tensor([[-1.0, -0.5, 0.0, 0.5, 1.0]], dtype=torch.float16)
        minval = tensor.min(dim=-1).values.unsqueeze(-1)
        maxval = tensor.max(dim=-1).values.unsqueeze(-1)

        result = OakenQuantizer.uniform_quantization_threshold(tensor, 4, minval, maxval)

        old_minval, old_maxval = minval.item(), maxval.item()
        old_qx = (2**4 - 1) / (old_maxval - old_minval)
        old_offset = old_minval * old_qx
        old_quantized = torch.round(old_qx * tensor - old_offset)
        old_quantized = torch.nan_to_num(old_quantized, nan=2**4 - 1)
        expected = (old_quantized + old_offset) / old_qx
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_non_finite_range_fails_clearly(self):
        tensor = torch.ones((1, 4), dtype=torch.float32)
        bounds = torch.tensor([[float("nan")]])

        with self.assertRaisesRegex(ValueError, "range must be finite"):
            OakenQuantizer.uniform_quantization_threshold(tensor, 4, bounds, bounds)

    def test_non_finite_input_fails_clearly(self):
        tensor = torch.tensor([[1.0, float("nan")]], dtype=torch.float32)
        bounds = torch.tensor([[0.0]])

        with self.assertRaisesRegex(ValueError, "input must be finite"):
            OakenQuantizer.uniform_quantization_threshold(tensor, 4, bounds, bounds + 1)

    def test_multithreshold_all_zero_input_stays_finite(self):
        tensor = torch.zeros((2, 8), dtype=torch.float16)

        result, group_fractions, _ = MultiThresholdTokenwiseQuantizer.downsample(
            tensor,
            threshold_lowers=[-1.0, -0.5, 0.0],
            threshold_uppers=[1.0, 0.5, 0.25],
            quantize_outlier=True,
        )

        self.assertTrue(torch.isfinite(result).all().item())
        torch.testing.assert_close(result, tensor, rtol=0, atol=0)
        self.assertAlmostEqual(float(sum(group_fractions)), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
