import math
import os
import torch
from typing import Optional

class OakenQuantizer:
    QUANTIZE_BITS = 4
    OUTLIER_BITS = 5
    FLOAT_TOLERANCE = 1e-6
    
    @classmethod
    def get_outlier_threshold(cls, input_tensor: torch.Tensor, threshold_lower: float, threshold_upper: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        outlier_mask = torch.logical_or(input_tensor <= threshold_lower, threshold_upper <= input_tensor)

        outlier = input_tensor * outlier_mask
        inlier = input_tensor * ~outlier_mask

        return inlier, outlier, outlier_mask

    @classmethod
    def get_multigroup_threshold(cls, input_tensor: torch.Tensor, threshold_lowers: list[float], threshold_uppers: list[float]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if len(threshold_lowers) < 2:
            raise ValueError("At least two threshold groups are required")
        if len(threshold_lowers) != len(threshold_uppers):
            raise ValueError("Lower and upper threshold lists must have equal lengths")
        threshold_lowers = [float(value) for value in threshold_lowers]
        threshold_uppers = [float(value) for value in threshold_uppers]
        if not all(math.isfinite(value) for value in (*threshold_lowers, *threshold_uppers)):
            raise ValueError("Threshold values must be finite")

        # The final stored threshold pair is not used to construct a mask.
        # Validate the active intervals, while allowing zero-width intervals
        # caused by tied activation values.
        active_intervals = len(threshold_lowers) - 1
        for idx in range(active_intervals):
            if threshold_lowers[idx] > threshold_uppers[idx]:
                raise ValueError(f"Invalid threshold interval at group {idx}")
        for idx in range(active_intervals - 1):
            if not (
                threshold_lowers[idx] <= threshold_lowers[idx + 1]
                and threshold_uppers[idx + 1] <= threshold_uppers[idx]
            ):
                raise ValueError(f"Threshold intervals are not nested at group {idx + 1}")

        group_masks = list()
        group_tensors = list()
        prev_thr_low, prev_thr_up = None, None
        for idx, (thr_low, thr_up) in enumerate(zip(threshold_lowers, threshold_uppers)):
            if idx == len(threshold_lowers) - 1: 
                # Inner-most Group
                group_masks.append(mask := torch.logical_and(input_tensor > prev_thr_low, input_tensor < prev_thr_up))
            elif (prev_thr_low is not None) and (prev_thr_up is not None):
                group_masks.append(mask := torch.logical_or(
                    torch.logical_and(prev_thr_low < input_tensor, input_tensor <= thr_low),
                    torch.logical_and(thr_up <= input_tensor, input_tensor < prev_thr_up))
                )
            else:
                # Outer-most Group
                group_masks.append(mask := torch.logical_or(               input_tensor <= thr_low, thr_up <= input_tensor))
            prev_thr_low = thr_low
            prev_thr_up = thr_up

            group_tensors.append(input_tensor * mask)

        return group_tensors, group_masks
    
    @staticmethod
    def uniform_quantization_threshold(tensor, bits: int, minval: torch.Tensor, maxval: torch.Tensor):
        rangeval = maxval - minval

        if isinstance(rangeval, torch.Tensor):
            check_finite = os.environ.get("OAKEN_DEBUG_FINITE") == "1"
            if (tensor.device.type == "cpu" or check_finite) and not torch.isfinite(tensor).all():
                raise ValueError("Quantization input must be finite.")
            if rangeval.device.type == "cpu" or check_finite:
                if not torch.all(torch.isfinite(rangeval)):
                    input_nonfinite = torch.count_nonzero(~torch.isfinite(tensor)).item()
                    min_nonfinite = torch.count_nonzero(~torch.isfinite(minval)).item()
                    max_nonfinite = torch.count_nonzero(~torch.isfinite(maxval)).item()
                    raise ValueError(
                        "Quantization range must be finite "
                        f"(input_nonfinite={input_nonfinite}, "
                        f"min_nonfinite={min_nonfinite}, max_nonfinite={max_nonfinite})."
                    )
            zero_range = rangeval == 0
            safe_range = torch.where(zero_range | ~torch.isfinite(rangeval), torch.ones_like(rangeval), rangeval)
        else:
            if not math.isfinite(rangeval):
                raise ValueError("Quantization range must be finite.")
            if rangeval == 0:
                # A constant tensor is already exactly representable; avoid
                # dividing by zero and preserve its value.
                return tensor
            zero_range = None
            safe_range = rangeval

        qx = (2 ** bits - 1) / safe_range
        offset = minval * qx
        quantized = torch.round(qx * tensor - offset)
        quantized = torch.nan_to_num(quantized, nan=2 ** bits - 1)
        dequantized = (quantized + offset) / qx

        if isinstance(qx, torch.Tensor) and qx.dtype == torch.float16:
            # Compute a stable alternative without a host synchronization.
            # Use it only for rows where the original FP16 scale overflowed,
            # preserving the original arithmetic for all ordinary rows.
            tensor32 = tensor.float()
            minval32 = minval.float() if isinstance(minval, torch.Tensor) else minval
            maxval32 = maxval.float() if isinstance(maxval, torch.Tensor) else maxval
            range32 = maxval32 - minval32
            zero_range32 = range32 == 0
            safe_range32 = torch.where(zero_range32 | ~torch.isfinite(range32), torch.ones_like(range32), range32)
            qx32 = (2 ** bits - 1) / safe_range32
            offset32 = minval32 * qx32
            quantized32 = torch.round(qx32 * tensor32 - offset32)
            quantized32 = torch.nan_to_num(quantized32, nan=2 ** bits - 1)
            dequantized32 = (quantized32 + offset32) / qx32
            dequantized32 = torch.where(zero_range32, tensor32, dequantized32)
            overflow_scale = (
                ~torch.isfinite(qx)
                | ~torch.isfinite(offset)
                | ~torch.isfinite(dequantized)
            )
            dequantized = torch.where(overflow_scale, dequantized32.to(dtype=tensor.dtype), dequantized)

        if zero_range is not None:
            # Per-row groups can be constant (commonly all-zero rows). Those
            # rows have no quantization range, so retain their exact values.
            dequantized = torch.where(zero_range, tensor, dequantized)
        return dequantized

    @staticmethod
    def uniform_quantization(tensor, bits: int):
        maxval = torch.max(tensor).cpu().item()
        minval = torch.min(tensor).cpu().item()
        return OakenQuantizer.uniform_quantization_threshold(tensor, bits, minval, maxval)
    
    @classmethod
    def downsample_mantissa(cls, tensor):
        int16_tensor = tensor.view(torch.int16)
        truncated = int16_tensor & 0b1_11111_1110_0000_00
        return truncated.view(torch.float16)

class MultiThresholdTokenwiseQuantizer(OakenQuantizer):
    @classmethod
    def downsample(cls, input_tensor: torch.Tensor, threshold_lowers: list[float], threshold_uppers: list[float],
                    quantize_outlier: bool=False, use_group_shift: bool=True) -> tuple[torch.Tensor, list[float], torch.Tensor]:
        grouped_tensors, masks = cls.get_multigroup_threshold(input_tensor, threshold_lowers, threshold_uppers)
        result_tensor = torch.zeros_like(input_tensor).to(input_tensor.device).half()

        if quantize_outlier:
            # Quantize inner-most group
            minval_tensor = torch.min(grouped_tensors[-1], dim=-1).values.unsqueeze(-1)
            maxval_tensor = torch.max(grouped_tensors[-1], dim=-1).values.unsqueeze(-1)
            grouped_tensors[-1] = cls.uniform_quantization_threshold(grouped_tensors[-1], cls.OUTLIER_BITS, minval_tensor, maxval_tensor)

            # Quantize outer groups
            for idx in range(len(threshold_lowers) - 1):
                threshold_lower_tensor = torch.tensor(threshold_lowers[idx]).to(input_tensor.device).half()
                threshold_upper_tensor = torch.tensor(threshold_uppers[idx]).to(input_tensor.device).half()

                higher_mask = grouped_tensors[idx] > 0
                lower_mask = grouped_tensors[idx] < 0
                higher_outlier = grouped_tensors[idx] * higher_mask
                lower_outlier = grouped_tensors[idx] * lower_mask

                if use_group_shift:
                    higher_outlier -= threshold_upper_tensor
                    lower_outlier -= threshold_lower_tensor

                if idx == len(threshold_lowers) - 2:
                    total_outlier = cls.uniform_quantization(higher_outlier * higher_mask + lower_outlier * lower_mask, cls.QUANTIZE_BITS)
                else:
                    total_outlier = cls.uniform_quantization(higher_outlier * higher_mask + lower_outlier * lower_mask, cls.OUTLIER_BITS)

                higher_outlier = total_outlier * higher_mask
                lower_outlier = total_outlier * lower_mask
                
                if use_group_shift:
                    higher_outlier += threshold_upper_tensor
                    lower_outlier += threshold_lower_tensor

                grouped_tensors[idx] = (higher_outlier * higher_mask) + (lower_outlier * lower_mask)
        else:
            # Quantize middle_group
            minval_tensor = torch.min(grouped_tensors[-2], dim=-1).values.unsqueeze(-1)
            maxval_tensor = torch.max(grouped_tensors[-2], dim=-1).values.unsqueeze(-1)
            grouped_tensors[-2] = cls.uniform_quantization_threshold(grouped_tensors[-2], cls.QUANTIZE_BITS, minval_tensor, maxval_tensor)

        # heat_map = torch.zeros_like(input_tensor)
        for idx, (tensor, mask) in enumerate(zip(grouped_tensors, masks)):
            result_tensor += tensor * mask
            # heat_map += idx * mask
        heat_map = None

        # Keep these scalar counts on-device; callers can aggregate them and
        # transfer once after evaluation instead of synchronizing the GPU for
        # every projection hook.
        val_frac = [torch.count_nonzero(mask).to(torch.float32) / torch.numel(mask) for mask in masks]
        return (result_tensor, val_frac, heat_map)
