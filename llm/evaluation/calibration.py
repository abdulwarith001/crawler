"""
CalibrationEvaluator: Computes Expected Calibration Error (ECE) and probabilistic reliability metrics.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass
class CalibrationBin:
    bin_index: int
    bin_lower: float
    bin_upper: float
    sample_count: int
    mean_confidence: float
    mean_accuracy: float
    absolute_gap: float


class CalibrationEvaluator:
    """
    Computes Expected Calibration Error (ECE) and binned confidence distributions.
    """

    @staticmethod
    def compute_ece(
        confidences: List[float],
        accuracies: List[bool],
        num_bins: int = 10,
    ) -> Dict[str, Any]:
        """
        Computes ECE, MCE, and binned reliability diagram points.
        """
        if not confidences or len(confidences) != len(accuracies):
            return {"ece": 0.0, "mce": 0.0, "sample_count": 0, "bins": []}

        confs = np.array(confidences, dtype=np.float64)
        accs = np.array(accuracies, dtype=np.float64)
        total_n = len(confs)

        bin_boundaries = np.linspace(0.0, 1.0, num_bins + 1)
        bins_data: List[CalibrationBin] = []
        weighted_ece = 0.0
        max_gap = 0.0

        for b in range(num_bins):
            lower = bin_boundaries[b]
            upper = bin_boundaries[b + 1]

            if b == num_bins - 1:
                mask = (confs >= lower) & (confs <= upper)
            else:
                mask = (confs >= lower) & (confs < upper)

            bin_n = int(np.sum(mask))
            if bin_n > 0:
                bin_acc = float(np.mean(accs[mask]))
                bin_conf = float(np.mean(confs[mask]))
                gap = abs(bin_acc - bin_conf)
                weighted_ece += (bin_n / total_n) * gap
                max_gap = max(max_gap, gap)
            else:
                bin_acc = 0.0
                bin_conf = (lower + upper) / 2.0
                gap = 0.0

            bins_data.append(
                CalibrationBin(
                    bin_index=b,
                    bin_lower=round(lower, 2),
                    bin_upper=round(upper, 2),
                    sample_count=bin_n,
                    mean_confidence=round(bin_conf, 4),
                    mean_accuracy=round(bin_acc, 4),
                    absolute_gap=round(gap, 4),
                )
            )

        return {
            "expected_calibration_error": round(float(weighted_ece), 4),
            "max_calibration_error": round(float(max_gap), 4),
            "total_samples": total_n,
            "overall_mean_confidence": round(float(np.mean(confs)), 4),
            "overall_accuracy": round(float(np.mean(accs)), 4),
            "bins": [
                {
                    "bin": b.bin_index,
                    "range": f"[{b.bin_lower:.2f}, {b.bin_upper:.2f}]",
                    "count": b.sample_count,
                    "confidence": b.mean_confidence,
                    "accuracy": b.mean_accuracy,
                    "gap": b.absolute_gap,
                }
                for b in bins_data
            ],
        }
