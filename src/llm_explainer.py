"""Offline anomaly explanation utilities for maintenance-friendly output."""

from __future__ import annotations

from typing import Dict, Optional


def _safe_float(value: object, default: float = 0.0) -> float:
    """Convert unknown inputs to float safely."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def explain_prediction(result: Dict[str, object], threshold: Optional[float] = None) -> str:
    """Return a concise 2-3 sentence explanation for anomaly output.

    Expected keys in result:
    - is_anomaly: bool
    - reconstruction_error or error: float
    - Optional vibration features: rms, peak, p2p, mean, std
    """
    error = _safe_float(result.get("reconstruction_error", result.get("error", 0.0)))
    if threshold is None:
        threshold = _safe_float(result.get("threshold"), 0.05)
    else:
        threshold = _safe_float(threshold, 0.05)

    ratio = error / threshold if threshold > 0 else 0.0
    is_anomaly = bool(result.get("is_anomaly", ratio > 1.0))

    rms = _safe_float(result.get("rms"))
    peak = _safe_float(result.get("peak"))
    std = _safe_float(result.get("std"))

    if ratio >= 2.0:
        severity = "critical"
        action = "Plan immediate inspection and possible shutdown to avoid secondary damage."
    elif ratio >= 1.5:
        severity = "high"
        action = "Schedule urgent maintenance this week and increase monitoring frequency."
    elif ratio >= 1.0:
        severity = "moderate"
        action = "Schedule preventive maintenance soon and watch trend progression daily."
    else:
        severity = "low"
        action = "Continue normal operation and keep routine monitoring active."

    if rms > 4.0 and peak > 7.0:
        cause = "The elevated RMS and peak levels suggest possible lubrication loss or internal bearing wear."
    elif std > 1.5:
        cause = "The high variability indicates intermittent contact, looseness, or misalignment."
    else:
        cause = "Feature levels are not extreme, but the reconstruction pattern differs from healthy behavior."

    if is_anomaly:
        first_sentence = (
            f"An anomaly is detected with {severity} severity: reconstruction error is {error:.4f}, "
            f"about {ratio:.2f}x the threshold ({threshold:.4f})."
        )
    else:
        first_sentence = (
            f"No anomaly is currently flagged: reconstruction error is {error:.4f}, "
            f"which is {ratio:.2f}x the threshold ({threshold:.4f})."
        )

    return f"{first_sentence} {cause} {action}"


class AnomalyExplainer:
    """Compatibility wrapper used by the API layer."""

    def __init__(self, provider: str = "rule_based") -> None:
        self.provider = provider

    def explain_anomaly(
        self,
        reconstruction_error: float,
        features: Dict[str, object],
        threshold: float,
        history: Optional[list] = None,
    ) -> Dict[str, str]:
        ratio = reconstruction_error / threshold if threshold > 0 else 0.0

        if ratio >= 2.0:
            severity = "CRITICAL"
        elif ratio >= 1.5:
            severity = "HIGH"
        elif ratio >= 1.0:
            severity = "MEDIUM"
        else:
            severity = "LOW"

        explanation = explain_prediction(
            {
                "is_anomaly": ratio >= 1.0,
                "reconstruction_error": reconstruction_error,
                "threshold": threshold,
                **features,
            },
            threshold=threshold,
        )

        if history:
            explanation = f"{explanation} Recent history suggests a similar trend over {len(history)} prior samples."

        return {
            "severity": severity,
            "explanation": explanation,
        }


if __name__ == "__main__":
    demo = {
        "is_anomaly": True,
        "reconstruction_error": 0.087,
        "threshold": 0.045,
        "rms": 5.2,
        "peak": 8.1,
        "std": 0.8,
    }

    print("=" * 70)
    print("ANOMALY EXPLANATION (OFFLINE)")
    print("=" * 70)
    print(explain_prediction(demo))
