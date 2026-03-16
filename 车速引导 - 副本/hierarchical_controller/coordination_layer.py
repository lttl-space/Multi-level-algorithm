from typing import Dict

from .models import Snapshot


def adapt_weights(snapshot: Snapshot) -> Dict[str, float]:
    """Coordination layer: event-aware adaptive objective weights."""
    # Adaptive baseline weights based on target headway.
    # Smaller headway requires tighter control and faster response.
    H_target = float(getattr(snapshot.config, 'H_target', 120.0))
    headway_factor = max(0.5, min(2.0, 120.0 / H_target))  # 45s→2.67, 120s→1.0, 180s→0.67
    
    # Baseline weights (normal condition).
    # Note: signal weight is applied to (delta_t)^2, so effective weight is lower.
    w_align = 0.8 * headway_factor  # Increase alignment pressure for small headways
    w_balance = 1.2 * headway_factor  # Stronger equalization for tight spacing
    w_signal = 0.08 * headway_factor  # Scaled for squared penalty (equivalent to ~0.8 for linear)
    w_dwell = 0.02 * headway_factor
    w_exec = 0.4
    w_jerk = 0.1
    w_effort = 1.0
    hard_penalty = 200.0

    severe_count = 0
    for event in snapshot.events:
        if not bool(getattr(event, "active", True)):
            continue

        et = str(getattr(event, "event_type", "") or "").upper()
        confidence = max(0.0, min(1.0, float(getattr(event, "confidence", 1.0) or 1.0)))

        if et == "DELAY":
            # DELAY severity uses seconds.
            sev = max(0.0, float(getattr(event, "severity", 0.0) or 0.0))
            ratio = min(1.0, sev / 20.0) * confidence
            # Delay events usually amplify bunching; increase headway-recovery pressure.
            w_align *= 1.0 + 0.50 * ratio
            w_balance *= 1.0 + 0.40 * ratio
            # Allow more signal intervention for recovery (scaled for squared penalty).
            w_signal *= 1.0 + 0.60 * ratio
            w_dwell *= 1.0 + 0.20 * ratio
            if sev >= 10.0:
                severe_count += 1
        elif et == "SPEED_LIMIT":
            # SPEED_LIMIT severity uses effective max speed in m/s (lower means more severe).
            vmax_evt = max(0.1, float(getattr(event, "severity", 999.0) or 999.0))
            # Use 5.56m/s (20km/h) as nominal scenario max to normalize.
            ratio = min(1.0, max(0.0, (5.56 - vmax_evt) / 5.56)) * confidence
            # Under speed bottleneck, relax strict equalization and prioritize feasibility.
            w_align *= 1.0 - 0.35 * ratio
            w_balance *= 1.0 - 0.20 * ratio
            # Increase signal intervention to help vehicles pass bottlenecks efficiently.
            w_signal *= 1.0 + 0.80 * ratio
            w_exec *= 1.0 + 0.15 * ratio
            if vmax_evt < 5.0:
                severe_count += 1
        else:
            # Unknown disturbance: mild robustification.
            w_signal *= 1.05
            w_exec *= 1.05

    if severe_count > 0:
        scale = min(1.0, 0.25 * float(severe_count))
        w_exec *= 1.0 + 0.20 * scale
        w_jerk *= 1.0 + 0.20 * scale
        hard_penalty *= 1.0 + 0.10 * scale

    # Keep the optimizer numerically stable and avoid negative/degenerate weights.
    w_align = max(0.10, float(w_align))
    w_balance = max(0.10, float(w_balance))
    w_signal = max(0.05, float(w_signal))
    w_dwell = max(0.0, float(w_dwell))
    w_exec = max(0.05, float(w_exec))
    w_jerk = max(0.01, float(w_jerk))
    w_effort = max(0.05, float(w_effort))
    hard_penalty = max(10.0, float(hard_penalty))

    return {
        "w_align": float(w_align),
        "w_balance": float(w_balance),
        "w_signal": float(w_signal),
        "w_dwell": float(w_dwell),
        "w_exec": float(w_exec),
        "w_jerk": float(w_jerk),
        "w_effort": float(w_effort),
        "hard_penalty": float(hard_penalty),
    }
