from typing import Dict
from .models import Snapshot

def adapt_weights(snapshot: Snapshot) -> Dict[str, float]:
    """
    Coordination Layer: Adaptive dynamic parameter tuning.
    Adjusts objective weights based on disturbance events for the Platoon Layer.
    """
    # Default weights for normal operation
    w_align = 0.8
    w_balance = 1.2
    w_signal = 0.2
    
    has_severe_disturbance = False
    
    for event in snapshot.events:
        if not event.active:
            continue
        
        # Determine severity of the event
        if event.event_type == "DELAY" and event.severity > 10.0:
            has_severe_disturbance = True
        elif event.event_type == "SPEED_LIMIT" and event.severity < 5.0: # e.g. < 18 km/h
            has_severe_disturbance = True
            
    if has_severe_disturbance:
        # Prioritize passing the disturbance safely over strict headway alignment
        w_align *= 0.5
        w_balance *= 0.5
        # Be slightly more willing to adjust the signal to clear the queue/disturbance
        w_signal *= 0.8
        
    return {
        "w_align": w_align,
        "w_balance": w_balance,
        "w_signal": w_signal,
        "w_dwell": 0.02,
        "w_exec": 0.4,
        "w_jerk": 0.1,
        "hard_penalty": 200.0
    }
