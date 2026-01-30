
import json
import os
import sys

# Add project root to path
sys.path.append(os.getcwd())

from hierarchical_controller.kafka_adapter import KafkaStateAdapter, KafkaAdapterConfig, convert_plan_to_control_data
from hierarchical_controller.models import ControllerConfig, Plan, SignalAction, SignalActionType

def test():
    # Mock data based on user example
    mock_participants = {
        "participantTrajectories": [
            {
                "role": "仿真车",
                "value": [
                    {
                        "id": "101",
                        "longitude": 116.488859, # P1
                        "latitude": 39.729864,
                        "speed": 36, # 10 m/s
                    },
                    {
                        "id": "102",
                        "longitude": 116.488159, # P2 (Closer?)
                        "latitude": 39.728790,
                        "speed": 30, # 8.3 m/s
                    }
                ]
            }
        ]
    }
    
    mock_signal = {
        "trafficSignalId": "c1",
        "greenRemainTime": 15,
        "phasePosition": 1,
        "periods": 120
    }
    
    # Config
    cfg = ControllerConfig(
        v_min=2.0, v_max=15.0, a_min=-3.0, a_max=2.0, jerk_max=2.0,
        H_target=10.0, h_min=5.0, delta_t_max=5.0, horizon_cycles=2,
        top_m=3, time_step=0.1, sample_per_window=5, switch_penalty=0.1,
        max_extra_dwell=10.0, safety_gap_min=5.0
    )
    
    adapter_cfg = KafkaAdapterConfig(
        net_file="taiheqiao/guoqi.net.xml",
        junction_map={'c1': 'J4'} # Dummy map
    )
    
    adapter = KafkaStateAdapter(cfg, adapter_cfg)
    
    print("Parsing messages...")
    snapshot = adapter.parse_messages(mock_participants, mock_signal)
    
    print(f"Snapshot created: T={snapshot.t_now}, Vehicles={len(snapshot.vehicles)}")
    for v in snapshot.vehicles:
        print(f"  Veh {v.veh_id}: Dist={v.dist_to_stopline:.2f}m, Speed={v.speed:.2f}m/s, Gap={v.front_gap}")
        
    print(f"Signal: Cycle={snapshot.signal.cycle}, GreenEnd={snapshot.signal.green_end_abs:.2f}")

    # Test Plan Conversion
    dummy_plan = Plan(
        t_now=snapshot.t_now,
        intersection_id="c1",
        signal_action=SignalAction(action="GREEN_EXTEND", delta_t=10.0), # Extend 10s
        per_vehicle=[],
        predicted_headways=[],
        objective_breakdown={},
        infeasible_flag=False
    )
    
    control_msg = convert_plan_to_control_data(dummy_plan, traffic_light_id=1)
    print("Control Message:", json.dumps(control_msg, indent=2))

if __name__ == "__main__":
    test()
