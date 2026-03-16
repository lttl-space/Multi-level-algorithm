from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import time
from datetime import datetime
from typing import Any, Dict, Optional

from hierarchical_controller import HierarchicalController
from hierarchical_controller.real_vehicle_adapter import load_snapshot_from_control_frame


def _plan_to_control_frame_output(
    *,
    frame_id: Optional[int],
    plan: Any,
    compute_latency_ms: float,
) -> Dict[str, Any]:
    # Map Plan -> user-facing control_frame_output.json shape (global mode).
    # Notes:
    # - If doc mode exposes a per-TLS vector, pick the most impactful TLS action as an example V2I output.
    # - Otherwise, if plan.debug contains per_vehicle_signal_request, pick the highest-priority request.
    signal_request = None
    try:
        dbg = getattr(plan, "debug", None) or {}
        doc_global_signal = dict(dbg.get("doc_global_signal") or {})
        tls_vector = dict(doc_global_signal.get("tls_vector") or {})
        best_req = None
        if tls_vector:
            for tl_id, req in tls_vector.items():
                if not isinstance(req, dict):
                    continue
                score = (
                    int(req.get("vehicle_count") or 0),
                    float(req.get("delta_t") or 0.0),
                    float(req.get("signal_gain") or 0.0),
                )
                if best_req is None or tuple(score) > tuple(best_req[0]):
                    best_req = (score, {"tl_id": tl_id, **dict(req)})
        if best_req is None:
            reqs = dbg.get("per_vehicle_signal_request") or {}
            if isinstance(reqs, dict) and reqs:
                for _veh_id, req in reqs.items():
                    if not isinstance(req, dict):
                        continue
                    score = (
                        float(req.get("priority_score", 0.0) or 0.0),
                        float(req.get("delta_t", 0.0) or 0.0),
                    )
                    if best_req is None or tuple(score) > tuple(best_req[0]):
                        best_req = (score, req)
        if best_req is not None:
            req = dict(best_req[1])
            signal_request = {
                "intersection_id": str(req.get("tl_id") or ""),
                "action": str(req.get("action") or "KEEP"),
                "param_delta_t": float(req.get("delta_t") or 0.0),
                "priority_level": 1,
            }
    except Exception:
        signal_request = None

    predicted = list(getattr(plan, "predicted_headways", []) or [])
    per_vehicle = list(getattr(plan, "per_vehicle", []) or [])

    stop_dwell_by_id: Dict[str, Any] = {}
    try:
        dbg = getattr(plan, "debug", None) or {}
        stop_dwell_by_id = dict((dbg.get("stop_dwell") or {}).get("per_vehicle") or {})
    except Exception:
        stop_dwell_by_id = {}

    fleet_control = []
    for i, vp in enumerate(per_vehicle):
        veh_id = str(getattr(vp, "veh_id"))
        headway = None
        if i < len(predicted):
            headway = float(predicted[i])
        dwell_dbg = stop_dwell_by_id.get(veh_id) if isinstance(stop_dwell_by_id, dict) else None
        if not isinstance(dwell_dbg, dict):
            dwell_dbg = {}
        fleet_control.append(
            {
                "veh_id": veh_id,
                "control_cmd": {
                    "target_speed_mps": float(getattr(vp, "target_speed")),
                    "target_accel_mps2": float(getattr(vp, "target_accel")),
                    "exec_speed_cmd_mps": float(getattr(vp, "exec_speed_cmd")),
                    "extra_dwell_s": float(getattr(vp, "extra_dwell_cmd")),
                },
                "debug_info": {
                    "target_toa_abs": float(getattr(vp, "target_toa")),
                    "exec_mode": str(getattr(vp, "exec_mode")),
                    "predicted_headway_s": headway,
                    # Predictive stop dwell suggestion (latched before entering the stop).
                    "planned_stop_dwell_total_s": dwell_dbg.get("planned_total_dwell_s"),
                    "planned_stop_extra_hold_s": dwell_dbg.get("planned_extra_hold_s"),
                    "stop_dwell_latched": dwell_dbg.get("latched"),
                    "stop_dwell_trigger_time_abs": dwell_dbg.get("trigger_time_abs"),
                },
            }
        )

    cost = None
    try:
        bd = dict(getattr(plan, "objective_breakdown", {}) or {})
        cost = float(bd.get("J_total")) if "J_total" in bd else None
    except Exception:
        cost = None

    return {
        "header": {
            "timestamp": float(getattr(plan, "t_now")),
            "frame_id": frame_id,
            "compute_latency_ms": int(round(float(compute_latency_ms))),
            "status": "OK",
        },
        "signal_request": signal_request,
        "fleet_control": fleet_control,
        "system_meta": {
            "infeasible_flag": bool(getattr(plan, "infeasible_flag", False)),
            "optimization_cost": cost,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline demo: real-vehicle JSON -> Snapshot -> global plan.")
    parser.add_argument("--config", required=True, help="Path to controller_config.json.")
    parser.add_argument("--input", required=True, help="Path to control_frame_input.json.")
    parser.add_argument(
        "--out-dir",
        default="results/real_vehicle_demo",
        help="Base output directory (default: results/real_vehicle_demo/<timestamp>/).",
    )
    parser.add_argument("--out-plan", default="", help="Output path for internal Plan JSON (default: <out-dir>/plan_internal.json).")
    parser.add_argument(
        "--out-control-frame",
        default="",
        help="Output path for mapped control_frame_output.json (default: <out-dir>/control_frame_output.json).",
    )
    args = parser.parse_args()

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(str(args.out_dir), timestamp_str)
    os.makedirs(run_dir, exist_ok=True)
    out_plan_path = str(args.out_plan) if args.out_plan else os.path.join(run_dir, "plan_internal.json")
    out_cf_path = (
        str(args.out_control_frame) if args.out_control_frame else os.path.join(run_dir, "control_frame_output.json")
    )

    parsed = load_snapshot_from_control_frame(
        control_frame_input_path=str(args.input),
        controller_config_path=str(args.config),
    )

    controller = HierarchicalController()
    t0 = time.perf_counter()
    plan = controller.step_fleet(parsed.snapshot)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    # Dump internal plan (dataclass -> dict)
    with open(out_plan_path, "w", encoding="utf-8") as f:
        json.dump(asdict(plan), f, indent=2, ensure_ascii=False)

    # Dump mapped control-frame output (user protocol)
    out = _plan_to_control_frame_output(frame_id=parsed.meta.frame_id, plan=plan, compute_latency_ms=dt_ms)
    with open(out_cf_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(
        f"[demo] OK frame_id={parsed.meta.frame_id} vehicles={len(parsed.snapshot.vehicles)} "
        f"latency_ms={dt_ms:.1f} out_dir={run_dir} out_plan={out_plan_path} out_cf={out_cf_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
