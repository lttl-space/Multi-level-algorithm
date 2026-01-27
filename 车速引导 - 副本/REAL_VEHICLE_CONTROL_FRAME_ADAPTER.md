# global 实车控制帧 → `Snapshot` 适配器（Adapter）

本项目核心算法（`hierarchical_controller`）的输入固定为 `models.py::Snapshot`。为保证**核心逻辑不修改**即可对接实车数据，本仓库提供一个适配器层，把外部协议 `control_frame_input.json` 解析为 `Snapshot`。

- 适配器代码：`hierarchical_controller/real_vehicle_adapter.py`
- 核心输入模型：`hierarchical_controller/models.py::Snapshot`
- global 入口：`hierarchical_controller/controller.py::HierarchicalController.step_fleet(snapshot)`

---

## 1) 外部输入文件（建议名）：`control_frame_input.json`

适配器支持你给出的结构（字段名含单位）：

- `header.timestamp`：Unix Timestamp（秒，浮点）→ **必须**作为 `Snapshot.t_now`
- `vehicles[].state.*`：车辆自车状态（速度、加速度、里程、控制视距等）
- `vehicles[].perception.*`：可选（前车间距/相对速度）
- `vehicles[].v2x_info.*`：可选（下一路口距离/剩余时间/绿窗）
- `signal_info.green_windows`：全局层面的绿窗段（用于 `Snapshot.signal` 校验；并可作为 `v2x_info` 绿窗的兜底来源）

> 注意：算法内部要求所有时间字段同一绝对时间轴（`t_now`/绿窗 `start_abs/end_abs`/输出 `target_toa`）。

---

## 2) 静态配置（建议名）：`controller_config.json`

你要求“每帧不传 ControllerConfig”，适配器按此设计：`ControllerConfig` 在初始化时从 JSON 文件加载一次。

该 JSON 的 key **需与 `ControllerConfig` 字段同名**，例如：

```json
{
  "v_min": 2.78,
  "v_max": 13.89,
  "a_min": -2.0,
  "a_max": 1.5,
  "jerk_max": 1.0,
  "H_target": 60.0,
  "h_min": 10.0,
  "delta_t_max": 10.0,
  "horizon_cycles": 3,
  "top_m": 6,
  "time_step": 1.0,
  "sample_per_window": 5,
  "switch_penalty": 0.2,
  "max_extra_dwell": 20.0,
  "safety_gap_min": 5.0,
  "route_length": 3000.0,
  "v_cruise": 4.17
}
```

---

## 3) 字段映射（外部协议 → 核心模型）

### 3.1 顶层映射

| 外部字段 | 核心字段 | 说明 |
|---|---|---|
| `header.timestamp` | `Snapshot.t_now` | **必需**（Unix 秒） |
| `header.intersection_id` | （不直接使用） | global 内部建议固定 `"FLEET"` 作为记忆 key |
| `signal_info.*` | `Snapshot.signal` | global 模式主要用于 `validate()` 通过 |
| （静态文件）`controller_config.json` | `Snapshot.config` | 初始化加载一次 |

适配器会把 `Snapshot.intersection_id` 固定为 `GlobalAdapterOptions.fleet_intersection_id`（默认 `"FLEET"`），避免因为路口 ID 变化导致控制器内部“上一帧记忆/jerk 记忆”频繁切换。

### 3.2 车辆映射

| 外部字段 | 核心字段 | 必需 | 说明 |
|---|---|---:|---|
| `vehicles[].veh_id` | `VehicleState.veh_id` | 是 | 车辆唯一 ID |
| `vehicles[].order_index` | `VehicleState.order_index` | 是 | **必须严格为 0..N-1 连续，且 0=尾车，N-1=首车** |
| `state.global_distance` | `VehicleState.global_distance` | 是（global） | 跨车一致的线路坐标/累计里程 |
| `state.dist_to_stopline` | `VehicleState.dist_to_stopline` | 是 | global 下作为“控制视距/目标点距离 D” |
| `state.speed_mps` | `VehicleState.speed` | 是 | m/s |
| `state.accel_mps2` | `VehicleState.accel` | 否 | m/s²（可为 null） |
| `state.at_stop` | `VehicleState.at_stop` | 是 | 只表示“站内服务”，不要把红灯停车当驻站 |
| `state.dwell_elapsed_s` | `VehicleState.dwell_elapsed` | 是 | s |
| `state.pending_stop_remaining_s` | `VehicleState.pending_stop_duration` | at_stop=true 时强制 | s；缺失会导致站内/出站阶段速度反算异常 |
| `perception.front_gap_m` | `VehicleState.front_gap` | 否 | m（可为 null） |
| `perception.front_rel_speed_mps` | `VehicleState.front_rel_speed` | 否 | m/s（可为 null） |
| `v2x_info.next_tl_*` | `VehicleState.next_tl_*` | 否 | 仅用于绿窗约束/诊断（可缺省） |

### 3.3 绿窗兜底逻辑

- 若 `v2x_info` 自身提供 `green_windows`/`next_green_windows`，适配器会解析为 `VehicleState.next_tl_green_segments_abs`。
- 若未提供，但 `v2x_info.next_tl_id == header.intersection_id` 且 `signal_info.green_windows` 存在，则用 `signal_info.green_windows` 作为 `next_tl_green_segments_abs` 的兜底。

---

## 4) 使用方式

### 4.1 代码调用（推荐）

```python
from hierarchical_controller.real_vehicle_adapter import load_snapshot_from_control_frame

parsed = load_snapshot_from_control_frame(
    control_frame_input_path="control_frame_input.json",
    controller_config_path="controller_config.json",
)
snapshot = parsed.snapshot
```

### 4.1.1 仓库内示例数据（可直接跑通）

示例文件位于 `real_vehicle_examples/`：

- `real_vehicle_examples/controller_config.json`
- `real_vehicle_examples/control_frame_input_basic.json`（3 车行驶场景）
- `real_vehicle_examples/control_frame_input_stop.json`（含 at_stop + pending_stop_remaining_s 场景）
- `real_vehicle_examples/control_frame_input_approach_stop.json`（触发“进站前一次性驻站时间建议”的场景）

### 4.2 命令行验证（适配结果自检）

```bash
python -m hierarchical_controller.real_vehicle_adapter \
  --config controller_config.json \
  --input control_frame_input.json \
  --dump-snapshot snapshot_internal.json
```

`snapshot_internal.json` 会把 `Snapshot/VehicleState/SignalState/ControllerConfig` 以 JSON 形式落盘，便于你和上游数据融合模块做字段对齐排查。

### 4.3 离线跑一帧 global 算法（含输出映射示例）

```bash
python run_real_vehicle_global_demo.py \
  --config real_vehicle_examples/controller_config.json \
  --input real_vehicle_examples/control_frame_input_basic.json \
  --out-plan plan_internal.json \
  --out-control-frame control_frame_output.json
```

- `plan_internal.json`：核心 `Plan` 的直接序列化（用于核对 `exec_speed_cmd/exec_mode/target_toa`）
- `control_frame_output.json`：把 `Plan` 映射到你定义的输出协议结构（仅示例，用于联调）

> 预测式驻站建议输出位置：`plan.debug["stop_dwell"]["per_vehicle"][veh_id]`；demo 会把它映射到 `control_frame_output.json` 的 `fleet_control[].debug_info.planned_stop_dwell_total_s`。
