# 分层级算法所需数据与当前获取/执行方式

## 1) 算法输入（`hierarchical_controller` 约定）

每个控制步以 `Snapshot` 为输入（见 `hierarchical_controller/models.py`）：

- **车辆状态** `VehicleState`（按“尾车→头车”排序）：
  - `dist_to_stopline`：到最近停车线距离（m）
  - `speed` / `accel`：当前速度/加速度（m/s, m/s^2）
  - `at_stop` / `dwell_elapsed`：是否在站停、已停站时间（s）
  - `front_gap` / `front_rel_speed`：跟车距离与相对速度（可选）
  - `pending_stop_duration`：当前路段站点的预估停车时间（s）
  - `global_distance`：全局累计距离（m，用于环形时距）

- **信号状态** `SignalState`：
  - `cycle`、`green_start_abs`、`green_end_abs` 为绝对时间（秒）
  - `green_segments_abs` 可选（用于非连续绿段）
  - `confidence` 表示信号状态可信度

- **控制参数** `ControllerConfig`：
  - 速度/加速度/jerk 约束：`v_min/v_max/a_min/a_max/jerk_max`
  - 车头时距约束：`H_target` / `h_min`
  - 信号微调：`delta_t_max`
  - 搜索参数：`horizon_cycles/top_m/sample_per_window/switch_penalty`
  - 执行参数：`max_extra_dwell/safety_gap_min`
  - 环形长度：`route_length`

可选：`global_spacetime_gaps`（来自历史轨迹的时距估计）。

## 2) 当前数据如何获取（`network_extractor.py` + `run_algorithm_test.py`）

- **路段距离**：使用 `traci.vehicle.getNextTLS()` 获取最近 TLS 的距离。
- **绿窗模型**：通过 `trafficlight.getAllProgramLogics()` 解析周期；有条件时使用 `get_green_segments_abs()` 生成多绿段。
- **停站信息**：由 `taiheqiao.add.xml` 的站点配置 + 当前停站状态合成 `pending_stop_duration`。
- **跟驰信息**：用 `traci.vehicle.getLeader()` 采集 `front_gap` / `front_rel_speed`。
- **环形距离**：由 `MetricsCollector` 计算的 `global_distance` 作为环形时距基准。

## 3) 输出与执行（`run_algorithm_test.py`）

- **L2 输出**：`Plan`（每路口一个），含 `signal_action` 与每车 `target_toa`。
- **L0 执行**：将 `target_toa` 转为 `exec_speed_cmd`，并做 v/a/jerk/安全夹紧。
- **仿真实施**：
  - 速度：`traci.vehicle.setMaxSpeed(bus_id, exec_speed_cmd)`
  - 信号：`traci.trafficlight.setPhaseDuration()`，受 `--tl-control-min-interval` 限制

## 4) 数据质量检查

- 使用 `--strict-data` 可在关键数据缺失时直接中止。
- 查看 `results/algo_debug_snapshot.json` 的 `data_quality` 字段定位异常。
